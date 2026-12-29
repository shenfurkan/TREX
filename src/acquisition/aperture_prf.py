"""The official TESS PRF files: validation, retained copies and download."""

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np

from trex.runtime.storage import write_bytes, write_json
from trex.runtime.transport import AcquisitionError


# Official SPOC PRF product geometry, from PRF_BASE_URL + start_s0001/00README.txt and
# start_s0004/00README.txt (STScI).
TESS_PRF_PHYSICAL_PIXELS_PER_AXIS = 13
TESS_PRF_SAMPLES_PER_PIXEL = 9
TESS_PRF_ARRAY_PIXELS_PER_AXIS = TESS_PRF_PHYSICAL_PIXELS_PER_AXIS * TESS_PRF_SAMPLES_PER_PIXEL
PRF_BASE_URL = "https://archive.stsci.edu/missions/tess/models/prf_fitsfiles/"
_GRID_FILE_PATTERN = re.compile(r'href="(tess\d+-prf-(\d)-(\d)-row(\d{4})-col(\d{4})\.fits)"')


def load_empirical_prf_template(path):
    """Load and normalize a finite, nonnegative empirical PRF FITS image."""
    try:
        from astropy.io import fits
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("astropy is required to read the calibrated PRF FITS template") from exc
    try:
        with fits.open(path, memmap=False) as hdul:
            template = np.asarray(hdul[0].data, dtype=float)
    except (OSError, ValueError, IndexError) as exc:
        raise RuntimeError("calibrated PRF template FITS is unreadable") from exc
    if template.ndim != 2 or template.size == 0 or not np.all(np.isfinite(template)) or np.any(template < 0.0):
        raise RuntimeError("calibrated PRF template must be a finite non-negative 2-D image")
    total = float(np.sum(template))
    if total <= 0.0:
        raise RuntimeError("calibrated PRF template has zero total response")
    return template / total


def validate_official_prf_fits(path):
    """Validate documented STScI PRF arrays and metadata without normalizing."""
    from astropy.io import fits

    try:
        with fits.open(path, memmap=False) as hdul:
            primary = hdul[0]
            template = np.asarray(primary.data, dtype=float)
            uncertainty = np.asarray(hdul[1].data, dtype=float)
            samples_per_pixel = int(primary.header["NSAMP"])
            datatype = str(primary.header["DATATYPE"]).strip()
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        raise RuntimeError("official TESS PRF FITS structure is unreadable") from exc
    expected_shape = (TESS_PRF_ARRAY_PIXELS_PER_AXIS, TESS_PRF_ARRAY_PIXELS_PER_AXIS)
    if template.shape != expected_shape or uncertainty.shape != expected_shape:
        raise RuntimeError("official TESS PRF FITS arrays do not match the documented dimensions")
    if samples_per_pixel != TESS_PRF_SAMPLES_PER_PIXEL or datatype != "PRF":
        raise RuntimeError("official TESS PRF FITS metadata does not match the documented product")
    if not np.all(np.isfinite(template)) or np.any(template < 0.0) or not np.any(template > 0.0):
        raise RuntimeError("official TESS PRF image must contain finite non-negative response values")
    if not np.all(np.isfinite(uncertainty)) or np.any(uncertainty < 0.0):
        raise RuntimeError("official TESS PRF uncertainty image must be finite and non-negative")
    return {"array_shape": [int(template.shape[0]), int(template.shape[1])],
            "physical_pixels_per_axis": TESS_PRF_PHYSICAL_PIXELS_PER_AXIS,
            "samples_per_pixel": samples_per_pixel}


def target_detector_position(cube):
    """Resolve target CCD position from the TPF aperture WCS and CRVALnP [pixels].

    Uses the loaded cube's ``aperture_header`` (TPF HDU 2); only a cube without
    it reopens ``cube["path"]``.
    """
    from astropy.io import fits
    from astropy.wcs import WCS

    header = cube["header"]
    try:
        camera = int(header["CAMERA"])
        ccd = int(header["CCD"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("candidate TPF header lacks a usable CAMERA/CCD assignment") from exc
    aperture_header = cube.get("aperture_header")
    if aperture_header is None:
        with fits.open(cube["path"], memmap=False) as hdul:
            aperture_header = hdul[2].header.copy()
    try:
        corner_column = float(aperture_header["CRVAL1P"])
        corner_row = float(aperture_header["CRVAL2P"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("TPF aperture header lacks the physical-WCS CRVAL1P/CRVAL2P keywords") from exc
    wcs = equatorial_celestial_wcs(WCS(aperture_header))
    if wcs is None:
        raise RuntimeError("TPF aperture WCS is not a two-axis equatorial celestial WCS")
    # CRPIX is the target's observation-epoch WCS reference, not RA_OBJ/DEC_OBJ.
    local_x, local_y = (float(value) - 1.0 for value in wcs.wcs.crpix)
    ny, nx = cube["flux"].shape[1:]
    if not (0.0 <= local_x < nx and 0.0 <= local_y < ny):
        raise RuntimeError("target sky position projects outside the ingested TPF cutout")
    if not (math.isfinite(local_x) and math.isfinite(local_y)):
        raise RuntimeError("target pixel position is not finite")
    return {"local_x": local_x, "local_y": local_y, "absolute_column": corner_column + local_x,
            "absolute_row": corner_row + local_y, "camera": camera, "ccd": ccd}


def _retained_official_prf(output, position, sector, camera, ccd):
    """Reuse a validated PRF product retained for the same detector grid selection."""
    for manifest in sorted(output.glob("prf_query_*.json")):
        try:
            record = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (not isinstance(record, dict) or record.get("status") != "available"
                or record.get("sector") != sector or record.get("camera") != camera
                or record.get("ccd") != ccd):
            continue
        listing = record.get("listing")
        product = record.get("product")
        if not isinstance(listing, dict) or not isinstance(product, dict):
            continue
        listing_name, product_name = listing.get("path"), product.get("path")
        if (not isinstance(listing_name, str) or not isinstance(product_name, str)
                or Path(listing_name).name != listing_name or Path(product_name).name != product_name):
            continue
        listing_path, product_path = output / listing_name, output / product_name
        if not listing_path.is_file() or not product_path.is_file():
            continue
        try:
            body = listing_path.read_bytes()
        except OSError:
            continue
        grid = [(int(row), int(col)) for _name, cam, chip, row, col in
                _GRID_FILE_PATTERN.findall(body.decode("utf-8", errors="replace"))
                if int(cam) == camera and int(chip) == ccd]
        if not grid:
            continue
        row, column = min(grid, key=lambda item: (item[0] - position["absolute_row"]) ** 2
                          + (item[1] - position["absolute_column"]) ** 2)
        field = product.get("field_position")
        if not isinstance(field, dict) or field.get("row") != row or field.get("column") != column:
            continue
        try:
            structure = validate_official_prf_fits(product_path)
        except RuntimeError:
            continue
        return product_path, {**record, "product_structure": structure}
    return None


def acquire_official_prf(cube, output_dir, transport):
    """Retain the STScI listing and nearest validated detector PRF for a TPF."""
    position = target_detector_position(cube)
    sector = cube["sector"]
    if isinstance(sector, bool) or not isinstance(sector, int) or sector < 1:
        raise ValueError("sector must be a positive integer")
    camera, ccd = position["camera"], position["ccd"]
    if camera not in range(1, 5) or ccd not in range(1, 5):
        raise ValueError("TESS camera and CCD must be between 1 and 4")
    output = Path(output_dir)
    retained = _retained_official_prf(output, position, sector, camera, ccd)
    if retained is not None:
        return retained
    directory = "start_s0001" if sector <= 3 else "start_s0004"
    url = f"{PRF_BASE_URL}{directory}/cam{camera}_ccd{ccd}/"
    body = transport._http_get_bytes(url, "text/html")
    if body is None:
        failure = transport.transport_failures[-1] if transport.transport_failures else None
        detail = getattr(failure, "reason", None)
        reason = "STScI PRF listing request failed" + (f": {detail}" if detail else "")
        error = AcquisitionError(reason, retryable=bool(failure and failure.retryable))
        error.network_failure = failure
        raise error
    identifier = uuid4().hex
    listing = output / f"prf_grid_{identifier}.html"
    write_bytes(listing, body)
    retrieved = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    record = {"status": "in-progress", "sector": sector, "camera": camera, "ccd": ccd,
              "detector_position": position, "listing": {"path": listing.name, "uri": url, "retrieved_utc": retrieved}}
    manifest = output / f"prf_query_{identifier}.json"
    write_json(manifest, record)
    grid = [(int(row), int(col), name) for name, cam, chip, row, col in
            _GRID_FILE_PATTERN.findall(body.decode("utf-8", errors="replace"))
            if int(cam) == camera and int(chip) == ccd]
    if not grid:
        record.update(status="unavailable", reason="STScI PRF listing has no matching detector grid")
        write_json(manifest, record)
        raise AcquisitionError(record["reason"])
    row, column, name = min(grid, key=lambda item: (item[0] - position["absolute_row"]) ** 2
                            + (item[1] - position["absolute_column"]) ** 2)
    product = output / f"prf_{identifier}.fits"
    downloaded = transport.download(url + name, product)
    if downloaded is None:
        failure = transport.transport_failures[-1] if transport.transport_failures else None
        detail = getattr(failure, "reason", None)
        record.update(status="unavailable", reason="STScI PRF FITS download failed"
                      + (f": {detail}" if detail else ""))
        if failure is not None:
            record["network_failure"] = failure.to_manifest()
        write_json(manifest, record)
        error = AcquisitionError(record["reason"], retryable=bool(failure and failure.retryable))
        error.network_failure = failure
        raise error
    record["product"] = {"path": product.name, "uri": url + name, "retrieved_utc":
                         datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                         "field_position": {"row": row, "column": column}}
    try:
        record["product_structure"] = validate_official_prf_fits(product)
    except RuntimeError as exc:
        record.update(status="unavailable", reason=str(exc))
        write_json(manifest, record)
        raise AcquisitionError("STScI PRF FITS validation failed") from exc
    record["status"] = "available"
    write_json(manifest, record)
    return product, record


def equatorial_celestial_wcs(wcs):
    """Return a two-axis equatorial RA/Dec WCS, refusing swapped or non-equatorial axes."""
    try:
        if not bool(wcs.has_celestial):
            return None
        celestial = wcs.celestial
        if celestial.pixel_n_dim != 2 or celestial.world_n_dim != 2:
            return None
        if (celestial.wcs.lng, celestial.wcs.lat) != (0, 1):
            return None
        if (celestial.wcs.lngtyp, celestial.wcs.lattyp) != ("RA", "DEC"):
            return None
    except (AttributeError, TypeError, ValueError):
        return None
    return celestial
