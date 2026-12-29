"""The SPOC light curves and pixel files of one TOI, retained or downloaded."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

from trex.runtime.transport import sleep_before_retry


CANDIDATE = "candidate"
SPOC_EXPOSURE_SECONDS = 120

# Waits of 2, 4, 8, 16 and 32 s: the archive refuses requests for a minute or so at a time.
REQUEST_ATTEMPTS = 6


def _label(row):
    return CANDIDATE if row["toi"] == CANDIDATE else f"TOI {row['toi']}"


def _folder(row):
    return _label(row).replace(" ", "-")


def _complete_fits(path):
    """Whether a cached FITS product can be read through its science table."""
    try:
        from astropy.io import fits

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with fits.open(path, memmap=False) as hdul:
                if len(hdul) < 2 or hdul[1].data is None or len(hdul[1].data) == 0:
                    return False
                names = hdul[1].columns.names
                if "TIME" in names:
                    times = np.asarray(hdul[1].data["TIME"], dtype=float)
                    if times.size == 0 or not np.any(np.isfinite(times)):
                        return False
                return True
    except Exception:  # noqa: BLE001 - any parse failure means an incomplete cached file
        return False


def _cached_product_path(download_dir, collection, observation, name):
    return Path(download_dir) / "mastDownload" / str(collection) / str(observation) / str(name)


def _quarantine_incomplete(path):
    """Move an incomplete cached download aside so the archive client fetches it again."""
    destination = path.with_name(path.name + ".incomplete")
    counter = 1
    while destination.exists():
        destination = path.with_name(f"{path.name}.incomplete{counter}")
        counter += 1
    try:
        path.replace(destination)
    except OSError as error:
        raise RuntimeError(
            f"cached MAST file {path} is incomplete or corrupt and could not be moved aside: {error}; "
            "remove it manually and rerun"
        ) from error
    print(
        f"warning: cached MAST file {path} was incomplete or corrupt; "
        f"moved it to {destination} and downloading it again",
        file=sys.stderr, flush=True,
    )


def _ask_mast(request):
    """The answer of one MAST request, asked again while the archive refuses or does not reply."""
    from astroquery.exceptions import RemoteServiceError, TimeoutError as QueryTimeoutError

    for attempt in range(1, REQUEST_ATTEMPTS):
        try:
            return request()
        except (OSError, RemoteServiceError, QueryTimeoutError) as error:
            print(f"MAST did not answer ({type(error).__name__}); asking again, attempt {attempt + 1} of "
                  f"{REQUEST_ATTEMPTS}", file=sys.stderr, flush=True)
            sleep_before_retry(2.0 ** attempt)
    return request()


def _spoc_search(tic_id):
    import lightkurve

    try:
        search = _ask_mast(lambda: lightkurve.search_lightcurve(
            f"TIC {tic_id}", mission="TESS", author="SPOC", exptime=SPOC_EXPOSURE_SECONDS))
    except Exception as error:  # noqa: BLE001 - external archive query
        raise RuntimeError(
            f"the MAST SPOC 2-minute light-curve query for TIC {tic_id} failed: {error}; "
            "check network access and rerun"
        ) from error
    if len(search) == 0:
        raise LookupError(
            f"TIC {tic_id} has no SPOC 2-minute light curve at MAST; "
            "check the TIC number or choose a star with SPOC 2-minute data"
        )
    return search


def _light_curves(search, download_dir):
    table = search.table
    required = {"productFilename", "obs_collection", "obs_id"}
    if not required.issubset(set(table.colnames)):
        raise ValueError(
            "MAST SPOC search result lacks the product identity columns; "
            "retry the query or report incomplete archive metadata"
        )
    for name, collection, observation in zip(
            table["productFilename"], table["obs_collection"], table["obs_id"]):
        cached = _cached_product_path(download_dir, collection, observation, name)
        if cached.is_file() and not _complete_fits(cached):
            _quarantine_incomplete(cached)
    try:
        downloaded = _ask_mast(lambda: search.download_all(flux_column="pdcsap_flux", download_dir=str(download_dir)))
    except Exception as error:  # noqa: BLE001 - external archive download and file read
        raise RuntimeError(
            f"downloading the SPOC 2-minute light curves from MAST failed: {error}; "
            "check network access and rerun"
        ) from error
    if downloaded is None:
        raise RuntimeError(
            "MAST returned no SPOC 2-minute light curves; retry the query or report missing archive products"
        )
    return _curves_by_sector(downloaded)


def _aperture_total(curve, sector):
    """Normalized PDCSAP flux put back into the light of the whole aperture.

    PDCSAP already has the other stars' constant light, a share ``1 - CROWDSAP``, subtracted (NASA TESS GI,
    "Understanding Crowding", section 5; Stumpe et al. 2012, Sec. X). The engine removes that light itself,
    for each possible host with the scene's own shares, so leaving it out here would remove it twice.
    """
    share = curve.meta.get("CROWDSAP")
    if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0.0 < share <= 1.0:
        raise ValueError(f"the SPOC light curve of sector {sector} has no valid CROWDSAP; its flux cannot be "
                         "put into the frame of the whole aperture")
    framed = curve.copy()
    framed.flux = share * curve.flux + (1.0 - share)
    framed.flux_err = share * curve.flux_err
    return framed


def _curves_by_sector(downloaded):
    curves = {}
    for curve in downloaded:
        sector = int(curve.meta["SECTOR"])
        if sector in curves:
            raise ValueError(
                f"sector {sector} has more than one SPOC 2-minute light curve; "
                "inspect the MAST search results for duplicate products"
            )
        curves[sector] = _aperture_total(curve.remove_nans().normalize(), sector)
    if not curves:
        raise RuntimeError(
            "MAST returned no SPOC 2-minute light curves; retry the query or report missing archive products"
        )
    return curves


def _tpf_paths(search, download_dir):
    """Download the SPOC TPFs paired with the light-curve rows from the same search."""
    table = search.table
    required = {"productFilename", "dataURI", "obs_collection", "obs_id", "sequence_number"}
    if not required.issubset(set(table.colnames)):
        raise ValueError(
            "MAST SPOC search result lacks the product identity columns; "
            "retry the query or report incomplete archive metadata"
        )
    names, uris, collections, observations = [], [], [], []
    for name, uri, collection, observation in zip(
            table["productFilename"], table["dataURI"], table["obs_collection"], table["obs_id"]):
        name, uri = str(name), str(uri)
        if not name.lower().endswith("_lc.fits") or not uri.endswith(name):
            raise ValueError(
                f"MAST SPOC light-curve product {name!r} has no paired TPF identity; "
                "retry the MAST query or report incomplete archive metadata"
            )
        tpf_name = name[:-len("_lc.fits")] + "_tp.fits"
        names.append(tpf_name)
        uris.append(uri[:-len(name)] + tpf_name)
        collections.append(str(collection))
        observations.append(str(observation))
    from astropy.table import Table
    from astroquery.mast import Observations

    products = Table({
        "obs_collection": collections,
        "obs_id": observations,
        "productFilename": names,
        "dataURI": uris,
    })
    paths = {}
    for index in range(len(products)):
        row = products[index:index + 1]
        name = names[index]
        path = _cached_product_path(download_dir, collections[index], observations[index], name)
        if path.is_file() and not _complete_fits(path):
            _quarantine_incomplete(path)
        if not path.is_file():
            try:
                responses = _ask_mast(lambda row=row: Observations.download_products(
                    row, mrp_only=False, download_dir=str(download_dir)))
            except Exception as error:  # noqa: BLE001 - external archive download
                raise RuntimeError(
                    f"MAST TPF download of {name} failed: {error}; check network access and rerun"
                ) from error
            if len(responses) == 0 or responses[0]["Status"] != "COMPLETE":
                message = responses[0]["Message"] if len(responses) else "no response"
                raise RuntimeError(
                    f"MAST TPF download of {name} failed: {message}; check network access and rerun"
                )
            path = Path(responses[0]["Local Path"])
            if not path.is_file():
                raise RuntimeError(
                    f"MAST TPF download of {name} left no local file; rerun the download"
                )
            if not _complete_fits(path):
                _quarantine_incomplete(path)
                raise RuntimeError(
                    f"MAST TPF download of {name} left an incomplete file; rerun to download it again"
                )
        raw_sector = table["sequence_number"][index]
        if isinstance(raw_sector, (bool, np.bool_)) or not isinstance(raw_sector, (int, np.integer)):
            raise ValueError(
                f"MAST SPOC product {name!r} has an invalid sector; "
                "retry the query or report incomplete archive metadata"
            )
        sector = int(raw_sector)
        if sector <= 0 or sector in paths:
            raise ValueError(
                f"MAST SPOC TPF sector {sector} is invalid or duplicated; "
                "retry the query or report incomplete archive metadata"
            )
        paths[sector] = path
    return paths


def spoc_light_curves(tic_id, download_dir):
    """Every sector's SPOC 2-minute PDCSAP light curve, as relative flux of the whole aperture, keyed by sector."""
    return _light_curves(_spoc_search(tic_id), download_dir)


def spoc_products(tic_id, download_dir, *, download_tpfs=True):
    """SPOC light curves and their paired TPF files from one MAST observation query.

    A finished download leaves ``spoc_products.json`` beside its files; a rerun
    reads those files and does not query MAST again.
    """
    retained = Path(download_dir) / "spoc_products.json"
    products = _retained_products(retained, tic_id, download_tpfs)
    if products is not None:
        return products
    search = _spoc_search(tic_id)
    curves = _light_curves(search, download_dir)
    tpfs = _tpf_paths(search, download_dir) if download_tpfs else {}
    relative = {kind: {str(sector): str(Path(path).resolve().relative_to(Path(download_dir).resolve()))
                       for sector, path in paths.items()}
                for kind, paths in (("light_curves", {s: c.meta["FILENAME"] for s, c in curves.items()}),
                                    ("target_pixel_files", tpfs))}
    retained.write_text(json.dumps({"tic_id": int(tic_id), **relative}, indent=1) + "\n", encoding="utf-8")
    return curves, tpfs


def _retained_products(record, tic_id, download_tpfs):
    """A finished download's curves and TPF paths, or None when any file must be fetched."""
    try:
        products = json.loads(record.read_text(encoding="utf-8"))
        if products["tic_id"] != int(tic_id):
            return None
        curves, tpfs = ({int(sector): record.parent / path for sector, path in products[kind].items()}
                        for kind in ("light_curves", "target_pixel_files"))
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None
    if not download_tpfs:
        tpfs = {}
    elif set(tpfs) != set(curves):
        return None
    if not curves or not all(path.is_file() and _complete_fits(path) for path in [*curves.values(), *tpfs.values()]):
        return None
    import lightkurve

    return _curves_by_sector(lightkurve.read(str(path), flux_column="pdcsap_flux")
                             for path in curves.values()), tpfs


def _needs_tpfs(rows, output):
    for row in rows:
        request_path = output / _folder(row) / "scene" / "scene_request.json"
        if not request_path.is_file():
            return True
        try:
            retained = json.loads(request_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return True
        if not isinstance(retained, dict) or not isinstance(retained.get("aperture_inputs"), list):
            continue
        try:
            retained_paths = [Path(item["path"]) for item in retained["aperture_inputs"]]
        except (KeyError, TypeError, ValueError):
            return True
        if any(not path.is_file() or not _complete_fits(path) for path in retained_paths):
            return True
    return False
