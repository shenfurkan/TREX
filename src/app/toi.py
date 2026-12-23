"""FPP and NFPP for a known TESS TOI from its TIC number alone.

``python -m trex.toi TIC NEW_DIRECTORY`` (or ``run_toi``) carries out the steps
of the tutorial (docs/tutorial.md) for every TOI of the star:

1. the period, epoch, duration and depth come from the NASA Exoplanet Archive
   TOI table, as published; nothing is searched or refitted;
2. every SPOC 2-minute PDCSAP light curve of the star is downloaded, with the
   default quality mask, normalized per sector, and its slow trend divided out
   with the transits and the half-phase window masked;
3. cadences inside the transits of the star's other TOIs are removed, so a
   sibling planet is neither counted as noise nor folded into this signal;
4. the flux uncertainty is calibrated on the native cadences
   (``calibrate_trex_noise``), then the whole orbit is folded and binned;
5. the stellar scene is acquired with ``target.from_tic`` and every scenario
   runs at 1,000,000 draws (``calc_probs``).

Each TOI writes ``TOI-<number>/inputs.json`` (the TOI row and its query, the
sectors and the noise record), ``scene/`` and ``result/``. A rerun into the same
directory reuses the retained TOI table, light curves and scene, so
``--prepare`` (steps 1-5 without the probabilities) can run on a host without a
GPU and the probabilities later on a GPU host.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
import urllib.parse
import urllib.request
import warnings
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np

from trex import __version__
from trex.acquisition.transport import DEFAULT_USER_AGENT, sleep_before_retry
from trex.app.target import target
from trex.foundation.errors import TrexEvidenceUnavailableError
from trex.foundation.physical_constants import PARTS_PER_MILLION
from trex.models.noise import calibrate_trex_noise
from trex.photometry.binning import weighted_phase_bins
from trex.runtime.logging import host_logger
from trex.runtime.memory import configure_host_allocator, limit_host_batch_memory, release_host_memory

TOI_TABLE_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
TOI_COLUMNS = ("toi", "tid", "tfopwg_disp", "pl_orbper", "pl_orbpererr1", "pl_tranmid", "pl_tranmiderr1",
               "pl_trandurh", "pl_trandurherr1", "pl_trandep", "pl_trandeperr1")
# TESS BTJD = BJD_TDB - 2457000 (TESS Science Data Products Description, Sec. 5.1).
BTJD_OFFSET_DAYS = 2457000.0
SPOC_EXPOSURE_SECONDS = 120
PRODUCTION_DRAWS = 1_000_000
CPU_PRODUCTION_WARNING = (
    "on the CPU, 1,000,000 draws per scenario take hours; run on a machine with an NVIDIA GPU "
    "(`pip install trex`), or use --prepare here and compute on a GPU later."
)
HOURS_PER_DAY = 24.0
REQUEST_ATTEMPTS = 3
# NUMERICAL_POLICY: Savitzky-Golay trend window (lightkurve ``flatten``). At least
# 3 T14 so a masked transit is at most a third of the window and its trend comes
# from both sides; at least one day so red noise on the transit timescale stays in
# the data for the beta calibration rather than being filtered out with the trend.
TREND_WINDOW_DURATIONS = 3.0
MINIMUM_TREND_WINDOW_DAYS = 1.0
# REPORTING_POLICY: a catalogue ephemeris whose 1-sigma mid-transit uncertainty at
# the farthest folded transit exceeds a tenth of T14 (about a planet's ingress)
# smears the folded ingress and egress that separate eclipsing binaries from planets.
TIMING_WARNING_DURATION_FRACTION = 0.1
# NUMERICAL_POLICY: beyond half of T14 the predicted mid-transit can fall outside the
# transit itself, so folding that sector adds out-of-transit flux at the event.
MAXIMUM_TIMING_DURATION_FRACTION = 0.5
# NUMERICAL_POLICY: out-of-transit phase-bin width in units of T14.
BASELINE_BIN_DURATION_FRACTION = 0.25


def toi_rows(tic_id):
    """Every TOI of ``tic_id`` in the NASA Exoplanet Archive TOI table, and the query record."""
    query = f"select {','.join(TOI_COLUMNS)} from toi where tid = {tic_id}"
    url = f"{TOI_TABLE_URL}?{urllib.parse.urlencode({'query': query, 'format': 'json'})}"
    request = urllib.request.Request(url, headers={"User-Agent": DEFAULT_USER_AGENT})
    attempt = 1
    while True:
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                rows = json.loads(response.read())
            break
        except (OSError, ValueError) as error:
            if attempt == REQUEST_ATTEMPTS:
                raise RuntimeError(
                    f"the NASA Exoplanet Archive TOI table did not answer: {error}; "
                    "check network access and rerun"
                ) from error
            sleep_before_retry(2.0 ** attempt)
            attempt += 1
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise RuntimeError(
            "the NASA Exoplanet Archive TOI table returned an unexpected response; "
            "retry the query or check the archive status"
        )
    return rows, {"url": url, "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def _positive(row, column):
    value = row.get(column)
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) and value > 0 else None


def _cpu_only():
    """True when JAX device selection leaves no usable accelerator for production draws."""
    try:
        from trex.accelerators._jax_models import _usable_jax_devices

        devices = _usable_jax_devices()
    except Exception:  # noqa: BLE001 - an unavailable device probe still means CPU execution
        return True
    return not any(getattr(device, "platform", "cpu") not in ("cpu", "interpreter") for device in devices)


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


def _spoc_search(tic_id):
    import lightkurve

    try:
        search = lightkurve.search_lightcurve(f"TIC {tic_id}", mission="TESS", author="SPOC",
                                              exptime=SPOC_EXPOSURE_SECONDS)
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
        downloaded = search.download_all(flux_column="pdcsap_flux", download_dir=str(download_dir))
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


def _curves_by_sector(downloaded):
    curves = {}
    for curve in downloaded:
        sector = int(curve.meta["SECTOR"])
        if sector in curves:
            raise ValueError(
                f"sector {sector} has more than one SPOC 2-minute light curve; "
                "inspect the MAST search results for duplicate products"
            )
        curves[sector] = curve.remove_nans().normalize()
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
                responses = Observations.download_products(row, mrp_only=False, download_dir=str(download_dir))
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
    """Every sector's SPOC 2-minute PDCSAP light curve, normalized, keyed by sector."""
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
        request_path = output / f"TOI-{row['toi']}" / "scene" / "scene_request.json"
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


def _flattened(curves, rows, period, epoch, duration):
    """Native photometry with each sector's slow trend divided out around masked events.

    The masked windows are every TOI's transits and this TOI's half-phase window
    (the circular secondary that ``calibrate_trex_noise`` also excludes), so the
    trend under them is interpolated, not fitted to the eclipse.
    """
    parts, cadence_days = [], {}
    for sector, curve in sorted(curves.items()):
        cadence = float(curve.meta["TIMEDEL"])
        time = np.asarray(curve.time.value, dtype=float)
        half_phase = (time - epoch) % period - 0.5 * period
        masked = ~_outside_transits(time, rows, cadence) | (np.abs(half_phase) <= 0.5 * (duration + cadence))
        window = max(TREND_WINDOW_DURATIONS * duration, MINIMUM_TREND_WINDOW_DAYS)
        flat = curve.flatten(window_length=int(np.ceil(window / cadence)) | 1, mask=masked)
        cadence_days[sector] = cadence
        parts.append((np.asarray(flat.time.value, dtype=float), np.asarray(flat.flux.value, dtype=float),
                      np.asarray(flat.flux_err.value, dtype=float), np.full(len(flat), sector)))
    time, flux, sigma, sectors = (np.concatenate(column) for column in zip(*parts))
    return time, flux, sigma, sectors, cadence_days


def _ephemeris(row):
    epoch = _positive(row, "pl_tranmid")
    duration = _positive(row, "pl_trandurh")
    if epoch is None or duration is None:
        raise ValueError(
            f"TOI {row['toi']} has no published epoch or duration in the NASA Exoplanet Archive TOI table; "
            "choose a TOI with a published ephemeris or supply one"
        )
    return _positive(row, "pl_orbper"), epoch - BTJD_OFFSET_DAYS, duration / HOURS_PER_DAY


def _runnable_ephemeris(row):
    """Ephemeris and depth required before downloading or folding a TOI."""
    period, epoch, duration = _ephemeris(row)
    if period is None:
        raise ValueError(
            f"TOI {row['toi']} has no published period in the NASA Exoplanet Archive TOI table; "
            "choose a TOI with a published period or supply one"
        )
    depth = _positive(row, "pl_trandep")
    if depth is None:
        raise ValueError(
            f"TOI {row['toi']} has no published depth in the NASA Exoplanet Archive TOI table; "
            "choose a TOI with a published depth or supply one"
        )
    return period, epoch, duration, depth


def _outside_transits(time, rows, cadence_days):
    """Cadences outside every listed TOI's transits, padded by half a cadence."""
    keep = np.ones(time.size, dtype=bool)
    for row in rows:
        period, epoch, duration = _ephemeris(row)
        offset = time - epoch if period is None else (time - epoch + 0.5 * period) % period - 0.5 * period
        keep &= np.abs(offset) > 0.5 * (duration + cadence_days)
    return keep


def _placed_sectors(row, curves):
    """Split sectors by whether the catalogue ephemeris places their transits; without errors all are kept."""
    period, epoch, duration = _runnable_ephemeris(row)[:3]
    kept, dropped = {}, {}
    for sector, curve in curves.items():
        timing = _timing_uncertainty_days(row, np.asarray(curve.time.value, dtype=float), period, epoch)
        if timing is not None and timing > MAXIMUM_TIMING_DURATION_FRACTION * duration:
            dropped[int(sector)] = timing
        else:
            kept[sector] = curve
    return kept, dropped


def _timing_uncertainty_days(row, time, period, epoch):
    """1-sigma catalogue mid-transit uncertainty at the observed transit farthest from the epoch."""
    period_error, epoch_error = _positive(row, "pl_orbpererr1"), _positive(row, "pl_tranmiderr1")
    if period_error is None or epoch_error is None:
        return None
    cycles = float(np.max(np.abs(np.round((time - epoch) / period))))
    return math.hypot(epoch_error, cycles * period_error)


def _unplaced_message(row, unplaced):
    worst = min(unplaced.values()) * HOURS_PER_DAY
    return (f"TOI {row['toi']} has no usable sector: the catalogue ephemeris places its transits only to "
            f"{worst:.1f} h or worse in sectors {sorted(unplaced)}, more than half of the "
            f"{_positive(row, 'pl_trandurh'):.1f} h transit; use a refined period and epoch")


def _folded(time, flux, sigma, period, epoch, duration, exposure):
    """Inverse-variance phase bins over two periods: cadence-wide in transit, a quarter of T14 outside.

    A secondary eclipse can fall anywhere outside the transit, so those bins stay
    narrower than its edges; at T14 width a binary evidence errs by about 0.6 nats.

    Folding at 2P keeps odd and even transits apart, so a binary with twice the
    period must match their depths and spacing instead of a stacked average.
    """
    phase = (time - epoch + 0.5 * period) % (2.0 * period) - 0.5 * period
    norm = np.median(flux)
    transit_bins = max(2, int(np.ceil(duration / exposure)))
    baseline_bins = max(1, int(np.ceil((0.5 * period - 0.5 * duration) / (BASELINE_BIN_DURATION_FRACTION * duration))))
    orbit = np.concatenate((
        np.linspace(-0.5 * period, -0.5 * duration, baseline_bins + 1)[:-1],
        np.linspace(-0.5 * duration, 0.5 * duration, transit_bins + 1),
        np.linspace(0.5 * duration, 0.5 * period, baseline_bins + 1)[1:-1],
    ))
    edges = np.concatenate((orbit, orbit + period, [1.5 * period]))
    binned = weighted_phase_bins(phase, flux / norm, sigma / norm, edges)
    order = np.argsort(binned["time_days"])
    return (binned["time_days"][order], binned["flux"][order], binned["flux_err"][order],
            binned["widths_days"][order])


def _event_depth_ppm(time_days, flux, sigma, period, duration):
    """Depth of the folded event's centre below its surroundings, and its 1-sigma error [ppm]."""
    offset = np.abs((time_days + 0.5 * period) % period - 0.5 * period)

    def level(selected):
        weights = sigma[selected] ** -2.0
        return float(np.sum(weights * flux[selected]) / np.sum(weights)), float(np.sum(weights)) ** -0.5

    centre, centre_error = level(offset <= max(0.2 * duration, float(offset.min())))
    around, around_error = level((offset > 0.6 * duration) & (offset <= 3.0 * duration))
    return PARTS_PER_MILLION * (1.0 - centre / around), PARTS_PER_MILLION * math.hypot(centre_error, around_error)


def _host_depth_ppm(row, catalogue, measured, error):
    """The shallower of the listed depth and the one this light curve shows, which decides who can host the event.

    A listed depth can come from other photometry and be wrong by a large factor. Taking the deeper one
    would exclude a faint neighbour that does cause the event; the noise bounds how shallow it can be.
    """
    if not 0.5 < measured / catalogue < 2.0:
        print(f"warning: TOI {row['toi']}: the archive lists a depth of {catalogue:.0f} ppm, this light curve shows "
              f"{measured:.0f} +- {error:.0f} ppm; the shallower one decides which stars can cause the event",
              file=sys.stderr, flush=True)
    return min(catalogue, max(measured, 3.0 * error))


def _log_step(step, started):
    seconds = time.monotonic() - started
    host_logger(__name__).info("trex.toi step %s took %.1f s", step, seconds,
                               extra={"event": "trex.toi.step", "phase": step, "wall_seconds": seconds})


def _remove_result_path(path):
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


def _discard_result_path(path):
    try:
        _remove_result_path(path)
    except OSError:
        pass


def _refuse_symlink_result(result):
    if result.is_symlink():
        raise FileExistsError(f"output path must not be a symlink: {result}; move it aside and rerun")


def _publish_result(star, directory):
    """Write a fresh result beside any retained one, then replace it after success."""
    result = Path(directory) / "result"
    _refuse_symlink_result(result)
    temporary = Path(directory) / f".result-new-{uuid4().hex}"
    try:
        star.write_outputs(temporary)
    except BaseException:
        _discard_result_path(temporary)
        raise
    if result.is_symlink():
        _discard_result_path(temporary)
        _refuse_symlink_result(result)
    if not result.exists():
        try:
            temporary.rename(result)
        except BaseException:
            _discard_result_path(temporary)
            raise
        return
    backup = Path(directory) / f".result-old-{uuid4().hex}"
    try:
        result.rename(backup)
    except OSError as error:
        _discard_result_path(temporary)
        raise RuntimeError(
            f"could not move the previous result aside at {result}; the previous result was left in place: {error}; "
            "check directory permissions and free space and rerun"
        ) from error
    try:
        temporary.rename(result)
    except BaseException as error:
        try:
            backup.rename(result)
        except OSError as restore_error:
            raise RuntimeError(
                f"could not place the new result at {result} and could not restore the previous result "
                f"from {backup}: {restore_error}; restore the previous result from the backup path manually"
            ) from error
        _discard_result_path(temporary)
        raise RuntimeError(
            f"could not place the new result at {result}; the previous result was restored: {error}; "
            "check directory permissions and free space and rerun"
        ) from error
    try:
        _remove_result_path(backup)
    except OSError as error:
        print(
            f"warning: new result written to {result}, but the previous result could not be removed from "
            f"{backup}: {error}; remove that backup manually",
            file=sys.stderr, flush=True,
        )


def run_one(row, rows, curves, directory, *, draws, random_seed, cache_dir, prepare_only=False,
            aperture_tpfs=None):
    """Prepare one TOI's folded light curve and scene, then compute its probabilities."""
    configure_host_allocator()
    started = time.monotonic()
    period, epoch, duration, depth = _runnable_ephemeris(row)
    curves, unplaced = _placed_sectors(row, curves)
    if unplaced:
        print(f"warning: TOI {row['toi']}: sectors {sorted(unplaced)} are not used; the catalogue ephemeris "
              "cannot place their transits within half the transit duration", file=sys.stderr, flush=True)
    time_btjd, flux, sigma_native, sectors, cadence_days = _flattened(curves, rows, period, epoch, duration)
    exposure = min(cadence_days.values())
    siblings = [other for other in rows if other is not row]
    keep = _outside_transits(time_btjd, siblings, exposure)
    time_btjd, flux, sigma_native, sectors = (array[keep] for array in (time_btjd, flux, sigma_native, sectors))
    observed = sorted(int(sector) for sector in np.unique(sectors))
    noise = calibrate_trex_noise(time_btjd, flux, sigma_native, sectors, period_days=period,
                                 epoch_btjd=epoch, duration_days=duration,
                                 cadence_days_by_sector={sector: cadence_days[sector] for sector in observed})
    # Each sector keeps its own measured factor: the largest one would drown a clean sector in another's noise.
    sigma = sigma_native.copy()
    for sector in observed:
        sigma[sectors == sector] *= noise["sectors"][str(sector)]["effective_error_factor"]
    noise["sector_combination"] = "each sector's own effective-error factor"
    weights = {sector: float(np.sum(sigma[sectors == sector] ** -2.0)) for sector in observed}
    folded_time, folded_flux, folded_sigma, widths = _folded(time_btjd, flux, sigma, period, epoch,
                                                             duration, exposure)
    listed_depth, (shown_depth, shown_error) = depth, _event_depth_ppm(folded_time, folded_flux, folded_sigma,
                                                                       period, duration)
    depth = _host_depth_ppm(row, listed_depth, shown_depth, shown_error)
    timing = _timing_uncertainty_days(row, time_btjd, period, epoch)
    if timing is None or timing > TIMING_WARNING_DURATION_FRACTION * duration:
        host_logger(__name__).warning(
            "TOI %s: catalogue mid-transit uncertainty at the farthest sector is %s d against T14 %.4f d; "
            "the fold may smear ingress and egress", row["toi"], timing, duration)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "inputs.json").write_text(json.dumps({
        "toi": row, "sectors": observed,
        "unplaced_sector_timing_uncertainty_days": unplaced,
        "masked_sibling_tois": [other["toi"] for other in siblings],
        "trend_window_days": max(TREND_WINDOW_DURATIONS * duration, MINIMUM_TREND_WINDOW_DAYS),
        "farthest_transit_timing_uncertainty_days": timing,
        "cadences_kept": int(time_btjd.size), "noise": noise,
        "depth": {"used_ppm": depth, "listed_ppm": listed_depth, "light_curve_ppm": shown_depth,
                  "light_curve_error_ppm": shown_error},
    }, indent=1, allow_nan=False, default=str) + "\n", encoding="utf-8")
    _log_step("detrend-noise-fold", started)
    measured = {}
    depth_sigma = _positive(row, "pl_trandeperr1") if depth == listed_depth else shown_error
    duration_sigma = _positive(row, "pl_trandurherr1")
    if depth_sigma is not None:
        measured["depth_sigma_ppm"] = depth_sigma
    if duration_sigma is not None:
        measured["duration_sigma_days"] = duration_sigma / HOURS_PER_DAY
    scene_directory = directory / "scene"
    scene_tpfs = None
    request_path = scene_directory / "scene_request.json"
    retained_request = None
    if request_path.is_file():
        try:
            retained_request = json.loads(request_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            retained_request = None
    if aperture_tpfs is not None:
        selected = {sector: aperture_tpfs[sector] for sector in observed if sector in aperture_tpfs}
        if len(selected) == len(observed):
            scene_tpfs = selected
        if scene_tpfs is not None and isinstance(retained_request, dict) and "aperture_inputs" not in retained_request:
            scene_tpfs = None
    if scene_tpfs is None and isinstance(retained_request, dict) and isinstance(
            retained_request.get("aperture_inputs"), list):
        try:
            scene_tpfs = {int(item["sector"]): item["path"] for item in retained_request["aperture_inputs"]}
        except (KeyError, TypeError, ValueError):
            scene_tpfs = None
    started = time.monotonic()
    print(f"TOI {row['toi']}: acquiring the stellar scene from public archives; this can take a few minutes",
          file=sys.stderr, flush=True)
    star = target.from_tic(int(row["tid"]), observed, output_dir=scene_directory, depth_ppm=depth,
                           cache_dir=cache_dir, sector_weights=weights, exptime_days=exposure,
                           bin_integration_days=widths.tolist(), random_seed=random_seed,
                           duration_days=duration, aperture_tpfs=scene_tpfs,
                           event={"period_days": period, "epoch_btjd": epoch, "duration_days": duration,
                                  "keep": lambda time: _outside_transits(time, siblings, exposure)}, **measured)
    _log_step("scene", started)
    release_host_memory(collect=True)
    if prepare_only:
        return star
    with limit_host_batch_memory():
        try:
            # Per version: a checkpoint resumes only under the code that wrote it, so an upgrade starts its own.
            star.calc_probs(folded_time, folded_flux, folded_sigma, period, exptime=exposure, N=draws,
                            escalation_checkpoint_directory=str(directory / f"escalation-{__version__}"))
        except TrexEvidenceUnavailableError:
            # An unconverged evidence is a deferral with its diagnosis in failure.json,
            # not a probability; only a recorded numerical failure stops the run.
            if star.failure_record is None or star.failure_record["operational_diagnosis"]["status"] == "failed":
                raise
        finally:
            if star.trex_result is not None or star.failure_record is not None:
                _publish_result(star, directory)
            release_host_memory(collect=True)
    return star


def run_toi(tic_id, output_dir, *, toi=None, draws=PRODUCTION_DRAWS, random_seed=None, cache_dir=None,
            prepare_only=False):
    """Run every TOI of TIC ``tic_id`` (or only ``toi``, e.g. "181.01") into ``output_dir``.

    Returns ``{toi: target}``; each target carries ``FPP``, ``NFPP`` and
    ``probs``. ``draws`` below 1,000,000 runs a diagnostic only, not a
    scientific result. ``cache_dir`` holds the shared catalogue releases and
    defaults to ``output_dir / "cache"``. A rerun into ``output_dir`` reuses
    its retained TOI table, light curves and scene; ``prepare_only`` stops
    before the probabilities.
    """
    if isinstance(tic_id, bool) or not isinstance(tic_id, (int, np.integer)) or tic_id <= 0:
        raise ValueError("tic_id must be a positive integer; pass the star's TIC number as the first argument")
    configure_host_allocator()
    output = Path(output_dir)
    started = time.monotonic()
    table = output / "toi_table.json"
    if table.is_file():
        try:
            retained = json.loads(table.read_text(encoding="utf-8"))
            rows, query = retained["rows"], retained["query"]
            if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
                raise ValueError("rows must be a list of TOI records")
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise ValueError(
                "the retained TOI table is unreadable or incomplete; "
                "move it aside and rerun to fetch it again"
            ) from error
        if any(row.get("tid") != int(tic_id) for row in rows):
            raise ValueError(
                f"{output} holds the TOI table of another star; choose a new output directory for TIC {tic_id}"
            )
    else:
        rows, query = toi_rows(int(tic_id))
    if not rows:
        raise LookupError(
            f"TIC {tic_id} has no TOI in the NASA Exoplanet Archive TOI table; "
            "check the TIC number or choose a star with a TOI"
        )
    if not table.is_file():
        output.mkdir(parents=True, exist_ok=True)
        table.write_text(json.dumps({"rows": rows, "query": query}, indent=1) + "\n", encoding="utf-8")
    _log_step("toi-table", started)
    for row in rows:
        row["query"] = query
    if toi is None:
        chosen = [row for row in rows if _positive(row, "pl_orbper") is not None]
        for row in rows:
            if row not in chosen:
                host_logger(__name__).warning("TOI %s has no published period and is not run", row["toi"])
    else:
        chosen = [row for row in rows if str(row["toi"]) == str(toi)]
    available = "[" + ", ".join(str(row["toi"]) for row in rows) + "]"
    if not chosen:
        if toi is None:
            raise LookupError(
                f"TIC {tic_id} has no TOI with a published period in the NASA Exoplanet Archive TOI table; "
                "choose a target with a published period or supply one"
            )
        raise LookupError(
            f"TIC {tic_id} has no TOI to run among {available}; "
            "check --toi or omit it to run every TOI with a published period"
        )
    for row in chosen:
        _runnable_ephemeris(row)
        if not prepare_only:
            _refuse_symlink_result(output / f"TOI-{row['toi']}" / "result")
    if draws == PRODUCTION_DRAWS and not prepare_only and _cpu_only():
        print(CPU_PRODUCTION_WARNING, file=sys.stderr, flush=True)
    started = time.monotonic()
    print(f"TOI {', '.join(str(row['toi']) for row in chosen)}: downloading SPOC 2-minute light curves and "
          "pixel files from MAST", file=sys.stderr, flush=True)
    curves, tpfs = spoc_products(int(tic_id), output / "lightcurves", download_tpfs=_needs_tpfs(chosen, output))
    _log_step("light-curves", started)
    release_host_memory(collect=True)
    usable, messages = [], []
    for row in chosen:
        kept, unplaced = _placed_sectors(row, curves)
        if kept:
            usable.append(row)
        else:
            messages.append(_unplaced_message(row, unplaced))
    if not usable:
        raise LookupError("; ".join(messages))
    for message in messages:
        print(f"warning: {message}; it is not run", file=sys.stderr, flush=True)
    chosen = usable
    cache = Path(cache_dir) if cache_dir is not None else output / "cache"
    return {str(row["toi"]): run_one(row, rows, curves, output / f"TOI-{row['toi']}", draws=draws,
                                     random_seed=random_seed, cache_dir=cache, prepare_only=prepare_only,
                                     aperture_tpfs=tpfs)
            for row in chosen}


def main(arguments=None):
    parser = argparse.ArgumentParser(prog="python -m trex.toi", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tic_id", type=int, help="TIC number of the TOI host star.")
    parser.add_argument("directory", type=Path,
                        help="Output directory; a rerun into it reuses its retained inputs.")
    parser.add_argument("--toi", help="Run only this TOI, e.g. 181.01.")
    parser.add_argument("--draws", type=int, default=PRODUCTION_DRAWS,
                        help="Draws per scenario; below 1,000,000 runs a diagnostic only, not a scientific result.")
    parser.add_argument("--seed", type=int, help="Random seed recorded with the result.")
    parser.add_argument("--prepare", action="store_true",
                        help="Acquire the light curves and scene only; a later run computes the probabilities.")
    options = parser.parse_args(arguments)
    try:
        stars = run_toi(options.tic_id, options.directory, toi=options.toi, draws=options.draws,
                        random_seed=options.seed, prepare_only=options.prepare)
    except KeyboardInterrupt:
        print("interrupted; retained files are kept; rerun the same command to resume",
              file=sys.stderr, flush=True)
        return 130
    exit_code = 0
    for name, star in stars.items():
        if options.prepare:
            print(f"TOI {name}: prepared in {options.directory}/TOI-{name}", flush=True)
        elif star.trex_result is None:
            exit_code = 3
            print(f"TOI {name}: deferred; see {options.directory}/TOI-{name}/result/failure.json", flush=True)
        else:
            if star.trex_result.status != "ok":
                exit_code = 3
            print(f"TOI {name}: status={star.trex_result.status} FPP={star.FPP} NFPP={star.NFPP}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
