"""FPP and NFPP for a known TESS TOI, or a signal of your own, from its TIC number.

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
sectors and the noise record), ``folded_light_curve.csv`` (the curve the scenarios
are compared with), ``scene/`` and ``result/``. A rerun into the same directory reuses the retained TOI table, light curves and scene, so
``--prepare`` (steps 1-5 without the probabilities) can run on a host without a
GPU and the probabilities later on a GPU host.

A signal without a TOI number takes ``--period``, ``--epoch``, ``--duration`` and
``--depth`` in place of step 1 and writes ``candidate/``; the star's known TOIs
are still removed from its light curve.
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
from scipy.optimize import least_squares

from trex import __version__
from trex.acquisition.transport import DEFAULT_USER_AGENT, sleep_before_retry
from trex.app.contrast_lookup import public_contrast_curve
from trex.app.scene import measured_contrast_curve
from trex.app.target import target
from trex.evidence.diagnostics import TrexDiagnostic
from trex.foundation.errors import TrexEvidenceUnavailableError
from trex.foundation.physical_constants import PARTS_PER_MILLION
from trex.models.noise import calibrate_trex_noise
from trex.photometry.binning import weighted_phase_bins
from trex.runtime.logging import host_logger
from trex.runtime.memory import configure_host_allocator, release_host_memory

TOI_TABLE_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
TOI_COLUMNS = ("toi", "tid", "tfopwg_disp", "pl_orbper", "pl_orbpererr1", "pl_tranmid", "pl_tranmiderr1",
               "pl_trandurh", "pl_trandurherr1", "pl_trandep", "pl_trandeperr1")
# TESS BTJD = BJD_TDB - 2457000 (TESS Science Data Products Description, Sec. 5.1).
BTJD_OFFSET_DAYS = 2457000.0
CANDIDATE = "candidate"
SPOC_EXPOSURE_SECONDS = 120
PRODUCTION_DRAWS = 1_000_000
CPU_PRODUCTION_WARNING = (
    "on the CPU, 1,000,000 draws per scenario take hours; run on a machine with an NVIDIA GPU "
    "(`pip install trex`), or use --prepare here and compute on a GPU later."
)
HOURS_PER_DAY = 24.0
# Waits of 2, 4, 8, 16 and 32 s: the archive refuses requests for a minute or so at a time.
REQUEST_ATTEMPTS = 6
# NUMERICAL_POLICY: Savitzky-Golay trend window (lightkurve ``flatten``). At least
# 3 T14 so a masked transit is at most a third of the window and its trend comes
# from both sides; at least one day so red noise on the transit timescale stays in
# the data for the beta calibration rather than being filtered out with the trend.
TREND_WINDOW_DURATIONS = 3.0
MINIMUM_TREND_WINDOW_DAYS = 1.0
# REPORTING_POLICY: a catalogue ephemeris whose 1-sigma mid-transit uncertainty at
# the farthest folded transit exceeds a tenth of T14 (about a planet's ingress)
# smears the folded ingress and egress that separate eclipsing binaries from planets.
# The same limit applies to the drift between two sectors: a constant offset only
# moves the folded event, a drift folds several displaced events into one.
TIMING_WARNING_DURATION_FRACTION = 0.1
# The detection threshold of transit surveys (Jenkins, Caldwell & Borucki 2002, ApJ 564, 495, doi:10.1086/324143).
TRANSIT_DETECTION_SIGMA = 7.1
# A sector's own transit time is sought only within 0.3 T14 of a known ephemeris: a handful of independent trials,
# not the 1e11 that threshold is set for. At 5 sigma chance gives fewer than one false time in a million.
SECTOR_TIMING_SIGMA = 5.0
# NUMERICAL_POLICY: out-of-transit phase-bin width in units of T14.
BASELINE_BIN_DURATION_FRACTION = 0.25
# The listed TOIs that gave no result and why; absent when every one was run.
NOT_RUN_FILE = "not_run.json"
# How far below the measured depth, in its own errors, a star may fall and still host the event.
HOST_DEPTH_SIGMA = 3.0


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


def _signal_row(tic_id, signal):
    """A caller's own signal in the columns of the TOI table."""
    required = {"period_days": "pl_orbper", "epoch_btjd": "pl_tranmid", "duration_hours": "pl_trandurh",
                "depth_ppm": "pl_trandep"}
    optional = {"period_error_days": "pl_orbpererr1", "epoch_error_days": "pl_tranmiderr1"}
    if set(signal) - set(required) - set(optional) or set(required) - set(signal):
        raise ValueError(f"signal needs {', '.join(required)}, and may give {', '.join(optional)}")
    row = {"toi": CANDIDATE, "tid": int(tic_id)}
    for name, column in (required | optional).items():
        if name in signal:
            row[column] = signal[name]
            if _positive(row, column) is None:
                raise ValueError(f"signal {name} must be a positive number")
    if len(set(optional) & set(signal)) == 1:
        raise ValueError("give period_error_days and epoch_error_days together; one alone cannot place the transits")
    if row["pl_trandep"] < 1.0:
        raise ValueError("signal depth_ppm is in parts per million; a depth of 0.001 is 1000 ppm")
    if row["pl_trandurh"] >= row["pl_orbper"] * HOURS_PER_DAY:
        raise ValueError("signal duration_hours must be shorter than the period")
    if row["pl_tranmid"] >= BTJD_OFFSET_DAYS:
        raise ValueError("signal epoch_btjd is BJD - 2457000; subtract 2457000 from a full Julian date")
    row["pl_tranmid"] += BTJD_OFFSET_DAYS
    return row


def _label(row):
    return CANDIDATE if row["toi"] == CANDIDATE else f"TOI {row['toi']}"


def _folder(row):
    return _label(row).replace(" ", "-")


def _positive(row, column):
    value = row.get(column)
    return (float(value) if isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0 else None)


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
            f"{_label(row)} has no published epoch or duration in the NASA Exoplanet Archive TOI table; "
            "choose a TOI with a published ephemeris or supply one"
        )
    return _positive(row, "pl_orbper"), epoch - BTJD_OFFSET_DAYS, duration / HOURS_PER_DAY


def _runnable_ephemeris(row):
    """Ephemeris and depth required before downloading or folding a TOI."""
    period, epoch, duration = _ephemeris(row)
    if period is None:
        raise ValueError(
            f"{_label(row)} has no published period in the NASA Exoplanet Archive TOI table; "
            "choose a TOI with a published period or supply one"
        )
    depth = _positive(row, "pl_trandep")
    if depth is None:
        raise ValueError(
            f"{_label(row)} has no published depth in the NASA Exoplanet Archive TOI table; "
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


def _placed_sectors(row, rows, curves):
    """The TOI with an ephemeris that fits the light curve, the sectors it places, and those it cannot.

    A catalogue ephemeris that places every transit to ``TIMING_WARNING_DURATION_FRACTION`` of T14, or has no
    errors, places every sector. Otherwise a slightly wrong period moves the event by a good part of its duration
    after hundreds of orbits, so it is looked for sector by sector, best placed first, and each one found narrows
    the period and epoch (a linear Gaussian update of the catalogue values) for the next. A sector stays out
    when its event is neither placed nor found. ``_aligned`` then removes what is left, a common offset or a drift between the sectors.
    """
    period, epoch, duration = _runnable_ephemeris(row)[:3]
    timing = {sector: _timing_uncertainty_days(row, np.asarray(curve.time.value, dtype=float), period, epoch)
              for sector, curve in curves.items()}
    limit = TIMING_WARNING_DURATION_FRACTION * duration
    if not timing or None in timing.values() or max(timing.values()) <= limit:
        refined, shifts, alignment = _aligned(row, row, rows, curves, {}) if curves else (row, {}, {})
        return refined, dict(curves), {}, shifts, alignment
    time_btjd, flux, sigma, sectors, cadence_days = _flattened(curves, rows, period, epoch, duration)
    free = _outside_transits(time_btjd, [other for other in rows if other is not row], max(cadence_days.values()))
    correction = np.zeros(2)  # epoch and period [d]
    covariance = np.diag([_positive(row, "pl_tranmiderr1") ** 2, _positive(row, "pl_orbpererr1") ** 2])
    kept, dropped, shifts = {}, {}, {}
    for sector in sorted(timing, key=timing.get):
        used = free & (sectors == sector)
        if not used.any():
            dropped[int(sector)] = timing[sector]
            continue
        orbits = np.array([1.0, np.round((np.median(time_btjd[used]) - epoch) / period)])
        predicted, spread = float(orbits @ correction), math.sqrt(orbits @ covariance @ orbits)
        found = None
        if 3.0 * spread < 0.5 * period:
            found = _event_shift_days(time_btjd[used], flux[used], sigma[used], period, epoch, duration, predicted, spread)
        if found is None and spread > limit:
            dropped[int(sector)] = spread
            continue
        kept[sector] = curves[sector]
        if found is not None:
            shift, error = found
            gain = covariance @ orbits / spread ** 2
            correction = correction + gain * (shift - predicted)
            covariance = covariance - np.outer(gain, gain) * (spread ** 2 - error ** 2)
            shifts[int(sector)] = shift
    refined = {**row, "pl_tranmid": row["pl_tranmid"] + float(correction[0]), "pl_orbper": period + float(correction[1])}
    alignment = {}
    if kept:
        refined, shifts, alignment = _aligned(row, refined, rows, kept, shifts)
    return refined, kept, dropped, shifts, alignment


def _timing_uncertainty_days(row, time, period, epoch):
    """1-sigma catalogue mid-transit uncertainty at the observed transit farthest from the epoch."""
    period_error, epoch_error = _positive(row, "pl_orbpererr1"), _positive(row, "pl_tranmiderr1")
    if period_error is None or epoch_error is None:
        return None
    cycles = float(np.max(np.abs(np.round((time - epoch) / period))))
    return math.hypot(epoch_error, cycles * period_error)


def _unplaced_message(row, unplaced):
    worst = min(unplaced.values()) * HOURS_PER_DAY
    return (f"{_label(row)} has no usable sector: the catalogue ephemeris places its transits only to "
            f"{worst:.1f} h or worse in sectors {sorted(unplaced)}, and the light curve does not show the "
            f"{_positive(row, 'pl_trandurh'):.1f} h transit there; use a refined period and epoch")


def _folded(time, flux, sigma, sectors, period, epoch, duration, exposure):
    """Inverse-variance phase bins over two periods: cadence-wide in transit, a quarter of T14 outside.

    A secondary eclipse can fall anywhere outside the transit, so those bins stay
    narrower than its edges; at T14 width a binary evidence errs by about 0.6 nats.

    Folding at 2P keeps odd and even transits apart, so a binary with twice the
    period must match their depths and spacing instead of a stacked average.
    Returns times, fluxes, errors, the box widths that stand for the exposures of
    each bin, and the inverse variance each sector gave to each bin.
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
    kept = binned["bin_indices"][order]
    shares = {int(sector): np.histogram(phase[sectors == sector], bins=edges,
                                        weights=sigma[sectors == sector] ** -2.0)[0][kept]
              for sector in np.unique(sectors)}
    return (binned["time_days"][order], binned["flux"][order], binned["flux_err"][order],
            binned["response_days"][order], shares)


def _event_depth_ppm(time_days, flux, sigma, period, duration):
    """Depth of the folded event's centre below its surroundings, and its 1-sigma error [ppm]."""
    offset = np.abs((time_days + 0.5 * period) % period - 0.5 * period)
    beside = (offset > 0.6 * duration) & (offset <= 3.0 * duration)
    if offset.min() > 0.5 * duration or not beside.any():
        raise ValueError("the light curve has no data " + ("beside" if offset.min() <= 0.5 * duration else "during")
                         + " the transit, so its depth cannot be measured")

    def level(selected):
        weights = sigma[selected] ** -2.0
        return float(np.sum(weights * flux[selected]) / np.sum(weights)), float(np.sum(weights)) ** -0.5

    centre, centre_error = level(offset <= max(0.2 * duration, float(offset.min())))
    around, around_error = level(beside)
    return (PARTS_PER_MILLION * (1.0 - centre / around),
            PARTS_PER_MILLION * math.hypot(centre_error, around_error * centre / around) / around)


def _event_shift_days(time_days, flux, sigma, period, epoch, duration, predicted, spread):
    """The event's offset from the ephemeris and its error [d], or ``None`` when the light curve does not show it.

    The offset has the normal density ``predicted`` +- ``spread``; the data enter as the likelihood of a box of
    the listed duration. The event counts as seen when the box is a ``TRANSIT_DETECTION_SIGMA`` detection and
    its offset is known to ``TIMING_WARNING_DURATION_FRACTION`` of T14.
    """
    step = duration / 50.0
    shifts = predicted + step * np.arange(-math.ceil(3.0 * spread / step), math.ceil(3.0 * spread / step) + 1)
    offset = (time_days - epoch - predicted + 0.5 * period) % period - 0.5 * period + predicted
    near = np.abs(offset - predicted) <= 3.0 * spread + 2.0 * duration
    offset, flux, weights = offset[near], flux[near], sigma[near] ** -2.0
    detection = np.zeros(shifts.size)
    for index, shift in enumerate(shifts):
        inside = np.abs(offset - shift) <= 0.5 * duration
        beside = ~inside & (np.abs(offset - shift) <= 1.5 * duration)
        inner, outer = float(weights[inside].sum()), float(weights[beside].sum())
        if inner and outer:
            depth = (float(np.sum((weights * flux)[beside])) / outer - float(np.sum((weights * flux)[inside])) / inner)
            detection[index] = max(depth, 0.0) / math.sqrt(1.0 / inner + 1.0 / outer)
    score = 0.5 * detection ** 2 - 0.5 * ((shifts - predicted) / spread) ** 2
    density = np.exp(score - score.max())
    density /= density.sum()
    mean = float(density @ shifts)
    error = max(math.sqrt(float(density @ (shifts - mean) ** 2)), step)
    if detection[int(np.argmax(score))] < TRANSIT_DETECTION_SIGMA or error > TIMING_WARNING_DURATION_FRACTION * duration:
        return None
    return mean, error


def _trapezoid_shift_days(offset, flux, sigma, duration):
    """Offset of the event from zero and its error [d] by a trapezoid on a parabola, or ``None`` when it is not timed."""
    near = np.abs(offset) <= 1.5 * duration
    phase, root = offset[near] / duration, 1.0 / sigma[near]
    if phase.size < 10:
        return None

    def solve(shape):
        centre, width, ingress = shape
        dip = np.clip((0.5 * width - np.abs(phase - centre)) / ingress, 0.0, 1.0)
        design = np.column_stack((np.ones(phase.size), phase, phase ** 2, dip)) * root[:, None]
        coefficients = np.linalg.lstsq(design, root * flux[near], rcond=None)[0]
        return design, coefficients, root * flux[near] - design @ coefficients

    fit = least_squares(lambda shape: solve(shape)[2], (0.0, 1.0, 0.15), bounds=((-0.3, 0.5, 0.02), (0.3, 1.5, 0.75)),
                        x_scale=(0.05, 0.1, 0.1))
    design, coefficients, _ = solve(fit.x)
    curvature, normal = fit.jac.T @ fit.jac, design.T @ design
    if (not fit.success or fit.active_mask[0] or np.linalg.matrix_rank(curvature) < 3
            or np.linalg.matrix_rank(normal) < 4):
        return None
    scatter = max(1.0, math.sqrt(2.0 * fit.cost / (phase.size - 7)))
    if -coefficients[3] < SECTOR_TIMING_SIGMA * scatter * math.sqrt(np.linalg.inv(normal)[3, 3]):
        return None
    error = duration * scatter * math.sqrt(np.linalg.inv(curvature)[0, 0])
    return (duration * float(fit.x[0]), error) if error <= TIMING_WARNING_DURATION_FRACTION * duration else None


def _aligned(listed, row, rows, curves, shifts):
    """``row`` and ``shifts`` moved to the transit times the sectors themselves show, when these differ from ``row``.

    The box search places an event to minutes, and a catalogue ephemeris can be wrong by more than its error. The
    models hold mid-transit at the fold's zero, so a common offset skews the fitted shape, and a drift between sectors
    smears the ingress into one that no circular orbit has. A common offset moves the epoch; a drift is replaced by
    the straight line through the sector times, only when that line keeps every sector placed. When the sectors still
    lie off that line, each measured sector offset is returned so the sector can be folded at its own mid-transit time.
    """
    period, epoch, duration = _runnable_ephemeris(row)[:3]
    rows = [row if other is listed else other for other in rows]
    time_btjd, flux, sigma, sectors, cadence_days = _flattened(curves, rows, period, epoch, duration)
    free = _outside_transits(time_btjd, [other for other in rows if other is not row], max(cadence_days.values()))
    orbits, timed = {}, {}
    for sector in curves:
        used = free & (sectors == sector)
        if used.any():
            orbits[sector] = float(np.round((np.median(time_btjd[used]) - epoch) / period))
            offset = (time_btjd[used] - epoch + 0.5 * period) % period - 0.5 * period
            found = _trapezoid_shift_days(offset, flux[used], sigma[used], duration)
            if found is not None:
                timed[sector] = found
    if not timed:
        return row, shifts, {}
    orbit = np.array([orbits[sector] for sector in timed])
    offset, error = np.array(list(timed.values())).T
    common = float(np.average(offset, weights=error ** -2.0))
    alignment = {}
    if np.max(np.abs(offset - common) / error) > 3.0 and np.unique(orbit).size > 1:
        line, covariance = np.polyfit(orbit, offset, 1, w=1.0 / error, cov="unscaled")
        placed = np.column_stack((list(orbits.values()), np.ones(len(orbits))))
        if np.sqrt(np.einsum("ij,jk,ik->i", placed, covariance, placed)).max() > TIMING_WARNING_DURATION_FRACTION * duration:
            return row, shifts, {}
        scatter = offset - np.polyval(line, orbit)
        if np.max(np.abs(scatter) / error) > 5.0:
            print(f"warning: {_label(row)}: the sector transit times lie up to {np.max(np.abs(scatter)) * 1440.0:.0f} min off any "
                  "constant period; each sector is folded on its own measured mid-transit time", file=sys.stderr, flush=True)
            alignment = {int(sector): float(value) for sector, value in zip(timed, scatter)}
    elif abs(common) > 3.0 / math.sqrt(np.sum(error ** -2.0)):
        line = (0.0, common)
    else:
        return row, shifts, {}
    listed_period, listed_epoch = _runnable_ephemeris(listed)[:2]
    measured = {int(sector): float(epoch - listed_epoch + orbits[sector] * (period - listed_period) + timed[sector][0])
                for sector in timed}
    return ({**row, "pl_tranmid": row["pl_tranmid"] + float(line[1]), "pl_orbper": period + float(line[0])},
            {**shifts, **measured}, alignment)


def _event_depths_ppm(row, catalogue, measured, error):
    """The event's depth, its error, and the shallowest depth that decides which stars can host it [ppm].

    A listed depth can come from other photometry and be wrong by a large factor, so the light curve's own
    depth is used once it is a detection. A star whose light falls just short of that depth can still fit
    the noisy light curve, so a possible host is judged by the depth ``HOST_DEPTH_SIGMA`` errors shallower.
    The fourth return says whether the light curve itself detected the transit; False means the listed
    depth was kept and the result must state that the transit was not detected.
    """
    if not 0.5 < measured / catalogue < 2.0:
        print(f"warning: {_label(row)}: the listed depth is {catalogue:.0f} ppm, this light curve shows "
              f"{measured:.0f} +- {error:.0f} ppm; the shallower one decides which stars can cause the event",
              file=sys.stderr, flush=True)
    detected = measured >= HOST_DEPTH_SIGMA * error
    if not detected and measured + HOST_DEPTH_SIGMA * error < 0.5 * catalogue:
        raise ValueError(f"the light curve shows no transit at the listed period and epoch: {measured:.0f} +- "
                         f"{error:.0f} ppm where {catalogue:.0f} ppm is listed; a wrong period or epoch does this")
    depth, depth_error = (measured, error) if detected else (catalogue, _positive(row, "pl_trandeperr1"))
    return depth, depth_error, min(catalogue, max(measured - HOST_DEPTH_SIGMA * error, 1.0)), detected


def _add_transit_not_detected_diagnostic(diagnostics, measured, error, catalogue, catalogue_error=None):
    """Put the missing-transit statement into a result, before the overall thresholds.

    A curve too noisy to decide and a curve that contradicts the listed depth ask for different follow-up, so
    the text separates them. Only the wording depends on this comparison.
    """
    listed = f"{catalogue:.0f} ppm" if catalogue_error is None else f"{catalogue:.0f} +- {catalogue_error:.0f} ppm"
    depths = f"{measured:.0f} +- {error:.0f} ppm measured, {listed} listed (scaled to the light in the aperture)"
    if measured + HOST_DEPTH_SIGMA * error < catalogue:
        statement = (f"the light curve shows no transit at the listed period and epoch: {depths}; the measured depth "
                     f"lies more than {HOST_DEPTH_SIGMA:.0f} of its errors below the listed one, so check the "
                     "ephemeris, aperture and dilution")
    else:
        statement = f"the light curve is too noisy to show whether the listed transit is there: {depths}"
    diagnostic = TrexDiagnostic(
        name="transit-not-detected",
        status="warn",
        message=f"{statement}; the listed depth is used for scenario screening",
        value=float(measured),
        threshold=float(catalogue),
    )
    diagnostics.insert(
        next((index for index, item in enumerate(diagnostics) if item.name == "overall"), len(diagnostics)),
        diagnostic,
    )
    return diagnostic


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
    """Write a fresh result beside any retained one, then replace it after success.

    A failed run never replaces a retained success: its record goes to ``result-failed``.
    """
    result = Path(directory) / "result"
    _refuse_symlink_result(result)
    if star.failure_record is not None and (result / "summary.json").exists():
        print(f"warning: this run failed; the earlier result in {result} is kept and the failure is recorded in "
              f"{result}-failed", file=sys.stderr, flush=True)
        result = result.with_name("result-failed")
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


def run_one(listed, rows, placed, directory, *, draws, random_seed, cache_dir, prepare_only=False,
            aperture_tpfs=None, contrast_curve=None, contrast_band=None):
    """Prepare one TOI's folded light curve and scene, then compute its probabilities."""
    configure_host_allocator()
    started = time.monotonic()
    row, curves, unplaced, shifts, alignment = placed
    rows = [row if other is listed else other for other in rows]
    period, epoch, duration, depth = _runnable_ephemeris(row)
    if unplaced:
        print(f"warning: {_label(row)}: sectors {sorted(unplaced)} are not used; the listed period is not "
              "precise enough to place their transits and the light curve does not show them", file=sys.stderr, flush=True)
    if len(curves) > 1 and _timing_uncertainty_days(row, np.array([epoch]), period, epoch) is None:
        advice = "; add --period-error and --epoch-error" if row["toi"] == CANDIDATE else ""
        print(f"warning: {_label(row)}: the period and epoch have no errors, so TREX folds all {len(curves)} sectors "
              "without knowing whether their transits line up; a slightly wrong period can make a planet look "
              f"like a false positive{advice}", file=sys.stderr, flush=True)
    time_btjd, flux, sigma_native, sectors, cadence_days = _flattened(curves, rows, period, epoch, duration)
    if shifts:
        print(f"{_label(row)}: the transit was found "
              + ", ".join(f"{24 * shift:+.2f} h from the listed time in sector {sector}" for sector, shift in sorted(shifts.items())),
              flush=True)
    timing = _timing_uncertainty_days(listed, time_btjd, *_runnable_ephemeris(listed)[:2])
    siblings = [other for other in rows if other is not row]
    single = [other for other in siblings if _positive(other, "pl_orbper") is None]
    if single:
        print(f"warning: {', '.join(map(_label, single))}: the archive lists no period, so only its one listed "
              "transit is removed from the light curve", file=sys.stderr, flush=True)
    exposure = max(cadence_days.values())  # every sector is a 2-minute product
    keep = _outside_transits(time_btjd, siblings, exposure)
    inside = ~_outside_transits(time_btjd, [row], 0.0)
    if row["toi"] == CANDIDATE and np.count_nonzero(inside & ~keep) > 0.5 * np.count_nonzero(inside):
        known = ", ".join(str(other["toi"]) for other in siblings)
        raise ValueError(f"most of this signal's transits are those of a known TOI of the star ({known}); "
                         "run that one with --toi")
    time_btjd, flux, sigma_native, sectors = (array[keep] for array in (time_btjd, flux, sigma_native, sectors))
    if alignment:
        time_btjd = time_btjd.copy()
        for sector, residual in alignment.items():
            time_btjd[sectors == sector] -= residual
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
    folded_time, folded_flux, folded_sigma, widths, bin_weights = _folded(
        time_btjd, flux, sigma, sectors, period, epoch, duration, exposure)
    shown_depth, shown_error = _event_depth_ppm(folded_time, folded_flux, folded_sigma, period, duration)
    # A listed depth is the target's own; the light curve's is a share of the whole aperture's light.
    share = float(np.average([curves[sector].meta["CROWDSAP"] for sector in observed],
                             weights=[weights[sector] for sector in observed]))
    framed = {**row, **{key: share * row[key] for key in ("pl_trandep", "pl_trandeperr1") if _positive(row, key)}}
    listed_depth, depth = depth, framed["pl_trandep"]
    depth, depth_sigma, least_depth, detected = _event_depths_ppm(framed, depth, shown_depth, shown_error)
    if timing is None:
        host_logger(__name__).warning(
            "%s: the ephemeris has no errors, so the fold may smear ingress and egress", _label(row))
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "inputs.json").write_text(json.dumps({
        "toi": listed, "sectors": observed, "event_shift_days_by_sector": shifts,
        "fold_alignment_days_by_sector": alignment,
        "unplaced_sector_timing_uncertainty_days": unplaced,
        "masked_sibling_tois": [other["toi"] for other in siblings],
        "trend_window_days": max(TREND_WINDOW_DURATIONS * duration, MINIMUM_TREND_WINDOW_DAYS),
        "farthest_transit_timing_uncertainty_days": timing,
        "cadences_kept": int(time_btjd.size), "noise": noise,
        "depth": {"used_ppm": depth, "listed_ppm": listed_depth, "light_curve_ppm": shown_depth,
                  "light_curve_error_ppm": shown_error, "least_for_a_host_ppm": least_depth,
                  "target_share_of_aperture_light": share},
    }, indent=1, allow_nan=False, default=str) + "\n", encoding="utf-8")
    np.savetxt(directory / "folded_light_curve.csv", np.column_stack([folded_time, folded_flux, folded_sigma, widths]),
               delimiter=",", comments="", header="days_from_mid_transit,flux,flux_error,bin_width_days")
    _log_step("detrend-noise-fold", started)
    measured = {}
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
            if set(scene_tpfs) != set(observed):
                # The scene itself then refuses the changed sectors and asks for a new folder.
                scene_tpfs = None
        except (KeyError, TypeError, ValueError):
            scene_tpfs = None
    started = time.monotonic()
    print(f"{_label(row)}: acquiring the stellar scene from public archives; this can take a few minutes",
          file=sys.stderr, flush=True)
    star = target.from_tic(int(row["tid"]), observed, output_dir=scene_directory, depth_ppm=depth,
                           cache_dir=cache_dir, sector_weights=weights, exptime_days=exposure,
                           bin_integration_days=widths.tolist(), random_seed=random_seed,
                           folding={"odd_even_apart": True, "sector_weights": bin_weights,
                                    "host_depth_ppm": least_depth},
                           duration_days=duration, aperture_tpfs=scene_tpfs,
                           contrast_curve=contrast_curve, contrast_band=contrast_band,
                           event={"period_days": period, "epoch_btjd": epoch, "duration_days": duration,
                                  "keep": lambda time: _outside_transits(time, siblings, exposure)}, **measured)
    _log_step("scene", started)
    release_host_memory(collect=True)
    if prepare_only:
        return star
    try:
        # Per version: a checkpoint resumes only under the code that wrote it, so an upgrade starts its own.
        star.calc_probs(folded_time, folded_flux, folded_sigma, period, exptime=exposure, N=draws,
                        escalation_checkpoint_directory=str(directory / f"escalation-{__version__}"))
        if not detected and star.trex_result is not None:
            _add_transit_not_detected_diagnostic(
                star.trex_result.diagnostics, shown_depth, shown_error, framed["pl_trandep"], depth_sigma)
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
            prepare_only=False, signal=None, contrast_curve=None, contrast_band=None, contrast_lookup=True):
    """Run every TOI of TIC ``tic_id`` (or only ``toi``, e.g. "181.01") into ``output_dir``.

    Returns ``{toi: target}``; each target carries ``FPP``, ``NFPP`` and
    ``probs``. ``draws`` below 1,000,000 runs a diagnostic only, not a
    scientific result. ``cache_dir`` holds the shared catalogue releases and
    defaults to ``output_dir / "cache"``. A rerun into ``output_dir`` reuses
    its retained TOI table, light curves and scene; ``prepare_only`` stops
    before the probabilities.

    ``signal`` runs a signal of your own instead: a mapping with ``period_days``,
    ``epoch_btjd`` (one mid-transit time, BJD - 2457000), ``duration_hours`` and
    ``depth_ppm``, and optionally ``period_error_days`` and ``epoch_error_days``,
    which leave out sectors where the transit time is no longer known. Its key
    and folder are ``candidate``.

    ``contrast_curve`` is a measured high-resolution imaging limit of the star and
    ``contrast_band`` the filter it was taken in, as in ``target.from_scene``; it
    limits the unseen companions. A folder prepared without it cannot take it later.
    When ``contrast_curve`` is omitted, a public ExoFOP table in a retained response
    band is used unless ``contrast_lookup`` is false.
    """
    if isinstance(tic_id, bool) or not isinstance(tic_id, (int, np.integer)) or tic_id <= 0:
        raise ValueError("tic_id must be a positive integer; pass the star's TIC number as the first argument")
    if signal is not None and toi is not None:
        raise ValueError("give either toi or signal, not both")
    own = None if signal is None else _signal_row(tic_id, signal)
    if contrast_curve is not None or contrast_band is not None:
        if contrast_curve is None:
            raise ValueError("contrast_band requires contrast_curve")
        measured_contrast_curve(contrast_curve, contrast_band)  # refuse a bad file before any download
    not_run = {}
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
    if not rows and own is None:
        raise LookupError(
            f"TIC {tic_id} has no TOI in the NASA Exoplanet Archive TOI table; "
            "check the TIC number, or give your own signal's period, epoch, duration and depth"
        )
    if not table.is_file():
        output.mkdir(parents=True, exist_ok=True)
        table.write_text(json.dumps({"rows": rows, "query": query}, indent=1) + "\n", encoding="utf-8")
    _log_step("toi-table", started)
    for row in rows:
        row["query"] = query
    if own is not None:
        # A listed TOI without an epoch or duration cannot be removed from the light curve.
        unmasked = [row for row in rows if not (_positive(row, "pl_tranmid") and _positive(row, "pl_trandurh"))]
        if unmasked:
            print(f"warning: {', '.join(map(_label, unmasked))}: the archive lists no epoch or duration, so its "
                  "transits stay in the light curve", file=sys.stderr, flush=True)
        rows = [row for row in rows if row not in unmasked] + [own]
        chosen = [own]
    elif toi is None:
        chosen = [row for row in rows if _positive(row, "pl_orbper") is not None]
        not_run = {_label(row): "the archive lists no period" for row in rows if row not in chosen}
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
            _refuse_symlink_result(output / _folder(row) / "result")
    retained_contrast_free = False
    if contrast_curve is None:
        for request_path in output.glob("*/scene/scene_request.json"):
            try:
                request = json.loads(request_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(request, dict) and not request.get("contrast_curve"):
                retained_contrast_free = True
                break
    if contrast_curve is None and contrast_lookup and not retained_contrast_free:
        found = public_contrast_curve(int(tic_id), output)
        if found is None:
            print(f"TIC {tic_id}: no ExoFOP public contrast table in a retained band; "
                  "no measured contrast curve is applied", file=sys.stderr, flush=True)
        else:
            contrast_curve, contrast_band, table = found
            details = [table["band"]]
            if table.get("observed_utc"):
                details.append(f"observed {table['observed_utc']}")
            details.append(table["download_url"])
            print(f"TIC {tic_id}: using the ExoFOP public contrast table {table['filename']} "
                  f"({'; '.join(details)})", file=sys.stderr, flush=True)
    if draws == PRODUCTION_DRAWS and not prepare_only and _cpu_only():
        print(CPU_PRODUCTION_WARNING, file=sys.stderr, flush=True)
    started = time.monotonic()
    print(f"{', '.join(_label(row) for row in chosen)}: downloading SPOC 2-minute light curves and "
          "pixel files from MAST", file=sys.stderr, flush=True)
    curves, tpfs = spoc_products(int(tic_id), output / "lightcurves", download_tpfs=_needs_tpfs(chosen, output))
    _log_step("light-curves", started)
    release_host_memory(collect=True)
    usable = []
    for row in chosen:
        placed = _placed_sectors(row, rows, curves)
        if placed[1]:
            usable.append((row, placed))
        else:
            not_run[_label(row)] = _unplaced_message(row, placed[2])
    if not usable:
        raise LookupError("; ".join(not_run.values()))
    if not_run:
        (output / NOT_RUN_FILE).write_text(json.dumps(not_run, indent=1) + "\n", encoding="utf-8")
    else:
        (output / NOT_RUN_FILE).unlink(missing_ok=True)
    chosen = usable
    cache = Path(cache_dir) if cache_dir is not None else output / "cache"
    return {str(row["toi"]): run_one(row, rows, placed, output / _folder(row), draws=draws,
                                     random_seed=random_seed, cache_dir=cache, prepare_only=prepare_only,
                                     aperture_tpfs=tpfs, contrast_curve=contrast_curve,
                                     contrast_band=contrast_band)
            for row, placed in chosen}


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
    parser.add_argument("--contrast-curve", type=Path, metavar="FILE",
                        help="High-resolution imaging limit of the star: separation [arcsec] and magnitude difference, "
                             "or a Gemini speckle table from ExoFOP.")
    parser.add_argument("--contrast-band", metavar="BAND",
                        help="Filter of that curve, e.g. Gemini/Zorro.EO_832, Keck/NIRC2.Brgamma or TESS.")
    parser.add_argument("--no-contrast-lookup", action="store_false", dest="contrast_lookup", default=True,
                        help="Do not apply a public ExoFOP contrast table automatically.")
    own = parser.add_argument_group("a signal without a TOI number (the first four together)")
    own.add_argument("--period", type=float, dest="period_days", help="Orbital period [days].")
    own.add_argument("--epoch", type=float, dest="epoch_btjd", help="One mid-transit time [BJD - 2457000].")
    own.add_argument("--duration", type=float, dest="duration_hours", help="Transit duration [hours].")
    own.add_argument("--depth", type=float, dest="depth_ppm", help="Transit depth [ppm].")
    own.add_argument("--period-error", type=float, dest="period_error_days", help="1-sigma period error [days].")
    own.add_argument("--epoch-error", type=float, dest="epoch_error_days", help="1-sigma epoch error [days].")
    options = parser.parse_args(arguments)
    names = ("period_days", "epoch_btjd", "duration_hours", "depth_ppm", "period_error_days", "epoch_error_days")
    signal = {name: getattr(options, name) for name in names if getattr(options, name) is not None}
    if signal and None in (options.period_days, options.epoch_btjd, options.duration_hours, options.depth_ppm):
        parser.error("your own signal needs --period, --epoch, --duration and --depth together")
    try:
        stars = run_toi(options.tic_id, options.directory, toi=options.toi, draws=options.draws,
                        random_seed=options.seed, prepare_only=options.prepare, signal=signal or None,
                        contrast_curve=options.contrast_curve, contrast_band=options.contrast_band,
                        contrast_lookup=options.contrast_lookup)
    except KeyboardInterrupt:
        print("interrupted; retained files are kept; rerun the same command to resume",
              file=sys.stderr, flush=True)
        return 130
    exit_code = 0
    for name, star in stars.items():
        label, folder = _label({"toi": name}), options.directory / _folder({"toi": name})
        if options.prepare:
            print(f"{label}: prepared in {folder}", flush=True)
        elif star.trex_result is None:
            exit_code = 3
            print(f"{label}: deferred; see {folder}/result/failure.json", flush=True)
        else:
            if star.trex_result.status != "ok":
                exit_code = 3
            print(f"{label}: status={star.trex_result.status} FPP={star.FPP} NFPP={star.NFPP}", flush=True)
            pixels = star.trex_result.pixel_evidence
            if "fpp_without_pixels" in pixels:
                print(f"{label}: without the pixel evidence (not calibrated), estimated "
                      f"FPP={pixels['fpp_without_pixels']:.3g} NFPP={pixels['nfpp_without_pixels']:.3g}", flush=True)
            for item in star.trex_result.diagnostics:
                if item.name in {"unsampled-support", "winning-explanation-fit", "transit-not-detected"} and item.status == "warn":
                    print(f"{label}: {item.message}", flush=True)
    if not options.prepare and (options.directory / NOT_RUN_FILE).is_file():
        not_run = json.loads((options.directory / NOT_RUN_FILE).read_text(encoding="utf-8"))
        exit_code = 3
        for label, reason in not_run.items():
            print(f"{label}: not run; {reason}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
