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
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from trex import __version__
from trex.acquisition.transport import DEFAULT_USER_AGENT, sleep_before_retry
from trex.app.target import target
from trex.foundation.errors import TrexEvidenceUnavailableError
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
                raise RuntimeError(f"the NASA Exoplanet Archive TOI table did not answer: {error}") from error
            sleep_before_retry(2.0 ** attempt)
            attempt += 1
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise RuntimeError("the NASA Exoplanet Archive TOI table returned an unexpected response")
    return rows, {"url": url, "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def _positive(row, column):
    value = row.get(column)
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) and value > 0 else None


def _spoc_search(tic_id):
    import lightkurve

    search = lightkurve.search_lightcurve(f"TIC {tic_id}", mission="TESS", author="SPOC",
                                          exptime=SPOC_EXPOSURE_SECONDS)
    if len(search) == 0:
        raise LookupError(f"TIC {tic_id} has no SPOC 2-minute light curve at MAST")
    return search


def _light_curves(search, download_dir):
    curves = {}
    for curve in search.download_all(flux_column="pdcsap_flux", download_dir=str(download_dir)):
        sector = int(curve.meta["SECTOR"])
        if sector in curves:
            raise ValueError(f"sector {sector} has more than one SPOC 2-minute light curve")
        curves[sector] = curve.remove_nans().normalize()
    return curves


def _tpf_paths(search, download_dir):
    """Download the SPOC TPFs paired with the light-curve rows from the same search."""
    table = search.table
    required = {"productFilename", "dataURI", "obs_collection", "obs_id", "sequence_number"}
    if not required.issubset(set(table.colnames)):
        raise ValueError("MAST SPOC search result lacks the product identity columns")
    names, uris, collections, observations = [], [], [], []
    for name, uri, collection, observation in zip(
            table["productFilename"], table["dataURI"], table["obs_collection"], table["obs_id"]):
        name, uri = str(name), str(uri)
        if not name.lower().endswith("_lc.fits") or not uri.endswith(name):
            raise ValueError(f"MAST SPOC light-curve product {name!r} has no paired TPF identity")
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
    root = Path(download_dir) / "mastDownload"
    for index in range(len(products)):
        row = products[index:index + 1]
        name = names[index]
        path = root / collections[index] / observations[index] / name
        if not path.is_file():
            responses = Observations.download_products(row, mrp_only=False, download_dir=str(download_dir))
            if len(responses) == 0 or responses[0]["Status"] != "COMPLETE":
                message = responses[0]["Message"] if len(responses) else "no response"
                raise RuntimeError(f"MAST TPF download of {name} failed: {message}")
            path = Path(responses[0]["Local Path"])
            if not path.is_file():
                raise RuntimeError(f"MAST TPF download of {name} left no local file")
        raw_sector = table["sequence_number"][index]
        if isinstance(raw_sector, (bool, np.bool_)) or not isinstance(raw_sector, (int, np.integer)):
            raise ValueError(f"MAST SPOC product {name!r} has an invalid sector")
        sector = int(raw_sector)
        if sector <= 0 or sector in paths:
            raise ValueError(f"MAST SPOC TPF sector {sector} is invalid or duplicated")
        paths[sector] = path
    return paths


def spoc_light_curves(tic_id, download_dir):
    """Every sector's SPOC 2-minute PDCSAP light curve, normalized, keyed by sector."""
    return _light_curves(_spoc_search(tic_id), download_dir)


def spoc_products(tic_id, download_dir, *, download_tpfs=True):
    """SPOC light curves and their paired TPF files from one MAST observation query."""
    search = _spoc_search(tic_id)
    curves = _light_curves(search, download_dir)
    tpfs = _tpf_paths(search, download_dir) if download_tpfs else {}
    return curves, tpfs


def _needs_tpfs(rows, output):
    for row in rows:
        request_path = output / f"TOI-{row['toi']}" / "scene" / "scene_request.json"
        if not request_path.is_file():
            return True
        try:
            retained = json.loads(request_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(retained, dict) and "aperture_inputs" in retained:
            continue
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
        raise ValueError(f"TOI {row['toi']} has no published epoch or duration")
    return _positive(row, "pl_orbper"), epoch - BTJD_OFFSET_DAYS, duration / HOURS_PER_DAY


def _outside_transits(time, rows, cadence_days):
    """Cadences outside every listed TOI's transits, padded by half a cadence."""
    keep = np.ones(time.size, dtype=bool)
    for row in rows:
        period, epoch, duration = _ephemeris(row)
        offset = time - epoch if period is None else (time - epoch + 0.5 * period) % period - 0.5 * period
        keep &= np.abs(offset) > 0.5 * (duration + cadence_days)
    return keep


def _timing_uncertainty_days(row, time, period, epoch):
    """1-sigma catalogue mid-transit uncertainty at the observed transit farthest from the epoch."""
    period_error, epoch_error = _positive(row, "pl_orbpererr1"), _positive(row, "pl_tranmiderr1")
    if period_error is None or epoch_error is None:
        return None
    cycles = float(np.max(np.abs(np.round((time - epoch) / period))))
    return math.hypot(epoch_error, cycles * period_error)


def _folded(time, flux, sigma, period, epoch, duration, exposure):
    """Whole-orbit inverse-variance phase bins: cadence-wide in transit, T14-wide outside."""
    phase = (time - epoch + 0.5 * period) % period - 0.5 * period
    norm = np.median(flux)
    transit_bins = max(2, int(np.ceil(duration / exposure)))
    baseline_bins = max(1, int(np.ceil((0.5 * period - 0.5 * duration) / duration)))
    edges = np.unique(np.concatenate((
        np.linspace(-0.5 * period, -0.5 * duration, baseline_bins + 1),
        np.linspace(-0.5 * duration, 0.5 * duration, transit_bins + 1),
        np.linspace(0.5 * duration, 0.5 * period, baseline_bins + 1),
    )))
    binned = weighted_phase_bins(phase, flux / norm, sigma / norm, edges)
    order = np.argsort(binned["time_days"])
    return (binned["time_days"][order], binned["flux"][order], binned["flux_err"][order],
            binned["widths_days"][order])


def _log_step(step, started):
    seconds = time.monotonic() - started
    host_logger(__name__).info("trex.toi step %s took %.1f s", step, seconds,
                               extra={"event": "trex.toi.step", "phase": step, "wall_seconds": seconds})


def run_one(row, rows, curves, directory, *, draws, random_seed, cache_dir, prepare_only=False,
            aperture_tpfs=None):
    """Prepare one TOI's folded light curve and scene, then compute its probabilities."""
    configure_host_allocator()
    started = time.monotonic()
    period, epoch, duration = _ephemeris(row)
    if period is None:
        raise ValueError(f"TOI {row['toi']} has no published period; the folded route needs one")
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
    timing = _timing_uncertainty_days(row, time_btjd, period, epoch)
    if timing is None or timing > TIMING_WARNING_DURATION_FRACTION * duration:
        host_logger(__name__).warning(
            "TOI %s: catalogue mid-transit uncertainty at the farthest sector is %s d against T14 %.4f d; "
            "the fold may smear ingress and egress", row["toi"], timing, duration)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "inputs.json").write_text(json.dumps({
        "toi": row, "sectors": observed, "masked_sibling_tois": [other["toi"] for other in siblings],
        "trend_window_days": max(TREND_WINDOW_DURATIONS * duration, MINIMUM_TREND_WINDOW_DAYS),
        "farthest_transit_timing_uncertainty_days": timing,
        "cadences_kept": int(time_btjd.size), "noise": noise,
    }, indent=1, allow_nan=False, default=str) + "\n", encoding="utf-8")
    _log_step("detrend-noise-fold", started)
    measured = {}
    depth_sigma, duration_sigma = _positive(row, "pl_trandeperr1"), _positive(row, "pl_trandurherr1")
    if depth_sigma is not None:
        measured["depth_sigma_ppm"] = depth_sigma
    if duration_sigma is not None:
        measured["duration_sigma_days"] = duration_sigma / HOURS_PER_DAY
    depth = _positive(row, "pl_trandep")
    if depth is None:
        raise ValueError(f"TOI {row['toi']} has no published depth")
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
    star = target.from_tic(int(row["tid"]), observed, output_dir=scene_directory, depth_ppm=depth,
                           cache_dir=cache_dir, sector_weights=weights, exptime_days=exposure,
                           bin_integration_days=widths.tolist(), random_seed=random_seed,
                           duration_days=duration, aperture_tpfs=scene_tpfs, **measured)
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
                star.write_outputs(directory / "result")
            release_host_memory(collect=True)
    return star


def run_toi(tic_id, output_dir, *, toi=None, draws=PRODUCTION_DRAWS, random_seed=None, cache_dir=None,
            prepare_only=False):
    """Run every TOI of TIC ``tic_id`` (or only ``toi``, e.g. "181.01") into ``output_dir``.

    Returns ``{toi: target}``; each target carries ``FPP``, ``NFPP`` and
    ``probs``. ``draws`` below 1,000,000 checks the software path only.
    ``cache_dir`` holds the shared catalogue releases and defaults to
    ``output_dir / "cache"``. A rerun into ``output_dir`` reuses its retained
    TOI table, light curves and scene; ``prepare_only`` stops before the
    probabilities.
    """
    if isinstance(tic_id, bool) or not isinstance(tic_id, (int, np.integer)) or tic_id <= 0:
        raise ValueError("tic_id must be a positive integer")
    configure_host_allocator()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    table = output / "toi_table.json"
    if table.is_file():
        retained = json.loads(table.read_text(encoding="utf-8"))
        rows, query = retained["rows"], retained["query"]
        if any(row.get("tid") != int(tic_id) for row in rows):
            raise ValueError(f"{output} holds the TOI table of another star")
    else:
        rows, query = toi_rows(int(tic_id))
        table.write_text(json.dumps({"rows": rows, "query": query}, indent=1) + "\n", encoding="utf-8")
    _log_step("toi-table", started)
    if not rows:
        raise LookupError(f"TIC {tic_id} has no TOI in the NASA Exoplanet Archive TOI table")
    for row in rows:
        row["query"] = query
    if toi is None:
        chosen = [row for row in rows if _positive(row, "pl_orbper") is not None]
        for row in rows:
            if row not in chosen:
                host_logger(__name__).warning("TOI %s has no published period and is not run", row["toi"])
    else:
        chosen = [row for row in rows if str(row["toi"]) == str(toi)]
    if not chosen:
        raise LookupError(f"TIC {tic_id} has no TOI to run among {[row['toi'] for row in rows]}")
    started = time.monotonic()
    curves, tpfs = spoc_products(int(tic_id), output / "lightcurves", download_tpfs=_needs_tpfs(chosen, output))
    _log_step("light-curves", started)
    release_host_memory(collect=True)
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
                        help="Draws per scenario; below 1,000,000 checks the software path only.")
    parser.add_argument("--seed", type=int, help="Random seed recorded with the result.")
    parser.add_argument("--prepare", action="store_true",
                        help="Acquire the light curves and scene only; a later run computes the probabilities.")
    options = parser.parse_args(arguments)
    stars = run_toi(options.tic_id, options.directory, toi=options.toi, draws=options.draws,
                    random_seed=options.seed, prepare_only=options.prepare)
    for name, star in stars.items():
        if options.prepare:
            print(f"TOI {name}: prepared in {options.directory}/TOI-{name}")
        elif star.trex_result is None:
            print(f"TOI {name}: deferred; see {options.directory}/TOI-{name}/result/failure.json")
        else:
            print(f"TOI {name}: status={star.trex_result.status} FPP={star.FPP} NFPP={star.NFPP}")
    return 0


if __name__ == "__main__":
    main()
