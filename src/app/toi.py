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
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from trex import __version__
from trex.acquisition.field import FIELD_CONTEXT_FILE
from trex.runtime.transport import DEFAULT_USER_AGENT, sleep_before_retry
from trex.app.contrast_lookup import public_contrast_curve
from trex.acquisition.contrast_curve import measured_contrast_curve
from trex.app.target import target
from trex.evidence.diagnostics import TrexDiagnostic
from trex.foundation.errors import TrexEvidenceUnavailableError
from trex.models.noise import calibrate_trex_noise
from trex.runtime.logging import host_logger
from trex.runtime.memory import configure_host_allocator, release_host_memory
from trex.app.toi_products import CANDIDATE, REQUEST_ATTEMPTS, _folder, _label, _needs_tpfs, spoc_products
from trex.app.toi_folding import (
    BTJD_OFFSET_DAYS,
    HOST_DEPTH_SIGMA,
    HOURS_PER_DAY,
    MINIMUM_TREND_WINDOW_DAYS,
    TREND_WINDOW_DURATIONS,
    _baseline_scatter_factor,
    _event_depth_ppm,
    _event_depths_ppm,
    _flattened,
    _folded,
    _outside_transits,
    _placed_sectors,
    _positive,
    _runnable_ephemeris,
    _timing_uncertainty_days,
    _unplaced_message,
)
from trex.app.toi_results import _publish_result, _refuse_symlink_result

TOI_TABLE_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
TOI_COLUMNS = ("toi", "tid", "tfopwg_disp", "pl_orbper", "pl_orbpererr1", "pl_tranmid", "pl_tranmiderr1",
               "pl_trandurh", "pl_trandurherr1", "pl_trandep", "pl_trandeperr1")
PRODUCTION_DRAWS = 1_000_000
CPU_PRODUCTION_WARNING = (
    "on the CPU, 1,000,000 draws per scenario take hours; run on a machine with an NVIDIA GPU "
    "(`pip install trex`), or use --prepare here and compute on a GPU later."
)
# The listed TOIs that gave no result and why; absent when every one was run.
NOT_RUN_FILE = "not_run.json"
# Above this Gaia RUWE the single-star astrometric solution fits poorly (Lindegren 2018, GAIA-C3-TN-LU-LL-124-01).
RUWE_SINGLE_STAR_LIMIT = 1.4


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


def _cpu_only():
    """True when JAX device selection leaves no usable accelerator for production draws."""
    try:
        from trex.accelerators._jax_devices import _usable_jax_devices

        devices = _usable_jax_devices()
    except Exception:  # noqa: BLE001 - an unavailable device probe still means CPU execution
        return True
    return not any(getattr(device, "platform", "cpu") not in ("cpu", "interpreter") for device in devices)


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
    return _insert_warning(diagnostics, "transit-not-detected",
                           f"{statement}; the listed depth is used for scenario screening", measured, catalogue)


def _add_ruwe_diagnostic(diagnostics, scene_directory):
    """Say when Gaia's astrometry of the target hints at a companion; the probabilities do not use it."""
    context = json.loads((scene_directory / "field" / FIELD_CONTEXT_FILE).read_text(encoding="utf-8"))
    ruwe = (context["target"] or {}).get("ruwe")
    if ruwe is None or not ruwe > RUWE_SINGLE_STAR_LIMIT:
        return None
    return _insert_warning(
        diagnostics, "target-ruwe",
        f"Gaia's RUWE of this star is {ruwe:.2f}, above {RUWE_SINGLE_STAR_LIMIT}: it may have an unseen companion. "
        "FPP and NFPP do not use this; high-resolution imaging and radial velocities can test it",
        ruwe, RUWE_SINGLE_STAR_LIMIT)


def _insert_warning(diagnostics, name, message, value, threshold):
    diagnostic = TrexDiagnostic(name=name, status="warn", message=message, value=float(value),
                                threshold=float(threshold))
    diagnostics.insert(
        next((index for index, item in enumerate(diagnostics) if item.name == "overall"), len(diagnostics)),
        diagnostic,
    )
    return diagnostic


def _log_step(step, started):
    seconds = time.monotonic() - started
    host_logger(__name__).info("trex.toi step %s took %.1f s", step, seconds,
                               extra={"event": "trex.toi.step", "phase": step, "wall_seconds": seconds})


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
    # One factor for the whole folded curve, the same for every scenario.
    noise["folded_baseline_scatter_factor"] = _baseline_scatter_factor(
        folded_time, folded_flux, folded_sigma, period, duration)
    folded_sigma = folded_sigma * noise["folded_baseline_scatter_factor"]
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
        if star.trex_result is not None:
            _add_ruwe_diagnostic(star.trex_result.diagnostics, scene_directory)
            if not detected:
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
                if item.name in {"unsampled-support", "winning-explanation-fit", "transit-not-detected", "target-ruwe"} and item.status == "warn":
                    print(f"{label}: {item.message}", flush=True)
    if not options.prepare and (options.directory / NOT_RUN_FILE).is_file():
        not_run = json.loads((options.directory / NOT_RUN_FILE).read_text(encoding="utf-8"))
        exit_code = 3
        for label, reason in not_run.items():
            print(f"{label}: not run; {reason}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
