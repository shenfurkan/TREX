"""Flatten, align and fold the sectors of one TOI, and measure its event."""

from __future__ import annotations

import math
import sys

import numpy as np
from scipy.optimize import least_squares

from trex.foundation.physical_constants import PARTS_PER_MILLION
from trex.photometry.binning import weighted_phase_bins
from trex.app.toi_products import _label


# TESS BTJD = BJD_TDB - 2457000 (TESS Science Data Products Description, Sec. 5.1).
BTJD_OFFSET_DAYS = 2457000.0

HOURS_PER_DAY = 24.0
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

# How far below the measured depth, in its own errors, a star may fall and still host the event.
HOST_DEPTH_SIGMA = 3.0


def _positive(row, column):
    value = row.get(column)
    return (float(value) if isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0 else None)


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
    # Eclipses pull the median of all points below the light level outside them.
    norm = np.median(flux[_outside_eclipses(phase, period, duration)])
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


def _outside_eclipses(phase_days, period, duration):
    """Points outside the transit and outside half phase, where a second eclipse is signal and not scatter."""
    away = np.abs((phase_days + 0.25 * period) % (0.5 * period) - 0.25 * period) > 0.5 * duration
    return away if np.count_nonzero(away) > 1 else np.ones_like(away)


def _baseline_scatter_factor(time_days, flux, sigma, period, duration):
    """How many times wider than its errors the folded curve scatters outside the eclipses; 1 when it does not.

    Slow scatter that repeats over a few orbits, such as scattered light, survives the per-sector calibration
    and folds into bumps no scenario can fit; with errors that small the least bad misfit decides the result.
    """
    outside = _outside_eclipses(time_days, period, duration)
    residual = (flux[outside] - np.median(flux[outside])) / sigma[outside]
    return math.sqrt(max(float(np.sum(residual ** 2)) / (residual.size - 1), 1.0))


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
