"""Which catalogued star dims during the event, from the SPOC target pixels.

The light lost in transit (out-of-transit minus in-transit image) has the detector's
point response centred on the star that dims (Bryson et al. 2013, PASP 125, 889, DOI
10.1086/671767, Sec. 3). Each star's likelihood is that of the measured difference image
given its response at the star's position, known to a stated error, with a free nonnegative amplitude: the depth is
already used by the light curve, so only the place of the loss enters here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from trex.populations.spatial_prior import DIFFERENCE_IMAGE_CONTRACT

from .aperture import (
    detector_prf_image,
    fit_prf_scene,
    fit_target_offset,
    load_empirical_prf_template,
    pipeline_aperture_mask,
    source_positions,
)
from trex.acquisition.aperture_prf import acquire_official_prf
from .gaia_sources import observation_epoch_jyear
from trex.runtime.storage import write_json
from .tpf import load_tpf

# EXECUTION_POLICY: spans in units of T14 from mid-transit; the gap keeps ingress and egress out of both.
_IN_EVENT, _BASELINE = 0.4, (0.7, 1.7)
_MINIMUM_CADENCES = 10
_RADIUS_PIXELS = 4.0
_QUIET_TRIALS = 2500
# The covariance of n pixels needs well over n quiet samples; the diagonal share keeps it invertible.
_MINIMUM_QUIET_PER_PIXEL, _DIAGONAL_SHARE = 2, 0.1
# fit_target_offset searches half a pixel each way: a fit at that edge has not found the star.
_MAXIMUM_OFFSET_PIXELS = 0.49
# Error of a star's place in the image, per axis, that the pixel noise does not show: the scatter of the
# difference image's own best position about 14 confirmed planet hosts in 28 sectors, beyond its noise
# (0.070, 68 % interval 0.054-0.088). Kepler's pipeline adds such a term too (Twicken et al. 2018,
# PASP 130, 064502, DOI 10.1088/1538-3873/aab694, Sec. 3.4.2).
_POSITION_ERROR_PIXELS = 0.07


def _event_image(time, summed, centre, duration):
    """Difference image of one event from cumulative pixel sums, or None when it is not covered."""
    def mean(start, stop):
        first, last = np.searchsorted(time, (centre + start * duration, centre + stop * duration))
        return None if last - first < _MINIMUM_CADENCES else (summed[last] - summed[first]) / (last - first)

    near, far = _BASELINE
    inside, before, after = mean(-_IN_EVENT, _IN_EVENT), mean(-far, -near), mean(near, far)
    return None if inside is None or before is None or after is None else 0.5 * (before + after) - inside


def _sector_log_likelihoods(cube, target, neighbors, template, oversampling, *, period, epoch, duration, keep):
    """Every star's log likelihood relative to the target in one sector, and what it rests on."""
    good = np.asarray(cube["quality_retained"], dtype=bool) & np.isfinite(cube["time"])
    good &= np.isfinite(cube["flux"]).all(axis=(1, 2))
    if keep is not None:
        good[good] = keep(cube["time"][good])
    time, flux = cube["time"][good], np.asarray(cube["flux"][good], dtype=float)
    if time.size == 0:
        return None, {"reason": "no usable pixel cadence"}
    phase = np.abs((time - epoch + 0.5 * period) % period - 0.5 * period)
    if not np.any(phase > duration):
        return None, {"reason": "no out-of-transit pixel cadence"}
    image = np.median(flux[phase > duration], axis=0)
    aperture = pipeline_aperture_mask(cube["aperture"], image.shape)
    positions = source_positions(cube["aperture_header"], target, neighbors, observation_epoch_jyear(time))
    in_image = [p for p in positions if p["is_target"] or (0 <= p["x_pixel"] < image.shape[1]
                                                          and 0 <= p["y_pixel"] < image.shape[0])]
    offset = fit_target_offset(image, aperture, in_image, template, oversampling)
    if max(map(abs, offset)) > _MAXIMUM_OFFSET_PIXELS:
        return None, {"reason": "the target's pixel position was not found"}
    scene = fit_prf_scene(image, aperture, in_image, template, oversampling, target_offset=offset,
                          background=True, diagnostics=True)
    # What the response leaves unexplained in the star's own image, it leaves unexplained in the event's.
    response_error = float(np.std(scene["residual_pixels"]) / image.max())
    row, column = np.indices(image.shape)
    used = np.hypot(column - positions[0]["x_pixel"], row - positions[0]["y_pixel"]) < _RADIUS_PIXELS
    def respond(dx=0.0, dy=0.0):
        return np.array([detector_prf_image(image.shape, p["x_pixel"] + offset[0] + dx, p["y_pixel"] + offset[1] + dy,
                                            template, oversampling)[used] for p in positions])

    step = _POSITION_ERROR_PIXELS
    responses = respond()
    # Change of each response over one standard deviation of its position, along columns and rows.
    shifts = 0.5 * np.array([respond(dx=step) - respond(dx=-step), respond(dy=step) - respond(dy=-step)])
    summed = np.vstack([np.zeros(int(used.sum())), np.cumsum(flux[:, used], axis=0)])
    cycles = np.arange(np.ceil((time[0] - epoch) / period), np.floor((time[-1] - epoch) / period) + 1)
    events = [event for event in (_event_image(time, summed, epoch + n * period, duration) for n in cycles)
              if event is not None]
    if not events:
        return None, {"reason": "no transit with pixel cadences inside and on both sides"}
    # The same difference taken where nothing happens measures the noise, pointing jitter included.
    centres = np.random.default_rng(0).uniform(time[0], time[-1], _QUIET_TRIALS)
    distance = np.abs((centres - epoch + 0.5 * period) % period - 0.5 * period)
    quiet = [event for event in (_event_image(time, summed, centre, duration)
                                 for centre in centres[distance > (_BASELINE[1] + 0.5) * duration]) if event is not None]
    if len(quiet) < _MINIMUM_QUIET_PER_PIXEL * int(used.sum()):
        return None, {"reason": "too little out-of-transit time to measure the pixel noise"}
    measured = np.mean(events, axis=0)
    covariance = np.cov(np.array(quiet).T)
    covariance = (1.0 - _DIAGONAL_SHARE) * covariance + _DIAGONAL_SHARE * np.diag(np.diag(covariance))
    covariance = covariance / len(events) + np.eye(measured.size) * (response_error * max(measured.max(), 0.0)) ** 2
    inverse = np.linalg.inv(covariance)
    explained, volume = np.zeros(len(responses)), np.zeros(len(responses))
    for star, response in enumerate(responses):
        amplitude = max(float(measured @ inverse @ response), 0.0) / float(response @ inverse @ response) \
            if np.any(response) else 0.0
        if amplitude == 0.0:
            continue
        # The position error, to first order, is two more Gaussian terms of the covariance.
        moved = amplitude * shifts[:, star]
        coupling = np.eye(2) + moved @ inverse @ moved.T
        reduced = inverse - inverse @ moved.T @ np.linalg.solve(coupling, moved @ inverse)
        projection = max(float(measured @ reduced @ response), 0.0)
        explained[star] = 0.5 * (measured @ (inverse - reduced) @ measured
                                 + projection ** 2 / (response @ reduced @ response))
        volume[star] = -0.5 * np.linalg.slogdet(coupling)[1]
    # A misfit of even the best star is unmodelled noise: it widens every star's error alike.
    misfit = float(measured @ inverse @ measured - 2.0 * explained.max()) / (measured.size - 1)
    explained = explained / max(1.0, misfit)
    likelihood = explained + volume
    return likelihood - likelihood[0], {
        "events": len(events), "quiet_samples": len(quiet), "pixels": int(used.sum()),
        "target_offset_pixels": list(offset), "response_error": response_error, "reduced_chi_square": misfit,
        "target_signal_to_noise": float(np.sqrt(2.0 * explained[0]))}


def locate_event(tpfs, tic_id, target, neighbors, output_dir, transport, *, period_days, epoch_btjd,
                 duration_days, keep=None):
    """Log likelihood of each neighbour as the star that dims, relative to the target, over every sector.

    ``tpfs`` maps sectors to SPOC target pixel files, ``target`` and ``neighbors`` are the
    Gaia rows of the scene and ``keep(time)`` optionally drops cadences in other planets' transits. A
    sector that cannot tell is listed with its reason and adds nothing. The record is
    retained in ``output_dir`` and reused for the same request.
    """
    output = Path(output_dir)
    path = output / "difference_image.json"
    request = {"sectors": sorted(int(sector) for sector in tpfs), "period_days": float(period_days),
               "epoch_btjd": float(epoch_btjd), "duration_days": float(duration_days),
               "position_error_pixels": _POSITION_ERROR_PIXELS,
               "source_ids": [str(neighbor["source_id"]) for neighbor in neighbors]}
    if path.is_file():
        retained = json.loads(path.read_text(encoding="utf-8"))
        if retained.get("schema") == DIFFERENCE_IMAGE_CONTRACT and retained.get("request") == request:
            return retained
    output.mkdir(parents=True, exist_ok=True)
    total, sectors = np.zeros(len(neighbors) + 1), []
    for sector in request["sectors"]:
        cube = load_tpf(tpfs[sector], tic_id, sector)
        response_path, response = acquire_official_prf(cube, output, transport)
        relative, basis = _sector_log_likelihoods(
            cube, target, neighbors, load_empirical_prf_template(response_path),
            response["product_structure"]["samples_per_pixel"], period=period_days, epoch=epoch_btjd,
            duration=duration_days, keep=keep)
        if relative is not None:
            total += relative
        sectors.append({"sector": sector, "used": relative is not None, **basis})
    used = any(item["used"] for item in sectors)
    record = {"schema": DIFFERENCE_IMAGE_CONTRACT, "status": "available" if used else "unavailable",
              "reference": "Bryson et al. (2013), PASP 125, 889, DOI 10.1086/671767", "request": request,
              "sectors": sectors,
              "neighbor_log_likelihoods": dict(zip(request["source_ids"], total[1:].tolist())) if used else {}}
    write_json(path, record)
    return record
