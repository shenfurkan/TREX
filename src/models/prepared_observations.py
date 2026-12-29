"""Observations prepared once for every likelihood call: quadrature nodes, weights and errors."""

from __future__ import annotations

import math
from numbers import Integral, Real

import numpy as np

from trex.foundation._numerics import (
    _per_bin_two_box_quadrature,
    _two_box_convolution_quadrature,
    exposure_widths,
    phase_bin_widths,
)
from trex.models.flux_calibration import validate_flux_uncertainty


class PreparedObservations:
    """Observation-only arrays and the fixed time quadrature of one integrand.

    ``time``, ``flux`` and ``sigma`` are the validated arrays; ``evaluation_times``
    is the flattened exposure/phase-bin grid and ``weights`` its reduction
    weights. A bound scalar integrand builds this once and passes it to every
    draw's likelihood, which skips revalidating the observations and rebuilding
    the grid. A likelihood given ``prepared`` requires the very arrays it was
    built from (identity), so a draw cannot silently use another scene's grid.
    """

    __slots__ = (
        "time", "flux", "sigma", "evaluation_times", "weights", "kind", "shape",
        "exptime_days", "nsamples", "bin_integration_days", "exposure_response",
        "fold_shift_days",
    )

    def __init__(self, time, flux, sigma, evaluation_times, weights, kind, shape,
                 exptime_days, nsamples, bin_integration_days, exposure_response,
                 fold_shift_days=0.0):
        self.time = time
        self.flux = flux
        self.sigma = sigma
        self.evaluation_times = evaluation_times
        self.weights = weights
        self.kind = kind
        self.shape = shape
        self.exptime_days = exptime_days
        self.nsamples = nsamples
        self.bin_integration_days = bin_integration_days
        self.exposure_response = exposure_response
        self.fold_shift_days = fold_shift_days


def _validate_fold_shift_days(fold_shift_days: float) -> float:
    if (isinstance(fold_shift_days, (bool, np.bool_))
            or not isinstance(fold_shift_days, Real)
            or not math.isfinite(fold_shift_days)
            or fold_shift_days < 0.0):
        raise ValueError("fold_shift_days must be a finite non-negative real scalar")
    return float(fold_shift_days)


def alias_fold_shift_days(time_days, period_days: float, odd_even_apart=None) -> float:
    """Shift that averages the two halves of a ``2P`` orbit, or 0 when the times keep them apart.

    ``odd_even_apart`` is what the caller knows of its own folding and decides
    alone. Without it the span of the times decides, which reads a ``2P`` fold or
    an unfolded curve that covers less than ``P`` as one folded at ``P``.

    A curve folded at ``P`` spans at most ``P`` and stacks alternate events, so a
    ``2P`` binary is compared as ``0.5 [F(t) + F(t + P)]``. A curve folded at
    ``2P`` spans more than ``P`` and keeps odd and even events separate: the
    binary is evaluated at its own times, and unequal depths or uneven spacing
    count against it.
    """
    if odd_even_apart is None:
        odd_even_apart = float(np.ptp(np.asarray(time_days, dtype=float))) > period_days
    return 0.0 if odd_even_apart else float(period_days)


def _quadrature(time_values, exptime_days, nsamples, bin_integration_days,
                exposure_response, fold_shift_days=0.0):
    """Flattened evaluation times and weights for one validated observation set.

    The three branches keep the exact expressions of the public path: an
    explicit response supplies its own grid, a per-point phase-bin width its own
    trapezoid rows, and the legacy exposure box its ``nsamples`` midpoints.
    A positive fold shift repeats each grid at the alias offset and averages
    the two folded epochs with equal weights.
    """
    if exposure_response is not None:
        response_times = exposure_response.evaluation_times(time_values)
        weights = exposure_response.weights
        if fold_shift_days > 0.0:
            shifted_times = exposure_response.evaluation_times(time_values + fold_shift_days)
            if shifted_times.shape != response_times.shape:
                raise ValueError("folded response grid changed shape at the alias shift")
            response_times = np.concatenate((response_times, shifted_times), axis=1)
            weights = 0.5 * np.concatenate((weights, weights), axis=-1)
        return response_times.reshape(-1), weights, "response", response_times.shape
    if isinstance(bin_integration_days, np.ndarray):
        # One trapezoid rule per bin: broad baseline bins integrate over
        # their own span, where an EB secondary eclipse can fall.
        row_offsets, row_weights = _per_bin_two_box_quadrature(bin_integration_days, exptime_days)
        if fold_shift_days > 0.0:
            row_offsets = np.concatenate((row_offsets, fold_shift_days + row_offsets), axis=1)
            row_weights = 0.5 * np.concatenate((row_weights, row_weights), axis=1)
        return (time_values[:, None] + row_offsets).reshape(-1), row_weights, "bin", row_offsets.shape
    if bin_integration_days > 0.0:
        offsets, weights = _two_box_convolution_quadrature(bin_integration_days, exptime_days)
    else:
        offsets = exptime_days * ((np.arange(nsamples) + 0.5) / nsamples - 0.5)
        weights = np.full(nsamples, 1.0 / nsamples)
    if fold_shift_days > 0.0:
        offsets = np.concatenate((offsets, fold_shift_days + offsets))
        weights = 0.5 * np.concatenate((weights, weights))
    return (time_values[:, None] + offsets[None, :]).reshape(-1), weights, "legacy", (time_values.size, offsets.size)


def prepare_observations(
    time: np.ndarray, flux: np.ndarray, sigma,
    exptime_days: float | np.ndarray | None, nsamples: int = 20, bin_integration_days: float = 0.0,
    *, exposure_response=None, fold_shift_days: float = 0.0,
) -> PreparedObservations:
    """Validate one observation set and build its time quadrature once.

    Public likelihood functions keep validating every call; this factory is for
    a bound integrand whose observations are fixed across draws. It applies the
    same checks and expressions as :func:`_batman_transit` and
    :func:`_validated_observations`, so an unprepared call and a prepared one
    evaluate exactly the same grid and likelihood.
    """
    from trex.photometry.exposure import ExposureResponse

    if exposure_response is not None and (
            not isinstance(exposure_response, ExposureResponse) or exptime_days is not None):
        raise ValueError("explicit exposure_response requires ExposureResponse and exptime_days=None")
    fold_shift_days = _validate_fold_shift_days(fold_shift_days)
    if isinstance(nsamples, (bool, np.bool_)) or not isinstance(nsamples, Integral) or nsamples < 1:
        raise ValueError("nsamples must be a positive integer")
    time_values = np.asarray(time)
    if (time_values.dtype.kind not in "iuf" or time_values.ndim != 1
            or not time_values.size or not np.all(np.isfinite(time_values))):
        raise ValueError("time must be a non-empty finite real one-dimensional array")
    time_values = time_values.astype(float, copy=False)
    bin_integration_days = phase_bin_widths(bin_integration_days, time_values.size)
    if exposure_response is None:
        exptime_days = exposure_widths(exptime_days, bin_integration_days)
    if exposure_response is not None and (np.ndim(bin_integration_days) or bin_integration_days != 0):
        raise ValueError("explicit exposure_response cannot also apply phase-bin integration")
    flux, sigma = _validated_observations(time_values, flux, sigma)
    evaluation_times, weights, kind, shape = _quadrature(
        time_values, exptime_days, nsamples, bin_integration_days, exposure_response,
        fold_shift_days=fold_shift_days)
    return PreparedObservations(
        time_values, flux, sigma, evaluation_times, weights, kind, shape,
        exptime_days,
        int(nsamples), bin_integration_days, exposure_response, fold_shift_days,
    )


def _validated_observations(time, flux, sigma):
    sigma = validate_flux_uncertainty(sigma, flux)
    flux = np.asarray(flux, dtype=float)
    if np.shape(time) != flux.shape:
        raise ValueError("time and flux must be aligned one-dimensional arrays")
    return flux, sigma
