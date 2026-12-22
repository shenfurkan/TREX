"""Conservative eclipse-contact windows in mean anomaly for opt-in culling.

The functions answer "could the occultor be in contact with the occulted body
at this mean anomaly?" without evaluating a limb-darkened disc, so a caller
can skip samples far from either conjunction.

The bound is conservative. For argument of latitude theta = omega + f, sky
separation d = r sqrt(cos^2 theta + sin^2 theta cos^2 i) (Winn 2010,
*Exoplanets*, Eq. 5; arXiv:1001.2010) with orbital radius r. Since
d >= r |cos theta| and r >= a (1 - e), contact d <= 1 + k requires

    |cos theta| <= s = min(1, (1 + k) / (a (1 - e))),

so every contact lies inside ``|theta - pi/2| <= arcsin(s)`` or
``|theta - 3 pi/2| <= arcsin(s)``. One condition serves primary and secondary
eclipse: the secondary is the same sky separation measured in companion radii,
``d / k <= 1 + 1/k``. The window is mapped to mean anomaly through the same
Kepler owner the production paths use, taking the larger of the two endpoint
offsets; a wrapped endpoint difference flags a span beyond pi and falls back
to a half turn. A non-detached orbit ``a (1 - e) <= 1 + k`` makes the bound
vacuous, so both windows are the full turn. Invalid inputs fall back to a full
turn, so culling cannot remove a finite sample that the geometry might place
in contact.

Keplerian orbit and mean anomaly: Murray & Correia (2010), *Exoplanets*.
Sky projection and conjunction convention: Winn (2010), Eq. 5.

Time convention: ``_jax_orbits._mean_anomaly_at`` puts ``t0_days`` at inferior
conjunction, ``M = mean_anomaly(pi/2 - omega) + 2 pi (t - t0) / P``. The
windows use that absolute mean anomaly, so the primary is centred on
``M(t0)`` and the secondary at true anomaly advanced by pi, not generally
half an orbital period later. The mean
anomaly is linear in time, so an eccentric orbit's contact windows are wide
or narrow in time exactly as their mean-anomaly width says; ``period_days``
enters through the mean motion. ``max_offset_days`` is the largest absolute
time offset (exposure or phase-bin quadrature node) applied to an observation
and extends each window half-width by ``2 pi max_offset_days / P``, so a
sample is kept when a neighbouring exposure can reduce the observed flux.

All arithmetic is JAX in the inputs' common floating dtype, angles are
degrees, times are TDB days, and radii are in units of the occulted body's
radius (``radius_ratio`` is the occultor radius in those units).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from threading import Lock

import numpy as np

from trex.accelerators._jax_batch import BatchEvaluator, contiguous_range
from trex.accelerators._jax_runtime import jnp
from trex.foundation.constants import Rearth, Rsun

_TWO_PI = 2.0 * math.pi


def _mean_anomaly(true_anomaly, ecc):
    """Mean anomaly from true anomaly, with the same branch convention as the forward orbit."""
    eccentric_anomaly = 2.0 * jnp.atan2(
        jnp.sqrt(jnp.maximum(1.0 - ecc, 0.0)) * jnp.sin(0.5 * true_anomaly),
        jnp.sqrt(jnp.maximum(1.0 + ecc, 0.0)) * jnp.cos(0.5 * true_anomaly),
    )
    return eccentric_anomaly - ecc * jnp.sin(eccentric_anomaly)


def _wrap_to_pi(angle):
    """Signed remainder of ``angle`` in [-pi, pi)."""
    return jnp.mod(angle + math.pi, _TWO_PI) - math.pi


def _conjunction_window(true_anomaly, ecc, delta, period_days, max_offset_days):
    """Conjunction mean anomaly and the half-width containing its contact window.

    ``true_anomaly`` is the conjunction true anomaly, ``delta`` the contact
    half-width in true anomaly. The mean anomaly is monotone in true anomaly,
    so the larger endpoint offset bounds the whole window. A negative wrapped
    offset means the true span crossed pi, where an endpoint no longer bounds
    it; a half turn is then the safe width.
    """
    centre = _mean_anomaly(true_anomaly, ecc)
    forward = _wrap_to_pi(_mean_anomaly(true_anomaly + delta, ecc) - centre)
    backward = _wrap_to_pi(centre - _mean_anomaly(true_anomaly - delta, ecc))
    bounded = (forward >= 0.0) & (backward >= 0.0)
    half = jnp.maximum(forward, backward) + _TWO_PI * jnp.maximum(max_offset_days, 0.0) / period_days
    return centre, jnp.where(bounded, jnp.minimum(half, math.pi), math.pi)


def contact_windows(ecc, argp_deg, a_rs, radius_ratio, period_days, max_offset_days):
    """Mean-anomaly windows that contain every possible contact.

    Args:
        ecc: Eccentricity, in [0, 1).
        argp_deg: Argument of periastron [degrees].
        a_rs: Semimajor axis [occulted body radii].
        radius_ratio: Occultor radius [occulted body radii], positive.
        period_days: Orbital period [days], positive.
        max_offset_days: Largest absolute quadrature/exposure offset [days],
            nonnegative; keeps a sample whose neighbouring exposure can be
            eclipsed even when its central time is not.

    Returns:
        ``(primary_lo, primary_width, secondary_lo, secondary_width)`` in mean
        anomaly rad, using the ``_mean_anomaly_at`` convention (``t0`` at
        inferior conjunction). The window is ``[lo, lo + width]`` modulo one
        turn. Widths are at most a full turn; a full turn means "cannot cull".

    A non-detached orbit (``a (1 - e) <= 1 + k``) returns a full turn for both
    windows: the contact bound carries no information there, so a caller using
    only the primary or only the secondary window must keep every sample. A
    non-finite or non-physical input also returns a full turn rather than a
    narrower or NaN window, because a culling predicate must never discard a
    finite sample on invalid geometry. The separate caller validity flags
    remain responsible for NaN/+inf failures.
    """
    raw = (ecc, argp_deg, a_rs, radius_ratio, period_days, max_offset_days)
    dtype = jnp.result_type(*raw)
    if not jnp.issubdtype(dtype, jnp.floating):
        dtype = jnp.float64
    values = tuple(jnp.asarray(value, dtype=dtype) for value in raw)
    ecc, argp_deg, a_rs, radius_ratio, period_days, max_offset_days = values
    finite = jnp.isfinite(values[0])
    for value in values[1:]:
        finite = finite & jnp.isfinite(value)
    valid = (finite & (ecc >= 0.0) & (ecc < 1.0) & (a_rs > 0.0)
             & (radius_ratio > 0.0) & (period_days > 0.0) & (max_offset_days >= 0.0))

    detached = a_rs * (1.0 - ecc)
    ratio = jnp.where(detached > 0.0, (1.0 + radius_ratio) / detached, 1.0)
    delta = jnp.arcsin(jnp.minimum(jnp.maximum(ratio, 0.0), 1.0))
    # ratio >= 1 is exactly the vacuous-bound case; arcsin(1) would otherwise
    # leave a half-turn shape that a single-window caller could cull against.
    undetached = ratio >= 1.0

    argp = jnp.radians(argp_deg)
    primary_centre, primary_half = _conjunction_window(
        0.5 * math.pi - argp, ecc, delta, period_days, max_offset_days)
    secondary_centre, secondary_half = _conjunction_window(
        1.5 * math.pi - argp, ecc, delta, period_days, max_offset_days)

    full_turn = math.pi
    informative = valid & ~undetached
    primary_half = jnp.where(informative, primary_half, full_turn)
    secondary_half = jnp.where(informative, secondary_half, full_turn)
    primary_lo = jnp.where(valid, primary_centre - primary_half, 0.0)
    secondary_lo = jnp.where(valid, secondary_centre - secondary_half, 0.0)
    return primary_lo, 2.0 * primary_half, secondary_lo, 2.0 * secondary_half


def in_contact_window(mean_anomaly, lo, width):
    """Whether a mean anomaly is inside ``[lo, lo + width]`` modulo one turn.

    A width of a full turn is always inside for finite input. Non-finite input
    is reported outside the window; a culling caller must keep its own
    validity/failure accounting and must not treat this predicate as a
    numerical-failure test.
    """
    return jnp.mod(mean_anomaly - lo, _TWO_PI) <= width


# Host-side window selection: map conservative contact windows onto rows so
# each draw evaluates only rows its own window can touch. Rows outside carry
# the exact baseline, so the kernel adds the baseline chi-square once per
# observation set and removes its active-row part. Each tile is one launch
# with its own host transfers, so a tile must hold enough draws for the device
# work to outlast them.
_WINDOW_DRAW_TILE = 2048
_WINDOW_MIN_DRAWS = 256
_WINDOW_EXECUTABLES_LIMIT = 64
_WINDOWED_EXECUTABLES = OrderedDict()
_WINDOWED_EXECUTABLES_LOCK = Lock()
_FLOAT64_EPS = np.finfo(np.float64).eps
_CONTACT_WINDOW_ROUNDOFF_MULTIPLIER = 256.0


def _mean_anomaly_numpy(true_anomaly, ecc):
    eccentric_anomaly = 2.0 * np.arctan2(
        np.sqrt(np.maximum(1.0 - ecc, 0.0)) * np.sin(0.5 * true_anomaly),
        np.sqrt(np.maximum(1.0 + ecc, 0.0)) * np.cos(0.5 * true_anomaly))
    return eccentric_anomaly - ecc * np.sin(eccentric_anomaly)


def _wrap_to_pi_numpy(angle):
    return np.mod(angle + math.pi, _TWO_PI) - math.pi


def _conjunction_window_numpy(true_anomaly, ecc, delta, period_days, max_offset_days):
    centre = _mean_anomaly_numpy(true_anomaly, ecc)
    forward = _wrap_to_pi_numpy(_mean_anomaly_numpy(true_anomaly + delta, ecc) - centre)
    backward = _wrap_to_pi_numpy(centre - _mean_anomaly_numpy(true_anomaly - delta, ecc))
    bounded = (forward >= 0.0) & (backward >= 0.0)
    half = np.maximum(forward, backward) + _TWO_PI * np.maximum(max_offset_days, 0.0) / period_days
    return centre, np.where(bounded, np.minimum(half, math.pi), math.pi)


def _contact_windows_numpy(ecc, argp_deg, a_rs, radius_ratio, period_days, max_offset_days):
    raw = (ecc, argp_deg, a_rs, radius_ratio, period_days, max_offset_days)
    values = tuple(np.asarray(value, dtype=np.float64) for value in raw)
    finite = np.isfinite(values[0])
    for value in values[1:]:
        finite = finite & np.isfinite(value)
    ecc, argp_deg, a_rs, radius_ratio, period_days, max_offset_days = values
    valid = (finite & (ecc >= 0.0) & (ecc < 1.0) & (a_rs > 0.0) & (radius_ratio > 0.0)
             & (period_days > 0.0) & (max_offset_days >= 0.0))
    detached = a_rs * (1.0 - ecc)
    ratio = np.where(detached > 0.0, (1.0 + radius_ratio) / detached, 1.0)
    delta = np.arcsin(np.minimum(np.maximum(ratio, 0.0), 1.0))
    argp = np.radians(argp_deg)
    primary_centre, primary_half = _conjunction_window_numpy(
        0.5 * math.pi - argp, ecc, delta, period_days, max_offset_days)
    secondary_centre, secondary_half = _conjunction_window_numpy(
        1.5 * math.pi - argp, ecc, delta, period_days, max_offset_days)
    informative = valid & ~(ratio >= 1.0)
    primary_half = np.where(informative, primary_half, math.pi)
    secondary_half = np.where(informative, secondary_half, math.pi)
    primary_lo = np.where(valid, primary_centre - primary_half, 0.0)
    secondary_lo = np.where(valid, secondary_centre - secondary_half, 0.0)
    return primary_lo, 2.0 * primary_half, secondary_lo, 2.0 * secondary_half


def _mean_anomaly_at_zero(ecc, argp_deg):
    return _mean_anomaly_numpy(0.5 * math.pi - np.radians(argp_deg), ecc)


def _contact_window_bounds(ecc, argp_deg, a_rs, radius_ratio, period_days):
    """Host contact windows from already host-side orbital geometry arrays."""
    p0, pw, s0, sw = _contact_windows_numpy(
        ecc, argp_deg, a_rs, radius_ratio, period_days,
        np.zeros_like(np.asarray(ecc, dtype=np.float64)))
    return p0, pw, s0, sw, _mean_anomaly_at_zero(ecc, argp_deg)


def _window_bounds(ecc, argp_deg, a_cm, r_host, ratio, period_days):
    a_rs = a_cm / (r_host * Rsun)
    return _contact_window_bounds(ecc, argp_deg, a_rs, ratio, period_days)


def _bucket_sizes(n_obs):
    sizes = [1]
    while sizes[-1] < n_obs:
        next_size = max(sizes[-1] + 1, int(math.ceil(sizes[-1] * 1.5)))
        sizes.append(min(next_size, n_obs))
    return tuple(sizes)


def _observation_window_set(time, eval_times, bin_weights, exposure_samples, exptime_days, p_orb):
    """Phase-sorted observation rows and per-row quadrature offset classes."""
    obs_time = np.asarray(time, dtype=np.float64)
    if obs_time.ndim != 1 or obs_time.size == 0 or not np.all(np.isfinite(obs_time)):
        return None
    if not (np.isfinite(p_orb) and p_orb > 0.0):
        return None
    n_obs = obs_time.size
    phase = np.mod(obs_time, p_orb) / p_orb
    if bin_weights is not None:
        weights = np.asarray(bin_weights)
        n_nodes = int(weights.shape[-1])
        if n_nodes <= 0:
            return None
        rows = np.asarray(eval_times, dtype=np.float64)
        if rows.size != n_obs * n_nodes:
            return None
        eval_rows = rows.reshape(n_obs, n_nodes)
        offsets = eval_rows - obs_time[:, None]
        max_abs_offset_row = np.max(np.abs(offsets), axis=1)
        max_abs_t = float(np.max(np.abs(eval_rows)))
        if not np.all(np.isfinite(max_abs_offset_row)) or not np.isfinite(max_abs_t):
            return None
    else:
        ns = int(exposure_samples)
        if ns > 1:
            sub = float(exptime_days) * ((np.arange(ns) + 0.5) / ns - 0.5)
            max_abs = float(np.max(np.abs(sub)))
        else:
            max_abs = 0.0
        max_abs_offset_row = np.full(n_obs, max_abs, dtype=np.float64)
        max_abs_t = float(np.max(np.abs(obs_time))) + max_abs
    tolerance = 16.0 * _FLOAT64_EPS * max(1.0, float(np.max(np.abs(obs_time))))
    if n_obs == 1:
        inverse = np.zeros(1, dtype=np.intp)
        class_offsets = np.array([float(max_abs_offset_row[0])])
        n_classes = 1
    else:
        sorted_index = np.argsort(max_abs_offset_row, kind="stable")
        sorted_values = max_abs_offset_row[sorted_index]
        breaks = np.ones(n_obs, dtype=bool)
        breaks[1:] = np.diff(sorted_values) > tolerance
        class_sorted = np.cumsum(breaks) - 1
        n_classes = int(class_sorted[-1]) + 1
        inverse = np.empty(n_obs, dtype=np.intp)
        inverse[sorted_index] = class_sorted
        class_offsets = np.full(n_classes, -np.inf)
        np.maximum.at(class_offsets, inverse, max_abs_offset_row)
    class_order = []
    class_phase = []
    for index in range(n_classes):
        rows = np.flatnonzero(inverse == index)
        ordered = rows[np.argsort(phase[rows], kind="stable")]
        class_order.append(ordered)
        class_phase.append(phase[ordered])
    return {"n_obs": n_obs, "p_orb": float(p_orb), "max_abs_t": max_abs_t,
            "class_offsets": class_offsets.tolist(), "class_order": class_order,
            "class_phase": class_phase}


def _select_active_rows(meta, windows, is_eb):
    """Rows whose base phase or quadrature support intersects a contact window."""
    p0, pw, s0, sw, m0 = (np.asarray(item, dtype=np.float64) for item in windows)
    n_draws = p0.size
    n_obs = meta["n_obs"]
    active = np.zeros((n_draws, n_obs), dtype=bool)
    full = (pw >= _TWO_PI) | ~np.isfinite(pw)
    if is_eb:
        full |= (sw >= _TWO_PI) | ~np.isfinite(sw)
    if np.any(full):
        active[full, :] = True
    nonfull = ~full
    if not np.any(nonfull):
        return active
    period = meta["p_orb"]
    safe_m0 = np.where(nonfull, m0, 0.0)
    bad_m0 = nonfull & ~np.isfinite(safe_m0)
    if np.any(bad_m0):
        active[bad_m0, :] = True
        nonfull = nonfull & ~bad_m0
        if not np.any(nonfull):
            return active
    margin_rad = _CONTACT_WINDOW_ROUNDOFF_MULTIPLIER * _FLOAT64_EPS * (
        1.0 + np.abs(safe_m0) + (_TWO_PI / period) * meta["max_abs_t"]
    )
    margin_phase = margin_rad / _TWO_PI
    window_pairs = [(p0, pw)] + ([(s0, sw)] if is_eb else [])
    draw_rows = np.arange(n_draws)
    for class_index, offset_days in enumerate(meta["class_offsets"]):
        phi = meta["class_phase"][class_index]
        order = meta["class_order"][class_index]
        n_class = phi.size
        difference = np.zeros((n_draws, n_class + 1), dtype=np.int32)
        offset_phase = float(offset_days) / period
        for lo_array, width_array in window_pairs:
            lo = np.broadcast_to(lo_array, (n_draws,))
            width = np.broadcast_to(width_array, (n_draws,))
            length = width / _TWO_PI + 2.0 * offset_phase + 2.0 * margin_phase
            extended_full = nonfull & (length >= 1.0)
            if np.any(extended_full):
                active[extended_full, :] = True
            use = nonfull & (length < 1.0)
            if not np.any(use):
                continue
            raw_start = np.where(
                use,
                np.mod((lo - safe_m0) / _TWO_PI, 1.0) - offset_phase - margin_phase,
                0.0,
            )
            start = np.mod(raw_start, 1.0)
            end = start + np.where(use, length, 0.0)
            pieces = (
                (start, np.minimum(end, 1.0), use),
                (np.zeros(n_draws), np.where(use, end - 1.0, 0.0), use & (end > 1.0)),
            )
            for piece_start, piece_end, valid in pieces:
                left = np.searchsorted(phi, piece_start, side="left")
                right = np.searchsorted(phi, piece_end, side="right")
                left = np.where(valid, left, 0)
                right = np.where(valid, right, 0)
                # Each draw row occurs once per statement, so buffered indexing adds exactly
                # what the unbuffered np.add.at would, without its per-element cost.
                difference[draw_rows, left] += 1
                difference[draw_rows, right] -= 1
        active[:, order] |= np.cumsum(difference[:, :n_class], axis=1) > 0
    return active


def _padded_rows(active_subset, width):
    n_draws, _ = active_subset.shape
    counts = active_subset.sum(axis=1)
    rows = np.zeros((n_draws, width), dtype=np.int32)
    mask = np.zeros((n_draws, width), dtype=bool)
    draw_positions, row_columns = np.nonzero(active_subset)
    if draw_positions.size:
        starts = np.cumsum(counts) - counts
        columns = np.arange(draw_positions.size) - np.repeat(starts, counts)
        rows[draw_positions, columns] = row_columns
        mask[draw_positions, columns] = True
    return rows, mask


def _out_of_window_constants(flux_obs, inv_sigma_sq, bin_weights):
    inv = np.asarray(inv_sigma_sq, dtype=np.float64)
    flux = np.broadcast_to(np.asarray(flux_obs, dtype=np.float64), inv.shape)
    if bin_weights is None:
        row_weights = np.ones(flux.size, dtype=np.float64)
    else:
        weights = np.asarray(bin_weights, dtype=np.float64)
        if weights.ndim == 1:
            row_weights = np.full(flux.size, float(np.sum(weights)), dtype=np.float64)
        else:
            row_weights = np.sum(weights, axis=-1, dtype=np.float64)
    offset = flux - 1.0
    weight_offset = row_weights - 1.0
    moments = np.array((np.sum(inv * offset * offset), np.sum(inv * offset),
                        np.sum(inv * offset * weight_offset), np.sum(inv * weight_offset),
                        np.sum(inv * weight_offset * weight_offset), np.sum(inv)),
                       dtype=np.float64)
    return moments, row_weights


class _WindowedBatchEvaluator(BatchEvaluator):
    def __init__(
        self, jax_module, jnp_module, kernel, window_kernel, shared, draws,
        elements_per_draw, *, static_arguments, family, window_meta, pilot_draws,
    ):
        super().__init__(jax_module, jnp_module, kernel, shared, draws, elements_per_draw,
                         static_arguments=static_arguments)
        self.window_kernel = window_kernel
        self.family = family
        self.window_meta = window_meta
        self._pilot_draws = int(pilot_draws)
        moments, row_weights = _out_of_window_constants(
            shared["flux_obs"], shared["inv_sigma_sq"], shared["bin_weights"])
        self._window_shared = {"baseline_moments": moments, "row_weights": row_weights}
        self._window_device_inputs = {}
        self._bucket_cache = {}
        self._precompiled_device = None

    def _window_constants(self, device):
        with self._lock:
            cached = self._window_device_inputs.get(device)
            if cached is None:
                cached = {
                    name: self.jnp.asarray(value, dtype=self.jnp.float64)
                    for name, value in self._window_shared.items()
                }
                self._window_device_inputs[device] = cached
            return cached

    def _compiled_bytes(self, size):
        required = super()._compiled_bytes(size)
        device = self._device()
        if device.platform not in ("cpu", "interpreter"):
            self._precompile_buckets(device)
        return required

    def _host_bounds(self, host_slice):
        period = float(self.shared["p_orb"])
        ecc = np.asarray(host_slice["ecc_arr"], dtype=np.float64)
        argp = np.asarray(host_slice["w_arr"], dtype=np.float64)
        a_cm = np.asarray(host_slice["a_cm_arr"], dtype=np.float64)
        r_host = np.asarray(host_slice["R_host_arr"], dtype=np.float64)
        if self.family == "tp":
            radius = np.asarray(host_slice["rp_arr"], dtype=np.float64)
            ratio = radius * Rearth / (r_host * Rsun)
        else:
            radius = np.asarray(host_slice["reb_arr"], dtype=np.float64)
            ratio = radius / r_host
        return _window_bounds(ecc, argp, a_cm, r_host, ratio, period)

    def _precompile_buckets(self, device):
        with self._lock:
            if self._precompiled_device == device:
                return
            self._precompiled_device = device
        sample = min(self.n_items, self._pilot_draws)
        host_slice = {
            name: np.asarray(value[:sample], dtype=np.float64)
            for name, value in self.draws.items()
        }
        bounds = self._host_bounds(host_slice)
        active = _select_active_rows(self.window_meta, bounds, self.family == "eb")
        nonfinite = np.zeros(sample, dtype=bool)
        for value in host_slice.values():
            nonfinite |= ~np.isfinite(value)
        if np.any(nonfinite):
            active[nonfinite, :] = True
        counts = active.sum(axis=1)
        n_obs = self.window_meta["n_obs"]
        sizes = np.asarray(_bucket_sizes(n_obs))
        for index in np.unique(np.searchsorted(sizes, counts, side="left")):
            self._bucket_executable(int(sizes[int(index)]), device, _WINDOW_DRAW_TILE)

    def _bucket_executable(self, bucket, device, tile):
        with self._lock:
            cached = self._bucket_cache.get((device, bucket, tile))
        if cached is not None:
            return cached
        kernel = self.window_kernel
        shared_dev = self._shared_arguments()
        n_obs = self.window_meta["n_obs"]
        lower_args = dict(shared_dev)
        lower_args["baseline_moments"] = self.jax.ShapeDtypeStruct((6,), self.jnp.float64)
        lower_args["row_weights"] = self.jax.ShapeDtypeStruct((n_obs,), self.jnp.float64)
        for name in self.draws:
            lower_args[name] = self.jax.ShapeDtypeStruct((tile,), self.jnp.float64)
        lower_args["row_indices"] = self.jax.ShapeDtypeStruct((tile, bucket), self.jnp.int32)
        lower_args["row_mask"] = self.jax.ShapeDtypeStruct((tile, bucket), np.bool_)
        static_names = {"nsamples", "secondary_to_host"}
        signature = []
        for name, value in sorted(lower_args.items()):
            if name in static_names or value is None:
                signature.append((name, "static", type(value),
                                  value if not hasattr(value, "shape") else None))
            elif hasattr(value, "shape"):
                signature.append((name, "array", tuple(value.shape), value.dtype))
            else:
                signature.append((name, "scalar", type(value)))
        global_key = (kernel, device, bucket, tile, tuple(signature))
        with _WINDOWED_EXECUTABLES_LOCK:
            executable = _WINDOWED_EXECUTABLES.get(global_key)
            if executable is not None:
                _WINDOWED_EXECUTABLES.move_to_end(global_key)
        if executable is None:
            executable = kernel.lower(**lower_args).compile()
            with _WINDOWED_EXECUTABLES_LOCK:
                executable = _WINDOWED_EXECUTABLES.setdefault(global_key, executable)
                _WINDOWED_EXECUTABLES.move_to_end(global_key)
                while len(_WINDOWED_EXECUTABLES) > _WINDOW_EXECUTABLES_LIMIT:
                    _WINDOWED_EXECUTABLES.popitem(last=False)
        with self._lock:
            self._bucket_cache[(device, bucket, tile)] = executable
        return executable

    def __call__(self, draws):
        start, stop = contiguous_range(draws, self.n_items)
        if stop <= start:
            return np.empty(0, dtype=float)
        device = self._device()
        if device.platform in ("cpu", "interpreter"):
            return super().__call__(draws)
        n_draws = stop - start
        host_slice = {
            name: np.asarray(value[start:stop], dtype=np.float64)
            for name, value in self.draws.items()
        }
        bounds = self._host_bounds(host_slice)
        active = _select_active_rows(self.window_meta, bounds, self.family == "eb")
        nonfinite = np.zeros(n_draws, dtype=bool)
        for value in host_slice.values():
            nonfinite |= ~np.isfinite(value)
        if np.any(nonfinite):
            active[nonfinite, :] = True
        counts = active.sum(axis=1)
        n_obs = self.window_meta["n_obs"]
        if np.all(counts == n_obs):
            return super().__call__(draws)
        sizes = np.asarray(_bucket_sizes(n_obs))
        order = np.argsort(counts, kind="stable")
        tile = _WINDOW_DRAW_TILE
        shared_dev = self._shared_arguments()
        window_dev = self._window_constants(device)
        value_parts = []
        position_parts = []
        for start in range(0, n_draws, tile):
            positions = order[start:start + tile]
            take = positions.size
            max_count = int(counts[positions].max())
            bucket = int(sizes[int(np.searchsorted(sizes, max_count, side="left"))])
            rows, row_mask = _padded_rows(active[positions], bucket)
            bucket_arrays = {name: np.ascontiguousarray(value[positions], dtype=np.float64)
                             for name, value in host_slice.items()}
            missing = tile - take
            if missing:
                rows = np.concatenate((rows, np.zeros((missing, bucket), dtype=np.int32)))
                row_mask = np.concatenate((row_mask, np.zeros((missing, bucket), dtype=bool)))
                for name, value in bucket_arrays.items():
                    bucket_arrays[name] = np.concatenate((value, np.repeat(value[-1:], missing, axis=0)))
            arguments = dict(shared_dev)
            arguments.update(window_dev)
            arguments.update({name: self.jnp.asarray(value, dtype=self.jnp.float64)
                              for name, value in bucket_arrays.items()})
            arguments.update(row_indices=self.jnp.asarray(rows, dtype=self.jnp.int32),
                             row_mask=self.jnp.asarray(row_mask, dtype=np.bool_))
            executable = self._bucket_executable(bucket, device, tile)
            value_parts.append((executable(**{name: arguments[name] for name in executable.in_avals[1]}), take))
            position_parts.append(positions)
        # The caller reads the values on the host, so they are put in draw order there:
        # device-side slicing and scattering are eager operations compiled per shape.
        output = np.empty(n_draws, dtype=float)
        output[np.concatenate(position_parts)] = np.concatenate(
            [np.asarray(values, dtype=float)[:take] for values, take in value_parts])
        return output
