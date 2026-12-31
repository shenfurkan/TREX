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
from functools import lru_cache, partial
from threading import Lock

import numpy as np

from trex.accelerators._jax_batch import BatchEvaluator, _required_bytes, contiguous_range, pad_to_block
from trex.runtime._jax_runtime import jax, jnp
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


# Window selection: each draw evaluates only the observation rows its own contact
# windows can touch. Rows outside carry the exact baseline, so the kernel adds the
# baseline chi-square once per observation set and removes its active-row part.
# The device marks and packs the rows; the host reads only their number per draw, to
# group draws of similar width. Each tile is one launch, so it must hold enough draws
# for the device work to outlast the launch.
_WINDOW_DRAW_TILE = 2048
# EXECUTION_POLICY: draws uploaded and grouped by window width together.
_WINDOW_GROUP_DRAWS = 8 * _WINDOW_DRAW_TILE
_WINDOW_MIN_DRAWS = 256
_WINDOW_EXECUTABLES_LIMIT = 64
_WINDOWED_EXECUTABLES = OrderedDict()
_WINDOWED_EXECUTABLES_LOCK = Lock()
# NUMERICAL_POLICY: orbital phase [turns] added to each window end. The rows are compared
# in float32, whose phase error is below 3e-7 turns; a wider window only adds rows.
_PHASE_MARGIN = 1.0e-6


def _bucket_sizes(n_obs):
    """Row counts the kernels are compiled for: a compile costs more than a few idle rows."""
    return tuple(sorted({math.ceil(n_obs * share / 16) for share in (1, 2, 4, 6, 8, 12, 16)}))


def _observation_window_set(time, eval_times, bin_weights, exposure_samples, exptime_days, p_orb,
                            fold_shift_days=0.0):
    """Orbital phase [turns] of every observation row and the reach of its quadrature nodes."""
    if (isinstance(fold_shift_days, (bool, np.bool_)) or np.ndim(fold_shift_days) != 0
            or not np.isfinite(float(fold_shift_days)) or float(fold_shift_days) < 0.0):
        return None
    fold_shift_days = float(fold_shift_days)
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
        if not np.all(np.isfinite(max_abs_offset_row)):
            return None
    else:
        ns = int(exposure_samples)
        if ns > 1:
            sub = float(exptime_days) * ((np.arange(ns) + 0.5) / ns - 0.5)
            max_abs = float(np.max(np.abs(sub)))
        else:
            max_abs = 0.0
        max_abs_offset_row = np.full(n_obs, max_abs, dtype=np.float64)
    return {"n_obs": n_obs, "p_orb": float(p_orb), "phase": phase.astype(np.float32),
            "reach": (max_abs_offset_row / float(p_orb)).astype(np.float32) + np.float32(_PHASE_MARGIN),
            "fold_phase_shift": (fold_shift_days / float(p_orb)) % 1.0}


def _active_rows(meta, ecc, argp_deg, a_rs, radius_ratio, *, secondary):
    """Rows of one draw whose base phase or quadrature support can touch a contact window."""
    single = jnp.float32
    primary_lo, primary_width, secondary_lo, secondary_width = contact_windows(
        ecc, argp_deg, a_rs, radius_ratio, meta["p_orb"], 0.0)
    at_zero = _mean_anomaly(0.5 * math.pi - jnp.radians(argp_deg), ecc)
    phase, reach = jnp.asarray(meta["phase"]), jnp.asarray(meta["reach"])
    shift = meta["fold_phase_shift"]
    # A nonfinite draw keeps every row: its kernel reports the failure.
    active = jnp.broadcast_to(~jnp.isfinite(jnp.stack((ecc, argp_deg, a_rs, radius_ratio))).all(), phase.shape)
    for lo, width in ((primary_lo, primary_width),) + (((secondary_lo, secondary_width),) if secondary else ()):
        for alias in (0.0, shift):
            start = jnp.asarray(jnp.mod((lo - at_zero) / _TWO_PI - alias, 1.0), dtype=single)
            active |= jnp.mod(phase - start + reach, single(1.0)) <= jnp.asarray(width / _TWO_PI, dtype=single) + 2.0 * reach
    return active


def _packed_rows(active, bucket):
    """The active rows of one draw in ``bucket`` slots, and which slots hold one."""
    rows = jnp.nonzero(active, size=bucket, fill_value=active.size)[0]
    mask = rows < active.size
    return jnp.where(mask, rows, 0), mask


def _width_ordered_tiles(counts, tile, n_obs):
    """Draw positions grouped by window width: ``(positions padded to tile, draws, bucket)``."""
    sizes = np.asarray(_bucket_sizes(n_obs))
    order = np.argsort(counts, kind="stable")
    for start in range(0, order.size, tile):
        positions = order[start:start + tile]
        bucket = int(sizes[np.searchsorted(sizes, counts[positions[-1]], side="left")])
        yield (np.concatenate((positions, np.repeat(positions[-1:], tile - positions.size))).astype(np.int32),
               positions.size, bucket)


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


@lru_cache(maxsize=None)
def _packed_row_kernel(window_kernel):
    """``window_kernel`` on the packed active rows of the draws at ``positions``."""
    @partial(jax.jit, static_argnames=("bucket", "static"))
    def evaluate(active, positions, draws, shared, *, bucket, static):
        rows, mask = jax.vmap(lambda draw: _packed_rows(draw, bucket))(active[positions])
        return window_kernel(**shared, **dict(static), row_indices=rows, row_mask=mask,
                             **{name: value[positions] for name, value in draws.items()})
    return evaluate


@partial(jax.jit, static_argnames=("secondary",))
def _draw_windows(meta, draws, *, secondary):
    """Active rows of every draw of a Monte Carlo batch and their number."""
    def rows(draw):
        radius = draw["reb_arr"] if "reb_arr" in draw else draw["rp_arr"] * Rearth / Rsun
        active = _active_rows(meta, draw["ecc_arr"], draw["w_arr"], draw["a_cm_arr"] / (draw["R_host_arr"] * Rsun),
                              radius / draw["R_host_arr"], secondary=secondary)
        # The kernel of a draw with any nonfinite input has to see every row.
        return active | ~jnp.isfinite(jnp.stack(list(draw.values()))).all()
    active = jax.vmap(rows)(draws)
    return active, active.sum(axis=1)


# XLA's autotuner spends minutes on this reduction and finds nothing faster.
@partial(jax.jit, static_argnames=("secondary",), compiler_options={"xla_gpu_autotune_level": 0})
def _row_bounds(meta, draws, outside, inside, *, secondary):
    """Per draw, the sum of ``inside`` over the rows its windows touch and of ``outside`` over the others."""
    active, _ = _draw_windows(meta, draws, secondary=secondary)
    return jnp.where(active, inside, outside).sum(axis=1)


class _WindowedBatchEvaluator(BatchEvaluator):
    """A batch whose accelerator work covers only the rows inside each draw's contact windows."""

    def __init__(self, jax_module, jnp_module, kernel, window_kernel, shared, draws,
                 elements_per_draw, *, static_arguments, family, window_meta):
        super().__init__(jax_module, jnp_module, kernel, shared, draws, elements_per_draw,
                         static_arguments=static_arguments)
        self.kernel_on_rows = _packed_row_kernel(window_kernel)
        # A planet's own light is hidden at superior conjunction, where a pair has its second eclipse.
        self.secondary = family == "eb" or "light_arr" in draws
        self.window_meta = window_meta
        self.window_static = tuple((name, shared[name]) for name in ("nsamples", "secondary_to_host", "fold_shift_days")
                                   if name in shared)
        moments, row_weights = _out_of_window_constants(
            shared["flux_obs"], shared["inv_sigma_sq"], shared["bin_weights"])
        self._window_shared = {"baseline_moments": moments, "row_weights": row_weights}
        self._window_device_inputs = {}
        self._bounded_rows = None

    def bound_rows_of(self, other):
        """Add to every value an upper limit of the log-likelihood over the rows of ``other``.

        Outside a draw's contact windows the model is exactly 1. Inside them it is at most 1,
        so a row above 1 still costs at least its distance from 1.
        """
        flux = np.asarray(other.shared["flux_obs"], dtype=np.float64)
        outside = -0.5 * np.asarray(other.shared["inv_sigma_sq"], dtype=np.float64) * np.square(flux - 1.0)
        self._bounded_rows = other.window_meta, outside, np.where(flux > 1.0, outside, 0.0)

    def _window_arguments(self, device):
        static = dict(self.window_static)
        shared = {name: value for name, value in self._shared_arguments().items() if name not in static}
        with self._lock:
            if device not in self._window_device_inputs:
                self._window_device_inputs[device] = {
                    name: self.jnp.asarray(value, dtype=self.jnp.float64)
                    for name, value in self._window_shared.items()}
            return {**shared, **self._window_device_inputs[device]}

    def _group(self, start, stop):
        """Upload one group of draws. Every group has the same shape, because each shape compiles its own kernels."""
        return {name: self.jnp.asarray(pad_to_block(
                    np.ascontiguousarray(value[start:stop], dtype=np.float64), _WINDOW_GROUP_DRAWS))
                for name, value in self.draws.items()}

    def _select(self, start, stop):
        """Upload one group of draws and mark their rows; nothing is read back here."""
        draws = self._group(start, stop)
        return start, stop, draws, *_draw_windows(self.window_meta, draws, secondary=self.secondary)

    def _row_executable(self, device, active, positions, draws, bucket):
        arguments = (active, positions, draws, self._window_arguments(device))
        leaves, structure = self.jax.tree.flatten(arguments)
        key = (self.kernel_on_rows, device, bucket, self.window_static, structure,
               tuple((value.shape, value.dtype) if hasattr(value, "shape") else type(value) for value in leaves))
        with _WINDOWED_EXECUTABLES_LOCK:
            executable = _WINDOWED_EXECUTABLES.get(key)
        if executable is None:
            # XLA's autotuner compiles candidate kernels first; for some shapes that takes minutes and it did not
            # make the evaluation faster.
            executable = self.kernel_on_rows.lower(*arguments, bucket=bucket, static=self.window_static).compile(
                compiler_options={"xla_gpu_autotune_level": 0})
        with _WINDOWED_EXECUTABLES_LOCK:
            executable = _WINDOWED_EXECUTABLES.setdefault(key, executable)
            _WINDOWED_EXECUTABLES.move_to_end(key)
            while len(_WINDOWED_EXECUTABLES) > _WINDOW_EXECUTABLES_LIMIT:
                _WINDOWED_EXECUTABLES.popitem(last=False)
        return executable, arguments

    def _compiled_bytes(self, size):
        """Working set of ``size`` draws: the first group's widest window scaled to every row."""
        device = self._device()
        if device.platform in ("cpu", "interpreter"):
            return super()._compiled_bytes(size)
        _, _, draws, active, counts = self._select(0, min(size, _WINDOW_GROUP_DRAWS, self.n_items))
        n_obs = self.window_meta["n_obs"]
        *_, (positions, _, bucket) = _width_ordered_tiles(np.asarray(counts), _WINDOW_DRAW_TILE, n_obs)
        required = _required_bytes(self._row_executable(device, active, positions, draws, bucket)[0])
        return None if required is None else required * n_obs // bucket * -(-size // _WINDOW_DRAW_TILE)

    def __call__(self, draws):
        values = self._log_likelihoods(draws)
        if self._bounded_rows is None or not values.size:
            return values
        meta, outside, inside = self._bounded_rows
        start, stop = contiguous_range(draws, self.n_items)
        bounds = [_row_bounds(meta, self._group(begin, min(begin + _WINDOW_GROUP_DRAWS, stop)), outside, inside,
                              secondary=self.secondary)
                  for begin in range(start, stop, _WINDOW_GROUP_DRAWS)]
        return values + np.concatenate([np.asarray(bound, dtype=float) for bound in bounds])[:stop - start]

    def _log_likelihoods(self, draws):
        start, stop = contiguous_range(draws, self.n_items)
        if stop <= start:
            return np.empty(0, dtype=float)
        device = self._device()
        if device.platform in ("cpu", "interpreter"):
            return super().__call__(draws)
        groups = iter(range(start, stop, _WINDOW_GROUP_DRAWS))
        tiles, output = [], np.empty(stop - start, dtype=float)

        def select_next():
            begin = next(groups, None)
            return None if begin is None else self._select(begin, min(begin + _WINDOW_GROUP_DRAWS, stop))

        ahead = select_next()
        while ahead is not None:
            # The next group is marked before this one is evaluated, so its row counts
            # do not wait behind the evaluation in the device's queue.
            (begin, end, inputs, active, counts), ahead = ahead, select_next()
            for positions, take, bucket in _width_ordered_tiles(
                    np.asarray(counts)[:end - begin], _WINDOW_DRAW_TILE, self.window_meta["n_obs"]):
                executable, arguments = self._row_executable(device, active, positions, inputs, bucket)
                tiles.append((executable(*arguments), begin - start + positions[:take]))
        for values, positions in tiles:
            output[positions] = np.asarray(values, dtype=float)[:positions.size]
        return output
