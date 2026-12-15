"""JAX-accelerated batched likelihood evaluators for TREX.

Provides vectorized GPU/CPU forward models for Mandel-Agol quadratic transit
and eclipsing binary scenarios with numerical Keplerian orbit propagation and
sub-cadence numerical supersampling. The orbit and light-curve physics, with
its sources, lives in ``trex.accelerators._jax_orbits``; this module owns
batching, device placement and the log-likelihood reduction.

All internal operations execute under full double precision (float64).
Time, period, and exposure duration use days; semimajor axis uses cm;
radii use R_earth / R_sun; angles use degrees; flux is normalized to unity.
Without a phase-bin box, sub-exposure integration averages ``nsamples``
midpoint nodes, the PyTransit 2.2 rule TRICERATOPS uses, matching the batman
reference path node for node.  With one, both boxes are carried by the exact
trapezoid kernel of ``_two_box_convolution_quadrature`` and the instantaneous
model is evaluated at its Gauss-Legendre nodes, matching the batman
reference path node for node.
"""

from __future__ import annotations

from trex.runtime.logging import host_logger

from collections import OrderedDict
from functools import partial as partial
from fractions import Fraction as Fraction
from threading import Lock
from typing import Optional as Optional, Tuple as Tuple

import numpy as np

from trex.foundation._numerics import _per_bin_two_box_quadrature as _per_bin_two_box_quadrature, _two_box_convolution_quadrature as _two_box_convolution_quadrature, phase_bin_widths as phase_bin_widths
from trex.accelerators._jax_batch import (
    BatchEvaluator as BatchEvaluator,
    contiguous_range as _contiguous_range,
)
from trex.foundation.constants import Rsun as Rsun, Rearth as Rearth
from trex.runtime.hardware import configure_jax_memory as configure_jax_memory
from trex.accelerators import _jax_runtime
from trex.accelerators._jax_runtime import (
    HAS_JAX_TREX as HAS_JAX_TREX,
    JAX_ALLOCATION_POLICY as JAX_ALLOCATION_POLICY,
    JAX_CUDA_LIBRARY_POLICY as JAX_CUDA_LIBRARY_POLICY,
    JAX_SETUP_FAILURE as JAX_SETUP_FAILURE,
)

# Dispatch helpers are re-exported here on purpose: ``_jax_dispatch._models()``
# looks them up on this module, so a test patches one name in one place.
from trex.accelerators._jax_dispatch import _jax_batch_device_memory_bytes as _jax_batch_device_memory_bytes
from trex.accelerators._jax_dispatch import _jax_batch_memory_budget_bytes as _jax_batch_memory_budget_bytes
from trex.accelerators._jax_dispatch import _jax_chunk_size as _jax_chunk_size
from trex.accelerators._jax_dispatch import _pilot_parity as _pilot_parity
from trex.accelerators._jax_dispatch import _compile_pilot as _compile_pilot
from trex.accelerators._jax_dispatch import _timed_pilot as _timed_pilot
from trex.accelerators._jax_dispatch import _device_pilot as _device_pilot
from trex.accelerators._jax_dispatch import _whole_blocks as _whole_blocks
from trex.accelerators._jax_dispatch import _PreparedBatch as _PreparedBatch
from trex.accelerators._jax_dispatch import _plan_batch_chunk as _plan_batch_chunk
from trex.accelerators._jax_dispatch import _run_jax_chunks as _run_jax_chunks

# Retain every eligible device. Placement belongs to each runtime batch, not
# process-global JAX configuration. Capacity is a policy, not a speed prediction.
JAX_DEVICE_SELECTION_REASON: Optional[str] = None
# The public tuple is populated on first access, not on import. Parser/help
# imports must not initialize a CUDA backend or reserve a device context.
JAX_USABLE_DEVICES: tuple


def _usable_jax_devices() -> tuple:
    """Resolve and cache the existing placement policy only when it is needed."""
    global JAX_DEVICE_SELECTION_REASON

    if "JAX_USABLE_DEVICES" in globals():
        cached = globals()["JAX_USABLE_DEVICES"]
        # A non-tuple (for example None from a mistaken override) would read as
        # "no accelerators" and silently move production work to the CPU.
        if not isinstance(cached, tuple):
            raise TypeError(f"JAX_USABLE_DEVICES must be a tuple of devices, got {type(cached).__name__}")
        return cached
    if not HAS_JAX_TREX:
        JAX_DEVICE_SELECTION_REASON = JAX_SETUP_FAILURE["reason"] if JAX_SETUP_FAILURE else "JAX is unavailable"
        globals()["JAX_USABLE_DEVICES"] = ()
        return ()
    from trex.runtime.hardware import accelerator_memory_floor_bytes

    accelerator_memory_floor_bytes()  # validate user policy outside driver handling
    try:
        from trex.runtime.hardware import accelerator_meets_memory_floor

        _accelerators = [
            _device
            for _device in jax.devices()
            if _device.platform not in ("cpu", "interpreter")
        ]
        devices = tuple(
            device for device in _accelerators if accelerator_meets_memory_floor(device)
        )
        if _accelerators and not devices:
            JAX_DEVICE_SELECTION_REASON = "no accelerator meets the memory policy floor; CPU execution selected"

            host_logger("trex").warning(JAX_DEVICE_SELECTION_REASON)
    except Exception as exc:  # noqa: BLE001 - placement is an optimisation, never a gate
        JAX_DEVICE_SELECTION_REASON = "JAX placement probe failed; CPU execution selected"

        host_logger("trex").warning(
            JAX_DEVICE_SELECTION_REASON, exc_info=True,
            extra={"event": "trex.hardware.fallback", "error_type": type(exc).__name__},
        )
        devices = ()
    globals()["JAX_USABLE_DEVICES"] = devices
    return devices


def __getattr__(name: str):
    """Preserve the public device-tuple facade without eager hardware probing."""
    if name == "JAX_USABLE_DEVICES":
        return _usable_jax_devices()
    if HAS_JAX_TREX and name in {
        "_kepler_true_anomaly", "_jax_batman_sky_separation", "_jax_transit",
        "_jax_secondary_eclipse_phase", "_simulate_tp_jax", "_simulate_eb_jax",
    }:
        return getattr(_jax_orbits, name)
    raise AttributeError("module {0!r} has no attribute {1!r}".format(__name__, name))


# Fixed-shape dispatch: one compiled bucket kernel per active-row bucket.
# The draw tile trades per-launch host overhead against padding of short
# buckets; two tiles is the smallest batch that can amortize it. The selection
# block bounds transient host masks and keeps one selector shape per device.
_WINDOW_DRAW_TILE = 128
_WINDOW_MIN_DRAWS = 2 * _WINDOW_DRAW_TILE
_WINDOW_SELECT_BLOCK = 32 * _WINDOW_DRAW_TILE
_FLOAT64_EPS = np.finfo(np.float64).eps
_TWO_PI = 2.0 * np.pi


def _bucket_sizes(n_obs: int) -> tuple:
    sizes = []
    size = 1
    while size <= n_obs:
        sizes.append(size)
        size <<= 1
    if not sizes or sizes[-1] != n_obs:
        sizes.append(n_obs)
    return tuple(sorted(set(sizes)))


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
    return {
        "n_obs": n_obs, "p_orb": float(p_orb), "max_abs_t": max_abs_t,
        "class_offsets": class_offsets.tolist(),
        "class_order": class_order, "class_phase": class_phase,
    }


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
    margin_rad = 64.0 * _FLOAT64_EPS * (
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
                np.add.at(difference, (draw_rows, left), 1)
                np.add.at(difference, (draw_rows, right), -1)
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


# JAX core models (only instantiated when JAX is present)

if HAS_JAX_TREX:
    from trex.accelerators import _jax_orbits

    jax, jnp, core_limb_dark = _jax_runtime.jax, _jax_runtime.jnp, _jax_runtime.core_limb_dark

    @partial(jax.jit, static_argnames=("companion_is_host", "nsamples"))
    def _batch_lnL_TP_jit(
        time: jnp.ndarray,
        flux_obs: jnp.ndarray,
        inv_sigma_sq: jnp.ndarray,
        rp_arr: jnp.ndarray,
        p_orb: float,
        inc_arr: jnp.ndarray,
        a_cm_arr: jnp.ndarray,
        R_host_arr: jnp.ndarray,
        u1_arr: jnp.ndarray,
        u2_arr: jnp.ndarray,
        exptime_days: float,
        ecc_arr: jnp.ndarray,
        w_arr: jnp.ndarray,
        cfr_arr: jnp.ndarray,
        companion_is_host: bool,
        nsamples: int,
        bin_weights: "jnp.ndarray | None" = None,
    ) -> jnp.ndarray:
        def single_eval(r_p, inc_val, a_val, r_host, u1_val, u2_val, ecc_val, w_val, cfr_val):
            model = _jax_orbits._simulate_tp_jax(
                time, r_p, p_orb, inc_val, a_val, r_host, u1_val, u2_val,
                exptime_days, ecc=ecc_val, argp_deg=w_val,
                companion_fluxratio=cfr_val,
                companion_is_host=companion_is_host,
                nsamples=nsamples,
            )
            if bin_weights is not None:
                # ``time`` arrived expanded to one row of quadrature nodes per
                # phase bin; the instantaneous model there is weighted by the
                # same trapezoid-kernel nodes and weights the batman reference
                # path uses, so the two paths convolve the two boxes identically.
                model = jnp.sum(
                    model.reshape(-1, bin_weights.shape[-1]) * bin_weights, axis=1
                )
            diff = flux_obs - model
            return -0.5 * jnp.sum(jnp.square(diff) * inv_sigma_sq)

        return jax.vmap(single_eval)(
            rp_arr, inc_arr, a_cm_arr, R_host_arr, u1_arr, u2_arr, ecc_arr, w_arr, cfr_arr
        )


    @partial(jax.jit, static_argnames=("companion_is_host", "nsamples", "secondary_to_host"))
    def _batch_lnL_EB_jit(
        time: jnp.ndarray,
        flux_obs: jnp.ndarray,
        inv_sigma_sq: jnp.ndarray,
        reb_arr: jnp.ndarray,
        feb_arr: jnp.ndarray,
        p_orb: float,
        inc_arr: jnp.ndarray,
        a_cm_arr: jnp.ndarray,
        R_host_arr: jnp.ndarray,
        u1_arr: jnp.ndarray,
        u2_arr: jnp.ndarray,
        eb_u1_arr: jnp.ndarray,
        eb_u2_arr: jnp.ndarray,
        exptime_days: float,
        ecc_arr: jnp.ndarray,
        w_arr: jnp.ndarray,
        cfr_arr: jnp.ndarray,
        companion_is_host: bool,
        nsamples: int,
        bin_weights: "jnp.ndarray | None" = None,
        secondary_to_host: bool = False,
    ) -> jnp.ndarray:
        def single_eval(r_eb, f_eb, inc_val, a_val, r_host, u1_val, u2_val, eb_u1, eb_u2, ecc_val, w_val, cfr_val):
            model = _jax_orbits._simulate_eb_jax(
                time, r_eb, None if secondary_to_host else f_eb, p_orb, inc_val, a_val, r_host, u1_val, u2_val,
                exptime_days, ecc=ecc_val, argp_deg=w_val,
                companion_fluxratio=cfr_val,
                companion_is_host=companion_is_host,
                nsamples=nsamples,
                u1_EB=eb_u1, u2_EB=eb_u2,
                secondary_to_host_flux_ratio=f_eb if secondary_to_host else None,
            )
            if bin_weights is not None:
                # Same trapezoid-kernel treatment as the TP path above.
                model = jnp.sum(
                    model.reshape(-1, bin_weights.shape[-1]) * bin_weights, axis=1
                )
            diff = flux_obs - model
            return -0.5 * jnp.sum(jnp.square(diff) * inv_sigma_sq)

        return jax.vmap(single_eval)(
            reb_arr, feb_arr, inc_arr, a_cm_arr, R_host_arr, u1_arr, u2_arr,
            eb_u1_arr, eb_u2_arr,
            ecc_arr, w_arr, cfr_arr,
        )

    from trex.accelerators._kepler_culling import contact_windows as _contact_windows
    from trex.models.flux_calibration import binary_flux_weights as _binary_flux_weights

    @jax.jit
    def _window_bounds_tp_jit(ecc, w, a_cm, r_host, r_p, period):
        ratio = r_p * Rearth / (r_host * Rsun)
        a_rs = a_cm / (r_host * Rsun)
        p0, pw, s0, sw = _contact_windows(ecc, w, a_rs, ratio, period, 0.0)
        m0 = _jax_orbits._mean_anomaly_at(jnp.zeros_like(ecc), period, ecc, w)
        return p0, pw, s0, sw, m0

    @jax.jit
    def _window_bounds_eb_jit(ecc, w, a_cm, r_host, r_eb, period):
        ratio = r_eb / r_host
        a_rs = a_cm / (r_host * Rsun)
        p0, pw, s0, sw = _contact_windows(ecc, w, a_rs, ratio, period, 0.0)
        m0 = _jax_orbits._mean_anomaly_at(jnp.zeros_like(ecc), period, ecc, w)
        return p0, pw, s0, sw, m0

    @partial(jax.jit, static_argnames=("companion_is_host", "nsamples"))
    def _batch_lnL_windowed_TP_jit(
        time, flux_obs, inv_sigma_sq, p_orb, exptime_days, companion_is_host, nsamples,
        bin_weights,
        rp_arr, inc_arr, a_cm_arr, R_host_arr, u1_arr, u2_arr, ecc_arr, w_arr, cfr_arr,
        row_indices, row_mask, active_mask,
    ):
        n_obs = inv_sigma_sq.shape[0]
        flux_vec = jnp.broadcast_to(flux_obs, (n_obs,))
        inv_vec = jnp.broadcast_to(inv_sigma_sq, (n_obs,))
        if bin_weights is not None:
            n_nodes = bin_weights.shape[-1]
            time_rows = time.reshape((n_obs, n_nodes))
            times = time_rows[row_indices]
            if bin_weights.ndim == 2:
                weights_all = bin_weights[row_indices]
                all_weights = bin_weights
            else:
                weights_all = jnp.broadcast_to(bin_weights, row_indices.shape + (n_nodes,))
                all_weights = jnp.broadcast_to(bin_weights, (n_obs, n_nodes))
        else:
            times = time[row_indices]
            weights_all = jnp.zeros_like(flux_vec[row_indices])
            all_weights = None
        flux_selected = flux_vec[row_indices]
        inv_selected = inv_vec[row_indices]

        def single_eval(r_p, inc_val, a_val, r_host, u1_val, u2_val, ecc_val, w_val,
                        cfr_val, t_draw, f_draw, i_draw, mask_draw, w_draw):
            model = _jax_orbits._simulate_tp_jax(
                t_draw, r_p, p_orb, inc_val, a_val, r_host, u1_val, u2_val,
                exptime_days, ecc=ecc_val, argp_deg=w_val,
                companion_fluxratio=cfr_val, companion_is_host=companion_is_host,
                nsamples=nsamples,
            )
            if bin_weights is not None:
                model = jnp.sum(model * w_draw, axis=-1)
            chi2_in = jnp.sum(
                jnp.where(mask_draw, i_draw * jnp.square(f_draw - model), 0.0)
            )
            radius = r_p * Rearth / (r_host * Rsun)
            delta_inf = core_limb_dark(
                jnp.array([u1_val, u2_val], dtype=jnp.float64),
                jnp.full((1,), jnp.inf, dtype=jnp.float64), radius,
            )[0]
            flux_inf = 1.0 + delta_inf
            host = jnp.where(companion_is_host, cfr_val, 1.0 - cfr_val)
            baseline = jnp.where(
                cfr_val > 0.0, host * flux_inf + (1.0 - host), flux_inf
            )
            return chi2_in, baseline

        chi2_in, baseline = jax.vmap(single_eval)(
            rp_arr, inc_arr, a_cm_arr, R_host_arr, u1_arr, u2_arr,
            ecc_arr, w_arr, cfr_arr, times, flux_selected, inv_selected,
            row_mask, weights_all,
        )
        if all_weights is not None:
            model_out = jnp.sum(baseline[:, None, None] * all_weights[None, :, :], axis=-1)
            residual_out = flux_vec[None, :] - model_out
        else:
            residual_out = flux_vec[None, :] - baseline[:, None]
        chi2_out = jnp.sum(
            jnp.where(active_mask, 0.0, inv_vec[None, :] * jnp.square(residual_out)),
            axis=1,
        )
        return -0.5 * (chi2_in + chi2_out)

    @partial(jax.jit, static_argnames=("companion_is_host", "nsamples", "secondary_to_host"))
    def _batch_lnL_windowed_EB_jit(
        time, flux_obs, inv_sigma_sq, p_orb, exptime_days, companion_is_host, nsamples,
        bin_weights, secondary_to_host,
        reb_arr, feb_arr, inc_arr, a_cm_arr, R_host_arr, u1_arr, u2_arr,
        eb_u1_arr, eb_u2_arr, ecc_arr, w_arr, cfr_arr,
        row_indices, row_mask, active_mask,
    ):
        n_obs = inv_sigma_sq.shape[0]
        flux_vec = jnp.broadcast_to(flux_obs, (n_obs,))
        inv_vec = jnp.broadcast_to(inv_sigma_sq, (n_obs,))
        if bin_weights is not None:
            n_nodes = bin_weights.shape[-1]
            time_rows = time.reshape((n_obs, n_nodes))
            times = time_rows[row_indices]
            if bin_weights.ndim == 2:
                weights_all = bin_weights[row_indices]
                all_weights = bin_weights
            else:
                weights_all = jnp.broadcast_to(bin_weights, row_indices.shape + (n_nodes,))
                all_weights = jnp.broadcast_to(bin_weights, (n_obs, n_nodes))
        else:
            times = time[row_indices]
            weights_all = jnp.zeros_like(flux_vec[row_indices])
            all_weights = None
        flux_selected = flux_vec[row_indices]
        inv_selected = inv_vec[row_indices]

        def single_eval(r_eb, f_eb, inc_val, a_val, r_host, u1_val, u2_val, eb_u1, eb_u2,
                        ecc_val, w_val, cfr_val, t_draw, f_draw, i_draw, mask_draw, w_draw):
            model = _jax_orbits._simulate_eb_jax(
                t_draw, r_eb, None if secondary_to_host else f_eb, p_orb, inc_val, a_val,
                r_host, u1_val, u2_val, exptime_days, ecc=ecc_val, argp_deg=w_val,
                companion_fluxratio=cfr_val, companion_is_host=companion_is_host,
                nsamples=nsamples, u1_EB=eb_u1, u2_EB=eb_u2,
                secondary_to_host_flux_ratio=f_eb if secondary_to_host else None,
            )
            if bin_weights is not None:
                model = jnp.sum(model * w_draw, axis=-1)
            chi2_in = jnp.sum(
                jnp.where(mask_draw, i_draw * jnp.square(f_draw - model), 0.0)
            )
            if secondary_to_host:
                weights = _binary_flux_weights(
                    f_eb, cfr_val, companion_is_host, array_module=jnp
                )
            else:
                companion = cfr_val / (1.0 - cfr_val)
                secondary = f_eb / (1.0 - f_eb)
                host = jnp.where(companion_is_host, companion, 1.0)
                other = jnp.where(companion_is_host, 1.0, companion)
                total = host + secondary + other
                weights = host / total, secondary / total, other / total
            baseline = (weights[0] + weights[1]) + weights[2]
            return chi2_in, baseline

        chi2_in, baseline = jax.vmap(single_eval)(
            reb_arr, feb_arr, inc_arr, a_cm_arr, R_host_arr, u1_arr, u2_arr,
            eb_u1_arr, eb_u2_arr, ecc_arr, w_arr, cfr_arr,
            times, flux_selected, inv_selected, row_mask, weights_all,
        )
        if all_weights is not None:
            model_out = jnp.sum(baseline[:, None, None] * all_weights[None, :, :], axis=-1)
            residual_out = flux_vec[None, :] - model_out
        else:
            residual_out = flux_vec[None, :] - baseline[:, None]
        chi2_out = jnp.sum(
            jnp.where(active_mask, 0.0, inv_vec[None, :] * jnp.square(residual_out)),
            axis=1,
        )
        return -0.5 * (chi2_in + chi2_out)

    _WINDOWED_EXECUTABLES = OrderedDict()
    _WINDOWED_EXECUTABLES_LOCK = Lock()
    _WINDOWED_EXECUTABLES_LIMIT = 64

    class _WindowedBatchEvaluator(BatchEvaluator):
        """BatchEvaluator that evaluates only each draw's active observation rows."""

        def __init__(self, jax_module, jnp_module, kernel, shared, draws, elements_per_draw, *,
                     static_arguments, family, window_meta):
            super().__init__(
                jax_module, jnp_module, kernel, shared, draws, elements_per_draw,
                static_arguments=static_arguments,
            )
            self.family = family
            self.window_meta = window_meta
            self._bucket_cache = {}
            self._precompiled_device = None

        def _compiled_bytes(self, size):
            required = super()._compiled_bytes(size)
            device = self._device()
            if device.platform not in ("cpu", "interpreter"):
                self._precompile_buckets(device)
            return required

        def _precompile_buckets(self, device):
            with self._lock:
                if self._precompiled_device == device:
                    return
                self._precompiled_device = device
            sample = min(self.n_items, DEVICE_PILOT_DRAWS)
            host_slice = {
                name: np.asarray(value[:sample], dtype=np.float64)
                for name, value in self.draws.items()
            }
            bounds = self._slice_bounds(host_slice, sample)
            active = _select_active_rows(self.window_meta, bounds, self.family == "eb")
            nonfinite = np.zeros(sample, dtype=bool)
            for value in host_slice.values():
                nonfinite |= ~np.isfinite(value)
            if np.any(nonfinite):
                active[nonfinite, :] = True
            counts = active.sum(axis=1)
            n_obs = self.window_meta["n_obs"]
            sizes = _bucket_sizes(n_obs)
            present = np.unique(np.searchsorted(np.asarray(sizes), counts, side="left"))
            for index in present:
                self._bucket_executable(int(sizes[int(index)]), device)

        def _bucket_executable(self, bucket, device):
            with self._lock:
                cached = self._bucket_cache.get((device, bucket))
            if cached is not None:
                return cached
            kernel = (_batch_lnL_windowed_TP_jit if self.family == "tp"
                      else _batch_lnL_windowed_EB_jit)
            shared_dev = self._shared_arguments()
            n_obs = self.window_meta["n_obs"]
            tile = _WINDOW_DRAW_TILE
            lower_args = dict(shared_dev)
            for name in self.draws:
                lower_args[name] = self.jax.ShapeDtypeStruct((tile,), self.jnp.float64)
            lower_args["row_indices"] = self.jax.ShapeDtypeStruct((tile, bucket), self.jnp.int32)
            lower_args["row_mask"] = self.jax.ShapeDtypeStruct((tile, bucket), np.bool_)
            lower_args["active_mask"] = self.jax.ShapeDtypeStruct((tile, n_obs), np.bool_)
            static_names = set(self._static_arguments or ())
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
                    while len(_WINDOWED_EXECUTABLES) > _WINDOWED_EXECUTABLES_LIMIT:
                        _WINDOWED_EXECUTABLES.popitem(last=False)
            with self._lock:
                self._bucket_cache[(device, bucket)] = executable
            return executable

        def _slice_bounds(self, host_slice, n_draws):
            selector = (_window_bounds_tp_jit if self.family == "tp"
                        else _window_bounds_eb_jit)
            radius_name = "rp_arr" if self.family == "tp" else "reb_arr"
            block = _WINDOW_SELECT_BLOCK
            parts = [[], [], [], [], []]
            for start in range(0, n_draws, block):
                stop = min(start + block, n_draws)
                take = stop - start
                chunk = {}
                for key in ("ecc_arr", "w_arr", "a_cm_arr", "R_host_arr", radius_name):
                    values = np.asarray(host_slice[key], dtype=np.float64)[start:stop]
                    if take < block:
                        values = np.concatenate((values, np.repeat(values[-1:], block - take)))
                    chunk[key] = self.jnp.asarray(values, dtype=self.jnp.float64)
                bounds = selector(
                    chunk["ecc_arr"], chunk["w_arr"], chunk["a_cm_arr"],
                    chunk["R_host_arr"], chunk[radius_name], self.shared["p_orb"],
                )
                for index, item in enumerate(bounds):
                    parts[index].append(np.asarray(item)[:take])
            return tuple(np.concatenate(part) for part in parts)

        def __call__(self, draws):
            start, stop = _contiguous_range(draws, self.n_items)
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
            bounds = self._slice_bounds(host_slice, n_draws)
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
            sizes = _bucket_sizes(n_obs)
            bucket_of = np.searchsorted(np.asarray(sizes), counts, side="left")
            shared_dev = self._shared_arguments()
            value_parts = []
            position_parts = []
            tile_size = _WINDOW_DRAW_TILE
            for index, bucket in enumerate(sizes):
                positions = np.flatnonzero(bucket_of == index)
                if positions.size == 0:
                    continue
                active_subset = active[positions]
                rows, row_mask = _padded_rows(active_subset, bucket)
                bucket_arrays = {
                    name: np.ascontiguousarray(value[positions], dtype=np.float64)
                    for name, value in host_slice.items()
                }
                executable = self._bucket_executable(bucket, device)
                for offset in range(0, positions.size, tile_size):
                    take = min(tile_size, positions.size - offset)
                    missing = tile_size - take
                    tile_arrays = {}
                    for name, value in bucket_arrays.items():
                        part = value[offset:offset + take]
                        if missing:
                            part = np.concatenate((part, np.repeat(part[-1:], missing, axis=0)))
                        tile_arrays[name] = self.jnp.asarray(part, dtype=self.jnp.float64)
                    tile_rows = rows[offset:offset + take]
                    tile_mask = row_mask[offset:offset + take]
                    tile_active = active_subset[offset:offset + take]
                    if missing:
                        tile_rows = np.concatenate(
                            (tile_rows, np.repeat(tile_rows[-1:], missing, axis=0)))
                        tile_mask = np.concatenate(
                            (tile_mask, np.repeat(tile_mask[-1:], missing, axis=0)))
                        tile_active = np.concatenate(
                            (tile_active, np.repeat(tile_active[-1:], missing, axis=0)))
                    arguments = dict(shared_dev)
                    arguments.update(tile_arrays)
                    arguments.update(
                        row_indices=self.jnp.asarray(tile_rows, dtype=self.jnp.int32),
                        row_mask=self.jnp.asarray(tile_mask, dtype=np.bool_),
                        active_mask=self.jnp.asarray(tile_active, dtype=np.bool_),
                    )
                    values = executable(
                        **{name: arguments[name] for name in executable.in_avals[1]}
                    )
                    value_parts.append(values[:take])
                    position_parts.append(positions[offset:offset + take])
            all_positions = self.jnp.asarray(
                np.concatenate(position_parts), dtype=self.jnp.int32
            )
            all_values = (value_parts[0] if len(value_parts) == 1
                          else self.jnp.concatenate(value_parts))
            output = self.jnp.zeros((n_draws,), dtype=self.jnp.float64).at[all_positions].set(all_values)
            return np.asarray(output, dtype=float)


# NUMERICAL_POLICY: multiplier on the nominal model-grid size to account for the
# temporaries XLA holds per draw (Kepler solve, sky separation, limb-darkened
# flux). Historical requested/nominal ratio was about 7.4. This seeds a pilot
# compile only on GPUs; XLA memory analysis then replaces the grid estimate.
_JAX_BATCH_MEMORY_OVERHEAD: int = 8

# EXECUTION_POLICY: conservative CPU/unknown-device working-set share. GPU auto
# mode instead sizes the complete compiled working set with measured VRAM.
_JAX_BATCH_MEMORY_DEVICE_DIVISOR: int = 4

# EXECUTION_POLICY: keep ten percent of observed allocator headroom outside the
# compiled working set for executable/context allocations and concurrent use.
# XLA temporaries are already measured, unlike the old quarter-grid policy.
_JAX_COMPILED_MEMORY_FRACTION = Fraction(9, 10)

# Per-process-tree override for the resolved batch budget, in bytes. Set it to
# pin the chunk size on a host whose device misreports its addressable memory.
JAX_BATCH_MEMORY_ENVIRONMENT_VARIABLE: str = "TREX_JAX_BATCH_MEMORY_BYTES"


# Device choice is measured per kernel, never inferred from a model name, a
# device count or float32 throughput. Algorithmic, not empirical: the pilot is
# large enough to saturate a GPU batch. The winning device's own pilot values
# supply the production prefix; CPU reference values never replace accelerator
# draws. Cached decisions retain placement only, never a previous run's values.
DEVICE_PILOT_DRAWS = 1 << 14
# A uniform per-draw ln-likelihood offset d changes a scenario evidence by the
# factor exp(d); the pilot must not admit a drift the adaptive proposal then
# amplifies. Measured on the real TP/EB/hosted-EB kernels, one GPU reproduced
# the CPU reference within 5.7e-12 nat where the weights can carry (4.2e-9 over
# every finite draw), while a +/-5e-7 nat per-point drift moved a reduced
# importance lnZ by 0.0126 nat through adaptation. This bar sits 50x below that
# drift and above every measured difference; an accelerator that cannot meet it
# is refused and recorded rather than silently used.
DEVICE_PILOT_LNL_TOLERANCE = 1e-8
# Draws more than this far below the pilot maximum underflow exp() relative to
# it in float64 (smallest subnormal ~ exp(-745)) and cannot move an evidence.
_FLOAT64_LOG_UNDERFLOW = 745.0
_DEVICE_DECISIONS: dict = {}


def _phase_bin_quadrature(
    time: np.ndarray, bin_integration_days: float, exposure_days: float
) -> Tuple[np.ndarray, "np.ndarray | None"]:
    """Expand phase times onto the two-box trapezoid-kernel quadrature nodes.

    Returns the flattened evaluation grid and the kernel weights (``None``
    when no phase-bin box applies). The offsets, ordering, and row-major
    flattening are identical to the batman reference path, so weighting the
    instantaneous model back by these nodes reproduces the same two-box
    convolution the exact trapezoid kernel defines.
    """
    values = np.asarray(time, dtype=float)
    widths = phase_bin_widths(bin_integration_days, values.size)
    if isinstance(widths, np.ndarray):
        offsets, weights = _per_bin_two_box_quadrature(widths, float(exposure_days))
        return (values[:, None] + offsets).reshape(-1), weights
    if widths <= 0.0:
        return values, None
    offsets, weights = _two_box_convolution_quadrature(
        float(bin_integration_days), float(exposure_days)
    )
    return (values[:, None] + offsets[None, :]).reshape(-1), weights


def _per_draw(value: np.ndarray | float, n_items: int, label: str) -> np.ndarray:
    """One value per draw: a read-only broadcast view of a scalar, or a validated array.

    The view costs no memory for a scalar shared by a million draws; blocks are
    copied into contiguous device buffers only when they are launched.
    """
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        return np.broadcast_to(array, (n_items,))
    if array.shape != (n_items,):
        raise ValueError(
            "{0} must be a scalar or an array of {1} per-draw values".format(label, n_items)
        )
    return array


def _shared_observation_inputs(time, flux_obs, sigma, bin_integration_days, exptime_days, nsamples):
    """Validated observation arrays and quadrature shared by every draw.

    ``sigma`` (relative flux) must be finite and positive: a zero or NaN
    uncertainty would silently become an infinite or NaN weight in every
    log-likelihood. Returns ``(inv_sigma_sq, eval_times, bin_weights,
    exposure_samples)``.
    """
    sigma_values = np.asarray(sigma, dtype=float)
    if not np.all(np.isfinite(sigma_values)) or np.any(sigma_values <= 0.0):
        raise ValueError("flux uncertainties must be finite and positive")
    inv_sigma_sq = np.broadcast_to(1.0 / np.square(sigma_values), np.shape(time))
    eval_times, bin_weights = _phase_bin_quadrature(time, bin_integration_days, exptime_days)
    # With the phase-bin kernel active the exposure box is already inside the
    # weights, so the model must be evaluated instantaneously (one exposure
    # sample); without it, ``nsamples`` keeps its exposure-supersampling role.
    exposure_samples = 1 if bin_weights is not None else nsamples
    return inv_sigma_sq, eval_times, bin_weights, exposure_samples


def _evaluate_batch(kernel, shared, draws, n_items, eval_times, exposure_samples,
                    chunk_size_divisor, chunk_plan, prepare_only,
                    *, family=None, window_meta=None):
    if (HAS_JAX_TREX and window_meta is not None and family is not None
            and n_items >= _WINDOW_MIN_DRAWS):
        evaluate = _WindowedBatchEvaluator(
            jax, jnp, kernel, shared, draws, eval_times.size * exposure_samples,
            static_arguments=("companion_is_host", "nsamples", "secondary_to_host"),
            family=family, window_meta=window_meta,
        )
    else:
        evaluate = BatchEvaluator(
            jax, jnp, kernel, shared, draws, eval_times.size * exposure_samples,
            static_arguments=("companion_is_host", "nsamples", "secondary_to_host"),
        )
    if prepare_only:
        return _PreparedBatch(evaluate, eval_times.size, exposure_samples)
    return _run_jax_chunks(
        n_items, eval_times.size, exposure_samples, evaluate, chunk_size_divisor, chunk_plan,
    )


def batch_lnL_TP(
    time: np.ndarray,
    flux_obs: np.ndarray,
    sigma: np.ndarray | float,
    rp_arr: np.ndarray,
    p_orb: float,
    inc_arr: np.ndarray,
    a_cm_arr: np.ndarray | float,
    R_host: np.ndarray | float,
    u1: np.ndarray | float,
    u2: np.ndarray | float,
    exptime_days: float,
    ecc_arr: np.ndarray,
    w_arr: np.ndarray,
    companion_fluxratio: np.ndarray | float = 0.0,
    companion_is_host: bool = False,
    nsamples: int = 20,
    bin_integration_days: float = 0.0,
    *,
    chunk_size_divisor: int = 1,
    _chunk_plan: Optional[dict] = None,
    _prepare_only: bool = False,
) -> np.ndarray | _PreparedBatch:
    """Evaluate log-likelihoods for an array of transiting planet draws concurrently.

    ``a_cm_arr``, ``R_host``, ``u1``, ``u2``, and ``companion_fluxratio`` each
    accept either a scalar shared by every draw or a per-draw array: the
    unresolved-companion scenarios marginalize over a companion population, so
    the host star and the diluting companion both vary draw by draw.
    ``chunk_size_divisor`` reduces only the runtime working set for a retry.
    Private ``_prepare_only`` returns a deferred batch for scenario overlap.
    """
    if not HAS_JAX_TREX:
        raise RuntimeError("JAX/jaxoplanet is not available in the current environment")
    n_items = len(rp_arr)
    if n_items == 0:
        return np.empty(0, dtype=float)
    inv_sigma_sq, eval_times, bin_weights, exposure_samples = _shared_observation_inputs(
        time, flux_obs, sigma, bin_integration_days, exptime_days, nsamples)
    shared = dict(
        time=eval_times, flux_obs=np.asarray(flux_obs), inv_sigma_sq=inv_sigma_sq,
        p_orb=float(p_orb), exptime_days=float(exptime_days),
        companion_is_host=bool(companion_is_host), nsamples=int(exposure_samples), bin_weights=bin_weights,
    )
    draws = dict(
        rp_arr=rp_arr, inc_arr=inc_arr, a_cm_arr=_per_draw(a_cm_arr, n_items, "a_cm"),
        R_host_arr=_per_draw(R_host, n_items, "R_host"), u1_arr=_per_draw(u1, n_items, "u1"),
        u2_arr=_per_draw(u2, n_items, "u2"), ecc_arr=ecc_arr, w_arr=w_arr,
        cfr_arr=_per_draw(companion_fluxratio, n_items, "companion_fluxratio"),
    )
    window_meta = (
        _observation_window_set(
            time, eval_times, bin_weights, exposure_samples, exptime_days, float(p_orb))
        if n_items >= _WINDOW_MIN_DRAWS else None
    )
    return _evaluate_batch(_batch_lnL_TP_jit, shared, draws, n_items, eval_times, exposure_samples,
                           chunk_size_divisor, _chunk_plan, _prepare_only,
                           family="tp", window_meta=window_meta)


def batch_lnL_EB(
    time: np.ndarray,
    flux_obs: np.ndarray,
    sigma: np.ndarray | float,
    reb_arr: np.ndarray,
    feb_arr: np.ndarray,
    p_orb: float,
    inc_arr: np.ndarray,
    a_cm_arr: np.ndarray | float,
    R_host: np.ndarray | float,
    u1: np.ndarray | float,
    u2: np.ndarray | float,
    exptime_days: float,
    ecc_arr: np.ndarray,
    w_arr: np.ndarray,
    companion_fluxratio: np.ndarray | float = 0.0,
    companion_is_host: bool = False,
    nsamples: int = 20,
    bin_integration_days: float = 0.0,
    *,
    u1_EB: np.ndarray | float,
    u2_EB: np.ndarray | float,
    secondary_to_host_flux_ratio=None,
    chunk_size_divisor: int = 1,
    _chunk_plan: Optional[dict] = None,
    _prepare_only: bool = False,
) -> np.ndarray | _PreparedBatch:
    """Evaluate log-likelihoods for an array of eclipsing binary draws concurrently.

    ``a_cm_arr``, ``R_host``, ``u1``, ``u2``, and ``companion_fluxratio`` each
    accept a scalar shared by every draw or a per-draw array (see
    ``batch_lnL_TP``). Required ``u1_EB, u2_EB`` describe the eclipsed
    secondary and likewise accept scalars or per-draw arrays; nonfinite values
    are refused, as in the CPU ``simulate_EB``.
    ``secondary_to_host_flux_ratio`` accepts F_secondary/F_primary instead of
    the legacy target-referenced feb_arr fraction, which must then be None.
    ``chunk_size_divisor`` reduces only the runtime working set for a retry.
    Private ``_prepare_only`` returns a deferred batch for scenario overlap.
    """
    if not HAS_JAX_TREX:
        raise RuntimeError("JAX/jaxoplanet is not available in the current environment")
    n_items = len(reb_arr)
    if n_items == 0:
        return np.empty(0, dtype=float)
    if secondary_to_host_flux_ratio is not None:
        from trex.models.flux_calibration import binary_flux_weights

        if feb_arr is not None:
            raise ValueError("explicit secondary-to-host flux requires feb_arr=None")
        binary_flux_weights(secondary_to_host_flux_ratio, companion_fluxratio, companion_is_host)
        feb_arr = _per_draw(secondary_to_host_flux_ratio, n_items, "secondary-to-host flux ratio")
    if any(np.asarray(value).dtype.kind not in "iuf" for value in (u1_EB, u2_EB)):
        raise ValueError("secondary limb-darkening coefficients must be finite real numbers")
    if not np.all(np.isfinite(u1_EB)) or not np.all(np.isfinite(u2_EB)):
        raise ValueError("secondary limb-darkening coefficients must be finite")
    inv_sigma_sq, eval_times, bin_weights, exposure_samples = _shared_observation_inputs(
        time, flux_obs, sigma, bin_integration_days, exptime_days, nsamples)
    shared = dict(
        time=eval_times, flux_obs=np.asarray(flux_obs), inv_sigma_sq=inv_sigma_sq,
        p_orb=float(p_orb), exptime_days=float(exptime_days),
        companion_is_host=bool(companion_is_host), nsamples=int(exposure_samples), bin_weights=bin_weights,
        secondary_to_host=secondary_to_host_flux_ratio is not None,
    )
    draws = dict(
        reb_arr=reb_arr, feb_arr=feb_arr, inc_arr=inc_arr, a_cm_arr=_per_draw(a_cm_arr, n_items, "a_cm"),
        R_host_arr=_per_draw(R_host, n_items, "R_host"), u1_arr=_per_draw(u1, n_items, "u1"),
        u2_arr=_per_draw(u2, n_items, "u2"), eb_u1_arr=_per_draw(u1_EB, n_items, "u1_EB"),
        eb_u2_arr=_per_draw(u2_EB, n_items, "u2_EB"), ecc_arr=ecc_arr, w_arr=w_arr,
        cfr_arr=_per_draw(companion_fluxratio, n_items, "companion_fluxratio"),
    )
    window_meta = (
        _observation_window_set(
            time, eval_times, bin_weights, exposure_samples, exptime_days, float(p_orb))
        if n_items >= _WINDOW_MIN_DRAWS else None
    )
    return _evaluate_batch(_batch_lnL_EB_jit, shared, draws, n_items, eval_times, exposure_samples,
                           chunk_size_divisor, _chunk_plan, _prepare_only,
                           family="eb", window_meta=window_meta)


__all__ = [
    "HAS_JAX_TREX",
    "JAX_USABLE_DEVICES",
    "batch_lnL_TP",
    "batch_lnL_EB",
]
