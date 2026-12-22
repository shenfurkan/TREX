"""Ordered native TREX unit-cube evaluation for defensive refinement.

Execution only: proposal generation, densities, RNG and the evidence/ESS
reductions stay in ``nested_evidence``. Values are log integrands in nats at
prior-quantile positions, from the real scenario callback with its own
photometry, priors and numerical-validity flags.

Runs through the shared measured-memory, device-pilot, lease and chunk
scheduler. Padding lanes repeat a retained point and never enter N or a
reduction; executed lanes (including pilots and retries) are counted per device.
"""

from __future__ import annotations

from collections import OrderedDict
from threading import Lock
from typing import NamedTuple

import numpy as np

from trex.accelerators import _jax_models as models
from trex.accelerators import _kepler_culling as culling
from trex.accelerators._jax_batch import (
    OrderedBlockPipeline, _required_bytes, contiguous_range, evaluation_block, pad_to_block,
    pipeline_capacity, validate_max_depth,
)
from trex.foundation.errors import NumericalLikelihoodError
from trex.runtime.hardware_resources import is_memory_exhaustion


class _NativeUnitResult(NamedTuple):
    log_integrand: object
    numerically_valid: object


class NativeUnitCubeBatch:
    """Device-owned scenario callbacks with bounded, ordered float64 outputs."""

    def __init__(self, reference, points, *, max_in_flight_blocks=None):
        self.max_in_flight_blocks = validate_max_depth(max_in_flight_blocks)
        self.reference = reference
        self.points = np.asarray(points, dtype=np.float64)
        if self.points.ndim != 2 or self.points.shape[1] != reference.n_dimensions:
            raise ValueError("native unit positions must have shape (draws, scenario dimensions)")
        if not np.isfinite(self.points).all():
            raise ValueError("native unit positions must be finite")
        self.block = evaluation_block(len(self.points), len(reference.time) * reference.nsamples)
        self._block_limits = {}
        self._kernels = {}
        self._natives = {}
        self._window_meta = {}
        self._bounds_kernels = {}
        self._window_kernels = OrderedDict()
        self._dispatches = {}
        self._executables = {}
        self._pipelines = {}
        self._integrity_failures = []
        self._numerical_failure = None
        self._lock = Lock()
        # ``__call__`` reads ``self.points``, which a subset evaluation replaces
        # for its duration; evaluations of one instance therefore never overlap.
        self._evaluation_lock = Lock()
        # The scheduler caches device decisions by kernel identity. A unique
        # token keeps decisions per scenario object without the global cache
        # holding this instance's proposal array through a bound method.
        self._device_pilot_key = object()

    def _native(self, device):
        with self._lock:
            native = self._natives.get(device)
        if native is not None:
            return native
        candidate = self.reference.jax_unit_integrand(device=device)
        with self._lock:
            native = self._natives.get(device)
            if native is None:
                native = candidate
                self._natives[device] = native
                self._kernels[device] = models.jax.jit(models.jax.vmap(native.evaluate))
                self._dispatches[device] = 0
            return native

    def _kernel(self, device):
        self._native(device)
        with self._lock:
            return self._kernels[device]

    def _record_failure(self, device, error):
        with self._lock:
            self._integrity_failures.append(f"{device}: {type(error).__name__}: {error}")
            if isinstance(error, NumericalLikelihoodError):
                self._numerical_failure = error

    def _block_for(self, device):
        with self._lock:
            return self._block_limits.get(device, self.block)

    def _retain_smaller_block(self, device, block):
        with self._lock:
            self._block_limits[device] = min(self._block_limits.get(device, self.block), max(1, block // 2))

    def _raise_recorded_failure(self):
        if self._numerical_failure is not None:
            raise self._numerical_failure
        raise RuntimeError("native unit numerical/execution integrity failure: "
                           + "; ".join(self._integrity_failures))

    def _bounds_kernel(self, native, device, block):
        key = (device, block)
        with self._lock:
            kernel = self._bounds_kernels.get(key)
        if kernel is None:
            def bounds(points):
                return models.jax.vmap(native.window_bounds)(points)

            kernel = models.jax.jit(bounds)
            with self._lock:
                kernel = self._bounds_kernels.setdefault(key, kernel)
        return kernel

    def _window_kernel(self, native, device, bucket, tile):
        key = (device, bucket, tile)
        with self._lock:
            kernel = self._window_kernels.get(key)
            if kernel is not None:
                self._window_kernels.move_to_end(key)
                return kernel
        kernel = models.jax.jit(models.jax.vmap(native.evaluate_selected_rows))
        with self._lock:
            existing = self._window_kernels.get(key)
            if existing is not None:
                self._window_kernels.move_to_end(key)
                return existing
            self._window_kernels[key] = kernel
            while len(self._window_kernels) > culling._WINDOW_EXECUTABLES_LIMIT:
                self._window_kernels.popitem(last=False)
        return kernel

    def _run_blocks(self, device, first, stop, block):
        jax, jnp = models.jax, models.jnp
        with self._lock:
            pipeline = self._pipelines.setdefault((device, block), OrderedBlockPipeline(self.max_in_flight_blocks))
        executable, required = self._executable(device, block)
        native = self._native(device)
        window_meta = None
        if len(self.points) >= culling._WINDOW_MIN_DRAWS and hasattr(native, "window_metadata"):
            with self._lock:
                if device not in self._window_meta:
                    self._window_meta[device] = native.window_metadata()
                window_meta = self._window_meta[device]
        windowed = (window_meta is not None
                    and hasattr(native, "window_bounds")
                    and hasattr(native, "evaluate_selected_rows"))
        if windowed:
            bounds_kernel = self._bounds_kernel(native, device, block)
            is_eb = bool(getattr(native, "window_is_eb", False))
            n_obs = int(window_meta["n_obs"])
            sizes = np.asarray(culling._bucket_sizes(n_obs))
            tile = min(culling._WINDOW_DRAW_TILE, block)
            staged = {}

            def stage(start, block):
                # A wave's bounds are read in one synchronization before any of its
                # evaluations is queued: read inside each launch, a block's bounds wait on
                # the device stream behind the previous block's evaluation, so the wave
                # never holds two blocks at once. A failed wave stages nothing, so its
                # retry uploads the same retained input again.
                wave = {}
                with models.jax.default_device(device):
                    for begin in range(start, min(stop, start + block * pipeline.depth), block):
                        points = self.points[begin:min(begin + block, len(self.points))]
                        block_points = jax.device_put(pad_to_block(points, block), device)
                        wave[begin] = (block_points, bounds_kernel(block_points), len(points))
                staged.update({begin: (block_points, np.asarray(raw, dtype=np.float64)[:count], count)
                               for begin, (block_points, raw, count) in wave.items()})

            def launch(start, block):
                if start not in staged:
                    stage(start, block)
                block_points, raw, count = staged.pop(start)
                ecc, argp, a_rs, ratio = (np.ascontiguousarray(raw[:, index]) for index in range(4))
                windows = culling._contact_window_bounds(
                    ecc, argp, a_rs, ratio, float(window_meta["p_orb"]))
                active = culling._select_active_rows(window_meta, windows, is_eb)
                nonfinite = ~np.isfinite(raw).all(axis=1)
                if np.any(nonfinite):
                    active[nonfinite, :] = True
                counts = active.sum(axis=1)
                if np.all(counts == n_obs):
                    with models.jax.default_device(device):
                        return executable(block_points), count, block
                order = np.argsort(counts, kind="stable")
                lanes = 0
                with models.jax.default_device(device):
                    values = jnp.zeros((block,), dtype=jnp.float64)
                    valid = jnp.zeros((block,), dtype=jnp.bool_)
                    for offset in range(0, count, tile):
                        lanes += tile
                        positions = order[offset:offset + tile]
                        take = int(positions.size)
                        max_count = int(counts[positions].max())
                        bucket = int(sizes[int(np.searchsorted(sizes, max_count, side="left"))])
                        rows, row_mask = culling._padded_rows(active[positions], bucket)
                        missing = tile - take
                        if missing:
                            rows = np.concatenate((rows, np.zeros((missing, bucket), dtype=np.int32)))
                            row_mask = np.concatenate(
                                (row_mask, np.zeros((missing, bucket), dtype=bool)))
                            padded_positions = np.concatenate(
                                (positions, np.repeat(positions[-1:], missing)))
                        else:
                            padded_positions = positions
                        pos_dev = jax.device_put(
                            np.ascontiguousarray(padded_positions, dtype=np.int32), device)
                        rows_dev = jax.device_put(
                            np.ascontiguousarray(rows, dtype=np.int32), device)
                        mask_dev = jax.device_put(
                            np.ascontiguousarray(row_mask, dtype=bool), device)
                        kernel = self._window_kernel(native, device, bucket, tile)
                        result = kernel(block_points[pos_dev], rows_dev, mask_dev)
                        scatter = jax.device_put(
                            np.ascontiguousarray(positions, dtype=np.int32), device)
                        values = values.at[scatter].set(result.log_integrand[:take])
                        valid = valid.at[scatter].set(result.numerically_valid[:take])
                    return _NativeUnitResult(values, valid), count, lanes
        else:
            def launch(start, block):
                points = self.points[start:min(start + block, len(self.points))]
                return executable(jax.device_put(pad_to_block(points, block), device)), len(points)

        def read(result, count, lanes=None, block=block):
            jax.block_until_ready(result)
            with self._lock:
                self._dispatches[device] += block if lanes is None else lanes
            if result.log_integrand.dtype != jnp.float64 or result.log_integrand.devices() != {device}:
                raise RuntimeError("native likelihood escaped its float64 execution device")
            return (np.asarray(result.log_integrand, dtype=np.float64)[:count],
                    np.asarray(result.numerically_valid, dtype=bool)[:count])

        return pipeline.run(range(first, stop, block), launch, read,
                            lambda: pipeline_capacity(required, block * np.dtype(np.float64).itemsize, device),
                            device=device, block=block)

    def __call__(self, subset):
        start, stop = contiguous_range(subset, len(self.points))
        if stop <= start:
            return np.empty(0, dtype=np.float64)
        jax = models.jax
        device = jax.config.jax_default_device or jax.devices()[0]
        if self._integrity_failures:
            # A device already produced an integrity failure: the final result
            # will be refused, so do not spend the remaining work on another device.
            self._raise_recorded_failure()
        while True:
            block = self._block_for(device)
            first = start - start % block
            try:
                blocks = self._run_blocks(device, first, stop, block)
            except Exception as error:
                if block <= 1 or not is_memory_exhaustion(error):
                    self._record_failure(device, error)
                    raise
                from trex.runtime.accelerator_pool import record_accelerator_event

                record_accelerator_event("native-unit-block-memory-retry", device, batch=block,
                                         reason="allocation exhausted memory", error_type=type(error).__name__)
                self._retain_smaller_block(device, block)
                continue
            window = slice(start - first, stop - first)
            output = np.concatenate([values for values, _ in blocks])[window]
            valid = np.concatenate([flags for _, flags in blocks])[window]
            failed = ~valid | np.isnan(output) | np.isposinf(output)
            if np.any(failed):
                error = NumericalLikelihoodError("native likelihood returned supported numerical failures", int(failed.sum()))
                self._record_failure(device, error)
                raise error
            return output

    def _executable(self, device, block):
        """Retain the device/block executable even when memory analysis is unavailable."""
        key = (device, block)
        with self._lock:
            if key in self._executables:
                return self._executables[key]
        kernel = self._kernel(device)
        signature = models.jax.ShapeDtypeStruct((block, self.points.shape[1]), models.jnp.float64)
        executable = kernel.lower(signature).compile()
        entry = (executable, _required_bytes(executable))
        with self._lock:
            return self._executables.setdefault(key, entry)

    def _compiled_bytes(self, device, block):
        return self._executable(device, block)[1]

    def plan_chunk(self, initial, maximum, budget, device):
        """Measure this fixed kernel's working set; only allocation OOM shrinks it.

        Unknown headroom (``budget is None``) admits one immutable block, the
        same rule the scheduler applies to any unknown device counter.
        """
        from trex.runtime.accelerator_pool import record_accelerator_event

        with models.jax.default_device(device):
            while True:
                block = self._block_for(device)
                try:
                    required = self._compiled_bytes(device, block)
                    if required is None:
                        record_accelerator_event("native-unit-compiler-memory-unavailable", device, batch=block)
                        return block
                except Exception as error:
                    if block <= 1 or not is_memory_exhaustion(error):
                        raise
                    record_accelerator_event("native-unit-compiler-memory-retry", device, batch=block,
                                             reason="compiler exhausted memory", error_type=type(error).__name__)
                    self._retain_smaller_block(device, block)
                    continue
                if budget is None:
                    record_accelerator_event("native-unit-memory-headroom-unavailable", device, batch=block,
                                             bytes_required=required)
                    return block
                if required > budget:
                    if block <= 1:
                        raise MemoryError("native unit callback exceeds measured memory headroom")
                    record_accelerator_event("native-unit-measured-memory-plan", device, batch=block,
                                             bytes_required=required, available_budget=budget)
                    self._retain_smaller_block(device, block)
                    continue
                record_accelerator_event("native-unit-compiled-memory", device, batch=block,
                                         bytes_required=required, available_budget=budget)
                # Ownership is separate from numerical granule and in-flight
                # depth. The pipeline re-probes capacity before each wave and
                # never treats this whole scheduler slice as one allocation.
                return max(block, min(int(maximum), max(int(initial), block)))

    def evaluate(self, *, subset=None):
        """Log integrands for every point, or for ``points[subset]`` in a recovery wave.

        A recovery wave keeps the compiled kernels, dispatch counters and
        scheduler state; it evaluates the subset as the current point set.
        """
        with self._evaluation_lock:
            if subset is None:
                return self._evaluate_points()
            points = self.points
            self.points = points[subset]
            try:
                return self._evaluate_points()
            finally:
                self.points = points

    def _evaluate_points(self):
        if len(self.points) == 0:
            return np.empty(0, dtype=np.float64)
        result = models._run_jax_chunks(len(self.points), len(self.reference.time), self.reference.nsamples,
                                        self, 1)
        # The shared auto-device pilot can demote a failed accelerator. A
        # supported numerical/dtype/callback failure is not merely a slower
        # device and must never become an adopted CPU fallback estimate.
        if self._integrity_failures:
            self._raise_recorded_failure()
        return result

    def provenance(self):
        """Observed execution counts, including padding, pilots and retries."""
        return {
            "backend": "jax-native-unit-cube",
            "logical_likelihood_calls": len(self.points),
            "reduction_backend": "numpy-cpu-original-order",
            "device_dispatches": [
                {"device": str(device), "platform": device.platform, "device_id": device.id,
                 "float_dtype": "float64", "executed_kernel_lanes": count}
                for device, count in self._dispatches.items()
            ],
            "final_evaluation_block": min(self._block_limits.values(), default=self.block),
            "device_evaluation_blocks": {str(device): self._block_for(device) for device in self._kernels},
            "adaptive_pipeline": [
                {"device": str(device), "evaluation_block": block, **pipeline.provenance()}
                for (device, block), pipeline in self._pipelines.items()
            ],
        }
