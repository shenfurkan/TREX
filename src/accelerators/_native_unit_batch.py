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

from threading import Lock
from typing import NamedTuple

import numpy as np

from trex.accelerators import _jax_dispatch, _jax_models as models
from trex.accelerators import _kepler_culling as culling
from trex.accelerators._jax_batch import (
    OrderedBlockPipeline, _required_bytes, contiguous_range, evaluation_block, pad_to_block,
    pipeline_capacity, validate_max_depth,
)
from trex.foundation._numerics import _TWO_BOX_PANEL_ORDER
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
        elements = len(reference.time) * reference.nsamples
        if np.any(np.asarray(getattr(reference, "bin_integration_days", 0.0), dtype=float) > 0.0):
            # A phase bin has its own node count, and contact windows skip most rows of a
            # draw; sized by the full grid, a block is too small to keep a GPU busy.
            elements = max(1, len(reference.time) * _TWO_BOX_PANEL_ORDER // 4)
        self.block = evaluation_block(len(self.points), elements)
        self._block_limits = {}
        self._kernels = {}
        self._natives = {}
        self._window_meta = {}
        self._selectors = {}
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

    def _window_selector(self, device):
        """Kernel marking each draw's rows inside its contact windows; None without windows."""
        native = self._native(device)
        with self._lock:
            if device in self._selectors:
                return self._selectors[device]
        meta = None
        if hasattr(native, "window_metadata") and (device.platform == "cpu" or getattr(native, "window_on_card", True)):
            meta = native.window_metadata()
        selector = None
        if meta is not None:
            jax, secondary = models.jax, bool(getattr(native, "window_is_eb", False))

            def select(points):
                active = jax.vmap(lambda point: culling._active_rows(
                    meta, *native.window_bounds(point), secondary=secondary))(points)
                return active, active.sum(axis=1)

            def evaluate(points, active, positions, bucket):
                rows, mask = jax.vmap(lambda draw: culling._packed_rows(draw, bucket))(active[positions])
                return jax.vmap(native.evaluate_selected_rows)(points[positions], rows, mask)

            selector = meta["n_obs"], jax.jit(select), jax.jit(evaluate, static_argnums=3)
        with self._lock:
            return self._selectors.setdefault(device, selector)

    def _window_executable(self, device, points, active, positions, bucket):
        """The compiled ``bucket``-row kernel for these input shapes."""
        key = (device, len(points), len(positions), bucket)
        with self._lock:
            if key in self._executables:
                return self._executables[key]
        kernel = self._window_selector(device)[2]
        with models.jax.default_device(device):
            executable = kernel.lower(points, active, positions, bucket).compile()
        with self._lock:
            return self._executables.setdefault(key, executable)

    def _run_blocks(self, device, first, stop, block):
        jax, jnp = models.jax, models.jnp
        with self._lock:
            pipeline = self._pipelines.setdefault((device, block), OrderedBlockPipeline(self.max_in_flight_blocks))
        executable, required = self._executable(device, block)
        if executable is None:
            n_obs, select, _ = self._window_selector(device)
            tile = min(culling._WINDOW_DRAW_TILE, block)
            staged = {}

            def stage(start, block):
                # A wave's row counts are read in one synchronization before any of its
                # evaluations is queued: read inside each launch, a block's counts wait on
                # the device stream behind the previous block's evaluation, so the wave
                # never holds two blocks at once. A failed wave stages nothing, so its
                # retry uploads the same retained input again.
                wave = {}
                for begin in range(start, min(stop, start + block * pipeline.depth), block):
                    points = self.points[begin:min(begin + block, len(self.points))]
                    block_points = jax.device_put(pad_to_block(points, block), device)
                    wave[begin] = (block_points, *select(block_points), len(points))
                staged.update({begin: (block_points, active, np.asarray(counts)[:count], count)
                               for begin, (block_points, active, counts, count) in wave.items()})

            def launch(start, block):
                if start not in staged:
                    stage(start, block)
                block_points, active, counts, count = staged.pop(start)
                tiles = [(self._window_executable(device, block_points, active, positions, bucket)(
                              block_points, active, positions), positions[:take])
                         for positions, take, bucket in culling._width_ordered_tiles(counts, tile, n_obs)]
                return tiles, count, tile * len(tiles)
        else:
            def launch(start, block):
                points = self.points[start:min(start + block, len(self.points))]
                return ([(executable(jax.device_put(pad_to_block(points, block), device)),
                          np.arange(len(points)))], len(points), block)

        def read(tiles, count, lanes):
            jax.block_until_ready([result for result, _ in tiles])
            with self._lock:
                self._dispatches[device] += lanes
            # Draw order is restored on the host: device-side scattering compiles per shape.
            values, valid = np.empty(count, dtype=np.float64), np.empty(count, dtype=bool)
            for result, positions in tiles:
                if result.log_integrand.dtype != jnp.float64 or result.log_integrand.devices() != {device}:
                    raise RuntimeError("native likelihood escaped its float64 execution device")
                values[positions] = np.asarray(result.log_integrand)[:len(positions)]
                valid[positions] = np.asarray(result.numerically_valid)[:len(positions)]
            return values, valid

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
        """The full-grid executable and its working set; None for it when draws are windowed.

        A windowed batch never runs the full grid, so nothing is compiled for it: the
        working set is that of the first block's widest window, scaled to every row.
        """
        windowed = len(self.points) >= culling._WINDOW_MIN_DRAWS and self._window_selector(device) is not None
        key = (device, block, windowed)
        with self._lock:
            if key in self._executables:
                return self._executables[key]
        if windowed:
            n_obs, select, _ = self._window_selector(device)
            points = models.jax.device_put(pad_to_block(self.points[:block], block), device)
            active, counts = select(points)
            tile = min(culling._WINDOW_DRAW_TILE, block)
            *_, (positions, _, bucket) = culling._width_ordered_tiles(np.asarray(counts), tile, n_obs)
            required = _required_bytes(self._window_executable(device, points, active, positions, bucket))
            entry = (None, None if required is None else required * n_obs // bucket)
            with self._lock:
                return self._executables.setdefault(key, entry)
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
        result = _jax_dispatch._run_jax_chunks(len(self.points), len(self.reference.time), self.reference.nsamples,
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
