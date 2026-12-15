"""Ordered float64 likelihood execution for native importance refinement."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np


_ESTIMATION_EXECUTOR = ContextVar("trex_importance_estimation_executor", default=None)


@contextmanager
def native_importance_session(*, accelerated, leased):
    """Hold one accelerator lease scope and worker executor for a refinement phase."""
    if not (accelerated and leased):
        yield 0
        return
    from trex.accelerators import _jax_models as models
    from trex.runtime.accelerator_pool import accelerator_execution_scope

    with accelerator_execution_scope(models._usable_jax_devices()) as devices:
        if not devices:
            raise RuntimeError("no accelerator lease was admitted for MC-pilot importance")
        with ThreadPoolExecutor(max_workers=len(devices)) as executor:
            token = _ESTIMATION_EXECUTOR.set(executor)
            try:
                yield len(devices)
            finally:
                _ESTIMATION_EXECUTOR.reset(token)


def native_importance_evaluator(*, accelerated):
    """Build one evaluator and retain each admitted device's pilot for this run."""
    from trex.accelerators import _jax_models as models

    pilots = {}
    cpu_device = None if accelerated else models.jax.devices("cpu")[0]

    def evaluate_accelerator(evaluator, subset):
        """Keep device leases and float64 parity while requiring accelerator execution."""
        from trex.runtime.accelerator_pool import accelerator_execution_scope, record_accelerator_event

        points = evaluator.points
        evaluator.points = points[subset]
        try:
            if not len(evaluator.points):
                return np.empty(0, dtype=float)
            with accelerator_execution_scope(models._usable_jax_devices()) as devices:
                if not devices:
                    raise RuntimeError("no accelerator lease was admitted for MC-pilot importance")
                unmeasured = [device for device in devices if device not in pilots]
                if unmeasured:
                    count = min(len(evaluator.points), models.DEVICE_PILOT_DRAWS, evaluator.block)
                    cpu = models.jax.devices("cpu")[0]
                    reference, cpu_seconds, count = models._timed_pilot(evaluator, cpu, count)
                    for device in unmeasured:
                        values, seconds, used = models._timed_pilot(evaluator, device, count)
                        parity = models._pilot_parity(reference[:used], values)
                        pilots[device] = {"device": str(device), "draws": int(used),
                                          "cpu_seconds": cpu_seconds, "accelerator_seconds": seconds,
                                          "parity": parity}
                        record_accelerator_event("mc-pilot-importance-device-pilot", device,
                                                 **{key: value for key, value in pilots[device].items() if key != "device"})
                admitted = tuple(device for device in devices if pilots[device]["parity"]["passed"])
                if not admitted:
                    raise RuntimeError("no accelerator passed MC-pilot importance float64 parity")
                result = models._run_jax_chunks(
                    len(evaluator.points), len(evaluator.reference.time), evaluator.reference.nsamples,
                    evaluator, 1, chunk_plan={device: len(evaluator.points) for device in admitted},
                    _allocated_devices=admitted, _executor=_ESTIMATION_EXECUTOR.get(),
                )
                if evaluator._integrity_failures:
                    if evaluator._numerical_failure is not None:
                        raise evaluator._numerical_failure
                    raise RuntimeError("native unit numerical/execution integrity failure: "
                                       + "; ".join(evaluator._integrity_failures))
                return result
        finally:
            evaluator.points = points

    def evaluate_native_batch(batch, subset=None, *, leased=True):
        """Ordered native evaluation: leased accelerator, bare native, or batched CPU kernel."""
        if accelerated and leased:
            return evaluate_accelerator(batch, slice(None) if subset is None else subset)
        if accelerated:
            return batch.evaluate() if subset is None else batch.evaluate(subset=subset)
        with models.jax.default_device(cpu_device):
            return batch.evaluate() if subset is None else batch.evaluate(subset=subset)

    return evaluate_native_batch, pilots
