"""Which devices TREX may use, how much memory a batch may take there, and the pilot's limits."""

from __future__ import annotations

from fractions import Fraction
from typing import Optional

import numpy as np

from trex.runtime.logging import host_logger
from trex.foundation.environment import read_environment
from trex.runtime import _jax_runtime


# Retain every eligible device. Placement belongs to each runtime batch, not
# process-global JAX configuration. Capacity is a policy, not a speed prediction.
JAX_DEVICE_SELECTION_REASON: Optional[str] = None
# The public tuple is populated on first access, not on import. Parser/help
# imports must not initialize a CUDA backend or reserve a device context.
JAX_USABLE_DEVICES: tuple


def _usable_jax_devices() -> tuple:
    """Resolve and cache the execution devices only when the policy is needed.

    An admitted accelerator is the only device kind used when one satisfies the
    memory floor. Otherwise the host CPU devices JAX exposes are the execution
    devices, so CPU batches can shard across the available cores instead of
    pinning one default device.
    """
    global JAX_DEVICE_SELECTION_REASON

    if "JAX_USABLE_DEVICES" in globals():
        cached = globals()["JAX_USABLE_DEVICES"]
        # A non-tuple (for example None from a mistaken override) would read as
        # "no accelerators" and silently move production work to the CPU.
        if not isinstance(cached, tuple):
            raise TypeError(f"JAX_USABLE_DEVICES must be a tuple of devices, got {type(cached).__name__}")
        return cached
    if not _jax_runtime.HAS_JAX_TREX:
        JAX_DEVICE_SELECTION_REASON = _jax_runtime.JAX_SETUP_FAILURE["reason"] if _jax_runtime.JAX_SETUP_FAILURE else "JAX is unavailable"
        globals()["JAX_USABLE_DEVICES"] = ()
        return ()
    from trex.runtime.hardware import accelerator_memory_floor_bytes

    accelerator_memory_floor_bytes()  # validate user policy outside driver handling
    try:
        from trex.runtime.hardware import accelerator_meets_memory_floor

        _accelerators = [
            _device
            for _device in _jax_runtime.jax.devices()
            if _device.platform not in ("cpu", "interpreter")
        ]
        devices = tuple(
            device for device in _accelerators if accelerator_meets_memory_floor(device)
        )
        if not devices:
            devices = tuple(
                device for device in _jax_runtime.jax.devices()
                if device.platform in ("cpu", "interpreter")
            )
        if _accelerators and not any(device.platform not in ("cpu", "interpreter") for device in devices):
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
# Float32 CPU and accelerator transcendental rounding differ by up to a few
# 1e-4 nat on high-likelihood draws; the wider bar still refuses a mismatched
# model while allowing the accelerator to run the selected model precision.
DEVICE_PILOT_LNL_TOLERANCE_FLOAT32 = 1e-2
# A draw further below the pilot maximum than this is smaller than float64's rounding
# of that maximum, so no evidence can see it (-ln of the unit roundoff, 2**-53).
_FLOAT64_LOG_ROUNDOFF = 53.0 * float(np.log(2.0))
_DEVICE_DECISIONS: dict = {}


def _jax_batch_device_memory_bytes(device=None) -> Optional[int]:
    """Measured driver/allocator headroom on the actual execution device.

    An explicit device is probed directly, without allocating on the default
    device. Legacy no-argument calls probe actual default placement. The shared
    hardware probe bounds driver-free VRAM by allocator headroom when both
    counters exist; an allocator capacity alone is not available memory.
    ``None`` means unknown memory, never zero. CPU memory uses OS counters.
    """
    if not _jax_runtime.HAS_JAX_TREX:
        return None
    try:
        from trex.runtime.hardware import device_memory_available_bytes

        devices = (device,) if device is not None else _jax_runtime.jnp.zeros(()).devices()
        reported = [device_memory_available_bytes(item) for item in devices]
    except Exception:  # noqa: BLE001 - an unreadable device is "unknown", never zero
        return None
    known = [limit for limit in reported if isinstance(limit, int) and limit >= 0]
    return min(known) if known else None


def _jax_batch_memory_budget_bytes(device=None) -> Optional[int]:
    """Bytes one vmapped chunk may occupy on the device it will run on.

    ``TREX_JAX_BATCH_MEMORY_BYTES`` wins when set. Accelerators budget the
    compiled working set from measured driver/allocator headroom, leaving ten percent
    outside it. GPU temporaries are not capped by a host-RAM model-grid guess.
    CPU estimates use remaining host/cgroup RAM. Unknown accelerator headroom
    permits a one-draw probe, not a host-RAM guess; unknown CPU RAM raises a
    recorded capacity failure. There is no fabricated byte budget or floor.
    This is a working-set estimate, not a guarantee against concurrent OOM.

    Raises:
        ValueError: If the override is set to something that is not a positive
            integer. A misread override would silently serialize a batch or
            exhaust the device, so it fails instead of falling back.
    """
    override = read_environment(
        JAX_BATCH_MEMORY_ENVIRONMENT_VARIABLE, "EXONYM_JAX_BATCH_MEMORY_BYTES"
    )
    if override is not None and override.strip():
        try:
            parsed = int(override.strip())
        except ValueError as exc:
            raise ValueError(
                "{0} must be a positive integer, got {1!r}".format(
                    JAX_BATCH_MEMORY_ENVIRONMENT_VARIABLE, override
                )
            ) from exc
        if parsed < 1:
            raise ValueError(
                "{0} must be a positive integer, got {1!r}".format(
                    JAX_BATCH_MEMORY_ENVIRONMENT_VARIABLE, override
                )
            )
        return parsed
    from trex.runtime.hardware import memory_resource_profile

    reported = (
        _jax_batch_device_memory_bytes() if device is None
        else _jax_batch_device_memory_bytes(device)
    )
    if device is None:
        device = _jax_runtime.jax.config.jax_default_device
        if device is None:
            device = next(iter(_jax_runtime.jnp.zeros(()).devices()))
    if device.platform not in ("cpu", "interpreter"):
        if reported is None:
            from trex.runtime.accelerator_pool import record_accelerator_event

            record_accelerator_event("device-memory-unavailable", device, batch=1)
            host_logger("trex").warning("%s: device memory unavailable; probing with one draw, no guessed RAM/VRAM budget", device)
            return None
        # GPU model grids live in VRAM, not the notebook instance's host RAM.
        budget = reported * _JAX_COMPILED_MEMORY_FRACTION.numerator // _JAX_COMPILED_MEMORY_FRACTION.denominator
    else:
        available = memory_resource_profile()["available_bytes"]
        counters = [value for value in (reported, available) if value is not None]
        if not counters:
            raise MemoryError("memory counters unavailable for a TREX JAX batch; no budget can be inferred")
        budget = min(counters) // _JAX_BATCH_MEMORY_DEVICE_DIVISOR
        # Host devices share one address space; each batch keeps its own share
        # so concurrent CPU workers do not exhaust the process allocation.
        host_devices = max(1, len(_jax_runtime.jax.devices("cpu")))
        budget = max(1, budget // host_devices)
    if budget <= 0:
        raise MemoryError("no measured memory headroom remains for a TREX JAX batch")
    return budget


def __getattr__(name: str):
    """Resolve the device tuple on first access, so importing TREX never starts CUDA."""
    if name == "JAX_USABLE_DEVICES":
        return _usable_jax_devices()
    raise AttributeError("module {0!r} has no attribute {1!r}".format(__name__, name))
