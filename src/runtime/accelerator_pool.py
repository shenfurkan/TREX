"""Accelerator admission for a computation.

Every visible accelerator is used unless the caller supplies a device-count cap.
Devices are shared between concurrent computations and processes; there is no
lease, so a busy device is never exchanged for the CPU.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from numbers import Real
from threading import Lock

from trex.foundation.environment import read_environment
from trex.runtime.hardware import driver_memory_profile
from trex.runtime.logging_format import _field
from trex.runtime.logging_values import _device, _metric

# A shared host or embedding supervisor divides the visible devices with this cap.
DEVICE_SHARE_ENVIRONMENT_VARIABLE = "TREX_ACCELERATOR_MAX_DEVICES"
_active_devices = ContextVar("trex_execution_devices", default=None)
_active_admission = ContextVar("trex_accelerator_admission", default=None)
_admission_observer = ContextVar("trex_admission_observer", default=None)
_EXECUTION_EVENT_LIMIT = 256
_EXECUTION_METRICS = frozenset({
    "batch", "in_flight_blocks", "retry_blocks", "bytes_required", "available_budget",
    "draws", "seconds", "cpu_seconds", "accelerator_seconds", "cpu_draws_per_second",
    "accelerator_draws_per_second", "device_budget_bytes", "host_available_bytes",
    "compiled_block_bytes", "output_block_bytes", "resident_input_bytes", "capacity_blocks",
    "effective_batch_draws", "kernel_lanes_per_second",
})
# Operational event identifiers an admission record may retain; a new producer
# adds its kind here rather than reusing an unrelated one.
_EXECUTION_KINDS = frozenset({
    "device-memory-unavailable", "evaluation-block-memory-retry", "device-pilot", "device-compile-failed",
    "compiler-memory-unavailable", "allocation-memory-retry", "adaptive-block-wave",
    "pipeline-memory-retry", "compiler-memory-retry", "native-unit-block-memory-retry",
    "native-unit-compiler-memory-unavailable", "native-unit-compiler-memory-retry",
    "native-unit-memory-headroom-unavailable", "native-unit-measured-memory-plan",
    "native-unit-compiled-memory", "mc-pilot-importance-device-pilot",
})
# Device workers of one scope update the same totals concurrently, and the
# event log is bounded while these sums must cover every dispatch it drops.
_DEVICE_TOTALS_LOCK = Lock()


def _device_totals():
    """One device's counters; compile stays unknown until a pilot reports it."""
    return {"kernel_calls": 0, "evaluation_block": 0, "executed_kernel_lanes": 0,
            "accelerator_seconds": 0.0, "compile_seconds": None}


def _accumulate_device_work(admission, kind, device, details):
    """Sum this scope's real per-device kernel work beside its bounded event log.

    A wave states what one device actually launched and how long it took, and a
    pilot states what that device compiled; the sum answers how the work split
    without re-reading a stream that omits old events.
    """
    if kind == "adaptive-block-wave":
        lanes, blocks, seconds = (details.get("effective_batch_draws"),
                                  details.get("in_flight_blocks"), details.get("seconds"))
        if not all(isinstance(value, Real) for value in (lanes, blocks, seconds)) or blocks <= 0:
            return
        with _DEVICE_TOTALS_LOCK:
            row = admission.setdefault("device_execution", {}).setdefault(
                _device(str(device)), _device_totals())
            row["kernel_calls"] += int(blocks)
            row["evaluation_block"] = int(lanes // blocks)
            row["executed_kernel_lanes"] += int(lanes)
            row["accelerator_seconds"] += float(seconds)
        return
    pilots = details.get("pilot") if kind == "device-pilot" else None
    for pilot in pilots if isinstance(pilots, (list, tuple)) else ():
        seconds = pilot.get("compile_seconds") if isinstance(pilot, dict) else None
        if not isinstance(seconds, Real):
            continue
        with _DEVICE_TOTALS_LOCK:
            row = admission.setdefault("device_execution", {}).setdefault(
                _device(str(pilot.get("device"))), _device_totals())
            row["compile_seconds"] = (row["compile_seconds"] or 0.0) + float(seconds)


def record_accelerator_event(kind, device, **details):
    """Retain bounded operational metrics, never arbitrary backend error text."""
    admission = _active_admission.get()
    if admission is not None:
        _accumulate_device_work(admission, kind, device, details)
        event = {"kind": kind if kind in _EXECUTION_KINDS else "<omitted>", "device": _device(str(device))}
        for key, value in details.items():
            if key in {"kernel", "chosen", "reason", "pilot", "cpu_reference_overlap",
                       "cpu_timing_condition", "accelerator_timing_condition", "error_type", "parity"}:
                event[key] = _field(key, value)
            elif key in _EXECUTION_METRICS and (value is None or isinstance(value, Real)):
                event[key] = _metric(value)
        events = admission.setdefault("execution_events", [])
        if len(events) < _EXECUTION_EVENT_LIMIT:
            events.append(event)
        else:
            admission["execution_events_omitted"] = admission.get("execution_events_omitted", 0) + 1
            key = event["kind"] + ":" + event["device"]
            aggregate = admission.setdefault("execution_event_overflow", {}).setdefault(key, {"count": 0})
            aggregate.update(last=event, count=aggregate["count"] + 1)


@contextmanager
def observe_accelerator_admissions(observer):
    """Install a caller-owned context manager receiving each scope's mutable record."""
    token = _admission_observer.set(observer)
    try:
        yield
    finally:
        _admission_observer.reset(token)


def execution_devices(devices):
    """Intersect with the enclosing allocation, preserving the requested device order."""
    active = _active_devices.get()
    return tuple(device for device in devices if device in active) if active is not None else tuple(devices)


@contextmanager
def accelerator_execution_scope(devices):
    """Admit the requested devices, at most ``TREX_ACCELERATOR_MAX_DEVICES`` accelerators.

    Accelerators are shared, not leased: concurrent scenarios and processes run
    on the same devices, and a chunk that exhausts device memory is retried
    smaller by the dispatcher.
    """
    devices = execution_devices(devices)
    if _active_devices.get() is not None:
        yield devices
        return
    override = read_environment(
        DEVICE_SHARE_ENVIRONMENT_VARIABLE, "EXONYM_ACCELERATOR_MAX_DEVICES"
    )
    override = "" if override is None else override.strip()
    maximum = len(devices)
    if override:
        try:
            maximum = int(override)
        except ValueError as exc:
            raise ValueError(f"{DEVICE_SHARE_ENVIRONMENT_VARIABLE} must be a positive integer") from exc
        if maximum < 1:
            raise ValueError(f"{DEVICE_SHARE_ENVIRONMENT_VARIABLE} must be a positive integer")
    cpu_devices = tuple(device for device in devices if device.platform in ("cpu", "interpreter"))
    profiles = [
        ({**driver_memory_profile(device), "device_kind": str(getattr(device, "device_kind", "")) or None}, device)
        for device in devices if device not in cpu_devices
    ]
    acquired = [device for _, device in profiles][:maximum]
    admitted = tuple(device for device in devices if device in acquired or device in cpu_devices)
    admission = {
        "devices": [dict(device=str(device), **profile) for profile, device in profiles],
        "acquired_devices": [str(device) for device in acquired],
        "maximum_devices": maximum,
        # Compile seconds are first-compile only when a persistent XLA cache
        # can serve the next process.
        "compilation_cache_configured": bool(
            (read_environment("JAX_COMPILATION_CACHE_DIR") or "").strip()),
    }
    admission_token = _active_admission.set(admission)
    token = _active_devices.set(admitted)
    try:
        observer = _admission_observer.get()
        with observer(admission) if observer is not None else nullcontext():
            yield admitted
    finally:
        _active_devices.reset(token)
        _active_admission.reset(admission_token)


__all__ = [
    "DEVICE_SHARE_ENVIRONMENT_VARIABLE",
    "accelerator_execution_scope",
    "execution_devices",
    "observe_accelerator_admissions",
    "record_accelerator_event",
]
