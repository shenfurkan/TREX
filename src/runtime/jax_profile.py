"""Optional per-scenario JAX profile capture for Monte Carlo evaluations.

``TREX_PROFILE_TRACE=<directory>`` enables capture for the first evaluated
planet (TP) and eclipsing-binary (EB) scenario. The helper is inert when the
variable is unset, and profiler failures never propagate into a scientific
run.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import gzip
import json
from pathlib import Path
from threading import Lock

from trex.foundation.environment import read_environment
from trex.runtime.logging import host_logger

TRACE_ENVIRONMENT_VARIABLE = "TREX_PROFILE_TRACE"
_TOP_KERNELS = 16
_ACTIVE = ContextVar("trex_mc_jax_profile", default=None)


def _microseconds(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _parse_trace(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    events = payload.get("traceEvents", []) if isinstance(payload, dict) else payload
    if not isinstance(events, list):
        raise ValueError("trace has no event list")

    process_names = {}
    for event in events:
        if not isinstance(event, dict) or event.get("ph") != "M":
            continue
        if event.get("name") != "process_name":
            continue
        arguments = event.get("args")
        if not isinstance(arguments, dict):
            continue
        name = arguments.get("name")
        if isinstance(name, str) and "/device:GPU:" in name:
            process_names[event.get("pid")] = name.split("/device:", 1)[1]

    devices = {}
    for event in events:
        if not isinstance(event, dict) or event.get("ph") != "X":
            continue
        pid = event.get("pid")
        if pid not in process_names:
            continue
        arguments = event.get("args")
        if not isinstance(arguments, dict):
            arguments = {}
        start_us = _microseconds(event.get("ts"))
        duration_us = _microseconds(event.get("dur"))
        end_us = start_us + duration_us
        raw_name = event.get("name") if isinstance(event.get("name"), str) else ""
        hlo_op = arguments.get("hlo_op")
        name = hlo_op if isinstance(hlo_op, str) and hlo_op else raw_name or "<unknown>"
        is_memcpy = "memcpy" in raw_name.lower() or "memcpy" in name.lower()
        card = process_names[pid]
        record = devices.setdefault(card, {
            "events": [], "memcpy_count": 0, "memcpy_us": 0.0,
        })
        record["events"].append((start_us, end_us, name, is_memcpy))
        if is_memcpy:
            record["memcpy_count"] += 1
            record["memcpy_us"] += max(duration_us, 0.0)

    cards = []
    for card in sorted(devices):
        record = devices[card]
        intervals = sorted(record["events"], key=lambda item: (item[0], item[1]))
        if not intervals:
            continue
        merged = []
        for start, end, _, _ in intervals:
            if end < start:
                end = start
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        span_us = merged[-1][1] - merged[0][0]
        busy_us = sum(end - start for start, end in merged)
        gap_us = max(span_us - busy_us, 0.0)
        max_gap_us = 0.0
        for (_, previous_end), (next_start, _) in zip(merged, merged[1:]):
            max_gap_us = max(max_gap_us, max(next_start - previous_end, 0.0))

        kernels = {}
        kernel_us = 0.0
        for start, end, name, is_memcpy in intervals:
            duration = max(end - start, 0.0)
            if is_memcpy:
                continue
            kernel_us += duration
            row = kernels.setdefault(name, {"count": 0, "total_us": 0.0, "max_us": 0.0})
            row["count"] += 1
            row["total_us"] += duration
            row["max_us"] = max(row["max_us"], duration)
        ordered = sorted(kernels.items(), key=lambda item: (-item[1]["total_us"], item[0]))
        top = []
        for name, row in ordered[:_TOP_KERNELS]:
            top.append({
                "name": name,
                "count": int(row["count"]),
                "device_seconds": round(row["total_us"] * 1e-6, 9),
                "mean_seconds": round(row["total_us"] / max(row["count"], 1) * 1e-6, 9),
                "max_seconds": round(row["max_us"] * 1e-6, 9),
            })
        other_us = sum(row["total_us"] for _, row in ordered[_TOP_KERNELS:])
        cards.append({
            "card": card,
            "span_seconds": round(span_us * 1e-6, 9),
            "busy_seconds": round(busy_us * 1e-6, 9),
            "busy_fraction": round(busy_us / span_us, 6) if span_us > 0 else 0.0,
            "gap_seconds": round(gap_us * 1e-6, 9),
            "max_gap_seconds": round(max_gap_us * 1e-6, 9),
            "kernel_seconds": round(kernel_us * 1e-6, 9),
            "memcpy_count": int(record["memcpy_count"]),
            "memcpy_seconds": round(record["memcpy_us"] * 1e-6, 9),
            "top_kernels": top,
            "other_device_seconds": round(other_us * 1e-6, 9),
        })
    return {"cards": cards}


class _ProfileSession:
    def __init__(self, directory: Path):
        self.directory = directory
        self._lock = Lock()
        self._claimed = set()
        self._broken = False
        self._scenarios = []
        self._errors = []
        self.summary = None

    def _ensure_directory(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        probe = self.directory / ".trex_profile_write_probe"
        probe.touch()
        probe.unlink()

    def claim(self, name, is_eb):
        kind = "eb" if bool(is_eb) else "tp"
        with self._lock:
            if self._broken or kind in self._claimed:
                return False
            self._claimed.add(kind)
        try:
            self._ensure_directory()
        except Exception as exc:  # noqa: BLE001 - profiling must not break a run
            self._record_error(kind, name, is_eb, "directory", exc)
            return False
        return True

    def _record_error(self, kind, name, is_eb, stage, exc):
        host_logger("trex").warning(
            "TREX JAX profiling %s failed for %s (%s: %s); continuing without a trace",
            stage, name, type(exc).__name__, exc,
            extra={"event": "trex.jax_profile.error", "error_type": type(exc).__name__},
        )
        with self._lock:
            self._errors.append({"scenario": str(name), "is_eb": bool(is_eb), "stage": stage,
                                 "error_type": type(exc).__name__})
            self._write_summary_locked()

    def _scenario_directory(self, is_eb):
        return self.directory / ("eb" if bool(is_eb) else "tp")

    def start(self, name, is_eb):
        try:
            import jax.profiler as profiler
            options = profiler.ProfileOptions()
            options.host_tracer_level = 1
            options.python_tracer_level = 0
            options.enable_hlo_proto = False
            log_dir = self._scenario_directory(is_eb)
            log_dir.mkdir(parents=True, exist_ok=True)
            profiler.start_trace(str(log_dir), profiler_options=options)
        except Exception as exc:  # noqa: BLE001 - profiling must not break a run
            kind = "eb" if bool(is_eb) else "tp"
            self._record_error(kind, name, is_eb, "start", exc)
            return False
        return True

    def stop_and_parse(self, name, is_eb):
        kind = "eb" if bool(is_eb) else "tp"
        try:
            import jax.profiler as profiler
            profiler.stop_trace()
        except Exception as exc:  # noqa: BLE001 - profiling must not break a run
            with self._lock:
                self._broken = True
            self._record_error(kind, name, is_eb, "stop", exc)
            return
        try:
            traces = sorted(
                self._scenario_directory(is_eb).rglob("*.trace.json.gz"),
                key=lambda path: (path.stat().st_mtime_ns, str(path)),
            )
            if not traces:
                raise FileNotFoundError("no *.trace.json.gz was written")
            trace = traces[-1]
            summary = _parse_trace(trace)
            scenario = {
                "name": str(name),
                "is_eb": bool(is_eb),
                "trace": trace.relative_to(self.directory).as_posix(),
                "trace_bytes": trace.stat().st_size,
                **summary,
            }
            with self._lock:
                self._scenarios.append(scenario)
                self._write_summary_locked()
        except Exception as exc:  # noqa: BLE001 - profiling must not break a run
            self._record_error(kind, name, is_eb, "parse", exc)

    def _write_summary_locked(self):
        summary = {
            "trace_directory": str(self.directory),
            "captured_scenarios": list(self._scenarios),
        }
        if self._errors:
            summary["errors"] = list(self._errors)
        self.summary = summary
        try:
            (self.directory / "summary.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8",
            )
        except Exception as exc:  # noqa: BLE001 - profiling must not break a run
            host_logger("trex").warning(
                "TREX JAX profile summary could not be written (%s: %s)",
                type(exc).__name__, exc,
                extra={"event": "trex.jax_profile.error", "error_type": type(exc).__name__},
            )

    def finish(self):
        with self._lock:
            self._write_summary_locked()


@contextmanager
def monte_carlo_profile():
    directory = (read_environment(TRACE_ENVIRONMENT_VARIABLE) or "").strip()
    if not directory:
        yield None
        return
    session = _ProfileSession(Path(directory))
    token = _ACTIVE.set(session)
    try:
        yield session
    finally:
        _ACTIVE.reset(token)
        session.finish()


@contextmanager
def jax_profile_scenario(name, is_eb):
    session = _ACTIVE.get()
    if session is None or not session.claim(name, is_eb):
        yield
        return
    if not session.start(name, is_eb):
        yield
        return
    try:
        yield
    finally:
        session.stop_and_parse(name, is_eb)


__all__ = ["TRACE_ENVIRONMENT_VARIABLE", "jax_profile_scenario", "monte_carlo_profile"]
