"""Host-owned logging hooks and an explicit standalone CLI lifecycle.

Portable callers use the ``trex`` namespace. Embedded callers explicitly supply
their root namespace so the host's handlers, context and redaction stay active.
Importing this module configures nothing. Logs are not scientific evidence.
Unknown messages/fields are visibly omitted. Reviewed message templates and
warning summaries below must be updated with their producers; source modules,
function names and exception types are validated structurally (the ``trex``
namespace, identifier syntax, and live exception classes), so new code needs no
allowlist edit. Paths and arbitrary payloads never become safe merely because
they came from a package module.
"""

import argparse
import importlib
import json
import logging
import multiprocessing.util
import numbers
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple
from uuid import uuid4

from trex.runtime import logging_namespace
from trex.runtime.logging_namespace import host_logger, set_host_namespace, get_logger as get_logger
from trex.runtime.logging_vocabulary import (
    WORKER_WARNING_PAYLOAD_LIMIT,
    _JAX_WARNING_TYPES,
    _KNOWN_WARNINGS,
    _WARNING_OMITTED,
    _WARNING_TYPES,
    _WORKER_WARNING_BYTES_LIMIT,
)
from trex.runtime.logging_values import (
    _allowed,
    _invocation,
    _line,
    _source_file,
)
from trex.runtime.logging_format import _JsonFormatter, _exception_frames, _exception_next_action

#: Host-supplied ``() -> (initializer, args)``; TREX worker pools run it in each worker.
_worker_log_setup: Optional[Callable[[], Tuple[Any, Tuple[Any, ...]]]] = None

#: Host-supplied ``(drain, adopt)`` for warnings captured inside pool workers.
_worker_warning_hooks: Optional[
    Tuple[Callable[[], List[Dict[str, Any]]], Callable[[List[Dict[str, Any]]], None]]
] = None

_standalone_state: Optional[Dict[str, Any]] = None
_standalone_warnings: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
_standalone_warning_lock = threading.Lock()


def set_worker_log_setup(setup: Optional[Callable[[], Tuple[Any, Tuple[Any, ...]]]]) -> None:
    """Let the host say how a spawned worker joins its logging, without TREX importing it."""
    global _worker_log_setup
    _worker_log_setup = setup


def worker_log_setup() -> Optional[Tuple[Any, Tuple[Any, ...]]]:
    """The picklable ``(initializer, args)`` for a pool started now, if a host set one."""
    return None if _worker_log_setup is None else _worker_log_setup()


def set_worker_warning_hooks(
    hooks: Optional[
        Tuple[Callable[[], List[Dict[str, Any]]], Callable[[List[Dict[str, Any]]], None]]
    ],
) -> None:
    """Let the host drain and adopt pool-worker warnings without TREX importing it."""
    global _worker_warning_hooks
    _worker_warning_hooks = hooks


def _diagnostic(text: str) -> None:
    """Last-resort stderr path must not echo a failed record or its arguments."""
    identity = " process=%d" % os.getpid()
    if _standalone_state is not None:
        identity += " invocation=%s" % _invocation(_standalone_state["invocation_id"])
    try:
        os.write(2, (text + identity + "\n").encode("utf-8"))
    except OSError:
        pass


class _StreamHandler(logging.StreamHandler):
    def handleError(self, record: logging.LogRecord) -> None:
        _diagnostic("TREX logging: stderr output failed; a diagnostic was lost")


class _FileHandler(logging.StreamHandler):
    def __init__(self, path: Path):
        # O_EXCL guarantees that even a reused PID cannot share an existing sink.
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            stream = os.fdopen(descriptor, "w", encoding="utf-8")
        except BaseException:
            os.close(descriptor)
            raise
        super().__init__(stream)
        self.failed_writes = 0

    def handleError(self, record: logging.LogRecord) -> None:
        self.failed_writes += 1
        if self.failed_writes == 1:
            _diagnostic("TREX logging: file write failed; diagnostics are continuing on stderr")

    def close(self) -> None:
        try:
            self.stream.close()
        except OSError:
            self.failed_writes += 1
            _diagnostic("TREX logging: file close failed; diagnostics may be incomplete")
        finally:
            super().close()


def _standalone_showwarning(message: Any, category: type, filename: str, lineno: int,
                            file: Any = None, line: Optional[str] = None) -> None:
    # Arbitrary warning text can contain observations or credentials, even if
    # it was written as a source literal. Only reviewed summaries are emitted.
    text = str(message)
    if text in _KNOWN_WARNINGS:
        summary = text
    elif text.startswith("TREX host limb-darkening requests fell outside the TRICERATOPS TESS grid bounds;"):
        summary = "Limb darkening grid bounds exceeded; nearest nodes used"
    elif text.startswith("progress callback ") and (" failed: " in text or text.startswith("progress callback failed:")):
        summary = "Progress callback failed; details omitted"
    else:
        summary = None
        match = re.fullmatch(
            r"JAX batched (TP|EB) likelihood failed \(([A-Za-z_][A-Za-z0-9_]{0,63}(?:Error|Exception)): "
            r".*\); evaluating these draws with the NumPy reference likelihood instead",
            text, re.DOTALL,
        )
        if match and match.group(2) in _JAX_WARNING_TYPES:
            summary = "JAX batched %s likelihood failed (%s); NumPy reference likelihood used" % match.groups()
        elif match:
            summary = "JAX batch failed; NumPy reference likelihood used"
    summary = summary or _WARNING_OMITTED
    category_name = _allowed(getattr(category, "__name__", None), _WARNING_TYPES)
    line_number = _line(lineno)
    location = "%s:%d" % (_source_file(filename), line_number) if line_number is not None else "<omitted>"
    key = (category_name, location, summary)
    with _standalone_warning_lock:
        if key in _standalone_warnings:
            _standalone_warnings[key]["count"] += 1
        elif len(_standalone_warnings) < WORKER_WARNING_PAYLOAD_LIMIT - 1:
            _standalone_warnings[key] = {"category": category_name, "location": location,
                                         "message": summary, "count": 1}
        else:
            overflow = ("WarningCaptureLimit", "trex.runtime.logging", "Additional distinct warnings omitted")
            entry = _standalone_warnings.setdefault(overflow, {
                "category": overflow[0], "location": overflow[1], "message": overflow[2], "count": 0,
            })
            entry["count"] += 1
            return  # The owning overflow record counts repeats without per-draw log spam.
    host_logger("warnings").warning(
        "Python warning captured", extra={"event": "warning.captured", "warning_category": category_name,
                                           "warning_location": location, "warning_summary": summary},
    )


def _drain_standalone_warnings() -> List[Dict[str, Any]]:
    with _standalone_warning_lock:
        entries = list(_standalone_warnings.values())
        _standalone_warnings.clear()
    return entries


def _adopt_standalone_warnings(entries: List[Dict[str, Any]]) -> None:
    for entry in entries:
        if not isinstance(entry, dict):
            _diagnostic("TREX logging: malformed worker warning entry omitted")
            continue
        summary = "Pool worker warning reports lost" if entry.get("category") == "WorkerWarningLoss" else entry.get("message")
        host_logger("warnings").warning(
            "Worker warning received", extra={"event": "warning.worker", "warning_category": entry.get("category"),
                                              "warning_location": entry.get("location"),
                                              "warning_summary": summary, "count": entry.get("count")},
        )


def _prime_warning_hook() -> None:
    # Both libraries install their own warning hook on first import.
    for name in ("astropy", "astroquery"):
        try:
            importlib.import_module(name)
        except Exception as error:  # noqa: BLE001 - capture can continue even if a library import fails
            host_logger("warnings").warning(
                "Warning capture library setup failed", exc_info=True,
                extra={"event": "warning.setup.degraded", "warning_module": name,
                       "error_type": type(error).__name__},
            )
    warnings.showwarning = _standalone_showwarning


def _standalone_worker_setup() -> Tuple[Any, Tuple[Any, ...]]:
    assert _standalone_state is not None
    return _initialize_standalone_worker, (_standalone_state["invocation_id"], _standalone_state["directory"])


def _configure_standalone(invocation_id: str, directory: Optional[str]) -> None:
    """Install process-local handlers only for an explicitly invoked standalone CLI."""
    global _standalone_state
    if _standalone_state is not None:
        raise RuntimeError("standalone logging is already active")
    logger = logging.getLogger("trex")
    _standalone_state = {
        "invocation_id": invocation_id, "directory": directory, "handlers": list(logger.handlers),
        "level": logger.level, "propagate": logger.propagate, "namespace": logging_namespace._host_namespace,
        "worker_setup": _worker_log_setup, "warning_hooks": _worker_warning_hooks,
        "showwarning": warnings.showwarning, "file": None,
    }
    logger.handlers = []
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = _JsonFormatter(invocation_id)
    console = _StreamHandler(sys.stderr)
    console.setFormatter(formatter)
    logger.addHandler(console)
    set_host_namespace("trex")
    set_worker_log_setup(_standalone_worker_setup)
    set_worker_warning_hooks((_drain_standalone_warnings, _adopt_standalone_warnings))
    warnings.showwarning = _standalone_showwarning
    if directory is not None:
        try:
            path = Path(directory) / ("trex-%d-%s.jsonl" % (os.getpid(), uuid4().hex))
            handler = _FileHandler(path)
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            _standalone_state["file"] = handler
        except OSError:
            _diagnostic("TREX logging: file unavailable; diagnostics are continuing on stderr")


def _shutdown_standalone() -> None:
    global _standalone_state
    state = _standalone_state
    if state is None:
        return
    logger = logging.getLogger("trex")
    for handler in logger.handlers:
        handler.close()
    file_handler = state["file"]
    if file_handler is not None and file_handler.failed_writes:
        _diagnostic("TREX logging: %d file record(s) lost or incomplete" % file_handler.failed_writes)
    logger.handlers = state["handlers"]
    logger.setLevel(state["level"])
    logger.propagate = state["propagate"]
    warnings.showwarning = state["showwarning"]
    set_host_namespace(state["namespace"])
    set_worker_log_setup(state["worker_setup"])
    set_worker_warning_hooks(state["warning_hooks"])
    with _standalone_warning_lock:
        _standalone_warnings.clear()
    _standalone_state = None


def _initialize_standalone_worker(invocation_id: str, directory: Optional[str]) -> None:
    _configure_standalone(invocation_id, directory)
    host_logger("worker").info("TREX worker started", extra={"event": "trex.worker.start"})

    def stop_worker() -> None:
        host_logger("worker").info("TREX worker stopped", extra={"event": "trex.worker.stop"})
        _shutdown_standalone()

    # Warning reporting (+10) must finish before this handler shutdown (-10).
    multiprocessing.util.Finalize(None, stop_worker, exitpriority=-10)
    # Since Python 3.13 a worker runs Finalize handlers from atexit, not right after run();
    # get_logger() re-registers that hook after logging's, so it runs before logging.shutdown
    # closes the handler and the stop record is still written.
    multiprocessing.util.get_logger()
    _prime_warning_hook()


def _user_facing_error(error: BaseException) -> Tuple[List[str], Optional[str]]:
    """Plain-English failure lines for the user's own terminal.

    A reason raised in TREX's own code is shown in full; text from other libraries is
    named by type only, because it can carry anything.
    """
    summary = _exception_frames(error)
    message = summary.get("message")
    action = _exception_next_action(error)
    if message is None:
        label = summary.get("type")
        if label in (None, "<omitted>"):
            label = "unexpected error"
        message = label
        reason = summary.get("reason")
        frames = summary["frames"]
        if frames and frames[-1]["file"].startswith("trex/"):
            message += ": %s" % error
        elif reason:
            message += " (%s)" % reason
    if action is not None and message.endswith("; " + action):
        message = message[:-len("; " + action)]
    lines = ["TREX stopped: %s" % message]
    if action is not None:
        lines.append("Next action: %s" % action)
    return lines, action


def standalone_cli(module: str) -> int:
    """Run an entry point with a private invocation directory and stderr diagnostics."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--log-dir", type=Path)
    options.add_argument("--no-log-file", action="store_true")
    controls, arguments = parser.parse_known_args()
    help_requested = any(arg in ("-h", "--help") for arg in arguments)
    invocation_id = uuid4().hex
    directory = None
    if not controls.no_log_file:
        state = Path(os.environ.get("XDG_STATE_HOME", ""))
        root = controls.log_dir or (state if state.is_absolute() else Path.home() / ".local" / "state") / "trex" / "log"
        try:
            root.mkdir(parents=True, exist_ok=True, mode=0o700)
            path = root / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + invocation_id)
            path.mkdir(mode=0o700)
            directory = str(path)
        except OSError:
            if controls.log_dir is not None:
                _diagnostic("TREX logging: requested log directory unavailable; command not started")
                return 2
            _diagnostic("TREX logging: default log directory unavailable; continuing on stderr")
    _configure_standalone(invocation_id, directory)
    if controls.log_dir is not None and _standalone_state["file"] is None:
        _diagnostic("TREX logging: requested log file unavailable; command not started")
        _shutdown_standalone()
        if directory is not None:
            try:
                Path(directory).rmdir()
            except OSError:
                pass  # Never remove a directory another process has populated.
        return 2
    log = host_logger("cli")
    started = time.monotonic()
    command = module.rsplit(".", 1)[-1]
    exit_code = 1
    if not help_requested:
        from trex import __version__

        log.info("TREX CLI started", extra={"event": "trex.cli.start", "command": command,
                                             "version": __version__})
    try:
        if not help_requested:
            _prime_warning_hook()
        exit_code = importlib.import_module(module).main(arguments)
        exit_code = 0 if exit_code is None else exit_code
        return exit_code
    except SystemExit as exc:
        exit_code = 0 if exc.code is None else exc.code if isinstance(exc.code, int) else 1
        if exit_code == 0 and help_requested:
            print("\nLogging options:\n  --log-dir DIR  write per-process logs under DIR\n"
                  "  --no-log-file  use stderr only, including workers")
        raise
    except KeyboardInterrupt:
        exit_code = 130
        log.warning("TREX CLI stopped", exc_info=True,
                    extra={"event": "trex.cli.stopped", "command": command, "category": "interrupted"})
        raise
    except Exception as exc:
        lines, action = _user_facing_error(exc)
        fields = {"event": "trex.cli.stopped", "command": command, "error_type": type(exc).__name__}
        if action is not None:
            fields["next_action"] = action
        log.error("TREX CLI stopped", exc_info=True, extra=fields)
        for line in lines:
            print(line, file=sys.stderr, flush=True)
        return 1
    finally:
        status = {0: "finished", 2: "refused", 3: "deferred", 75: "paused"}.get(exit_code, "failed")
        if not help_requested:
            log.info("TREX CLI finished", extra={"event": "trex.cli.finish", "command": command,
                                                 "exit_code": exit_code, "status": status,
                                                 "wall_seconds": time.monotonic() - started,
                                                 **resource_use()})
        _shutdown_standalone()


def resource_use() -> Dict[str, float]:
    """CPU time of this process and its finished workers, and this process's peak memory."""
    try:
        import resource
    except ImportError:  # Windows has no such module
        return {}
    own, workers = (resource.getrusage(who) for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    return {"process_cpu_seconds": own.ru_utime + own.ru_stime + workers.ru_utime + workers.ru_stime,
            "peak_memory_bytes": own.ru_maxrss * (1 if sys.platform == "darwin" else 1024)}


def phase_cost(before: Mapping[str, float], wall_seconds: float) -> Dict[str, float]:
    """What one phase used since ``before``, an earlier ``resource_use()``; only wall time where the counters are absent."""
    now = resource_use()
    if not now or not before:
        return {"wall_seconds": wall_seconds}
    cpu = now["process_cpu_seconds"] - before["process_cpu_seconds"]
    return {"wall_seconds": wall_seconds, "cpu_seconds": cpu,
            **({"mean_cores": cpu / wall_seconds} if wall_seconds > 0 else {}),
            "peak_memory_bytes": now["peak_memory_bytes"]}


def start_worker_warning_spool() -> Optional[str]:
    """Create the directory a pool's workers write their final warning payloads into.

    Returns ``None`` when the host has no warning record to adopt from. The spool is a
    short-lived transport, not a log: the parent removes it once it has collected the
    payloads, and a worker that dies first simply leaves no payload behind.
    """
    if _worker_warning_hooks is None:
        return None
    try:
        return tempfile.mkdtemp(prefix="trex-worker-warnings-")
    except OSError as exc:
        message = "pool warning transport unavailable; worker warnings cannot be adopted"
        host_logger("trex").warning(
            message, exc_info=True,
            extra={"event": "warning.transport.unavailable", "category": "WorkerWarningTransportUnavailable",
                   "error_type": type(exc).__name__},
        )
        _worker_warning_hooks[1]([{
            "category": "WorkerWarningTransportUnavailable", "location": "trex.runtime.logging",
            "message": message, "count": 1,
        }])
        return None


def worker_warning_report(spool: Optional[str]) -> Optional[Tuple[str, Callable[[], List[Dict[str, Any]]]]]:
    """The picklable payload a pool initializer installs in each worker, or ``None``."""
    if spool is None or _worker_warning_hooks is None:
        return None
    return spool, _worker_warning_hooks[0]


def install_worker_warning_report(
    report: Optional[Tuple[str, Callable[[], List[Dict[str, Any]]]]],
) -> None:
    """Write this worker's captured warnings to the spool when the process exits.

    Multiprocessing finalization reports what every task accumulated without a
    per-likelihood call. A terminated worker is counted as lost by the parent.
    """
    if report is None:
        return
    spool, drain = report

    try:
        (Path(spool) / "started-{0}".format(os.getpid())).touch()
    except OSError:
        host_logger("trex").warning(
            "Worker warning start marker unavailable", exc_info=True,
            extra={"event": "warning.transport.marker_unavailable"},
        )

    def report_warnings() -> None:
        try:
            entries = list(drain())
            if len(entries) > WORKER_WARNING_PAYLOAD_LIMIT:
                omitted = len(entries) - WORKER_WARNING_PAYLOAD_LIMIT + 1
                entries = entries[:WORKER_WARNING_PAYLOAD_LIMIT - 1] + [{
                    "category": "WorkerWarningCaptureLimit", "location": "trex.runtime.logging",
                    "message": "Additional distinct worker warnings were omitted", "count": omitted,
                }]
            destination = Path(spool) / "worker-{0}.json".format(os.getpid())
            temporary = destination.with_name(destination.name + ".tmp")
            temporary.write_text(json.dumps(entries, allow_nan=False), encoding="utf-8")
            os.replace(temporary, destination)
        except Exception:  # noqa: BLE001 - the parent also counts the missing report
            host_logger("trex").warning(
                "Worker warning report failed", exc_info=True,
                extra={"event": "warning.transport.report_failed"},
            )

    multiprocessing.util.Finalize(None, report_warnings, exitpriority=10)


def collect_worker_warnings(spool: Optional[str], expected_workers: int) -> None:
    """Adopt every worker's payload and record the workers that never reported one.

    ``expected_workers`` is the pool size the parent started. A worker that reported
    no warnings counts as reported; one whose payload is missing or damaged counts as
    lost, so a crash cannot silently disappear from the owning record. Valid entries
    from a partially damaged report are retained, alongside its explicit loss marker.
    """
    if spool is None:
        return
    if isinstance(expected_workers, bool) or not isinstance(expected_workers, numbers.Integral) or expected_workers < 0:
        raise ValueError("expected_workers must be a nonnegative integer")
    entries: List[Dict[str, Any]] = []
    reported_pids = set()
    started_pids = set()
    directory = Path(spool)
    try:
        for marker in directory.glob("started-*"):
            started_pids.add(marker.name[len("started-"):])
        for path in sorted(directory.glob("worker-*.json")):
            try:
                with path.open("rb") as handle:
                    text = handle.read(_WORKER_WARNING_BYTES_LIMIT + 1)
                if len(text) > _WORKER_WARNING_BYTES_LIMIT:
                    continue
                payload = json.loads(text)
            except (OSError, UnicodeError, ValueError, TypeError):
                continue  # A damaged payload is lost, not trusted.
            if not isinstance(payload, list):
                continue
            valid = len(payload) <= WORKER_WARNING_PAYLOAD_LIMIT
            for entry in payload[:WORKER_WARNING_PAYLOAD_LIMIT]:
                if not isinstance(entry, dict) or "message" not in entry:
                    valid = False
                    continue
                try:
                    count = entry.get("count", 1)
                    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                        raise ValueError("invalid warning count")
                    if not all(isinstance(entry.get(key, ""), str) for key in ("category", "location", "message")):
                        raise ValueError("invalid warning fields")
                except (TypeError, ValueError):
                    valid = False
                    continue
                entries.append(
                    {
                        "category": str(entry.get("category", "Warning")),
                        "location": str(entry.get("location", "")),
                        "message": str(entry["message"]),
                        "count": count,
                    }
                )
            if valid:
                reported_pids.add(path.name[len("worker-"):-len(".json")])
    finally:
        try:
            shutil.rmtree(spool)
        except OSError:
            host_logger("trex").warning(
                "Worker warning spool cleanup failed", exc_info=True,
                extra={"event": "warning.transport.cleanup_failed"},
            )
    # A worker the pool replaced after a crash has a start marker and no report,
    # which the plain pool-size difference would miss.
    lost = max(
        max(0, int(expected_workers) - len(reported_pids)),
        len(started_pids - reported_pids),
    )
    if lost:
        message = (
            "warnings from {0} pool worker process(es) were lost before they could report "
            "({1} of {2} workers reported)".format(
                lost, len(reported_pids), int(expected_workers)
            )
        )
        entries.append(
            {
                "category": "WorkerWarningLoss",
                "location": "trex.runtime.logging.collect_worker_warnings",
                "message": message,
                "count": lost,
            }
        )
        host_logger("trex").warning(
            "warnings from %d pool worker process(es) were lost (%d of %d reported)",
            lost, len(reported_pids), int(expected_workers),
            extra={"event": "warning.transport.lost", "category": "WorkerWarningLoss", "count": lost},
        )
    if entries and _worker_warning_hooks is not None:
        _worker_warning_hooks[1](entries)


__all__ = [
    "WORKER_WARNING_PAYLOAD_LIMIT", "get_logger", "host_logger", "set_host_namespace",
    "set_worker_log_setup", "worker_log_setup", "set_worker_warning_hooks", "standalone_cli",
    "start_worker_warning_spool", "worker_warning_report", "install_worker_warning_report",
    "collect_worker_warnings",
]
