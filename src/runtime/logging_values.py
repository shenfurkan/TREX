"""Admit one logged value: a number, a device, a scenario or a source location, never free text."""

import math
import numbers
import os
import re
import sys
from typing import Any, Dict, Optional

from trex.runtime.logging_vocabulary import (
    _DEVICE_ID,
    _EXCEPTION_NAME,
    _FUNCTION_NAME,
    _INVOCATION_ID,
    _LIBRARY_FILES,
    _LIBRARY_ROOTS,
    _SCENARIOS,
    _SOURCE_ROOT,
    _TEXT_VALUES,
    _TOI_NUMBER,
    _TREX_SOURCE_FILE,
)


def _metric(value: Any) -> Any:
    """Keep numeric metrics; text, arbitrary objects and scientific arrays are not metrics."""
    if value is None:
        return value
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        number = float(value)
        return number if math.isfinite(number) else str(number)
    return "<omitted>"


def _finite_real(value: Any) -> bool:
    if not isinstance(value, numbers.Real) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, TypeError, ValueError):
        return False


def _toi_value(value: Any) -> Optional[str]:
    if isinstance(value, bool):
        return None
    if isinstance(value, numbers.Integral) and value > 0:
        text = str(int(value))
        return text if _TOI_NUMBER.fullmatch(text) else None
    if _finite_real(value) and float(value) > 0:
        text = str(float(value))
        return text if _TOI_NUMBER.fullmatch(text) else None
    if isinstance(value, str) and _TOI_NUMBER.fullmatch(value):
        return value
    return None


def _allowed(value: Any, choices: Any) -> Any:
    if value is None:
        return None
    return value if isinstance(value, str) and value in choices else "<omitted>"


def _invocation(value: Any) -> str:
    return value if isinstance(value, str) and _INVOCATION_ID.fullmatch(value) else "<omitted>"


def _source_file(value: Any) -> str:
    """Keep a module identifier, never an absolute or unreviewed filesystem path.

    A bare ``trex/...`` name is already a namespace identifier. An absolute path
    is accepted only when its resolved location is inside the TREX source root or
    the interpreter's library roots, and only its relative module name is emitted.
    """
    if not isinstance(value, str):
        return "<external>"
    if value in _LIBRARY_FILES or _TREX_SOURCE_FILE.fullmatch(value):
        return value
    if not os.path.isabs(value):
        return "<external>"
    try:
        path = os.path.realpath(value)
        if os.path.commonpath((path, _SOURCE_ROOT)) == _SOURCE_ROOT:
            identifier = "trex/" + os.path.relpath(path, _SOURCE_ROOT).replace(os.sep, "/")
            if _TREX_SOURCE_FILE.fullmatch(identifier):
                return identifier
        if any(os.path.commonpath((path, root)) == root for root in _LIBRARY_ROOTS):
            for identifier in _LIBRARY_FILES:
                if path.endswith(os.sep + identifier.replace("/", os.sep)):
                    return identifier
    except (OSError, ValueError):
        pass
    return "<external>"


def _name(value: Any, pattern: re.Pattern[str]) -> Any:
    if value is None:
        return None
    return value if isinstance(value, str) and pattern.fullmatch(value) else "<omitted>"


def _live_exception_types() -> frozenset[str]:
    """Names of every exception class this process has loaded, including new ones."""
    names: set[str] = set()
    seen: set[type[BaseException]] = set()
    pending = [BaseException]
    while pending:
        exception = pending.pop()
        if exception in seen:
            continue
        seen.add(exception)
        names.add(exception.__name__)
        pending.extend(exception.__subclasses__())
    return frozenset(names)


def _exception_type(value: Any) -> Any:
    """Exception type names are code identities; payload text is not one."""
    if value is None:
        return None
    if not isinstance(value, str):
        return "<omitted>"
    return value if _EXCEPTION_NAME.fullmatch(value) or value in _live_exception_types() else "<omitted>"


def _line(value: Any) -> Optional[int]:
    if isinstance(value, numbers.Integral) and not isinstance(value, bool) and 0 <= value <= sys.maxsize:
        return int(value)
    return None


def _source(value: Any, line: Any, function: Any) -> Dict[str, Any]:
    filename = _source_file(value)
    return {"file": filename, "line": _line(line),
            "function": _name(function, _FUNCTION_NAME)}


def _warning_location(value: Any) -> str:
    if not isinstance(value, str):
        return "<omitted>"
    if value in ("trex.runtime.logging", "trex.runtime.logging.collect_worker_warnings",
                 "trex.logging.collect_worker_warnings"):
        return "trex/runtime/logging.py"
    if ":" not in value:
        return "<omitted>"
    filename, line = value.rsplit(":", 1)
    if not re.fullmatch(r"[0-9]{1,10}", line, re.ASCII):
        return "<omitted>"
    return "%s:%d" % (_source_file(filename), int(line))


def _scenario(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str) and (value in _SCENARIOS or re.fullmatch(
            r"(?:N[0-9]{1,10}|Neighbor [0-9]{1,10}(?: N(?:TP|EB|EBx2P))?)", value)):
        return value
    return "<omitted>"


def _kernel(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        for name in ("_batch_lnL_TP_jit", "_batch_lnL_EB_jit"):
            if value == name or re.fullmatch(r"<PjitFunction of <function " + name + r" at 0x[0-9a-f]+>>", value):
                return name
    return "<omitted>"


def _device(value: Any) -> str:
    """Keep only recognized device identifiers, not arbitrary device labels."""
    return value if isinstance(value, str) and _DEVICE_ID.fullmatch(value) else "<omitted>"


def _pilot_metric(key: str, value: Any) -> Any:
    if value is None:
        return None
    if key in ("reference", "eligible", "same_nonfinite_pattern", "passed"):
        return value if isinstance(value, bool) else "<omitted>"
    if key == "draws":
        return int(value) if isinstance(value, numbers.Integral) and not isinstance(value, bool) else "<omitted>"
    return _metric(value) if isinstance(value, numbers.Real) and not isinstance(value, bool) else "<omitted>"


_TOI_ACTIONS = frozenset({
    "pass the star's TIC number as the first argument",
    "check network access and rerun",
    "retry the query or check the archive status",
    "move it aside and rerun to fetch it again",
    "move it aside and rerun",
    "check directory permissions and free space and rerun",
    "restore the previous result from the backup path manually",
    "check the TIC number or choose a star with a TOI",
    "choose a target with a published period or supply one",
    "check --toi or omit it to run every TOI with a published period",
    "choose a TOI with a published ephemeris or supply one",
    "choose a TOI with a published period or supply one",
    "choose a TOI with a published depth or supply one",
    "check the TIC number or choose a star with SPOC 2-minute data",
    "retry the query or report incomplete archive metadata",
    "retry the MAST query or report incomplete archive metadata",
    "retry the query or report missing archive products",
    "inspect the MAST search results for duplicate products",
    "rerun the download",
    "rerun to download it again",
    "remove it manually and rerun",
})
_TOI_ACTION_PATTERNS = (
    re.compile(r"choose a new output directory for TIC [0-9]{1,10}", re.ASCII),
)


def _reviewed_action(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        if value in _TEXT_VALUES["next_action"] or value in _TOI_ACTIONS:
            return value
        if any(pattern.fullmatch(value) for pattern in _TOI_ACTION_PATTERNS):
            return value
    return "<omitted>"
