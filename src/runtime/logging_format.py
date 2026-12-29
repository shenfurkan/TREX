"""Turn a log record or an exception into the reviewed line TREX writes."""

import errno
import itertools
import io
import json
import logging
import numbers
import os
import re
import traceback
from datetime import datetime, timezone
from multiprocessing.pool import RemoteTraceback
from typing import Any, Dict, Optional, Tuple

from trex.runtime import logging_namespace
from trex.runtime.logging_vocabulary import (
    _BATCH_FIELDS,
    _DEVICE_REASONS,
    _EVENTS,
    _EXCEPTION_CHAIN_LIMIT,
    _EXCEPTION_FRAME_LIMIT,
    _EXCEPTION_NOTE_LIMIT,
    _LOGGERS,
    _METRIC_FIELDS,
    _PARITY_FIELDS,
    _PILOT_FIELDS,
    _REMOTE_FRAME,
    _SAFE_EXCEPTION_REASONS,
    _SAFE_FORMATS,
    _SAFE_MESSAGES,
    _SAFE_WARNING_SUMMARIES,
    _TEXT_VALUES,
    _TOI_NUMBER,
    _VERSION_TOKEN,
    _WARNING_TYPES,
)
from trex.runtime.logging_values import (
    _TOI_ACTIONS,
    _TOI_ACTION_PATTERNS,
    _allowed,
    _device,
    _exception_type,
    _finite_real,
    _invocation,
    _kernel,
    _line,
    _metric,
    _pilot_metric,
    _reviewed_action,
    _scenario,
    _source,
    _toi_value,
    _warning_location,
)


def _toi_cause(text: str) -> Optional[str]:
    if re.fullmatch(r"tic_id must be a positive integer", text):
        return text
    if re.fullmatch(r"the NASA Exoplanet Archive TOI table did not answer: .+", text, re.DOTALL):
        return "the NASA Exoplanet Archive TOI table did not answer; details omitted"
    if re.fullmatch(r"the NASA Exoplanet Archive TOI table returned an unexpected response", text):
        return text
    if re.fullmatch(r"the retained TOI table is unreadable or incomplete", text):
        return text
    if re.fullmatch(r".+ holds the TOI table of another star", text, re.DOTALL):
        return "output directory holds the TOI table of another star; path omitted"
    if re.fullmatch(r"TIC [0-9]{1,10} has no TOI in the NASA Exoplanet Archive TOI table", text):
        return text
    if re.fullmatch(
        r"TIC [0-9]{1,10} has no TOI with a published period in the NASA Exoplanet Archive TOI table", text,
    ):
        return text
    match = re.fullmatch(r"TIC ([0-9]{1,10}) has no TOI to run among \[(.*)\]", text, re.DOTALL)
    if match:
        listed = match[2]
        if not listed or all(_TOI_NUMBER.fullmatch(item) for item in listed.split(", ")):
            return text
        return "TIC %s has no TOI to run; TOI list omitted" % match[1]
    if re.fullmatch(
        r"TOI [0-9]{1,10}(?:\.[0-9]{1,10})? has no published epoch or duration"
        r"(?: in the NASA Exoplanet Archive TOI table)?", text,
    ):
        return text
    if re.fullmatch(
        r"TOI [0-9]{1,10}(?:\.[0-9]{1,10})? has no published period"
        r"(?: in the NASA Exoplanet Archive TOI table)?(?:; the folded route needs one)?", text,
    ):
        return text
    if re.fullmatch(
        r"TOI [0-9]{1,10}(?:\.[0-9]{1,10})? has no published depth"
        r"(?: in the NASA Exoplanet Archive TOI table)?", text,
    ):
        return text
    match = re.fullmatch(r"the MAST SPOC 2-minute light-curve query for TIC ([0-9]{1,10}) failed: .+", text, re.DOTALL)
    if match:
        return "the MAST SPOC 2-minute light-curve query for TIC %s failed; details omitted" % match[1]
    if re.fullmatch(r"TIC [0-9]{1,10} has no SPOC 2-minute light curve at MAST", text):
        return text
    if re.fullmatch(r"MAST SPOC search result lacks the product identity columns", text):
        return text
    if re.fullmatch(r"downloading the SPOC 2-minute light curves from MAST failed: .+", text, re.DOTALL):
        return "downloading the SPOC 2-minute light curves from MAST failed; details omitted"
    if re.fullmatch(r"MAST returned no SPOC 2-minute light curves", text):
        return text
    if re.fullmatch(r"sector [0-9]{1,10} has more than one SPOC 2-minute light curve", text):
        return text
    if re.fullmatch(r"MAST SPOC light-curve product .+ has no paired TPF identity", text, re.DOTALL):
        return "MAST SPOC light-curve product has no paired TPF identity; product name omitted"
    if re.fullmatch(r"MAST TPF download of .+ failed: .+", text, re.DOTALL):
        return "MAST TPF download failed; details omitted"
    if re.fullmatch(r"MAST TPF download of .+ left no local file", text, re.DOTALL):
        return "MAST TPF download left no local file; product name omitted"
    if re.fullmatch(r"MAST TPF download of .+ left an incomplete file", text, re.DOTALL):
        return "MAST TPF download left an incomplete file; product name omitted"
    if re.fullmatch(r"MAST SPOC product .+ has an invalid sector", text, re.DOTALL):
        return "MAST SPOC product has an invalid sector; product name omitted"
    if re.fullmatch(r"MAST SPOC TPF sector [0-9]{1,10} is invalid or duplicated", text):
        return text
    if re.fullmatch(
        r"cached MAST file .+ is incomplete or corrupt and could not be moved aside: .+", text, re.DOTALL,
    ):
        return "cached MAST file is incomplete or corrupt and could not be moved aside; path and details omitted"
    if re.fullmatch(r"output path must not be a symlink: .+", text, re.DOTALL):
        return "output path must not be a symlink; path omitted"
    if re.fullmatch(
        r"could not move the previous result aside at .+; the previous result was left in place: .+",
        text, re.DOTALL,
    ):
        return "could not move the previous result aside; the previous result was left in place; details omitted"
    if re.fullmatch(
        r"could not place the new result at .+; the previous result was restored: .+", text, re.DOTALL,
    ):
        return "could not place the new result; the previous result was restored; details omitted"
    if re.fullmatch(
        r"could not place the new result at .+ and could not restore the previous result from .+: .+",
        text, re.DOTALL,
    ):
        return "could not place the new result and could not restore the previous result from its backup; details omitted"
    return None


def _toi_exception(text: Any) -> Optional[Tuple[str, Optional[str]]]:
    if not isinstance(text, str):
        return None
    action = None
    cause_text = text
    for candidate in _TOI_ACTIONS:
        suffix = "; " + candidate
        if text.endswith(suffix):
            action = candidate
            cause_text = text[:-len(suffix)]
            break
    else:
        for pattern in _TOI_ACTION_PATTERNS:
            match = re.search(r"; (" + pattern.pattern + r")$", text, re.ASCII)
            if match:
                action = match[1]
                cause_text = text[:match.start()]
                break
    cause = _toi_cause(cause_text)
    if cause is None:
        return None
    return cause, action


def _exception_reason(text: Any) -> Optional[str]:
    """Match the same reviewed reasons in local and pickled worker exceptions."""
    if not isinstance(text, str):
        return None
    if text in _SAFE_EXCEPTION_REASONS:
        return text
    if re.match(r"phoenix-[a-z0-9-]+: [0-9]+ unsupported atmosphere request\(s\) ", text):
        return "unsupported atmosphere requests; no star removed or fallback used"
    if re.fullmatch(r"Teff [0-9.eE+-]+ K lies outside the retained main-sequence relation", text):
        return "Teff lies outside the retained main-sequence relation"
    if re.fullmatch(r"Teff [0-9.eE+-]+ K is reached by more than one mass on the retained relation", text):
        return "Teff is reached by more than one mass on the retained relation"
    if re.fullmatch(r"effective temperatures must be finite and inside the blackbody reference table \[[0-9.eE+, -]+\] K", text):
        return "effective temperatures outside the finite blackbody reference table"
    # Retain the failure category/column/row, never the caller's cache path or cells.
    match = re.fullmatch(
        r"(TRILEGAL population cache has (?:data after its footer|a truncated row)"
        r"|TRILEGAL population has (?:a non-numeric|invalid) (?:TESS|Mact|logg|logTe|\[M/H\]|Av|m-M0))"
        r" at .+:([0-9]+)", text,
    )
    if match:
        return f"{match[1]} at row {match[2]}; path omitted"
    if text.startswith("TRILEGAL population cache is unreadable: "):
        return "TRILEGAL population cache is unreadable; path omitted"
    prefix = "TRILEGAL population cache lacks required columns: "
    if text.startswith(prefix) and all(
        name in {"TESS", "Mact", "logg", "logTe", "[M/H]"} for name in text[len(prefix):].split(", ")
    ):
        return text
    if text.startswith("native unit numerical/execution integrity failure: "):
        return "native unit numerical/execution integrity failure; details omitted"
    if re.fullmatch(r"monitored nested likelihood budget of \d+ evaluations exhausted", text):
        return "monitored nested likelihood budget exhausted"
    if re.fullmatch(
        r"nested wall deadline reached during importance refinement; \d+ of \d+ likelihoods retained", text,
    ):
        return "nested wall deadline reached during importance refinement; likelihood progress retained"
    if re.fullmatch(
        r"the .+ nested run exhausted its registered \d+-evaluation likelihood budget after \d+ "
        r"monitored evaluations; the partial history is unresolved and must defer", text,
    ):
        return "nested likelihood budget exhausted; partial history is unresolved and must defer"
    if re.fullmatch(r".+: \d+ supported likelihood evaluations failed", text):
        return "supported likelihood evaluations failed"
    toi = _toi_exception(text)
    if toi is not None:
        cause, action = toi
        return cause + ("; " + action if action is not None else "")
    return None


def _failure_record_note(note: str) -> Optional[str]:
    """Keep the app's record-write status without copying paths or exception payloads."""
    if note.startswith("TREX failure record: "):
        return "TREX failure record written; location omitted"
    prefix = "TREX failure record not written: "
    if not note.startswith(prefix):
        return None
    problem = note[len(prefix):]
    known = (
        "the target failure record could not be written",
        "failure record could not be written",
        "output directory could not be created",
        "output directory already exists",
        "the empty output is retained for resume",
    )
    reason = next((item for item in known if problem == item or problem.startswith(item + ": ")), None)
    if reason is None:
        return prefix + "details omitted"
    detail = problem[len(reason):].removeprefix(": ")
    match = re.match(
        r"(?:\[Errno (\d{1,6})\]|(PermissionError|FileNotFoundError|FileExistsError|OSError|RuntimeError)\((\d{1,6})?)",
        detail,
    )
    if match:
        number = match.group(1) or match.group(3)
        if number and int(number) in errno.errorcode:
            reason += " (" + os.strerror(int(number)) + ")"
        elif match.group(2):
            reason += " (" + match.group(2) + "; details omitted)"
    return prefix + reason


def _field(key: str, value: Any) -> Any:
    if key == "warning_location":
        return _warning_location(value)
    if key == "version":
        return value if isinstance(value, str) and _VERSION_TOKEN.fullmatch(value) else "<omitted>"
    if key == "warning_category":
        return _allowed(value, _WARNING_TYPES)
    if key == "error_type":
        return _exception_type(value)
    if key == "device":
        return _device(value)
    if key == "next_action":
        return _reviewed_action(value)
    if key in _TEXT_VALUES:
        return _allowed(value, _TEXT_VALUES[key])
    if key == "reason":
        return _allowed(value, _DEVICE_REASONS)
    if key == "warning_summary":
        return _allowed(value, _SAFE_WARNING_SUMMARIES)
    if key == "kernel":
        return _kernel(value)
    if key == "chosen":
        return [_device(item) for item in value[:64]] if isinstance(value, (list, tuple)) else "<omitted>"
    if key == "pilot":
        if not isinstance(value, (list, tuple)):
            return "<omitted>"
        rows = []
        for row in value[:64]:
            if isinstance(row, dict):
                clean = {}
                for name, item in row.items():
                    if name == "device":
                        clean[name] = _device(item)
                    elif name == "parity":
                        clean[name] = ({part: _pilot_metric(part, number) for part, number in item.items()
                                        if part in _PARITY_FIELDS} if isinstance(item, dict) else "<omitted>")
                    elif name in _PILOT_FIELDS:
                        clean[name] = _pilot_metric(name, item)
                rows.append(clean)
        return rows
    if key == "parity":
        return ({part: _pilot_metric(part, number) for part, number in value.items()
                 if part in _PARITY_FIELDS} if isinstance(value, dict) else "<omitted>")
    if key in ("scenario", "cpu_reference_overlap"):
        if key == "cpu_reference_overlap" and isinstance(value, bool):
            return value
        return _scenario(value)
    return _metric(value)


def _exception_next_action(error: BaseException) -> Optional[str]:
    candidates = []
    diagnosis = getattr(error, "trex_diagnosis", None)
    if isinstance(diagnosis, dict):
        candidates.append(diagnosis.get("next_action"))
    candidates.append(getattr(error, "next_action", None))
    for value in candidates:
        action = _reviewed_action(value)
        if action not in (None, "<omitted>"):
            return action
    args = getattr(error, "args", ())
    if isinstance(args, tuple) and len(args) == 1:
        toi = _toi_exception(args[0])
        if toi is not None and toi[1] is not None:
            return toi[1]
    return None


def _message(record: logging.LogRecord) -> str:
    """Describe known templates without interpolating untrusted arguments."""
    if not isinstance(record.msg, str):
        return "Unstructured message omitted"
    if not record.args:
        return record.msg if record.msg in _SAFE_MESSAGES else "Unstructured message omitted"
    if record.msg == "trex.toi step %s took %.1f s":
        args = record.args
        if isinstance(args, tuple) and len(args) == 2:
            step, seconds = args
            if isinstance(step, str) and step in _TEXT_VALUES["phase"] and _finite_real(seconds):
                return "TOI preparation step %s finished in %.1f s" % (step, float(seconds))
        return "TOI preparation step finished"
    if record.msg == "TOI %s has no published period and is not run":
        args = record.args
        toi = _toi_value(args[0]) if isinstance(args, tuple) and len(args) == 1 else None
        return ("TOI %s has no published period and is not run" % toi if toi is not None
                else "A TOI has no published period and is not run")
    if record.msg == ("TOI %s: catalogue mid-transit uncertainty at the farthest sector is %s d "
                      "against T14 %.4f d; the fold may smear ingress and egress"):
        args = record.args
        if isinstance(args, tuple) and len(args) == 3:
            toi = _toi_value(args[0])
            timing, duration = args[1], args[2]
            if toi is not None and (timing is None or _finite_real(timing)) and _finite_real(duration):
                timing_text = "unknown" if timing is None else str(timing)
                return ("TOI %s: catalogue mid-transit uncertainty at the farthest sector is %s d "
                        "against T14 %.4f d; the fold may smear ingress and egress"
                        % (toi, timing_text, float(duration)))
        return "TOI fold may smear ingress and egress; catalogue timing uncertainty exceeds the threshold"
    return _SAFE_FORMATS.get(record.msg, "Unstructured message omitted")


def _exception_frames(exc: BaseException) -> Dict[str, Any]:
    """Keep raise sites and safe reasons without serializing exception arguments or locals."""
    seen = set()

    def visit(error: BaseException) -> Dict[str, Any]:
        seen.add(id(error))
        traceback_frames = []
        frames_omitted = 0
        for frame, line in traceback.walk_tb(error.__traceback__):
            traceback_frames.append(_source(frame.f_code.co_filename, line, frame.f_code.co_name))
            if len(traceback_frames) > _EXCEPTION_FRAME_LIMIT:
                traceback_frames.pop(0)
                frames_omitted += 1
        text = error.args[0] if len(error.args) == 1 else None
        message = _exception_reason(text)
        result = {
            "type": _exception_type(type(error).__name__),
            "message_omitted": message is None,
            "frames": traceback_frames,
        }
        if message is not None:
            result["message"] = message
            if message != text:
                result["message_redacted"] = True
        if frames_omitted:
            result["frames_omitted"] = frames_omitted
        notes = []
        for note in itertools.islice(getattr(error, "__notes__", ()), _EXCEPTION_NOTE_LIMIT):
            safe = (_failure_record_note(note) if isinstance(note, str) else None)
            safe = safe or _exception_reason(note)
            notes.append(safe or "<note omitted>")
        if notes:
            result["notes"] = notes
        note_count = len(getattr(error, "__notes__", ()))
        if note_count > _EXCEPTION_NOTE_LIMIT:
            result["notes_omitted"] = note_count - _EXCEPTION_NOTE_LIMIT
        if isinstance(error, OSError) and isinstance(error.errno, int):
            try:
                result["reason"] = os.strerror(error.errno)
            except (OverflowError, ValueError):
                pass
        if isinstance(error, RemoteTraceback):
            # Pool exceptions carry the original worker traceback as text in their
            # cause. Extract only frame locations, never source lines or error text.
            in_stack = False
            for line in io.StringIO(error.tb):
                line = line.rstrip("\r\n")
                if line == "Traceback (most recent call last):":
                    in_stack = True
                elif in_stack:
                    frame = _REMOTE_FRAME.fullmatch(line)
                    if frame:
                        result["frames"].append(_source(frame[1], int(frame[2]), frame[3]))
                        if len(result["frames"]) > _EXCEPTION_FRAME_LIMIT:
                            result["frames"].pop(0)
                            result["frames_omitted"] = result.get("frames_omitted", 0) + 1
                    elif line and not line.startswith(" "):
                        in_stack = False
        cause = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
        if cause is not None and id(cause) not in seen:
            if len(seen) < _EXCEPTION_CHAIN_LIMIT:
                result["cause"] = visit(cause)
            else:
                result["cause_omitted"] = True
        return result

    return visit(exc)


class _JsonFormatter(logging.Formatter):
    def __init__(self, invocation_id: str):
        super().__init__()
        self.invocation_id = invocation_id

    def format(self, record: logging.LogRecord) -> str:
        raw_event = getattr(record, "event", None)
        event = raw_event if raw_event is None or isinstance(raw_event, str) and raw_event in _EVENTS else "<omitted>"
        try:
            timestamp = datetime.fromtimestamp(record.created, timezone.utc).isoformat()
        except (OSError, OverflowError, TypeError, ValueError):
            timestamp = None
        levels = {logging.DEBUG: "DEBUG", logging.INFO: "INFO", logging.WARNING: "WARNING",
                  logging.ERROR: "ERROR", logging.CRITICAL: "CRITICAL"}
        canonical_name = record.name
        if logging_namespace._host_namespace != "trex":
            if record.name == logging_namespace._host_namespace:
                canonical_name = "trex"
            elif record.name.startswith(logging_namespace._host_namespace + "."):
                suffix = record.name[len(logging_namespace._host_namespace) + 1:]
                canonical_name = suffix if suffix == "trex" or suffix.startswith("trex.") else "trex." + suffix
        payload = {
            "timestamp_utc": timestamp,
            "invocation_id": _invocation(self.invocation_id),
            "process": _line(record.process),
            "level": levels.get(record.levelno, "OTHER") if isinstance(record.levelno, int) else "OTHER",
            "logger": record.name if canonical_name in _LOGGERS else "<omitted>",
            "event": event,
            "message": _message(record),
            "source": _source(record.pathname, record.lineno, record.funcName),
        }
        fields = {key: _field(key, value) for key, value in record.__dict__.items() if key in _METRIC_FIELDS}
        if (canonical_name == "trex" and event == "trex.batch_plan" and isinstance(record.msg, str)
                and isinstance(record.args, tuple) and record.msg in _BATCH_FIELDS):
            names = _BATCH_FIELDS[record.msg]
            values = record.args[1:]
            if len(values) == len(names) and all(
                isinstance(value, numbers.Integral) and not isinstance(value, bool) for value in values
            ):
                fields.update(zip(names, map(int, values), strict=True))
        if fields:
            payload["fields"] = fields
        if record.exc_info and record.exc_info[1] is not None:
            payload["exception"] = _exception_frames(record.exc_info[1])
        return json.dumps(payload, allow_nan=False, sort_keys=True)
