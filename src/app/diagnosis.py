"""The failure record every TREX entry point attaches to a refused, deferred or failed run."""

from __future__ import annotations

from collections.abc import Mapping
from functools import wraps
import inspect
import logging
import time
from time import monotonic

from trex.foundation.errors import NumericalLikelihoodError, TrexEvidenceUnavailableError
from trex.runtime.logging import host_logger


# Failure stages name the boundary the engine refused at, not merely the run
# mode: pre-draw admission, a target API contract, or the evidence stage.
INPUT_ADMISSION = "input-admission"
TARGET_BINDING = "target-binding"


def failure_diagnosis(error, *, stage):
    """Separate missing inputs, convergence, numerical defects and checkpoint pauses.

    ``NumericalLikelihoodError`` is a demonstrated supported-likelihood failure.
    A recorded ``numerical_failures`` table takes precedence over the aggregate
    convergence gate in ``TrexEvidenceUnavailableError``: a deferred run with a
    recorded numerical defect is ``failed``, not merely under-sampled.
    """
    from trex.evidence.nested_checkpoint import NestedCheckpointPaused

    diagnostics = getattr(error, "diagnostics", None)
    diagnostics = diagnostics if isinstance(diagnostics, Mapping) else {}
    if isinstance(error, NestedCheckpointPaused):
        category, action = "paused", "Resume the retained checkpoint with the same inputs and budget."
    elif isinstance(error, NumericalLikelihoodError):
        category, action = "numerical-failure", "Repair the failed supported likelihood; retain every scenario."
    elif isinstance(error, TrexEvidenceUnavailableError):
        if diagnostics.get("numerical_failures"):
            category, action = (
                "numerical-failure",
                "Inspect the recorded scenario failures, repair the supported likelihood and retain every scenario.",
            )
        elif ("effective_sample_sizes" in diagnostics or "unconverged_probability_mass" in diagnostics
              or "unconverged_scenarios" in diagnostics):
            category, action = "convergence", "Inspect retained scenario convergence; do not lower the scientific budget."
        else:
            category, action = "missing-evidence", "Supply the recorded required evidence or supported model configuration."
    elif isinstance(error, (ValueError, TypeError, FileNotFoundError, NotImplementedError)):
        category, action = "invalid-input", "Correct the supplied inputs or unsupported option before retrying."
    else:
        category, action = "execution-error", "Inspect the original traceback and repair the failing production path."
    diagnosis = {"status": "deferred" if category in {"paused", "convergence", "missing-evidence"} else "failed",
                 "stage": stage, "category": category, "error_type": type(error).__name__,
                 "reason": str(error), "next_action": action}
    if category == "paused":
        phase = next((name for name in ("mc_importance", "nested_escalation")
                      if name in diagnostics), None)
        if phase is not None:
            diagnosis["phase"] = phase
    return diagnosis


def _log_input_report(report):
    """Log one read-only input check with its boundary and timing, never inputs."""
    host_logger("trex.doctor").log(
        logging.WARNING if report["status"] != "ready" else logging.INFO,
        "TREX input check: %s", report["status"],
        extra={"event": "trex.doctor.inputs", "status": report["status"],
               "category": report.get("category"), "stage": report.get("stage"),
               "next_action": report.get("next_action"), "wall_seconds": report["wall_seconds"]})
    return report


def failed_input_report(error, *, stage, started):
    """Build and log a writable, no-draw diagnosis at the failing boundary."""
    report = {"kind": "trex-input-health", "evidence_draws": 0,
              **failure_diagnosis(error, stage=getattr(error, "trex_boundary", stage)),
              "wall_seconds": monotonic() - started}
    if isinstance(error, TrexEvidenceUnavailableError):
        report["diagnostics"] = error.diagnostics
    return _log_input_report(report)


def record_engine_execution(operation):
    """Log the actual engine call and retain a diagnosis on its original exception."""
    signature = inspect.signature(operation)

    @wraps(operation)
    def run(*args, **kwargs):
        controls = signature.bind(*args, **kwargs)
        controls.apply_defaults()
        values = controls.arguments
        fields = {key: values[key] for key in ("n_draws", "nsamples", "n_jobs", "random_seed") if key in values}
        fields["stage"] = "resume" if values.get("escalation_state_in") is not None else "full"
        log = host_logger("trex.engine")
        started = time.monotonic()
        log.info("TREX calculation started", extra={"event": "trex.engine.start", **fields})
        try:
            result = operation(*args, **kwargs)
        except Exception as error:
            diagnosis = failure_diagnosis(
                error, stage=getattr(error, "trex_boundary", fields["stage"]))
            error.trex_diagnosis = diagnosis
            if isinstance(error, TrexEvidenceUnavailableError):
                error.diagnostics = {**error.diagnostics, "operational_diagnosis": dict(diagnosis)}
            stopped = {"event": "trex.engine.stopped", **fields,
                       "category": diagnosis["category"], "error_type": diagnosis["error_type"],
                       "next_action": diagnosis["next_action"],
                       "wall_seconds": time.monotonic() - started}
            if diagnosis.get("phase"):
                stopped["phase"] = diagnosis["phase"]
            elif diagnosis["stage"] != fields["stage"]:
                stopped["phase"] = diagnosis["stage"]
            log.log(logging.WARNING if diagnosis["status"] == "deferred" else logging.ERROR,
                    "TREX calculation stopped: %s", diagnosis["category"], exc_info=True,
                    extra=stopped)
            raise
        pending = values.get("escalation_state_out")
        # Logging must not fail a completed scientific result: a substituted
        # operation or result without engine attributes still finishes normally.
        status = getattr(result, "status", None)
        log.info("TREX calculation %s", "paused for handoff" if pending else "finished",
                 extra={"event": "trex.engine.finish", **fields,
                        "wall_seconds": time.monotonic() - started,
                        "status": "paused" if pending else status,
                        "FPP": None if pending else getattr(result, "fpp", None),
                        "NFPP": None if pending else getattr(result, "nfpp", None)})
        return result

    return run


def record_target_failure(operation):
    """Keep early API refusals as well as engine failures available to write_outputs."""
    @wraps(operation)
    def run(self, *args, **kwargs):
        try:
            return operation(self, *args, **kwargs)
        except Exception as error:
            attached = getattr(error, "trex_diagnosis", None)
            diagnosis = attached or failure_diagnosis(
                error, stage=getattr(error, "trex_boundary", "target-api"))
            record = self.failure_record or {"error_type": type(error).__name__, "reason": str(error)}
            self.failure_record = {**record, "operational_diagnosis": diagnosis}
            if attached is None:
                error.trex_diagnosis = diagnosis
                if isinstance(error, TrexEvidenceUnavailableError):
                    error.diagnostics = {**error.diagnostics, "operational_diagnosis": dict(diagnosis)}
                host_logger("trex.target").log(
                    logging.WARNING if diagnosis["status"] == "deferred" else logging.ERROR,
                    "TREX input refused: %s", diagnosis["category"], exc_info=True,
                    extra={"event": "trex.target.refused", "stage": diagnosis["stage"],
                           "category": diagnosis["category"], "error_type": diagnosis["error_type"],
                           "next_action": diagnosis["next_action"]})
            raise
    return run
