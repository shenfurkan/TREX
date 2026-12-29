"""Evaluate and marginalize TREX scenario evidence over a finite period measure.

The engine's fixed-period path evaluates every scenario once at one period.
This module evaluates the same hypotheses and resolved hosts at every period
in a :class:`~trex.evidence.period_posterior.PeriodMeasure`, then delegates the
prior-weighted integration to the marginalizer.  It owns no likelihood of its
own: every row comes from the real ``calc_target_evidences`` callable, with the
same draw budget, seed, scene and observations.  Per-period rows are retained
so a failed period is visible and cannot be dropped into a finite decision.

A period row is failed when a supported scenario is unavailable or raises a
numerical likelihood failure.  A structural zero is a scenario the producer
excluded for this period (the G21 prior is exactly zero, the host cannot reach
the observed depth, or the scenario prior is impossible); that is recorded as
zero support, not as a sampled zero or a numerical failure.  An evaluated
scenario below the registered effective-sample-size floor stays in the outcome
for the same aggregate gate the fixed-period path uses; the caller's final
normalization decides whether its realized mass could change the result.

Each retained row's ``lnZ`` is prior-free at that period.  The engine's
scenario fits carry the marginalized, prior-weighted evidence that formed the
scenario probability; a report must read the per-period table for the
prior-free rows and the marginalization record for the applied G21 prior.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional
from zipfile import BadZipFile

import numpy as np

from trex.evidence.scenario_table import (
    _SCENARIO_NAMES,
    N_NEIGHBOR_SCENARIOS,
    N_TARGET_SCENARIOS,
    scenario_period_log_priors,
)
from trex.evidence.period_posterior import (
    PeriodMeasure,
    compute_fpp_nfpp_period_marginal,
)
from trex.foundation.errors import NumericalLikelihoodError


PERIOD_EVIDENCE_METHOD = "per-period-engine-evidence-marginalization"
PERIOD_CURSOR_FILE = "period_evidence_cursor.npz"
# The cursor is boundary state, not evidence: it names the exact measure,
# scene identity, seed, draw budget and scenario layout that produced its rows.
_CURSOR_SCHEMA = "trex-period-evidence-cursor-v1"

# A structural zero is a producer exclusion, not a zero-weight sample.  These
# statuses are the engine's own words for an unavailable host and the G21
# period support; keeping the list here prevents a later status rename from
# silently reclassifying physical exclusion as an estimator failure.
_STRUCTURAL_STATUSES = frozenset({"prior-unsupported", "host-excluded", "not-evaluated"})


@dataclass
class PeriodEvidenceOutcome:
    """Retained result of one period-measure evaluation.

    ``lnZ`` is None when no complete set of usable rows exists; the record then
    carries the failed or incomplete rows.  ``effective_sample_sizes`` is the
    per-scenario minimum over evaluated periods, a conservative routing input
    for the same convergence gate, not a combined mixture ESS.
    """

    status: str
    lnZ: Optional[np.ndarray]
    effective_sample_sizes: dict
    scenario_fits: dict
    fpp: Optional[float]
    nfpp: Optional[float]
    probs: Optional[np.ndarray]
    record: dict
    wall_seconds: float
    failure_kind: Optional[str] = None


def _scenario_count(evidence_inputs: Mapping[str, Any]) -> int:
    neighbors = evidence_inputs.get("nearby_stars") or ()
    return N_TARGET_SCENARIOS + len(neighbors) * N_NEIGHBOR_SCENARIOS


def _scenario_name(index: int) -> str:
    return _SCENARIO_NAMES.get(index, "N{0}".format(index))


def _minimum_effective_sample_sizes(ess_rows) -> dict:
    """Return the smallest ESS observed for each scenario across usable rows.

    NaN or non-finite ESS remains non-finite so the aggregate gate sees it.  A
    scenario never evaluated has no entry; that is a structural exclusion, not
    zero convergence.
    """
    collected: dict = {}
    for row in ess_rows:
        for index, value in row.items():
            collected.setdefault(int(index), []).append(float(value))
    result = {}
    for index, values in collected.items():
        if any(not math.isfinite(value) for value in values):
            result[index] = float("nan")
        else:
            result[index] = float(min(values))
    return result


def _row_failure_reasons(lnZ, status, fits, ess, prior, count):
    """Return failure reasons, their kind, and the structural-zero mask.

    ``unavailable`` is missing required evidence; ``numerical`` is a supported
    likelihood failure; ``estimator`` is an evaluated scenario without its
    convergence record.  The engine routes the first to a deferral and the
    second to a failed run, matching the fixed-period failure vocabulary.
    """
    structural = np.zeros(count, dtype=bool)
    failures = []
    numerical_failures = {}
    unavailable = False
    numerical = bool(status == "unresolved-numerical")
    estimator = False
    if status == "unavailable":
        unavailable = True
        failures.append("row-status: unavailable")
    for index in range(count):
        fit = fits.get(index)
        if fit is None:
            estimator = True
            failures.append("{0}: missing scenario record".format(_scenario_name(index)))
            continue
        fit_status = fit.get("status")
        if fit_status in _STRUCTURAL_STATUSES:
            structural[index] = True
            continue
        if fit_status == "unavailable":
            unavailable = True
            failures.append("{0}: {1}".format(
                _scenario_name(index), fit.get("reason") or "scenario unavailable"))
            continue
        failed_count = int(fit.get("unresolved_numerical_failures", 0) or 0)
        if failed_count > 0:
            numerical = True
            numerical_failures[_scenario_name(index)] = failed_count
            failures.append("{0}: {1} numerical failures".format(
                _scenario_name(index), failed_count))
            continue
        if not math.isfinite(prior[index]):
            structural[index] = True
            continue
        if index not in ess:
            estimator = True
            failures.append("{0}: evaluated scenario has no effective-sample-size record".format(
                _scenario_name(index)))
    if numerical and not numerical_failures:
        numerical_failures["period-row"] = 1
    kind = "numerical" if numerical else "unavailable" if unavailable else "estimator" if estimator else None
    return failures, structural, kind, numerical_failures


def _progress_wrapper(callback, period, position, period_count):
    """Adapt the engine's scenario progress to the period row, keeping kwargs."""
    if callback is None:
        return None

    def report(step, done=None, total=None, **kwargs):
        callback(
            "P={0:g} d ({1}/{2}) {3}".format(period, position + 1, period_count, step),
            done=done, total=total, **kwargs)

    return report


def _portable(value):
    """Convert numpy containers and scalars to the JSON types the cursor stores."""
    if isinstance(value, Mapping):
        return {str(key): _portable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_portable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _portable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def _cursor_key(measure, n_draws, random_seed, input_identity, scenario_count):
    return {"schema": _CURSOR_SCHEMA, "measure": _portable(measure.record()),
            "n_draws": int(n_draws), "random_seed": int(random_seed),
            "scenario_count": int(scenario_count),
            "input_identity": None if input_identity is None else str(input_identity)}


def _save_cursor(path, key, rows):
    """Publish the completed-period cursor atomically; a kill leaves the prior rows."""
    from trex.evidence.nested_checkpoint import _save_archive

    _save_archive(Path(path), {**key, "rows": rows})


def _restore_cursor(path, key, periods, count):
    """Leading rows of this exact run: ``None`` for another run's cursor, ``ValueError`` for a damaged one."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as stored:
            payload = json.loads(str(stored["metadata"].item()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, BadZipFile) as exc:
        raise ValueError("period evidence cursor is corrupt or incomplete") from exc
    if not isinstance(payload, dict):
        raise ValueError("period evidence cursor is not an object")
    if {name: payload.get(name) for name in key} != key:
        # Rows produced by another measure, scene, seed or draw budget are not
        # boundary state of this run; a fresh evaluation replaces the cursor.
        return None
    rows = payload.get("rows")
    if not isinstance(rows, list) or len(rows) > periods.size:
        raise ValueError("period evidence cursor has an invalid completed-row count")
    restored = {"records": [], "fits": [], "ess": [], "evidence": [], "structural": [], "layout": None}
    for position, row in enumerate(rows):
        try:
            if (not isinstance(row, dict) or set(row) != {"record", "fits", "ess", "structural"}
                    or row["record"]["period_days"] != float(periods[position])
                    or row["record"]["status"] == "period-row-failed"):
                raise ValueError
            lnZ = np.asarray(row["record"]["lnZ"], dtype=float)
            mask = row["structural"]
            # np.asarray(..., bool) treats any non-empty string as True, so a
            # stored "false" would admit an unmarked -inf; require real JSON booleans.
            if not isinstance(mask, list) or any(not isinstance(value, bool) for value in mask):
                raise ValueError
            structural = np.asarray(mask, dtype=bool)
            ess = row["ess"]
            fits = [dict(item) for item in row["fits"]]
            # A structurally excluded scenario carries -inf evidence, not missing
            # data, and so does a sampled one that drew no hit, which its zero ESS
            # records: reject NaN/+inf and any other -inf.
            if (lnZ.shape != (count,) or structural.shape != (count,)
                    or np.isnan(lnZ).any() or np.isposinf(lnZ).any()
                    or any(not isinstance(ess, dict) or ess.get(str(index)) != 0
                           for index in np.flatnonzero(np.isneginf(lnZ) & ~structural))
                    or len(fits) != count or not isinstance(ess, dict)
                    or not isinstance(row["record"], dict)):
                raise ValueError
            ess_rows = {}
            for name, value in ess.items():
                index = int(name)
                if (str(index) != name or not 0 <= index < count
                        or isinstance(value, bool) or not math.isfinite(value) or value < 0.0):
                    raise ValueError
                ess_rows[index] = float(value)
            locations = {
                index: (fit.get("scenario"), fit.get("source_id"), fit.get("neighbor_index"))
                for index, fit in enumerate(fits)
            }
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "period evidence cursor row {0} is incomplete or malformed".format(position)) from exc
        if restored["layout"] is None:
            restored["layout"] = locations
        elif locations != restored["layout"]:
            raise ValueError("period evidence cursor rows disagree on the scenario/host layout")
        restored["records"].append(row["record"])
        restored["fits"].append({index: fit for index, fit in enumerate(fits)})
        restored["ess"].append(ess_rows)
        restored["evidence"].append(lnZ)
        restored["structural"].append(structural)
    return restored


def evaluate_period_measure(
    measure: PeriodMeasure,
    *,
    evidence_inputs: Mapping[str, Any],
    n_draws: int,
    random_seed: int,
    progress_callback: Optional[Callable] = None,
    evidence_calculator: Callable,
    target_source_id: Any,
    depth_sigma_ppm: Optional[float] = None,
    duration_days: Optional[float] = None,
    duration_sigma_days: Optional[float] = None,
    scenario_photometry: Optional[Mapping[str, Any]] = None,
    checkpoint_directory=None,
    input_identity: Optional[str] = None,
) -> PeriodEvidenceOutcome:
    """Evaluate every period hypothesis with the real scenario evidence call.

    ``evidence_inputs`` is the engine's admitted scientific input mapping; its
    ``period_days`` entry is replaced by each hypothesis.  The same
    ``random_seed`` is used for every row, so a one-period measure reproduces
    the fixed-period draws exactly and aliases differ only through the period.
    With ``checkpoint_directory``, each verified row is committed to an atomic
    cursor keyed to the versioned measure, scene identity, seed, draw budget
    and scenario layout; an interrupted run restores that leading prefix in
    measure order and keeps the same minimum-ESS gate and failure accounting.
    A cursor written by another measure, scene, seed or draw budget is not this
    run's boundary state and is replaced; a matching cursor that is corrupt is
    refused, never silently recomputed.
    """
    measure.validate(scenario_photometry=scenario_photometry)
    base_record = {
        "method": PERIOD_EVIDENCE_METHOD,
        "measure": measure.record(),
        "n_draws": int(n_draws),
        "random_seed": int(random_seed),
        "same_seed_across_periods": True,
    }
    started = time.monotonic()
    issue = measure.completeness_issue()
    if issue is not None:
        return PeriodEvidenceOutcome(
            status="incomplete-period-support",
            lnZ=None, effective_sample_sizes={}, scenario_fits={}, fpp=None, nfpp=None,
            probs=None,
            record={**base_record, "status": "incomplete-period-support", "reason": issue,
                    "per_period": []},
            wall_seconds=time.monotonic() - started,
        )

    periods = np.asarray(measure.periods_days, dtype=float)
    count = _scenario_count(evidence_inputs)
    cursor_path = (None if checkpoint_directory is None
                   else Path(checkpoint_directory) / PERIOD_CURSOR_FILE)
    cursor_key = (_cursor_key(measure, n_draws, random_seed, input_identity, count)
                  if cursor_path is not None else None)
    rows = []
    fit_rows = []
    ess_rows = []
    evidence_rows = []
    structural_rows = []
    layout = None
    resumed = 0
    if cursor_path is not None:
        restored = _restore_cursor(cursor_path, cursor_key, periods, count)
        if restored is not None:
            rows, fit_rows = restored["records"], restored["fits"]
            ess_rows, evidence_rows = restored["ess"], restored["evidence"]
            structural_rows, layout = restored["structural"], restored["layout"]
            resumed = len(rows)
        base_record["resumed_period_rows"] = resumed
    for position, period in enumerate(periods):
        if position < resumed:
            continue
        row_ess: dict = {}
        row_fits: dict = {}
        row_support: dict = {}
        row_fallback: dict = {}
        row_centres: dict = {}
        row_ldc: list = []
        kwargs = dict(evidence_inputs)
        kwargs.update(
            period_days=float(period),
            n_draws=int(n_draws),
            random_seed=int(random_seed),
            progress_callback=_progress_wrapper(
                progress_callback, float(period), position, periods.size),
            ess_out=row_ess,
            support_state_out=row_support,
            jax_fallback_out=row_fallback,
            representative_fit_out=row_fits,
            importance_centres_out=row_centres,
            target_source_id=target_source_id,
            ldc_provenance=row_ldc,
        )
        if depth_sigma_ppm is not None:
            kwargs["depth_sigma_ppm"] = depth_sigma_ppm
        if duration_days is not None:
            kwargs["duration_days"] = duration_days
        if duration_sigma_days is not None:
            kwargs["duration_sigma_days"] = duration_sigma_days
        try:
            row_lnZ, row_status = evidence_calculator(**kwargs)
        except NumericalLikelihoodError as error:
            rows.append({
                "period_days": float(period),
                "status": "unresolved-numerical",
                "error_type": type(error).__name__,
                "reason": str(error),
                "numerical_failures": {"supported-likelihood": int(error.count)},
            })
            return PeriodEvidenceOutcome(
                status="period-row-failed", lnZ=None, effective_sample_sizes={},
                scenario_fits={}, fpp=None, nfpp=None, probs=None,
                record={**base_record, "status": "period-row-failed", "per_period": rows,
                        "failed_period_days": float(period),
                        "numerical_failures": {"supported-likelihood": int(error.count)}},
                wall_seconds=time.monotonic() - started, failure_kind="numerical",
            )
        row_lnZ = np.asarray(row_lnZ, dtype=float)
        if row_lnZ.ndim != 1 or row_lnZ.size != count:
            raise ValueError(
                "period row at {0:g} d returned {1} scenario evidences; expected {2}".format(
                    period, row_lnZ.size, count))
        if np.isnan(row_lnZ).any() or np.isposinf(row_lnZ).any():
            raise ValueError("period row at {0:g} d returned a nonfinite scenario evidence".format(period))
        prior = scenario_period_log_priors(float(period), count)
        failed, structural, failure_kind, numerical_failures = _row_failure_reasons(
            row_lnZ, row_status, row_fits, row_ess, prior, count)
        current_layout = {
            index: (fit.get("scenario"), fit.get("source_id"), fit.get("neighbor_index"))
            for index, fit in row_fits.items()
        }
        if layout is None:
            layout = current_layout
        elif current_layout != layout:
            return PeriodEvidenceOutcome(
                status="period-row-failed", lnZ=None, effective_sample_sizes={},
                scenario_fits={}, fpp=None, nfpp=None, probs=None,
                record={**base_record, "status": "period-row-failed", "per_period": rows,
                        "failed_period_days": float(period),
                        "failure_kind": "alignment",
                        "reason": "scenario/host layout changed across period hypotheses"},
                wall_seconds=time.monotonic() - started, failure_kind="alignment",
            )
        row_record = {
            "period_days": float(period),
            "status": row_status,
            "lnZ": row_lnZ.tolist(),
            "effective_sample_sizes": {
                _scenario_name(index): float(value) for index, value in sorted(row_ess.items())},
            "scenario_status": {
                _scenario_name(index): {
                    key: fit[key] for key in ("status", "reason") if key in fit}
                for index, fit in sorted(row_fits.items())
                if fit.get("status") in _STRUCTURAL_STATUSES or fit.get("status") == "unavailable"
            },
            "structural_zero_scenarios": [
                _scenario_name(index) for index in np.flatnonzero(structural)],
            "jax_batch_fallbacks": {
                _scenario_name(index): dict(record) for index, record in sorted(row_fallback.items())},
            "ldc_events": row_ldc,
        }
        if failed:
            row_record["failed_scenarios"] = failed
            row_record["failure_kind"] = failure_kind
            rows.append(row_record)
            return PeriodEvidenceOutcome(
                status="period-row-failed", lnZ=None, effective_sample_sizes={},
                scenario_fits={}, fpp=None, nfpp=None, probs=None,
                record={**base_record, "status": "period-row-failed",
                        "per_period": rows,
                        "failed_period_days": float(period),
                        "failure_kind": failure_kind,
                        **({"numerical_failures": numerical_failures}
                           if numerical_failures else {})},
                wall_seconds=time.monotonic() - started, failure_kind=failure_kind,
            )
        rows.append(row_record)
        fit_rows.append(row_fits)
        ess_rows.append(row_ess)
        evidence_rows.append(row_lnZ)
        structural_rows.append(structural)
        if cursor_path is not None:
            _save_cursor(cursor_path, cursor_key, [
                {"record": rows[row_index],
                 "fits": [_portable(fit_rows[row_index].get(scenario)) for scenario in range(count)],
                 "ess": {str(scenario): float(value) for scenario, value in sorted(ess_rows[row_index].items())},
                 "structural": [bool(value) for value in structural_rows[row_index]]}
                for row_index in range(len(rows))
            ])

    matrix = np.vstack(evidence_rows)
    structural_matrix = np.vstack(structural_rows)
    # The same aggregate gate the fixed-period path uses, with the smallest
    # per-scenario ESS so a single unconverged row cannot hide behind a
    # converged one.  The mixture ESS itself is not claimed.
    ess = _minimum_effective_sample_sizes(ess_rows)
    fpp, nfpp, probs, status, marginal_record = compute_fpp_nfpp_period_marginal(
        matrix, periods, measure.log_weights, ess,
        require_normalized=True, structural_zero=structural_matrix)
    reference_position = next(
        (index for index, period in enumerate(periods)
         if float(period) == float(measure.reference_period_days)),
        int(np.argmax(measure.log_weights)),
    )
    reference_fits = dict(fit_rows[reference_position])
    record = {
        **base_record,
        **marginal_record,
        "status": status,
        "reference_period_days": float(periods[reference_position]),
        "effective_sample_sizes": {
            _scenario_name(index): float(value) for index, value in sorted(ess.items())},
        "per_period": rows,
        "marginalized_lnZ": marginal_record["marginalized_log_evidences"],
        "sampling_uncertainty": (
            "Per-scenario minimum per-period ESS is a convergence routing input, not "
            "a mixture standard error; the supplied period masses are treated as fixed "
            "and their uncertainty is not propagated."),
    }
    return PeriodEvidenceOutcome(
        status=status,
        lnZ=np.asarray(marginal_record["marginalized_log_evidences"], dtype=float),
        effective_sample_sizes=ess,
        scenario_fits=reference_fits,
        fpp=None if not math.isfinite(fpp) else float(fpp),
        nfpp=None if not math.isfinite(nfpp) else float(nfpp),
        probs=probs,
        record=record,
        wall_seconds=time.monotonic() - started,
    )
