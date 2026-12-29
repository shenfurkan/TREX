"""Acceptance and routing policy for evidence escalation."""

from __future__ import annotations


import math
from typing import Any, List, Mapping, Optional, Tuple

import numpy as np

from trex.evidence.evidence_escalation_calls import _BLACKJAX_SAMPLER_NAME, _MAXIMUM_NESTED_LIKELIHOOD_CALLS
from trex.evidence.decision_residual import _failing_indices
from trex.evidence.mc_scenario import MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE
from trex.evidence.scenario_table import _period_weighted_evidences, prior_unsupported_scenarios
from trex.evidence.nested_controls import (
    NestedEvidenceUnavailableError,
    _STOP_REASON_EVIDENCE_TOLERANCE,
    _STOP_REASON_LIKELIHOOD_PLATEAU,
)
from trex.evidence.decision_residual import residual_could_flip_decision
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from functools import partial
import gc
from trex.foundation.errors import NumericalLikelihoodError
from trex.evidence.evidence_escalation_calls import _nested_call
from trex.runtime.hardware import resolve_n_jobs


# NUMERICAL_POLICY: the per-scenario log-evidence standard error the
# probability-ratio derivation in ``marginal_likelihoods`` holds to ten
# percent. It is the same 0.1-nat bar the effective-sample-size floor is
# derived from, applied to the ensemble of nested runs instead of to Kish ESS.
_MAXIMUM_ENSEMBLE_STANDARD_ERROR_NATS: float = 0.1

# NUMERICAL_POLICY: an ensemble that misses that bar is refined by importance
# sampling over its own pooled nested posteriors. The
# refinement must meet the same bar and the Monte Carlo effective-sample-size
# floor, and lie within this many combined standard errors of the ensemble
# mean -- the usual three-sigma consistency bound, so an ensemble whose runs
# never visited the refinement's evidence cannot be overruled by it.
_IMPORTANCE_AGREEMENT_SIGMA: float = 3.0

# NUMERICAL_POLICY: sub-floor scenarios this close to the best evidence [nats] get the
# MC-pilot stage. An ESS 1 Monte Carlo TP sat 42 nats under nested on the low-scatter control, so
# its small probability did not mean small mass. Twice that, rounded up; not a bound.
_STAGE_MARGIN_NATS: float = 100.0
# With at least this ESS the Monte Carlo fell at most 24 nats under the refinement in the recorded
# runs (up to 95 nats below ESS 1.5), and no scenario further than this margin below the best
# evidence ended within 39 nats of it.
_SAMPLED_STAGE_ESS: float = 3.0
_SAMPLED_STAGE_MARGIN_NATS: float = 40.0


def _ensemble_summary(values: List[float]) -> Tuple[float, float]:
    """Mean and standard error of independent nested log-evidence runs, in nats."""
    array = np.asarray(values, dtype=float)
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise NestedEvidenceUnavailableError("nested evidence ensemble is non-finite")
    if array.size == 1:
        return float(array[0]), float("nan")
    return float(np.mean(array)), float(np.std(array, ddof=1) / math.sqrt(array.size))


def _importance_refusal(refined: Any, ensemble_mean: float, ensemble_sem: float) -> Optional[str]:
    """Why an importance refinement cannot stand in for its nested ensemble, or ``None``.

    It must meet the same 0.1-nat bar and the Monte Carlo effective-sample-size
    floor the production estimator is held to, and agree with the ensemble it
    refines: a refinement far from every nested run means the proposal and the
    runs disagree about where the evidence is, which no error bar resolves.
    """
    if not (math.isfinite(refined.log_evidence) and math.isfinite(refined.log_evidence_error)):
        return "importance refinement returned a non-finite evidence or error"
    if not math.isfinite(refined.effective_sample_size) or refined.effective_sample_size < MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE:
        return "importance refinement effective sample size {0:.4g} is below the {1:g} floor".format(
            refined.effective_sample_size, MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE
        )
    if refined.log_evidence_error < 0 or refined.log_evidence_error > _MAXIMUM_ENSEMBLE_STANDARD_ERROR_NATS:
        return "importance refinement standard error {0:.3g} nat exceeds the {1:g}-nat bar".format(
            refined.log_evidence_error, _MAXIMUM_ENSEMBLE_STANDARD_ERROR_NATS
        )
    tolerance = _IMPORTANCE_AGREEMENT_SIGMA * math.hypot(refined.log_evidence_error, ensemble_sem)
    if not abs(refined.log_evidence - ensemble_mean) <= tolerance:
        return (
            "importance refinement {0:.4f} disagrees with the nested ensemble mean {1:.4f} "
            "beyond {2:g} combined standard errors".format(
                refined.log_evidence, ensemble_mean, _IMPORTANCE_AGREEMENT_SIGMA
            )
        )
    return None


def _mc_importance_refusal(refined: Any, log_evidence: float, mc_log_evidence: float, mc_ess: float) -> Optional[str]:
    """Registered ESS and error bars, then a one-sided check against the independent first stage.

    ESS and error see only the mass the kernels cover, so a pilot that missed a mode passes
    both, and then sits below Monte Carlo. A sub-floor Monte Carlo estimate can also
    err low, so agreement with it does not prove coverage.
    Its relative error is approximated by 1/sqrt(ESS) for Kish ESS, never below the plug-in error.
    """
    if not (math.isfinite(refined.log_evidence) and math.isfinite(refined.log_evidence_error)):
        return "MC-pilot importance returned non-finite evidence or error"
    if not math.isfinite(refined.effective_sample_size) or refined.effective_sample_size < MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE:
        return "MC-pilot importance effective sample size is below the registered floor"
    if refined.log_evidence_error < 0 or refined.log_evidence_error > _MAXIMUM_ENSEMBLE_STANDARD_ERROR_NATS:
        return "MC-pilot importance standard error exceeds the registered bar"
    mc_error = 1.0 / math.sqrt(mc_ess) if math.isfinite(mc_ess) and mc_ess > 0.0 else math.inf
    tolerance = _IMPORTANCE_AGREEMENT_SIGMA * math.hypot(refined.log_evidence_error, mc_error)
    if mc_log_evidence - log_evidence > tolerance:
        return "MC-pilot importance {0:.4f} sits below Monte Carlo {1:.4f} beyond {2:g} combined standard errors".format(
            log_evidence, mc_log_evidence, _IMPORTANCE_AGREEMENT_SIGMA)
    return None


def _format_nats(value: float) -> str:
    """A log-evidence ratio in nats for a failure message, or its absence."""
    return "{0:.3g}".format(value) if math.isfinite(value) else "unmeasured"


def _scenario_record(
    *, name: str, index: int, plan: Mapping[str, Any], support_state: Mapping[int, Any],
    acceptance: str, first: Any, refined: Any, nested_runs: List[Any], evidence_values: List[float],
    single_run_probability_bound: float, ensemble_sem: float, mean_evidence: float,
    first_cap: int, calibrated: Optional[bool], seeds: List[int], wall_seconds: float,
    stellar_light_configuration: Optional[dict],
) -> dict:
    """Build the committed per-scenario provenance record for one acceptance."""
    total_calls = sum(int(run.n_likelihood_calls) for run in nested_runs)
    total_monitored = sum(int(run.monitored_likelihood_calls) for run in nested_runs)
    if refined is not None:
        total_calls += int(refined.n_likelihood_calls)
        total_monitored += int(refined.n_likelihood_calls)
    total_iterations = sum(int(run.n_iterations) for run in nested_runs)
    return {
        **({"stellar_light": stellar_light_configuration}
           if stellar_light_configuration is not None else {}),
        "scenario": name,
        "index": index,
        "kind": plan["kind"],
        "use_2xP": bool(plan["use_2xP"]),
        "proposal_support": (
            dict(support_state[index])
            if isinstance(support_state.get(index), Mapping)
            else None
        ),
        "estimator": "nested-sampling" if refined is None else refined.estimator,
        "acceptance": acceptance,
        "log_evidence": float(
            refined.log_evidence
            if refined is not None
            else mean_evidence if acceptance == "ensemble" else first.log_evidence
        ),
        "importance_sampling": (
            None
            if refined is None
            else {
                "log_evidence": float(refined.log_evidence),
                "log_evidence_error_nats": float(refined.log_evidence_error),
                "n_draws": int(refined.n_draws),
                "n_likelihood_calls": int(refined.n_likelihood_calls),
                "effective_sample_size": float(refined.effective_sample_size),
                "maximum_weight_share": float(refined.maximum_weight_share),
                "n_centres": int(refined.n_centres),
                "defensive_fraction": float(refined.defensive_fraction),
                "random_seed": int(refined.random_seed),
                "execution_provenance": getattr(refined, "execution_provenance", None),
                "agreement_standard_errors": _IMPORTANCE_AGREEMENT_SIGMA,
            }
        ),
        "log_evidence_values": [float(value) for value in evidence_values],
        "ensemble_standard_error_nats": (
            None if not math.isfinite(ensemble_sem) else float(ensemble_sem)
        ),
        "substituted_probability": None,
        "single_run_probability_upper_bound": (
            single_run_probability_bound
            if acceptance == "single-run-below-bound"
            else None
        ),
        "seeds": [int(value) for value in seeds],
        "n_live_points": int(first.n_live_points),
        "max_likelihood_calls": first_cap,
        # None marks a non-BlackJAX estimator; this marker describes that route.
        "calibrated_configuration": calibrated,
        "n_likelihood_calls": total_calls,
        "n_iterations": total_iterations,
        "sampler": first.sampler,
        "sampler_version": first.sampler_version,
        "reported_log_evidence_error_nats": float(
            refined.log_evidence_error if refined is not None
            else ensemble_sem if acceptance == "ensemble" else first.log_evidence_error),
        "runs": [
            {
                "random_seed": int(run.random_seed),
                "log_evidence": float(run.log_evidence),
                "reported_log_evidence_error_nats": float(run.log_evidence_error),
                "n_live_points": int(run.n_live_points),
                "n_likelihood_calls": int(run.n_likelihood_calls),
                "n_iterations": int(run.n_iterations),
                "sampler": run.sampler,
                "sampler_version": run.sampler_version,
                "stopped_short": bool(run.stopped_short),
                "monitored_likelihood_calls": int(run.monitored_likelihood_calls),
                "budget_exhausted": bool(run.budget_exhausted),
                "stopped_on_evidence_tolerance": bool(
                    run.stopped_on_evidence_tolerance
                ),
                "stop_reason": str(run.stop_reason),
                "base_run_delta_logz": (
                    float(run.base_run_delta_logz)
                    if math.isfinite(run.base_run_delta_logz)
                    else None
                ),
            }
            for run in nested_runs
        ],
        "total_n_likelihood_calls": total_calls,
        "total_monitored_likelihood_calls": total_monitored,
        "total_n_iterations": total_iterations,
        "wall_seconds": wall_seconds,
    }


def _nested_likelihood_call_cap(run: Any) -> int:
    """The run's own likelihood ceiling, or the dynesty-era default.

    Only the BlackJAX result records ``max_likelihood_calls``; a dynesty record
    without it keeps the shared 2,000,000-call limit unchanged.
    """
    cap = getattr(run, "max_likelihood_calls", None)
    return _MAXIMUM_NESTED_LIKELIHOOD_CALLS if cap is None else int(cap)


def _is_unresolved_nested_run(run: Any) -> bool:
    """Whether a nested result's recorded provenance says it did not integrate.

    Only evidence-tolerance and likelihood-plateau stops certify completion.
    Missing or unknown stop provenance cannot establish a completed integral.
    """
    return bool(
        run.stopped_short
        or run.budget_exhausted
        or str(run.stop_reason) not in (_STOP_REASON_EVIDENCE_TOLERANCE, _STOP_REASON_LIKELIHOOD_PLATEAU)
        or int(run.n_likelihood_calls) >= _nested_likelihood_call_cap(run)
    )


def _blackjax_accepts_stated_error(run: Any) -> bool:
    """Whether a calibrated BlackJAX run states an error within the 0.1-nat bar."""
    if getattr(run, "sampler", None) != _BLACKJAX_SAMPLER_NAME:
        return False
    error = getattr(run, "log_evidence_error", float("nan"))
    if (isinstance(error, bool) or not isinstance(error, (int, float, np.floating))
            or not math.isfinite(float(error)) or float(error) < 0.0
            or float(error) > _MAXIMUM_ENSEMBLE_STANDARD_ERROR_NATS):
        return False
    return bool(getattr(run, "configuration_calibrated", False))


def evidence_needs_escalation(
    lnZ: np.ndarray, ess: Mapping[int, float], *, degenerate: bool, at_production_budget: bool,
    period_days: Optional[float] = None,
) -> bool:
    """Shared escalation trigger for the engine and checkpoint loader."""
    return degenerate or (at_production_budget and (
        residual_could_flip_decision(lnZ, ess, period_days=period_days)
        or bool(stage_scenarios(lnZ, ess, period_days=period_days))
    ))


def stage_scenarios(
    lnZ: np.ndarray, ess: Mapping[int, float], *, period_days: Optional[float] = None
) -> list:
    """Sub-floor scenarios close enough to the best evidence for their Monte Carlo error to matter."""
    values = _period_weighted_evidences(lnZ, period_days)
    unsupported = set(prior_unsupported_scenarios(period_days, len(values)))
    finite = values[np.isfinite(values)]
    failing = [index for index in _failing_indices(values, ess) if index not in unsupported]
    if finite.size == 0:
        return [index for index in failing if np.isneginf(values[index])]
    best = float(np.max(finite))
    return [index for index in failing
            if np.isneginf(values[index]) or values[index] >= best - (
                _SAMPLED_STAGE_MARGIN_NATS if ess[index] >= _SAMPLED_STAGE_ESS else _STAGE_MARGIN_NATS)]


def _record_numerical_failure(outcome, name, exc):
    """Record a scenario's failed supported evaluations, whichever error type carries them.

    Every failure leaves the scenario unmet and the run continuing, so each
    caller logs it at warning level with the ``trex.nested.failed`` event.
    """
    count = exc.count if isinstance(exc, NumericalLikelihoodError) else getattr(exc, "numerical_failure_count", 0)
    if count:
        outcome["numerical_failures"][name] = {"count": int(count), "reason": str(exc)}


def _record_unmet(outcome, name, reason):
    outcome["unmet_scenarios"].append(name)
    outcome["unmet_reasons"][name] = reason
    if outcome["unmet_reason"] is None:
        outcome["unmet_reason"] = reason


def _ensemble_extra_runs(plan, call_inputs, extra_seeds, n_live_points):
    """Yield the additional ensemble runs in seed order, sharing workers when available."""
    workers = resolve_n_jobs(call_inputs.get("n_jobs"))
    if workers <= 1 or len(extra_seeds) <= 1:
        for seed in extra_seeds:
            yield _nested_call(plan, **call_inputs, random_seed=seed, n_live_points=n_live_points)
        return
    extra_inputs = {**call_inputs, "n_jobs": max(1, workers // len(extra_seeds))}
    with ThreadPoolExecutor(max_workers=len(extra_seeds)) as pool:
        futures = [
            pool.submit(copy_context().run, partial(
                _nested_call, plan, **extra_inputs, random_seed=seed, n_live_points=n_live_points,
            ))
            for seed in extra_seeds
        ]
        for future in futures:
            yield future.result()


def _release_card_memory() -> None:
    import jax

    gc.collect()
    jax.clear_caches()
    gc.collect()
