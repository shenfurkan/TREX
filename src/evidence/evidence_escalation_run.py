"""Execute nested evidence escalation for selected scenarios."""

from __future__ import annotations

from trex.runtime.logging import host_logger


from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from functools import partial
import gc
import math
import time as _time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
from trex.foundation.errors import NumericalLikelihoodError, TrexEvidenceUnavailableError
from trex.foundation.physical_constants import FRACTION_PER_PART_PER_MILLION
from trex.foundation._numerics import _normalize_probabilities
from trex.evidence._blackjax_types import BLACKJAX_CALIBRATED_LIVE_POINTS
from trex.evidence.diagnostics import RESIDUAL_UNDERESTIMATE_FACTOR
from trex.evidence.evidence_escalation_calls import (
    _BLACKJAX_SAMPLER_NAME,
    _DEFAULT_ESCALATION_WALL_SECONDS,
    _ENSEMBLE_RUNS,
    _MAXIMUM_ESCALATED_SCENARIOS_PER_RUN,
    _bounded_escalation,
    _escalation_runtime,
    _failing_indices,
    _importance_seed,
    _neighbor_plan_entry,
    _nested_call,
    _nested_dimensions,
    _population_blocks,
    _scenario_name,
    _scenario_seeds,
    _target_plan_entry,
    _blackjax_likelihood_call_cap,
    _blackjax_live_points,
    NestedEvidenceUnavailableError,
)
from trex.evidence.evidence_escalation_policy import (
    _MAXIMUM_ENSEMBLE_STANDARD_ERROR_NATS,
    _blackjax_accepts_stated_error,
    _ensemble_summary,
    _format_nats,
    _importance_refusal,
    _is_unresolved_nested_run,
    _nested_likelihood_call_cap,
    _scenario_record,
    residual_could_flip_decision,
    with_unresolved_estimates,
)
from trex.evidence.marginal_likelihoods import (
    MAXIMUM_UNCONVERGED_SCENARIO_PROBABILITY,
    _period_weighted_evidences,
    unconverged_probability_mass,
)
from trex.evidence.mc_target import N_TARGET_SCENARIOS
from trex.evidence.nested_checkpoint import NestedCheckpointPaused
from trex.evidence.nested_controls import (
    _DEFAULT_EVIDENCE_TOLERANCE,
    _accelerator_nested_estimator_available,
    _nested_estimator_requested,
    _selected_nested_estimator,
)
from trex.runtime.hardware import resolve_n_jobs
from trex.runtime.hardware_resources import is_memory_exhaustion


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


@_bounded_escalation
def run_nested_escalation(
    *,
    lnZ: np.ndarray,
    ess: Mapping[int, float],
    support_state: Mapping[int, Mapping[str, Any]],
    escalation_budget_floor: int,
    n_draws: int,
    random_seed: Optional[int],
    time: np.ndarray,
    flux: np.ndarray,
    sigma: "np.ndarray | float",
    period_days: float,
    depth_ppm: float,
    M_s_Msun: float,
    R_s_Rsun: float,
    u1: float,
    u2: float,
    exptime_days: float,
    bin_integration_days: float,
    target_aperture_flux_fraction: float,
    contrast_separations: Optional[np.ndarray],
    contrast_values: Optional[np.ndarray],
    plx: Optional[float],
    target_tess_mag: float,
    background_population: Optional[Mapping[str, np.ndarray]],
    background_area_sq_deg: Optional[float],
    nearby_stars: Optional[List[Mapping[str, Any]]],
    target_feh: Optional[float],
    resolution_limit_arcsec: Optional[float],
    nsamples: int,
    n_live_points: Optional[int] = None,
    n_jobs: Optional[int] = None,
    checkpoint_directory: Optional[Path] = None,
    wall_time_seconds: float = _DEFAULT_ESCALATION_WALL_SECONDS,
    deadline_monotonic: Optional[float] = None,
    target_teff_k: Optional[float] = None,
    baseline=None,
    stellar_light=None,
    joint_observations=None,
    target_distribution=None,
    unresolved_refinements: Optional[Mapping[int, float]] = None,
    folded: Optional[Mapping[str, Any]] = None,
) -> dict:
    """Re-integrate finite sub-floor scenarios with nested sampling.

    ``support_state`` records proposal-support diagnostics for this run.
    Eligibility depends on a sub-floor finite evidence and an available
    scenario integrator, never on this classification. Accepted records retain
    it as provenance without interpreting it as a zero-support certificate.
    Log evidences and errors are in nats; probabilities are dimensionless.
    This is integration-policy orchestration, not a new physical model.

    On an admitted accelerator, an unset ``TREX_NESTED_ESTIMATOR`` first runs
    the calibrated BlackJAX route; a resolved result whose stated uncertainty
    meets the 0.1-nat bar is accepted directly, otherwise dynesty runs with
    the configured workers. An explicit environment selection is honoured.

    ``unresolved_refinements`` maps a scenario index to the log evidence a refused
    importance refinement measured; the decision rule reads it beside ``lnZ``.

    ``n_live_points`` is an optional explicit live count; BlackJAX uses its
    calibrated 3,200 default when it is omitted and refuses a lower value.

    ``checkpoint_directory`` retains each seed's live sampler, completed result
    and refinement blocks. ``wall_time_seconds`` (capped at 540 minutes) and an
    optional earlier process-monotonic ``deadline_monotonic`` pause at a safe
    checkpoint boundary with ``NestedCheckpointPaused``. Repeating the same
    scientific call/directory restores it; neither limit changes the priors,
    support, evidence stopping rule or likelihood-evaluation budget. Per-attempt
    cost includes failed/paused work and survives the next process.
    An unresolved scenario retains its own reason while independent scenarios
    continue within the same cap and deadline. Any unresolved attempt still
    defers the combined result; later substitutions cannot erase it.

    Returns a mapping with the substituted evidence vector, the remaining
    Monte Carlo effective-sample-size mapping, per-scenario nested provenance
    records, and, when the waiver could not be brought within the allowance,
    the reason and the scenarios left unconverged. ``escalated`` is the list of
    substituted scenario indices; an empty list means the caller keeps the
    Monte Carlo evidence set unchanged.
    """
    outcome: dict = {
        "escalated": [],
        "lnZ": np.array(lnZ, dtype=float),
        "remaining_ess": dict(ess),
        "records": {},
        "unmet_reason": None,
        "unmet_scenarios": [],
        "unmet_reasons": {},
        "unsubstituted_reason": None,
        "unsubstituted_scenarios": [],
        "attempted_scenarios": [],
        "numerical_failures": {},
        "cap_binding": False,
        "seeds": [],
        "attempt_costs": _escalation_runtime.get()[2],
    }
    if int(n_draws) < int(escalation_budget_floor):
        outcome["unmet_reason"] = (
            "escalation requires the registered production draw budget of "
            "{0} draws".format(escalation_budget_floor)
        )
        return outcome

    failures = _failing_indices(lnZ, ess)
    if not failures:
        return outcome
    probs, _ = _normalize_probabilities(_period_weighted_evidences(lnZ, period_days))
    # Sub-floor mass above the allowance gates the run. Within it, a residual is still
    # re-integrated while its own estimate could flip C1/C2 under C5's registered factor.
    # Missing inputs or a failed attempt stay unmet even within that allowance.
    unresolved = dict(unresolved_refinements or {})
    could_flip = residual_could_flip_decision(lnZ, ess, period_days=period_days, unresolved=unresolved)
    gating = (
        unconverged_probability_mass(probs, ess, lnZ)
        > MAXIMUM_UNCONVERGED_SCENARIO_PROBABILITY
        or (any(np.isneginf(lnZ[index]) for index in failures)
             and could_flip)
    )
    if not gating and not could_flip:
        return outcome

    # Build the per-scenario plan, resolving populations and neighbor hosts
    # with the same population functions the Monte Carlo path uses.
    observed_depth_fraction = (folded or {}).get("host_depth_ppm", depth_ppm) * FRACTION_PER_PART_PER_MILLION
    blocks = _population_blocks(
        M_s_Msun=M_s_Msun,
        R_s_Rsun=R_s_Rsun,
        plx=plx,
        contrast_separations=contrast_separations,
        contrast_values=contrast_values,
        resolution_limit_arcsec=resolution_limit_arcsec,
        background_population=background_population,
        background_area_sq_deg=background_area_sq_deg,
        target_tess_mag=target_tess_mag,
        target_teff_k=target_teff_k,
        **({"stellar_light": stellar_light, "target_feh": target_feh} if stellar_light is not None else {}),
        **({"joint_observations": joint_observations} if joint_observations is not None else {}),
    )
    plans: Dict[int, dict] = {}
    for index in failures:
        if index < N_TARGET_SCENARIOS:
            plan = _target_plan_entry(
                index, **({"target_distribution": target_distribution} if target_distribution is not None else {}))
            if plan is None:
                continue
            plans[index] = plan
            continue
        plan = _neighbor_plan_entry(
            index, nearby_stars, target_feh, observed_depth_fraction, stellar_light,
            **({"joint_observations": joint_observations} if joint_observations is not None else {}),
        )
        if plan is not None:
            plans[index] = plan

    # Zero sampled weight is unbounded, so handle it before finite realized masses.
    # A failed attempt defers the combined result, not independent scenario work.
    rank, _ = _normalize_probabilities(
        _period_weighted_evidences(with_unresolved_estimates(lnZ, unresolved), period_days))
    ordered = sorted(failures, key=lambda index: (np.isneginf(lnZ[index]), float(rank[index])), reverse=True)
    if n_live_points is not None and _selected_nested_estimator() == "blackjax":
        _blackjax_live_points(n_live_points)
    seeds, recorded_seed = _scenario_seeds(random_seed, len(lnZ))
    outcome["seeds"] = seeds
    outcome["random_seed"] = recorded_seed
    substituted = np.array(lnZ, dtype=float)
    converged_reference = np.array(lnZ, dtype=float)
    converged_reference[failures] = float("-inf")
    remaining = dict(ess)
    call_inputs = dict(
        blocks=blocks, time=time, flux=flux, sigma=sigma, period_days=period_days,
        M_s_Msun=M_s_Msun, R_s_Rsun=R_s_Rsun, u1=u1, u2=u2, exptime_days=exptime_days,
        bin_integration_days=bin_integration_days, target_aperture_flux_fraction=target_aperture_flux_fraction,
        target_feh=target_feh, target_teff_k=target_teff_k, nsamples=nsamples, n_jobs=n_jobs,
        **({"baseline": baseline} if baseline is not None else {}),
        **({"stellar_light": stellar_light} if stellar_light is not None else {}),
        **({"joint_observations": joint_observations} if joint_observations is not None else {}),
        **({"folded": folded} if folded else {}),
    )
    requested_estimator = _nested_estimator_requested()
    auto_gpu = (requested_estimator is None and n_live_points is None
                and baseline is None and target_distribution is None
                and joint_observations is None
                and _accelerator_nested_estimator_available())
    fallback_estimator = "dynesty" if auto_gpu else None
    attempted = 0
    for index in ordered:
        plan = plans.get(index)
        name = _scenario_name(index)
        if plan is None:
            _record_unmet(outcome, name, "nested integration inputs are unavailable for {0}".format(name))
            continue
        if attempted >= _MAXIMUM_ESCALATED_SCENARIOS_PER_RUN:
            outcome["cap_binding"] = True
            reason = "per-run nested escalation cap of {0} scenarios reached".format(
                _MAXIMUM_ESCALATED_SCENARIOS_PER_RUN
            )
            if gating:
                _record_unmet(outcome, name, reason)
            else:
                # A capped, unattempted residual keeps the registered MC waiver, not a failed-integral label.
                outcome["unsubstituted_scenarios"].append(name)
                if outcome["unsubstituted_reason"] is None:
                    outcome["unsubstituted_reason"] = reason
            continue
        attempted += 1
        outcome["attempted_scenarios"].append(name)
        scenario_seed = seeds[index * _ENSEMBLE_RUNS]
        started = _time.monotonic()
        first = None
        if auto_gpu:
            on_card = partial(_nested_call, plan, **call_inputs, random_seed=scenario_seed,
                              n_live_points=n_live_points, estimator="blackjax", checkpoint_suffix="nested-gpu")
            try:
                try:
                    candidate = on_card()
                except Exception as exc:
                    if not is_memory_exhaustion(exc):
                        raise
                    candidate = None
                if candidate is None:
                    # The earlier stages' compiled kernels fill a small card; dynesty is far slower.
                    _release_card_memory()
                    candidate = on_card()
            except NestedCheckpointPaused:
                raise
            except (RuntimeError, MemoryError, ArithmeticError, np.linalg.LinAlgError, TrexEvidenceUnavailableError) as exc:
                host_logger("trex").warning(
                    "TREX GPU nested escalation of %s fell back to dynesty: %s: %s",
                    name, type(exc).__name__, exc,
                    extra={"event": "trex.nested.fallback", "scenario": name})
            else:
                if (not _is_unresolved_nested_run(candidate)
                        and math.isfinite(candidate.log_evidence)
                        and _blackjax_accepts_stated_error(candidate)):
                    first = candidate
            if first is None:
                host_logger("trex").warning("TREX nested %s continues on the processor", name,
                                            extra={"event": "trex.nested.processor", "scenario": name})
        if first is None:
            try:
                first = _nested_call(
                    plan, **call_inputs, random_seed=scenario_seed, n_live_points=n_live_points,
                    **({"estimator": fallback_estimator} if fallback_estimator else {}),
                )
            except NestedCheckpointPaused:
                raise
            except NumericalLikelihoodError as exc:
                _record_numerical_failure(outcome, name, exc)
                host_logger("trex").warning("TREX nested escalation of %s failed: %s: %s",
                                           name, type(exc).__name__, exc,
                                           extra={"event": "trex.nested.failed", "scenario": name})
                _record_unmet(outcome, name, "{0}: {1}".format(type(exc).__name__, exc))
                continue
            except NestedEvidenceUnavailableError as exc:
                _record_unmet(outcome, name, str(exc))
                continue
            except (RuntimeError, MemoryError, ArithmeticError, np.linalg.LinAlgError, TrexEvidenceUnavailableError) as exc:
                # An unavailable integrator defers this scenario; checkpoint and write errors must escape.
                _record_numerical_failure(outcome, name, exc)
                host_logger("trex").warning("TREX nested escalation of %s failed: %s: %s",
                                           name, type(exc).__name__, exc, exc_info=exc,
                                           extra={"event": "trex.nested.failed", "scenario": name})
                _record_unmet(outcome, name, "{0}: {1}".format(type(exc).__name__, exc))
                continue
        first_cap = _nested_likelihood_call_cap(first)
        if _is_unresolved_nested_run(first):
            if first.stopped_short or first.budget_exhausted or (
                first.n_likelihood_calls >= first_cap
            ):
                outcome["cap_binding"] = True
                reason = (
                    "{0} nested run reached its {1}-call ceiling before the "
                    "{2:g}-nat tolerance".format(
                        name,
                        first_cap,
                        _DEFAULT_EVIDENCE_TOLERANCE,
                    )
                )
            else:
                reason = (
                    "{0} nested run did not reach the {1:g}-nat evidence "
                    "tolerance (base-run remaining evidence {2} nat, stop "
                    "reason {3})".format(
                        name,
                        _DEFAULT_EVIDENCE_TOLERANCE,
                        _format_nats(first.base_run_delta_logz),
                        first.stop_reason,
                    )
                )
            _record_unmet(outcome, name, reason)
            continue

        if not all(
            math.isfinite(value)
            for value in (first.log_evidence, first.log_evidence_error, plan["log_prior"])
        ):
            _record_unmet(outcome, name,
                "{0} nested run returned non-finite evidence, error, or prior; "
                "this is not a zero-support certificate".format(name)
            )
            continue
        trial_log_evidence = first.log_evidence + float(plan["log_prior"])
        if not math.isfinite(trial_log_evidence):
            _record_unmet(outcome, name,
                "{0} nested evidence with its scenario prior is non-finite".format(name)
            )
            continue
        bound_vector = np.array(converged_reference, dtype=float)
        bound_vector[index] = trial_log_evidence
        bound_probs, bound_status = _normalize_probabilities(
            _period_weighted_evidences(bound_vector, period_days)
        )
        if bound_status != "ok" or not math.isfinite(float(bound_probs[index])):
            _record_unmet(outcome, name,
                "{0} nested probability bound has invalid normalization: {1}".format(
                    name, bound_status
                )
            )
            continue
        single_run_probability_bound = float(bound_probs[index])
        evidence_values = [first.log_evidence]
        nested_runs = [first]
        refined = None
        ensemble_sem = float("nan")
        mean_evidence = first.log_evidence
        acceptance = "single-run-below-bound"
        if _blackjax_accepts_stated_error(first):
            acceptance = "blackjax-stated-error"
        elif single_run_probability_bound * RESIDUAL_UNDERESTIMATE_FACTOR > MAXIMUM_UNCONVERGED_SCENARIO_PROBABILITY:
            # One run bounds the ratio only if its own evidence is right, so it stands
            # alone only where the registered underestimate would still not matter.
            acceptance = "ensemble"
            extra_seeds = [
                seeds[index * _ENSEMBLE_RUNS + extra] for extra in range(1, _ENSEMBLE_RUNS)
            ]
            try:
                for more in _ensemble_extra_runs(plan, call_inputs, extra_seeds, n_live_points):
                    more_cap = _nested_likelihood_call_cap(more)
                    if _is_unresolved_nested_run(more):
                        if more.stopped_short or more.budget_exhausted or (
                            more.n_likelihood_calls >= more_cap
                        ):
                            outcome["cap_binding"] = True
                            raise NestedEvidenceUnavailableError(
                                "{0} ensemble run was truncated by its "
                                "likelihood-call ceiling".format(name)
                            )
                        raise NestedEvidenceUnavailableError(
                            "{0} ensemble run did not reach the {1:g}-nat "
                            "evidence tolerance (stop reason {2})".format(
                                name,
                                _DEFAULT_EVIDENCE_TOLERANCE,
                                more.stop_reason,
                            )
                        )
                    if not all(
                        math.isfinite(value)
                        for value in (more.log_evidence, more.log_evidence_error)
                    ):
                        raise NestedEvidenceUnavailableError(
                            "{0} nested ensemble returned non-finite evidence or error; "
                            "this is not a zero-support certificate".format(name)
                        )
                    evidence_values.append(more.log_evidence)
                    nested_runs.append(more)
                mean_evidence, ensemble_sem = _ensemble_summary(evidence_values)
            except NestedCheckpointPaused:
                raise
            except (RuntimeError, MemoryError, ArithmeticError, np.linalg.LinAlgError, TrexEvidenceUnavailableError) as exc:
                # A failed seed invalidates the ensemble even when its first seed finished.
                _record_numerical_failure(outcome, name, exc)
                host_logger("trex").warning(
                    "nested ensemble for %s failed", name, exc_info=exc,
                    extra={"event": "trex.nested.failed", "scenario": name},
                )
                _record_unmet(outcome, name, "{0}: {1}".format(type(exc).__name__, exc))
                continue
            if not math.isfinite(ensemble_sem) or (
                ensemble_sem > _MAXIMUM_ENSEMBLE_STANDARD_ERROR_NATS
            ):
                failure = (
                    "{0} nested ensemble standard error {1:.3g} nat exceeds the "
                    "{2:g}-nat bar".format(
                        name,
                        ensemble_sem,
                        _MAXIMUM_ENSEMBLE_STANDARD_ERROR_NATS,
                    )
                )
                posteriors = [
                    (run.posterior_unit_samples, run.posterior_weights) for run in nested_runs
                ]
                if any(u is None or w is None for u, w in posteriors):
                    _record_unmet(outcome, name,
                        failure + " and no nested posterior is available to refine it"
                    )
                    continue
                try:
                    refined = _nested_call(
                        plan, **call_inputs,
                        random_seed=_importance_seed(recorded_seed, len(lnZ), index),
                        importance_posterior=posteriors,
                    )
                except NestedCheckpointPaused:
                    raise
                except (RuntimeError, MemoryError, ArithmeticError, np.linalg.LinAlgError,
                        TrexEvidenceUnavailableError) as exc:
                    # A failed proposal or likelihood cannot replace the unresolved ensemble.
                    _record_numerical_failure(outcome, name, exc)
                    host_logger("trex").warning(
                        "TREX importance refinement of %s failed: %s: %s",
                        name, type(exc).__name__, exc, exc_info=exc,
                        extra={"event": "trex.nested.failed", "scenario": name},
                    )
                    _record_unmet(outcome, name, "{0}; importance refinement failed: {1}: {2}".format(
                        failure, type(exc).__name__, exc
                    ))
                    continue
                refusal = _importance_refusal(refined, mean_evidence, ensemble_sem)
                if refusal is not None:
                    _record_unmet(outcome, name, "{0}; {1}".format(failure, refusal))
                    continue
                acceptance = "importance-refined"
            trial_log_evidence = (
                refined.log_evidence if refined is not None else mean_evidence
            ) + float(plan["log_prior"])
            if not math.isfinite(trial_log_evidence):
                _record_unmet(outcome, name,
                    "{0} nested ensemble evidence with its scenario prior is non-finite".format(
                        name
                    )
                )
                continue

        # Commit the substitution only after every acceptance check succeeds.
        # Rejected trials never modify the evidence vector or its MC ESS entry.
        substituted[index] = trial_log_evidence
        remaining.pop(index, None)
        outcome["escalated"].append(index)
        calibrated = None
        if first.sampler == _BLACKJAX_SAMPLER_NAME:
            calibrated = getattr(first, "configuration_calibrated", None)
            if calibrated is None:
                calibrated = (
                    int(first.n_live_points) == int(BLACKJAX_CALIBRATED_LIVE_POINTS)
                    and first_cap == _blackjax_likelihood_call_cap(
                        int(first.n_live_points), _nested_dimensions(plan, blocks)
                    )
                )
            calibrated = bool(calibrated)
        selected_light = plan.get("stellar_light") or stellar_light
        outcome["records"][name] = _scenario_record(
            name=name, index=index, plan=plan, support_state=support_state,
            acceptance=acceptance, first=first, refined=refined, nested_runs=nested_runs,
            evidence_values=evidence_values,
            single_run_probability_bound=single_run_probability_bound,
            ensemble_sem=ensemble_sem, mean_evidence=mean_evidence, first_cap=first_cap,
            calibrated=calibrated,
            seeds=seeds[index * _ENSEMBLE_RUNS:index * _ENSEMBLE_RUNS + len(evidence_values)],
            wall_seconds=_time.monotonic() - started,
            stellar_light_configuration=(
                selected_light.model_configuration() if selected_light is not None else None),
        )
        post_probs, _ = _normalize_probabilities(_period_weighted_evidences(substituted, period_days))
        if unconverged_probability_mass(
            post_probs, remaining, substituted
        ) <= MAXIMUM_UNCONVERGED_SCENARIO_PROBABILITY:
            could_flip = residual_could_flip_decision(
                substituted, remaining, period_days=period_days,
                unresolved={key: value for key, value in unresolved.items() if key in remaining})
            if not could_flip and not outcome["unmet_scenarios"]:
                break

    final_probs, _ = _normalize_probabilities(_period_weighted_evidences(substituted, period_days))
    for record in outcome["records"].values():
        record["substituted_probability"] = float(final_probs[record["index"]])
    outcome["cumulative_wall_seconds"] = float(
        sum(float(cost.get("wall_seconds", 0.0)) for cost in outcome["attempt_costs"])
    )
    outcome["lnZ"] = substituted
    outcome["remaining_ess"] = remaining
    if unconverged_probability_mass(
        final_probs, remaining, substituted
    ) > MAXIMUM_UNCONVERGED_SCENARIO_PROBABILITY and outcome["unmet_reason"] is None:
        outcome["unmet_reason"] = (
            "the unconverged remainder still exceeds the {0:g} allowance "
            "after nested escalation".format(MAXIMUM_UNCONVERGED_SCENARIO_PROBABILITY)
        )
    return outcome
