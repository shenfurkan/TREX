"""Decision-tree diagnostics for the TREX statistical vetting engine.

Produces FPP/NFPP threshold-screen explanations from Monte Carlo evidence for
human review.

References
----------
* Giacalone et al. (2021), AJ 161, 24, DOI
  ``10.3847/1538-3881/abc6af``, Section 4.2.

``lnZ`` is dimensionless log evidence; FPP, NFPP, and scenario probabilities
are dimensionless.  ``TrexDiagnostic.value`` and ``threshold`` use the unit of
their named diagnostic (probability for FPP/NFPP).  Numerical anomalies and
all-``-inf`` scenarios are explicitly degenerate, never passes.  These
conditional probabilities lack empirical scene-model calibration.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

from trex.evidence.marginal_likelihoods import (
    MAXIMUM_UNCONVERGED_SCENARIO_PROBABILITY,
    MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE,
    N_NEIGHBOR_SCENARIOS,
    N_TARGET_SCENARIOS,
    _SCENARIO_NAMES,
    compute_fpp_nfpp,
    degenerate_evidence_scenarios,
    scenario_period_log_priors,
    unconverged_probability_mass,
)
from trex.evidence.scenario_table import SCENARIO_DTP, SCENARIO_PTP, SCENARIO_TP
from trex.evidence.decision_residual import (
    FPP_THRESHOLD,
    NFPP_THRESHOLD,
    RESIDUAL_UNDERESTIMATE_FACTOR as RESIDUAL_UNDERESTIMATE_FACTOR,
    residual_could_change_decision as residual_could_change_decision,
)
from trex.evidence.result import (
    TrexDiagnostic,
    TrexResult,
    PUBLIC_PROBABILITY_COLUMNS as PUBLIC_PROBABILITY_COLUMNS,
    ALIGNED_FIT_ARRAY_NAMES as ALIGNED_FIT_ARRAY_NAMES,
)
from trex.evidence.sampling_uncertainty import (
    _default_scenario_label,
    _fpp_nfpp_sampling_uncertainty,
    _scenario_log_evidence_errors,
)

# Residual variance above this multiple of the calibrated noise variance is stated
# explicitly: the winning explanation's own best draw contradicts the light curve.
WINNING_EXPLANATION_FIT_LIMIT: float = 2.0


# One-sided 95% limit on the count behind zero hits is -ln(0.05); each of the two proposal
# windows sends half of the draws over the whole prior, so a supported region of
# prior probability p is hit with probability at least p / 4 per draw.
_ZERO_HIT_SUPPORT_COUNT: float = 4.0 * -math.log(0.05)


def _unsampled_support(lnZ, scenario_fits, period_days) -> Optional[Dict[str, Any]]:
    """FPP and NFPP ranges when scenarios without a single hit hold as much as the draws allow.

    Every sampled orbit of such a scenario overlapped the star, or its host was
    left out because an orbit fits outside it with a tiny known probability. Its
    evidence is at most the prior probability of the missed support times the
    likelihood of the best model any scenario found. ``None`` without such scenarios.
    """
    fits = scenario_fits or {}
    peaks = [record["representative_draw"]["max_lnL"] for record in fits.values()
             if (record.get("representative_draw") or {}).get("max_lnL") is not None]
    values = np.array(lnZ, dtype=float)
    if period_days is not None:
        values = values + scenario_period_log_priors(period_days, values.size)
    support = {}
    for index, record in fits.items():
        if not np.isneginf(lnZ[index]):
            continue
        if record.get("status") == "no-finite-likelihood-draws" and record.get("n_draws"):
            support[index] = min(1.0, _ZERO_HIT_SUPPORT_COUNT / record["n_draws"])
        elif record.get("support_probability"):
            support[index] = float(record["support_probability"])
    if not support or not peaks or not np.isfinite(values).any():
        return None
    priors = np.zeros(values.size) if period_days is None else scenario_period_log_priors(period_days, values.size)
    limits = {index: max(peaks) + math.log(probability) + priors[index] for index, probability in support.items()}
    scale = max(float(np.max(values)), *limits.values())
    weights = np.exp(values - scale)
    total = float(weights.sum())

    def bounds(member):
        inside = float(sum(weights[index] for index in range(values.size) if member(index)))
        more, less = (sum(math.exp(limit - scale) for index, limit in limits.items() if member(index) is wanted)
                      for wanted in (True, False))
        low = inside / (total + less) if total + less > 0.0 else 0.0
        return [low, (inside + more) / (total + more) if total + more > 0.0 else 1.0]

    planets = (SCENARIO_TP, SCENARIO_PTP, SCENARIO_DTP)
    return {
        "scenarios": {_SCENARIO_NAMES.get(index, f"N{index}"): support[index] for index in sorted(support)},
        "fpp_range": bounds(lambda index: index not in planets),
        "nfpp_range": bounds(lambda index: index >= N_TARGET_SCENARIOS),
        "method": "95% limit on the missed prior support times the best likelihood found",
    }


def generate_diagnostics(
    lnZ: np.ndarray,
    verbose: bool = False,
    effective_sample_sizes: Optional[Mapping[int, float]] = None,
    nested_provenance: Optional[Mapping[str, Mapping[str, Any]]] = None,
    scenario_fits: Optional[Mapping[int, Mapping[str, Any]]] = None,
    importance_provenance: Optional[Mapping[str, Mapping[str, Any]]] = None,
    *,
    period_days: Optional[float] = None,
    shared_period_draws: bool = False,
    n_observations: Optional[int] = None,
) -> TrexResult:
    """Generate diagnostic interpretations from scenario log-evidences.

    Args:
        lnZ: Log-evidence array per scenario. These are prior-free stored
            evidences; ``period_days`` is applied here, once, at normalization.
        verbose: Include per-scenario probability breakdown.
        effective_sample_sizes: Optional per-scenario Kish effective sample
            sizes from ``calc_target_evidences``. Supplying them lets a
            single-draw-dominated evidence set be reported as degenerate
            instead of being normalized into an FPP.
        nested_provenance: Optional per-scenario nested-sampling records for
            scenarios whose Monte Carlo evidence was re-integrated by the
            nested estimator (``evidence_escalation``). They are retained on
            the result so the report can disclose which estimator produced
            each substituted probability.
        scenario_fits: Retained per-scenario input/numerical status and actual
            Monte Carlo representative draws, indexed like ``lnZ``.
        importance_provenance: Accepted MC-pilot importance substitution records.
            Keys must not overlap ``nested_provenance``: one scenario has one
            final estimator.
        period_days: Optional observed transit period [days].  When supplied,
            the G21 Sect. 2.4.1 scenario prior is applied to every scenario
            before its probability is formed and the per-scenario factor is
            retained.  A resumed or escalated call passes the same prior-free
            evidences, so the factor is never applied twice.
        shared_period_draws: The log-evidences combine multiple period rows
            that reuse the same random draws. Their ESS values can route
            convergence, but do not estimate the mixture's sampling error.

    Returns:
        TrexResult with diagnostics and FPP/NFPP.
    """
    result = TrexResult()
    log_priors = (
        scenario_period_log_priors(period_days, len(lnZ))
        if period_days is not None
        else None
    )
    fpp, nfpp, probs, norm_status = compute_fpp_nfpp(
        lnZ, effective_sample_sizes, period_days=period_days, nested_provenance=nested_provenance
    )
    unavailable = [
        str(record.get("diagnostic_key", _SCENARIO_NAMES.get(index, f"N{index}")))
        for index, record in (scenario_fits or {}).items()
        if record.get("status") == "unavailable"
    ]
    numerical = {
        str(record.get("diagnostic_key", _SCENARIO_NAMES.get(index, f"N{index}"))): int(record.get("unresolved_numerical_failures", 0))
        for index, record in (scenario_fits or {}).items()
        if record.get("unresolved_numerical_failures", 0)
    }
    if (unavailable or numerical) and norm_status in ("ok", "all_neginf"):
        fpp, nfpp, norm_status = float("nan"), float("nan"), "degenerate_evidence"
    if unavailable or numerical:
        probs = None
    result.fpp = fpp if np.isfinite(fpp) else None
    result.nfpp = nfpp if np.isfinite(nfpp) else None
    result.probs = probs
    result.status = norm_status
    if probs is not None and norm_status == "ok" and not shared_period_draws:
        result.sampling_uncertainty = _fpp_nfpp_sampling_uncertainty(
            np.asarray(lnZ, dtype=float),
            probs,
            _scenario_log_evidence_errors(
                len(lnZ), effective_sample_sizes, nested_provenance, importance_provenance, scenario_fits),
        )
    else:
        if norm_status != "ok":
            reason = "degenerate-evidence-set"
        elif probs is None:
            reason = "no-normalized-probabilities"
        else:
            reason = "shared-period-draws"
        result.sampling_uncertainty = {
            "status": "unavailable",
            "reason": reason,
            "method": "delta-method-independent-scenario-log-evidence-errors",
            "error_unit": "nats",
            "population_spread_included": False,
            "missed_support_included": False,
            "limitations": (
                "Period rows share random draws and their covariance is not estimated. "
                "The minimum per-period ESS cannot quantify the mixture's sampling error."
                if shared_period_draws else
                "Draw-level delta-method error only; population/model spread and "
                "unsampled high-likelihood support are not bounded, and it is not "
                "a claim calibration."
            ),
            "scenarios_without_log_evidence_error": [],
        }
    if log_priors is not None:
        result.period_prior_period_days = float(period_days)
        result.period_log_priors = {
            _SCENARIO_NAMES.get(index, "N{0}".format(index)): float(value)
            for index, value in enumerate(log_priors)
        }
    if effective_sample_sizes is not None:
        result.effective_sample_sizes = {
            _SCENARIO_NAMES.get(index, "N{0}".format(index)): float(value)
            for index, value in effective_sample_sizes.items()
        }
    if nested_provenance:
        result.supplemental_nested_evidence = {
            str(name): dict(record) for name, record in nested_provenance.items()
        }
    if importance_provenance:
        if result.supplemental_nested_evidence.keys() & importance_provenance.keys():
            raise ValueError("a scenario cannot have both nested and MC-pilot importance substitutions")
        result.supplemental_nested_evidence.update({
            str(name): dict(record) for name, record in importance_provenance.items()
        })
    if scenario_fits:
        ordered_fits: List[Dict[str, Any]] = []
        for index in range(len(lnZ)):
            diagnostic_key = _SCENARIO_NAMES.get(index, "N{0}".format(index))
            raw = scenario_fits.get(index)
            if raw is None:
                entry: Dict[str, Any] = {
                    "scenario_index": index,
                    "scenario": _default_scenario_label(index),
                    "diagnostic_key": diagnostic_key,
                    "source_id": None,
                    "neighbor_index": None if index < N_TARGET_SCENARIOS else (index - N_TARGET_SCENARIOS) // N_NEIGHBOR_SCENARIOS,
                    "status": "record-unavailable",
                    "reason": "scenario fit record was not supplied",
                    "origin": None,
                    "evidence_origin": "unknown",
                    "has_representative_draw": False,
                    "representative_draw": None,
                    "star_num": 1,
                    "P_orb": float("nan"),
                    "mc_ln_evidence": float(lnZ[index]),
                    "ln_evidence": float(lnZ[index]),
                }
            else:
                entry = dict(raw)
                if entry.get("representative_draw") is not None:
                    entry["representative_draw"] = dict(entry["representative_draw"])
                entry["ln_evidence"] = float(lnZ[index])
            if nested_provenance and diagnostic_key in nested_provenance:
                entry["evidence_origin"] = "nested-escalation"
            elif importance_provenance and diagnostic_key in importance_provenance:
                entry["evidence_origin"] = "mc-pilot-defensive-importance"
            if log_priors is not None and index < log_priors.size:
                entry["period_log_prior"] = float(log_priors[index])
                entry["period_prior"] = float(math.exp(log_priors[index]))
            entry["prob"] = (
                float(probs[index])
                if probs is not None and index < len(probs) and norm_status == "ok"
                else float("nan")
            )
            ordered_fits.append(entry)
        result.scenario_fits = ordered_fits

    diags: List[TrexDiagnostic] = []

    if unavailable:
        result.degenerate = True
        diags.append(TrexDiagnostic(
            name="scenario-input-unavailable", status="fail",
            message="Required scenario inputs are unavailable, not zero support: " + ", ".join(unavailable),
        ))
    if numerical:
        result.degenerate = True
        diags.append(TrexDiagnostic(
            name="scenario-numerical-failure", status="fail",
            message="Supported likelihood evaluations failed numerically: "
                    + ", ".join(f"{name}={count}" for name, count in numerical.items()),
        ))

    uncertainty = result.sampling_uncertainty
    if uncertainty.get("status") == "available":
        correlation = uncertainty.get("fpp_nfpp_correlation")
        relation = (
            "" if correlation is None
            else ", correlation {0:.3g}".format(correlation)
        )
        diags.append(TrexDiagnostic(
            name="fpp-nfpp-sampling-uncertainty", status="info",
            message=(
                "Joint draw-level sampling standard error: SE(FPP) = {0:.3g}, "
                "SE(NFPP) = {1:.3g}, covariance {2:.3g}{3}. It propagates each "
                "scenario's own evidence error through the normalized probabilities; "
                "population/model spread and empirical calibration are not included."
            ).format(
                uncertainty["fpp_standard_error"], uncertainty["nfpp_standard_error"],
                uncertainty["fpp_nfpp_covariance"], relation,
            ),
            value=uncertainty["fpp_standard_error"],
        ))
    else:
        missing = uncertainty.get("scenarios_without_log_evidence_error") or []
        diags.append(TrexDiagnostic(
            name="fpp-nfpp-sampling-uncertainty", status="info",
            message=(
                "Joint FPP/NFPP sampling uncertainty unavailable ({0}){1}. "
                "No zero error is substituted and the affected probabilities "
                "carry no sampling-error estimate."
            ).format(
                uncertainty.get("reason", "not computed"),
                "" if not missing else "; missing per-scenario errors: " + ", ".join(missing),
            ),
        ))

    if effective_sample_sizes is not None:
        failures = degenerate_evidence_scenarios(lnZ, effective_sample_sizes)
        if failures:
            worst = sorted(failures.items(), key=lambda item: item[1])
            listed = ", ".join("{0}={1:.3g}".format(name, ess) for name, ess in worst[:5])
            mass = (
                unconverged_probability_mass(probs, effective_sample_sizes, lnZ)
                if probs is not None and len(probs)
                else 0.0
            )
            if norm_status == "degenerate_evidence":
                result.degenerate = True
                zero_names = [
                    _SCENARIO_NAMES.get(index, "N{0}".format(index))
                    for index in effective_sample_sizes
                    if 0 <= index < len(lnZ) and np.isneginf(lnZ[index])
                ]
                diags.append(TrexDiagnostic(
                    name="evidence-effective-sample-size", status="fail",
                    message=(
                        "{0} of {1} evaluated scenarios did not integrate to the "
                        "registered floor of {2:g} effective draws, and they hold "
                        "{3:.3g} of the realized normalized probability (allowance {4:g}). "
                        "Zero finite sampled weight is unbounded, not certified zero: {6}. "
                        "The smallest ESS values are {5}; no FPP is derived.".format(
                            len(failures), len(effective_sample_sizes),
                            MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE, mass,
                            MAXIMUM_UNCONVERGED_SCENARIO_PROBABILITY, listed,
                            ", ".join(zero_names) or "none",
                        )
                    ),
                    value=mass,
                    threshold=MAXIMUM_UNCONVERGED_SCENARIO_PROBABILITY,
                ))
            else:
                # Retain the heuristic and its limitation; small realized mass is not an error bound.
                diags.append(TrexDiagnostic(
                    name="evidence-effective-sample-size", status="info",
                    message=(
                        "{0} of {1} evaluated scenarios stayed below the {2:g}-draw "
                        "floor with estimated normalized mass {3:.3g}, within the "
                        "{4:g} routing allowance. This realized mass is not an "
                        "evidence-error bound and does not establish C5 convergence; "
                        "missed support can change FPP. The smallest are {5}.".format(
                            len(failures), len(effective_sample_sizes),
                            MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE, mass,
                            MAXIMUM_UNCONVERGED_SCENARIO_PROBABILITY, listed,
                        )
                    ),
                    value=mass,
                    threshold=MAXIMUM_UNCONVERGED_SCENARIO_PROBABILITY,
                ))

    unsampled = _unsampled_support(lnZ, scenario_fits, period_days) if norm_status == "ok" else None
    if unsampled is not None:
        result.sampling_uncertainty["unsampled_support"] = unsampled
        fpp_low, fpp_high = unsampled["fpp_range"]
        nfpp_low, nfpp_high = unsampled["nfpp_range"]
        change = max(fpp_high - fpp_low, nfpp_high - nfpp_low)
        diags.append(TrexDiagnostic(
            name="unsampled-support",
            status="info" if change <= MAXIMUM_UNCONVERGED_SCENARIO_PROBABILITY else "warn",
            message=(
                "No draw of {0} gave a possible orbit. With the most weight they could still hold, "
                "FPP lies in [{1:.3g}, {2:.3g}] and NFPP in [{3:.3g}, {4:.3g}].".format(
                    ", ".join(unsampled["scenarios"]), fpp_low, fpp_high, nfpp_low, nfpp_high)
            ),
            value=change, threshold=MAXIMUM_UNCONVERGED_SCENARIO_PROBABILITY,
        ))

    if importance_provenance:
        diags.append(TrexDiagnostic(
            name="mc-pilot-importance-substitution", status="info",
            message="MC-pilot defensive importance substituted: " + ", ".join(sorted(importance_provenance)),
        ))

    if nested_provenance:
        names = ", ".join(sorted(nested_provenance))
        substituted_mass = float(
            np.sum(
                [
                    float(record.get("substituted_probability", 0.0))
                    for record in nested_provenance.values()
                ]
            )
        )
        diags.append(TrexDiagnostic(
            name="evidence-estimator-substitution", status="info",
            message=(
                "{0} boundary-supported scenario(s) were re-integrated by nested "
                "sampling (importance-refined where the ensemble missed the "
                "0.1-nat bar) because their Monte Carlo evidence was a single-draw "
                "statistic: {1}. Their substituted probabilities total {2:.3g}; "
                "the per-scenario nested records are retained in the report.".format(
                    len(nested_provenance), names, substituted_mass
                )
            ),
            value=substituted_mass,
        ))

    if norm_status == "anomaly":
        result.degenerate = True
        diags.append(TrexDiagnostic(
            name="numerical-stability", status="fail",
            message="Numerical anomaly (NaN/+inf in log-evidences).",
        ))
    elif norm_status == "all_neginf":
        result.degenerate = True
        diags.append(TrexDiagnostic(
            name="all-neginf", status="fail",
            message="All lnZ are -inf: a failed computation; no FPP is reported.",
        ))

    if result.degenerate:
        result.diagnostics = diags
        return result

    if result.fpp is not None:
        fpp_ok = result.fpp < FPP_THRESHOLD
        diags.append(TrexDiagnostic(
            name="fpp", status="pass" if fpp_ok else "fail",
            message=f"FPP = {result.fpp:.6f} {'<' if fpp_ok else '>='} {FPP_THRESHOLD}",
            value=result.fpp, threshold=FPP_THRESHOLD,
        ))

    if result.nfpp is not None:
        nfpp_ok = result.nfpp < NFPP_THRESHOLD
        diags.append(TrexDiagnostic(
            name="nfpp", status="pass" if nfpp_ok else "fail",
            message=f"NFPP = {result.nfpp:.6f} {'<' if nfpp_ok else '>='} {NFPP_THRESHOLD}",
            value=result.nfpp, threshold=NFPP_THRESHOLD,
        ))

    if verbose and result.probs is not None:
        for name, prob in result.top_scenarios(5):
            diags.append(TrexDiagnostic(
                name=f"scenario-{name}", status="info",
                message=f"P({name}) = {prob:.4f}", value=prob,
            ))

    if (n_observations is not None and n_observations > 0
            and result.status == "ok" and result.probs is not None
            and len(result.scenario_fits) == len(result.probs)):
        index = int(np.argmax(result.probs))
        entry = result.scenario_fits[index]
        draw = entry.get("representative_draw") or {}
        max_ln_l = draw.get("max_lnL")
        if (isinstance(max_ln_l, (int, float)) and not isinstance(max_ln_l, bool)
                and math.isfinite(max_ln_l)):
            reduced = -2.0 * float(max_ln_l) / int(n_observations)
            label = entry.get("diagnostic_key") or entry.get("scenario") or str(index)
            bad = reduced > WINNING_EXPLANATION_FIT_LIMIT
            diags.append(TrexDiagnostic(
                name="winning-explanation-fit",
                status="warn" if bad else "info",
                message=(
                    "the winning explanation ({0}) fits the folded light curve badly: "
                    "its best draw leaves reduced chi-square {1:.2f} over {2} bins "
                    "(calibrated errors; limit {3:.1f})".format(
                        label, reduced, int(n_observations), WINNING_EXPLANATION_FIT_LIMIT)
                    if bad else
                    "the winning explanation ({0}) leaves reduced chi-square {1:.2f} "
                    "over {2} bins".format(label, reduced, int(n_observations))
                ),
                value=reduced,
                threshold=WINNING_EXPLANATION_FIT_LIMIT,
            ))

    overall = (
        result.fpp is not None and result.nfpp is not None
        and result.fpp < FPP_THRESHOLD and result.nfpp < NFPP_THRESHOLD
    )
    diags.append(TrexDiagnostic(
        name="overall", status="pass" if overall else "fail",
        message=(
            "FPP/NFPP threshold screen PASS (diagnostic only)"
            if overall
            else "FPP/NFPP threshold screen FAIL (diagnostic only)"
        ),
    ))

    result.diagnostics = diags
    return result


__all__ = [
    "RESIDUAL_UNDERESTIMATE_FACTOR",
    "residual_could_change_decision",
    "TrexDiagnostic", "TrexResult", "generate_diagnostics",
    "PUBLIC_PROBABILITY_COLUMNS", "ALIGNED_FIT_ARRAY_NAMES",
    "FPP_THRESHOLD", "NFPP_THRESHOLD",
    "MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE",
    "MAXIMUM_UNCONVERGED_SCENARIO_PROBABILITY",
]
