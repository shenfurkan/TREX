"""Sampling uncertainty of the scenario evidences, FPP and NFPP."""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional

import numpy as np

from trex.evidence.marginal_likelihoods import (
    NEIGHBOR_SCENARIO_NAMES,
    N_NEIGHBOR_SCENARIOS,
    N_TARGET_SCENARIOS,
    _SCENARIO_NAMES,
)
from trex.evidence.scenario_table import SCENARIO_DTP, SCENARIO_PTP, SCENARIO_TP


def _default_scenario_label(index: int) -> str:
    if index < N_TARGET_SCENARIOS:
        return _SCENARIO_NAMES[index]
    offset = (index - N_TARGET_SCENARIOS) % N_NEIGHBOR_SCENARIOS
    return NEIGHBOR_SCENARIO_NAMES[offset]


def _scenario_log_evidence_errors(
    count: int,
    effective_sample_sizes: Optional[Mapping[int, float]],
    nested_provenance: Optional[Mapping[str, Mapping[str, Any]]],
    importance_provenance: Optional[Mapping[str, Mapping[str, Any]]],
    scenario_fits: Optional[Mapping[int, Mapping[str, Any]]] = None,
) -> np.ndarray:
    """Per-scenario 1σ log-evidence error [nats], or NaN where none was reported.

    An unsubstituted scenario's error is ``1/sqrt(ESS)``, close to the Monte
    Carlo standard error when few of the draws carry the weight and above it
    otherwise. A substituted scenario
    takes its estimator's own reported error; its retained Monte Carlo ESS no
    longer describes the final evidence, so an absent reported error stays NaN
    instead of falling back to the replaced estimate. The first stage's error of a
    velocity weight adds in quadrature, whichever estimator carries the scenario.
    """
    errors = np.full(count, np.nan, dtype=float)
    for index, ess in (effective_sample_sizes or {}).items():
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            continue
        index = int(index)
        if not 0 <= index < count:
            continue
        if (isinstance(ess, (int, float)) and not isinstance(ess, bool)
                and math.isfinite(float(ess)) and float(ess) > 0.0):
            errors[index] = 1.0 / math.sqrt(float(ess))
    for records, error_key in (
        (nested_provenance, "reported_log_evidence_error_nats"),
        (importance_provenance, "log_evidence_error_nats"),
    ):
        for record in (records or {}).values():
            if not isinstance(record, Mapping):
                continue
            index = record.get("index")
            if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
                continue
            index = int(index)
            if not 0 <= index < count:
                continue
            value = record.get(error_key)
            errors[index] = (
                float(value)
                if isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(float(value)) and float(value) > 0.0
                else np.nan
            )
    for index, fit in (scenario_fits or {}).items():
        if fit.get("velocity_log_weight_error"):
            errors[index] = math.hypot(errors[index], fit["velocity_log_weight_error"])
    return errors


def _fpp_nfpp_sampling_uncertainty(lnZ: np.ndarray, probs: np.ndarray, errors: np.ndarray) -> Dict[str, Any]:
    """Delta-method joint standard error of normalized FPP/NFPP.

    Scenario evidences are sampled independently, so ``p_i = softmax(z)_i`` has
    gradient ``p_i (1{i in set} - p_set)`` for each summed set. Propagating each
    scenario's own evidence error through that gradient gives the FPP and NFPP
    variances and their covariance without assuming either is independent.
    Missing errors stay explicit: a scenario carrying normalized probability
    but no reported error makes the whole joint estimate unavailable rather
    than a zero-error or partial-sum certificate. This is draw-level sampling
    uncertainty only; population/model spread is a separate record.
    """
    count = len(lnZ)
    missing = [
        "{0}[{1}]".format(_default_scenario_label(index), index)
        for index in range(count)
        if np.isfinite(lnZ[index]) and probs[index] > 0.0 and not math.isfinite(errors[index])
    ]
    base = {
        "method": "delta-method-independent-scenario-log-evidence-errors",
        "error_unit": "nats",
        "population_spread_included": False,
        "missed_support_included": False,
        "limitations": (
            "Draw-level delta-method error only; population/model spread and "
            "unsampled high-likelihood support are not bounded, and it is not "
            "a claim calibration."
        ),
        "scenarios_without_log_evidence_error": missing,
    }
    if missing:
        return {**base, "status": "unavailable", "reason": "missing-scenario-log-evidence-error"}
    planet = (SCENARIO_TP, SCENARIO_PTP, SCENARIO_DTP)
    false_mask = np.ones(count, dtype=bool)
    false_mask[list(planet)] = False
    neighbour_mask = np.arange(count) >= N_TARGET_SCENARIOS
    weighted_probs = probs * np.where(np.isfinite(errors), errors, 0.0)
    # A set's probability can round to one before its complement rounds to zero.
    fpp_terms = weighted_probs * np.where(false_mask, probs[~false_mask].sum(), -probs[false_mask].sum())
    nfpp_terms = weighted_probs * np.where(
        neighbour_mask, probs[~neighbour_mask].sum(), -probs[neighbour_mask].sum())
    # The errors and correlation may still be representable when their squared scales underflow.
    fpp_standard_error = math.hypot(*fpp_terms)
    nfpp_standard_error = math.hypot(*nfpp_terms)
    correlation = None
    covariance = 0.0
    if fpp_standard_error > 0.0 and nfpp_standard_error > 0.0:
        correlation = float(np.dot(fpp_terms / fpp_standard_error, nfpp_terms / nfpp_standard_error))
        covariance = correlation * fpp_standard_error * nfpp_standard_error
    return {
        **base,
        "status": "available",
        "fpp_standard_error": fpp_standard_error,
        "nfpp_standard_error": nfpp_standard_error,
        "fpp_nfpp_covariance": covariance,
        "fpp_nfpp_correlation": correlation,
    }
