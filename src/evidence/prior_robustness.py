"""Prior-family leverage on the scenario masses of a completed TREX result.

The estimator's likelihood, draws and normalization are left untouched: each
family reweights only the scenario prior of the group it governs, exactly the
``k`` of ``dFPP/dlnk = w(F and group) - FPP*w(group)``. A family is applied one
at a time on the retained probabilities, so the record reports leverage, never
a replacement for the FPP or an adopted systematic error.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np

from trex.evidence.scenario_table import N_TARGET_SCENARIOS, TARGET_SCENARIO_SPECS


GROUP_ACTION_COMPANION_HOST = "companion-host"
GROUP_RESOLVED_NEIGHBOUR = "resolved-neighbour"

# Two observations compete here. The utility is the equal-cost,
# perfect-group-discrimination ranking of scenario false-positive mass, not a
# telescope-time allocation.
ACTION_GROUPS: Tuple[str, ...] = (GROUP_ACTION_COMPANION_HOST, GROUP_RESOLVED_NEIGHBOUR)

_GROUP_NAMES: Dict[str, str] = {
    "planet": "planet transiting the target or a resolved neighbour",
    "target-eclipsing-binary": "target eclipsing binary",
    "target-binary-with-bound-companion": "target binary with a bound companion",
    "diluted-eclipsing-binary": "diluted eclipsing binary",
    "background": "background source",
    GROUP_ACTION_COMPANION_HOST: "bound companion hosting the event",
    GROUP_RESOLVED_NEIGHBOUR: "resolved neighbour hosting the event",
}

# Scenario indices of the Giacalone et al. (2021) target-planet family; the
# FPP of ``compute_fpp_nfpp`` sums every other scenario, neighbour planets
# included. Shared by the target scenario table, not copied from a run.
TARGET_PLANET_SCENARIOS: Tuple[int, ...] = (0, 3, 9)
_COMPANION_HOST_SCENARIOS: Tuple[int, ...] = (6, 7, 8)


def scenario_group(index: int) -> str:
    """Report the physical group one scenario slot belongs to."""
    if index >= N_TARGET_SCENARIOS:
        local = (index - N_TARGET_SCENARIOS) % 3
        return "planet" if local == 0 else GROUP_RESOLVED_NEIGHBOUR
    is_planet, _is_EB, _use_2xP, companion_is_host, _flux, _flat, _prior, bound, background = (
        TARGET_SCENARIO_SPECS[index]
    )
    if background == "background":
        return "background"
    if companion_is_host:
        return GROUP_ACTION_COMPANION_HOST
    if is_planet:
        return "planet"
    if background == "diluted":
        return "diluted-eclipsing-binary"
    if bound is not None:
        return "target-binary-with-bound-companion"
    return "target-eclipsing-binary"


# 16-84 factors of the measured scenario-prior quantity each family governs.
# A factor is the new/old prior ratio at the stated percentile. Sources are the
# retained, verified relations the model already adopts, not new calibrations.
PRIOR_FAMILIES: Tuple[Dict[str, Any], ...] = (
    {
        "name": "companion-occurrence",
        "group": GROUP_ACTION_COMPANION_HOST,
        "statistical_16_84": (
            (0.324 - 0.014) / 0.324,
            (0.324 + 0.014) / 0.324,
        ),
        "structural_envelope": (0.6, 1.4),
        "source": (
            "Winters et al. (2019), AJ 157, 216, DOI 10.3847/1538-3881/ab05dc, "
            "Sect. 5.2: 0.324 +/- 0.014 companions per primary"
        ),
        "structural_source": (
            "Moe & Di Stefano (2017), ApJS 230, 15, DOI 10.3847/1538-4365/aa6fb6, "
            "Sect. 9.4: 20-40% companion-frequency uncertainty per period interval"
        ),
    },
    {
        "name": "planet-occurrence",
        "group": "planet",
        # The paper quotes the larger 15.87/84.13 percentile difference.
        "statistical_16_84": (1.0 - 0.69 / 1.57, 1.0 + 0.74 / 1.57),
        "structural_envelope": (0.5, 2.0),
        "source": (
            "Hsu et al. (2019), AJ 158, 109, DOI 10.3847/1538-3881/ab31ab, "
            "tab:occ_rates, FGK 0.50-1.00 d, 1.25-1.50 R_earth: "
            "1.57 (+0.74/-0.69)e-3"
        ),
        "structural_source": (
            "Fressin et al. (2013), ApJ 766, 81, Sect. 4: size-dependent "
            "contamination; envelope is illustrative"
        ),
    },
    {
        "name": "resolved-neighbour-weight",
        "group": GROUP_RESOLVED_NEIGHBOUR,
        "statistical_16_84": None,
        "structural_envelope": (0.8, 1.2),
        "source": None,
        "structural_source": (
            "Girardi et al. (2005), A&A 436, 895, DOI 10.1051/0004-6361:20042352, "
            "abstract: field-dependent star-count discrepancies; illustrative 20% bound"
        ),
    },
)

_POPULATION_DRAWS = 2048
_POPULATION_SEED = 1219


def _population_factors(family: Mapping[str, Any], family_index: int) -> np.ndarray:
    """Multipliers drawn uniformly in ln(k) over the family's 16-84 interval.

    A scale-free population for a multiplicative prior ratio, with the stated
    16-84 endpoints. A family without a measured interval has no draws.
    """
    statistical = family.get("statistical_16_84")
    if statistical is None:
        return np.ones(_POPULATION_DRAWS)
    low, high = statistical
    rng = np.random.default_rng([_POPULATION_SEED, family_index])
    return np.exp(rng.uniform(math.log(low), math.log(high), _POPULATION_DRAWS))


def _group_masks(count: int) -> Dict[str, np.ndarray]:
    masks: Dict[str, np.ndarray] = {}
    for index in range(count):
        masks.setdefault(scenario_group(index), np.zeros(count, dtype=bool))[index] = True
    return masks


def _fpp_planet_mask(count: int) -> np.ndarray:
    """The target-planet scenarios whose complement is the FPP."""
    mask = np.zeros(count, dtype=bool)
    mask[list(TARGET_PLANET_SCENARIOS)] = True
    return mask


def _renormalized(probs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    values = np.asarray(probs, dtype=float) * np.asarray(weights, dtype=float)
    total = float(values.sum())
    if not math.isfinite(total) or total <= 0.0:
        return values
    return values / total


def _fpp(probs: np.ndarray, planet_mask: np.ndarray) -> float:
    return float(probs[~planet_mask].sum())


def _mass(probs: np.ndarray, mask: np.ndarray) -> float:
    return float(probs[mask].sum())


def _mass_gradient(probs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """d(mass)/d(scenario log evidence) at fixed likelihoods."""
    return probs * (mask.astype(float) - probs[mask].sum())


def _fpp_gradient(probs: np.ndarray, planet_mask: np.ndarray) -> np.ndarray:
    false_mask = (~planet_mask).astype(float)
    return probs * (false_mask - probs[~planet_mask].sum())


def _delta_error(gradient: np.ndarray, evidence_errors: np.ndarray):
    """Delta-method sigma of a linear functional of the scenario evidences.

    A scenario with zero probability has a zero gradient and cannot move the
    functional, so its (often unreported) error is not required.
    """
    active = gradient != 0.0
    if not np.all(np.isfinite(evidence_errors[active])):
        return None
    return float(np.sqrt(np.sum(np.square(gradient[active] * evidence_errors[active]))))


def _evidence_errors(result, count: int) -> np.ndarray:
    """Per-scenario 1-sigma log-evidence errors from the retained records."""
    from trex.evidence.sampling_uncertainty import _scenario_log_evidence_errors
    from trex.evidence.scenario_table import _SCENARIO_NAMES

    names = {_SCENARIO_NAMES.get(index, "N{0}".format(index)): index for index in range(count)}
    ess = {}
    for name, value in (result.effective_sample_sizes or {}).items():
        index = names.get(name)
        if index is not None:
            ess[index] = value
    records = result.supplemental_nested_evidence or {}
    nested = {name: record for name, record in records.items()
              if "reported_log_evidence_error_nats" in record}
    importance = {name: record for name, record in records.items()
                  if "log_evidence_error_nats" in record}
    return _scenario_log_evidence_errors(count, ess, nested, importance, dict(enumerate(result.scenario_fits)))


def _family_record(family: Mapping[str, Any], factors: np.ndarray, probs: np.ndarray,
                   masks: Mapping[str, np.ndarray], planet_mask: np.ndarray) -> Dict[str, Any]:
    mask = masks[family["group"]]
    factor_16, factor_84 = family["structural_envelope"]
    lower_weights = np.ones_like(probs)
    lower_weights[mask] = factor_16
    upper_weights = np.ones_like(probs)
    upper_weights[mask] = factor_84
    lower_fpp = _fpp(_renormalized(probs, lower_weights), planet_mask)
    upper_fpp = _fpp(_renormalized(probs, upper_weights), planet_mask)
    statistical = family.get("statistical_16_84")
    record: Dict[str, Any] = {
        "name": family["name"],
        "group": family["group"],
        "applies_to": _GROUP_NAMES[family["group"]],
        "source": family["source"],
        "structural_source": family["structural_source"],
        "structural_envelope": [float(factor_16), float(factor_84)],
        "fpp_at_envelope": [lower_fpp, upper_fpp],
        "structural_leverage": abs(upper_fpp - _fpp(probs, planet_mask)),
        "statistical_16_84": None,
        "range_16_84_fpp": None,
        "draws": 0,
    }
    if statistical is None:
        return record
    values = np.empty(factors.size)
    for position, factor in enumerate(factors):
        weights = np.ones_like(probs)
        weights[mask] = factor
        values[position] = _fpp(_renormalized(probs, weights), planet_mask)
    lower, upper = np.percentile(values, [15.87, 84.13])
    record.update({
        "statistical_16_84": [float(statistical[0]), float(statistical[1])],
        "range_16_84_fpp": [float(lower), float(upper)],
        "draws": int(factors.size),
    })
    return record


def _joint_population(probs: np.ndarray, families: Sequence[Tuple[Mapping[str, Any], np.ndarray]],
                      masks: Mapping[str, np.ndarray], planet_mask: np.ndarray) -> Dict[str, Any]:
    """FPP and action margin over simultaneous justified population draws.

    One family at a time states leverage; applying every listed statistical
    interval together states how much of the reported range the listed laws
    can supply on their own.
    """
    absent = np.zeros(probs.size, dtype=bool)
    companion = masks.get(GROUP_ACTION_COMPANION_HOST, absent)
    neighbour = masks.get(GROUP_RESOLVED_NEIGHBOUR, absent)
    fpp_values = np.empty(_POPULATION_DRAWS)
    margin_values = np.empty(_POPULATION_DRAWS)
    for position in range(_POPULATION_DRAWS):
        weights = np.ones_like(probs)
        for family, factors in families:
            weights[masks[family["group"]]] *= factors[position]
        normalized = _renormalized(probs, weights)
        fpp_values[position] = _fpp(normalized, planet_mask)
        margin_values[position] = _mass(normalized, companion) - _mass(normalized, neighbour)
    fpp_16, fpp_84 = np.percentile(fpp_values, [15.87, 84.13])
    margin_16, margin_84 = np.percentile(margin_values, [15.87, 84.13])
    return {
        "draws": int(_POPULATION_DRAWS),
        "fpp_range_16_84": [float(fpp_16), float(fpp_84)],
        "margin_range_16_84": [float(margin_16), float(margin_84)],
        "margin_sign_convention": "companion-host minus resolved-neighbour mass",
        "winner_stable": bool(margin_16 > 0.0 or margin_84 < 0.0),
    }


def _actions(probs: np.ndarray, masks: Mapping[str, np.ndarray],
             evidence_errors: np.ndarray) -> Dict[str, Any]:
    # A scene without resolved neighbours (or companions) has no slot in that
    # group; its removable false-positive mass is zero, not undefined.
    absent = np.zeros(probs.size, dtype=bool)
    companion = masks.get(GROUP_ACTION_COMPANION_HOST, absent)
    neighbour = masks.get(GROUP_RESOLVED_NEIGHBOUR, absent)
    m_companion, m_neighbour = _mass(probs, companion), _mass(probs, neighbour)
    difference = m_companion - m_neighbour
    gradient = _mass_gradient(probs, companion) - _mass_gradient(probs, neighbour)
    winner = GROUP_ACTION_COMPANION_HOST if difference > 0.0 else GROUP_RESOLVED_NEIGHBOUR
    runner_up = (GROUP_RESOLVED_NEIGHBOUR if winner == GROUP_ACTION_COMPANION_HOST
                 else GROUP_ACTION_COMPANION_HOST)
    winner_mass = max(m_companion, m_neighbour)
    loser_mass = min(m_companion, m_neighbour)
    return {
        "utility_model": (
            "equal cost, perfect group discrimination: rank by the false-positive "
            "scenario mass the observation can remove"
        ),
        "masses": {GROUP_ACTION_COMPANION_HOST: m_companion,
                   GROUP_RESOLVED_NEIGHBOUR: m_neighbour},
        "winner": winner,
        "runner_up": runner_up,
        "margin": abs(difference),
        "margin_mc_error": _delta_error(gradient, evidence_errors),
        "crossing_relative_multiplier": (
            (winner_mass / loser_mass) if loser_mass > 0.0 else None),
    }


def prior_robustness(result) -> Dict[str, Any]:
    """Scenario-prior leverage on FPP and the follow-up ranking of one result.

    Returns an explicit unavailable record for a result without a finite
    probability vector. The field never changes ``FPP`` or ``NFPP``; it states
    what prior change would change the answer.
    """
    probs = getattr(result, "probs", None)
    if probs is None or getattr(result, "status", None) != "ok":
        return {"status": "unavailable", "reason": "no finite normalized scenario probabilities"}
    probs = np.asarray(probs, dtype=float)
    count = probs.size
    if count < N_TARGET_SCENARIOS or not np.all(np.isfinite(probs)) or probs.sum() <= 0.0:
        return {"status": "unavailable",
                "reason": "scenario probability vector is incomplete or non-finite"}
    masks = _group_masks(count)
    planet_mask = _fpp_planet_mask(count)
    evidence_errors = _evidence_errors(result, count)
    if (getattr(result, "sampling_uncertainty", None) or {}).get("reason") == "shared-period-draws":
        # The periods share their draws, so per-scenario sample sizes give no error for their sum.
        evidence_errors = np.full(count, np.nan)
    listed = [(family, _population_factors(family, position))
              for position, family in enumerate(PRIOR_FAMILIES)
              if family["group"] in masks]
    families = [
        _family_record(family, factors, probs, masks, planet_mask)
        for family, factors in listed
    ]
    actions = _actions(probs, masks, evidence_errors)
    population = _joint_population(
        probs, [(family, factors) for family, factors in listed
                if family.get("statistical_16_84") is not None],
        masks, planet_mask)
    # First listed family whose structural envelope contains the relative boost
    # the losing group would need to draw level.
    reversing = None
    crossing = actions["crossing_relative_multiplier"]
    if crossing is not None:
        for family in families:
            if family["group"] != actions["runner_up"]:
                continue
            low, high = family["structural_envelope"]
            if high >= crossing:
                reversing = {
                    "family": family["name"],
                    "factor": crossing if low <= crossing <= high else high,
                    "why": ("the runner-up group's scenario prior mass multiplied by "
                            "{0:g} removes the margin".format(crossing)),
                }
                break
        if reversing is None:
            reversing = {
                "family": None,
                "factor": crossing,
                "why": ("no listed family reaches the relative multiplier of {0:g}; a "
                        "structural change of at least that size is required".format(crossing)),
            }
    return {
        "status": "available",
        "method": ("single-family scenario-prior reweighting of the retained "
                   "probabilities; likelihoods, draws and scenario support are unchanged"),
        "fpp": _fpp(probs, planet_mask),
        "fpp_mc_error": _delta_error(_fpp_gradient(probs, planet_mask), evidence_errors),
        "nfpp": float(probs[N_TARGET_SCENARIOS:].sum()) if count > N_TARGET_SCENARIOS else 0.0,
        "families": families,
        "joint_population": population,
        "actions": {**actions, "reversing_assumption": reversing},
        "limitations": (
            "Scenario-prior ratios only: per-draw parameter-density ratios, scene "
            "completeness and unlisted population laws are not varied. The reported "
            "range is a prior-family sensitivity, not a systematic-error budget or a "
            "confidence interval, and no value here is a decision."
        ),
    }
