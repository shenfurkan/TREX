"""Whether scenarios without converged evidence could change the FPP/NFPP decision."""

from __future__ import annotations

import math
from typing import List, Mapping, Optional

import numpy as np

from trex.evidence.mc_scenario import MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE
from trex.evidence.scenario_table import (
    TARGET_SCENARIO_NAMES, _SCENARIO_NAMES, _period_weighted_evidences, prior_unsupported_scenarios,
)
from trex.foundation._numerics import _normalize_probabilities


# POLICY_THRESHOLD: Giacalone et al. (2021) used FPP < 0.015 for its
# published classification plane. TREX deliberately applies the stricter 0.01
# routing threshold as its claim boundary. A caller that records a vetting
# decision must use this same value, so a diagnostic pass never conflicts with
# that decision.
# ``MAXIMUM_UNCONVERGED_SCENARIO_PROBABILITY`` in ``marginal_likelihoods`` is one
# tenth of this routing boundary by registered convention, not because its
# realized mass bounds FPP error. The heuristic does not rule out missed support
# or guarantee that a routing threshold cannot be crossed.
FPP_THRESHOLD: float = 0.01  # dimensionless probability
NFPP_THRESHOLD: float = 0.001  # dimensionless probability

# NUMERICAL_POLICY: how far a residual sub-floor scenario's Monte Carlo probability is
# assumed underestimated beyond the largest value any preregistered repeat realization
# recorded for it. A registered decision-robustness margin, not an evidence-error bound: an
# ESS~1 estimate is heavy-tailed, so no number of repeats bounds its mean.
# In a synthetic scene, a resolved-neighbour scenario and SEBx2P (max
# probabilities 5e-6 and 9e-7) varied at most ~5x between seeds; EB
# varied 1e20x but never exceeded 3e-51, and EBx2P varied 1e11x up to 1.6e-6. The factor covers
# the first kind with three orders of magnitude to spare and makes the third decision-relevant,
# so such a scenario is nested-escalated in any run whose own estimate could flip C1/C2
# (``evidence_escalation``); no factor covers it by itself. Unbounded without repeats.
RESIDUAL_UNDERESTIMATE_FACTOR: float = 1e4
# Stands in for an unbounded evidence weight against normalized masses that sum to one.
_UNBOUNDED_WEIGHT: float = 1e200
PLANET_SCENARIO_NAMES = ("TP", "PTP", "DTP")


def residual_could_change_decision(
    scenarios: Mapping[str, float], residual, repeats, factor: float | None = None, *, unbounded_residual=()
) -> bool:
    """Whether residual sub-floor scenarios could flip the joint C1-and-C2 decision.

    Each residual scenario's weight ranges over ``[0, high]``: ``high`` is the largest
    probability any realization recorded for it times ``RESIDUAL_UNDERESTIMATE_FACTOR``, and
    unbounded without repeats. C1/C2 hold iff ``g1 = sum_false w - t1 sum w < 0`` and
    ``g2 = sum_neighbour w - t2 sum w < 0``, linear in the weights (FPP sums non-planet
    scenarios, NFPP resolved-neighbour ones, as ``compute_fpp_nfpp`` does). Planet residuals
    lower both, neighbour residuals raise both, and target false-positive residuals raise g1 and
    lower g2, so the extremes below are exact.
    """
    t1, t2 = FPP_THRESHOLD, NFPP_THRESHOLD
    factor = RESIDUAL_UNDERESTIMATE_FACTOR if factor is None else factor
    if (isinstance(factor, (bool, np.bool_)) or not math.isfinite(factor) or factor <= 0):
        raise ValueError("residual underestimate factor must be finite and positive")
    if any(name not in scenarios for name in residual):
        raise ValueError("every residual scenario must have a recorded probability")
    if any(isinstance(value, (bool, np.bool_)) or not math.isfinite(value) or value < 0.0
           for weights in (scenarios, *repeats) for value in weights.values()):
        raise ValueError("scenario weights must be finite and non-negative")
    if not 0 < t1 < 1 or not 0 < t2 < 1:
        raise ValueError("decision thresholds must lie strictly between zero and one")
    high = {
        name: (max([scenarios[name]] + [other.get(name, 0.0) for other in repeats]) * factor
               if repeats and name not in unbounded_residual else _UNBOUNDED_WEIGHT)
        for name in residual
    }

    def g(weights):
        total = math.fsum(weights.values())
        false = math.fsum(v for k, v in weights.items() if k not in PLANET_SCENARIO_NAMES)
        neighbour = math.fsum(v for k, v in weights.items() if k not in TARGET_SCENARIO_NAMES)
        return false - t1 * total, neighbour - t2 * total

    planet = [name for name in residual if name in PLANET_SCENARIO_NAMES]
    neighbour = [name for name in residual if name not in TARGET_SCENARIO_NAMES]
    target_false = [name for name in residual if name not in planet and name not in neighbour]
    g1, g2 = g(scenarios)
    if g1 < 0 and g2 < 0:
        raise_false = {**scenarios, **{n: (0.0 if n in planet else high[n]) for n in residual}}
        raise_neighbour = {**scenarios, **{n: (high[n] if n in neighbour else 0.0) for n in residual}}
        return g(raise_false)[0] >= 0 or g(raise_neighbour)[1] >= 0
    # Failing now: best case for passing is planets high, neighbours zero, and a total target
    # false-positive weight W in [0, H] with c1 + (1 - t1) W < 0 and c2 - t2 W < 0.
    c1, c2 = g({**scenarios, **{n: (high[n] if n in planet else 0.0) for n in residual}})
    H = math.fsum(high[n] for n in target_false)
    lowest = max(0.0, c2 / t2)
    return (1.0 - t1) * lowest + c1 < 0 and (c2 < 0 or lowest < H)


def _failing_indices(lnZ: np.ndarray, ess: Mapping[int, float]) -> List[int]:
    """Evaluated scenarios below the ESS floor, including zero sampled weight."""
    failing = []
    for index, value in ess.items():
        if index < 0 or index >= len(lnZ):
            continue
        if np.isneginf(lnZ[index]) or not math.isfinite(value) or value < MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE:
            failing.append(int(index))
    return failing


def _scenario_name(index: int) -> str:
    return _SCENARIO_NAMES.get(index, "N{0}".format(index))


def residual_could_flip_decision(
    lnZ: np.ndarray, ess: Mapping[int, float], *, period_days: Optional[float] = None,
    unresolved: Optional[Mapping[int, float]] = None,
) -> bool:
    """Whether sub-floor scenarios can flip C1/C2; zero sampled mass is unbounded.

    ``unresolved`` holds the log evidence [nats] a refused refinement measured for
    a scenario. It is a second realization: the larger estimate sets the bound.
    """
    values = _period_weighted_evidences(lnZ, period_days)
    probs, status = _normalize_probabilities(values)
    unsupported = set(prior_unsupported_scenarios(period_days, len(lnZ)))
    failures = [index for index in _failing_indices(lnZ, ess) if index not in unsupported]
    if not failures:
        return False
    if status != "ok":
        return status == "all_neginf" and any(np.isneginf(lnZ[index]) for index in failures)
    scenarios = {_scenario_name(index): float(value) for index, value in enumerate(probs)}
    residual = [_scenario_name(index) for index in failures]
    zero = [_scenario_name(index) for index in failures if np.isneginf(lnZ[index])]
    repeats = [scenarios]
    if unresolved:
        probs, _ = _normalize_probabilities(
            _period_weighted_evidences(with_unresolved_estimates(lnZ, unresolved), period_days))
        repeats.append({_scenario_name(index): float(value) for index, value in enumerate(probs)})
    return residual_could_change_decision(
        scenarios, residual, repeats, **({"unbounded_residual": zero} if zero else {})
    )


def with_unresolved_estimates(lnZ: np.ndarray, unresolved: Mapping[int, float]) -> np.ndarray:
    """Evidences [nats] with each refused refinement's estimate where it is the larger one."""
    values = np.array(lnZ, dtype=float)
    for index, value in unresolved.items():
        values[index] = max(values[index], value)
    return values
