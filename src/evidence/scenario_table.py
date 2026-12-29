"""Scenario identifiers, the target-scenario table and the period prior of each slot."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

from trex.populations.period_priors import TWIN_PERIOD_PRIOR_MAX_DAYS
from trex.populations.priors import PERIOD_PRIOR_MAX_DAYS, PERIOD_PRIOR_MIN_DAYS, scenario_period_log_prior
from trex.evidence.nested_controls import _validate_scalar


# Scenario identifiers and the target-scenario table. Each spec row is
# ``(is_planet, is_EB, use_2xP, companion_is_host, companion_fluxratio,
# use_flat_priors, lnprior_comp, bound_companion, background_star)``, exactly
# the arguments ``_eval_scenario`` receives from ``calc_target_evidences``.
# It is module-level so the nested-evidence escalation path can route the same
# scenario slots without duplicating (and drifting from) this table.
_SCENARIO_NAMES: Dict[int, str] = {
    0: "TP", 1: "EB", 2: "EBx2P", 3: "PTP", 4: "PEB", 5: "PEBx2P",
    6: "STP", 7: "SEB", 8: "SEBx2P", 9: "DTP", 10: "DEB", 11: "DEBx2P",
    12: "BTP", 13: "BEB", 14: "BEBx2P",
}

N_TARGET_SCENARIOS: int = 15
N_NEIGHBOR_SCENARIOS: int = 3
NEIGHBOR_SCENARIO_NAMES: Tuple[str, ...] = ("NTP", "NEB", "NEBx2P")

TARGET_SCENARIO_SPECS: Tuple[tuple, ...] = (
    (True, False, False, False, 0.0, False, 0.0, None, None),     # 0 TP
    (False, True, False, False, 0.0, False, 0.0, None, None),     # 1 EB
    (False, True, True, False, 0.0, False, 0.0, None, None),      # 2 EBx2P
    (True, False, False, False, 0.0, False, 0.0, "primary", None),     # 3 PTP
    (False, True, False, False, 0.0, False, 0.0, "primary", None),     # 4 PEB
    (False, True, True, False, 0.0, False, 0.0, "primary", None),      # 5 PEBx2P
    (True, False, False, True, 0.0, False, 0.0, "secondary", None),    # 6 STP
    (False, True, False, True, 0.0, False, 0.0, "secondary", None),    # 7 SEB
    (False, True, True, True, 0.0, False, 0.0, "secondary", None),     # 8 SEBx2P
    (True, False, False, False, 0.0, False, 0.0, None, "diluted"),     # 9 DTP
    (False, True, False, False, 0.0, True, 0.0, None, "diluted"),      # 10 DEB
    (False, True, True, False, 0.0, True, 0.0, None, "diluted"),       # 11 DEBx2P
    (True, False, False, True, 0.0, False, 0.0, None, "background"),   # 12 BTP
    (False, True, False, True, 0.0, True, 0.0, None, "background"),    # 13 BEB
    (False, True, True, True, 0.0, True, 0.0, None, "background"),     # 14 BEBx2P
)


def scenario_period_log_priors(period_days: float, count: int) -> np.ndarray:
    """Per-scenario log P_orb prior for the first ``count`` scenario slots.

    G21 Sect. 2.4.1 applies the planet prior to transiting-planet scenarios and
    the eclipsing-binary prior to every EB scenario; ``x2P`` scenarios apply
    ``2 P_orb`` to the model and therefore take the prior at that physical
    period.  The assignment follows :data:`TARGET_SCENARIO_SPECS` and the
    neighbour slots (NTP planet; NEB and NEBx2P EB), not the upstream code's
    unused function names.
    """
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 0:
        raise ValueError("scenario count must be a non-negative integer")
    period_days = _validate_scalar(period_days, "period_days", positive=True)
    values = np.zeros(count, dtype=float)
    categories = {}
    for index in range(values.size):
        if index < N_TARGET_SCENARIOS:
            is_planet = bool(TARGET_SCENARIO_SPECS[index][0])
            use_2xP = bool(TARGET_SCENARIO_SPECS[index][2])
        else:
            offset = (index - N_TARGET_SCENARIOS) % N_NEIGHBOR_SCENARIOS
            is_planet = offset == 0
            use_2xP = offset == 2
        key = (is_planet, use_2xP)
        if key not in categories:
            categories[key] = scenario_period_log_prior(period_days, planet=is_planet, use_2xP=use_2xP)
        values[index] = categories[key]
    return values


def _scenario_prior_category(index: int) -> tuple[bool, bool]:
    """Return ``(is_planet, use_2xP)`` for one scenario index."""
    if index < N_TARGET_SCENARIOS:
        spec = TARGET_SCENARIO_SPECS[index]
        return bool(spec[0]), bool(spec[2])
    offset = (index - N_TARGET_SCENARIOS) % N_NEIGHBOR_SCENARIOS
    return offset == 0, offset == 2


def prior_unsupported_scenarios(period_days: Optional[float], count: int) -> Dict[int, str]:
    """Scenarios whose G21 period prior density is exactly zero, with the reason.

    The G21 Sect. 2.4.1 density covers model periods of 0.1-50 d, and 0.1-100 d
    for a ``2 P_orb`` scenario, which takes the prior at that doubled period. A
    model period outside that support has zero prior mass: it is prior-unsupported,
    not an evaluated scenario whose sampled likelihood happened to be zero.
    """
    if period_days is None:
        return {}
    period_days = _validate_scalar(period_days, "period_days", positive=True)
    reasons: Dict[int, str] = {}
    for index in range(count):
        is_planet, use_2xP = _scenario_prior_category(index)
        if scenario_period_log_prior(period_days, planet=is_planet, use_2xP=use_2xP) != -math.inf:
            continue
        model_period = period_days * (2.0 if use_2xP else 1.0)
        reasons[index] = (
            "G21 2021, AJ 161, 24, Sect. 2.4.1 period prior density is zero at "
            "model period {0:.12g} d (support {1:g}-{2:g} d)".format(
                model_period, PERIOD_PRIOR_MIN_DAYS,
                TWIN_PERIOD_PRIOR_MAX_DAYS if use_2xP else PERIOD_PRIOR_MAX_DAYS)
        )
    return reasons


def _period_weighted_evidences(lnZ: np.ndarray, period_days: Optional[float]) -> np.ndarray:
    """Add the observed-period scenario factors without changing stored evidence."""
    values = np.asarray(lnZ, dtype=float)
    return values if period_days is None else values + scenario_period_log_priors(period_days, values.size)


SCENARIO_TP: int = 0
SCENARIO_EB: int = 1
SCENARIO_EBX2P: int = 2
SCENARIO_PTP: int = 3
SCENARIO_PEB: int = 4
SCENARIO_PEBX2P: int = 5
SCENARIO_STP: int = 6
SCENARIO_SEB: int = 7
SCENARIO_SEBX2P: int = 8
SCENARIO_DTP: int = 9
SCENARIO_DEB: int = 10
SCENARIO_DEBX2P: int = 11
SCENARIO_BTP: int = 12
SCENARIO_BEB: int = 13
SCENARIO_BEBX2P: int = 14
SCENARIO_NTP_OFFSET: int = 15
SCENARIO_NEB_OFFSET: int = 16
SCENARIO_NEBX2P_OFFSET: int = 17

TARGET_SCENARIO_NAMES: Tuple[str, ...] = tuple(
    _SCENARIO_NAMES[index] for index in range(N_TARGET_SCENARIOS)
)
