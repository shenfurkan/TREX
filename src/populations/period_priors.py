"""Observed-period weights, applied after scenario evidence integration."""

from __future__ import annotations

import math
from functools import lru_cache

from trex.populations._validation import boolean, real_scalar

# Giacalone et al. (2021), §2.4.1, Eq. Porb_jnt, DOI 10.3847/1538-3881/abc6af.
# Integrate the bin against the full-range density; a bin is not a density.
PERIOD_PRIOR_MIN_DAYS = 0.1
PERIOD_PRIOR_MAX_DAYS = 50.0
PERIOD_PRIOR_HALF_WIDTH_DAYS = 0.1
PLANET_PERIOD_PRIOR_BREAK_DAYS = 10.0
PLANET_PERIOD_PRIOR_LOW_EXPONENT = 1.5
PLANET_PERIOD_PRIOR_HIGH_EXPONENT = 0.0
EB_PERIOD_PRIOR_BREAK_DAYS = 0.3
EB_PERIOD_PRIOR_LOW_EXPONENT = 5.0
EB_PERIOD_PRIOR_HIGH_EXPONENT = 0.5

# Lower endpoint of the illustrative intrinsic planet/close-binary odds in
# Giacalone et al. (2021), §2.4.1, paragraph after the EB period law
# (DOI 10.3847/1538-3881/abc6af; retained TeX arxiv.tex:357). The authors
# rejected this boost in calibration. Use it only for sensitivity on FGKM
# dwarfs with short periods, without adding another eclipse-geometry factor.
G21_FGKM_OCCURRENCE_ODDS_LOW = 10.0


@lru_cache(maxsize=2)
def _period_prior_normalization(break_days, low_exponent, high_exponent):
    continuity = break_days ** low_exponent / break_days ** high_exponent
    first = (break_days ** (low_exponent + 1.0) - PERIOD_PRIOR_MIN_DAYS ** (low_exponent + 1.0)) / (low_exponent + 1.0)
    second = continuity * (
        PERIOD_PRIOR_MAX_DAYS ** (high_exponent + 1.0) - break_days ** (high_exponent + 1.0)
    ) / (high_exponent + 1.0)
    return continuity, 1.0 / (first + second)


def _period_prior_interval(
    period_days: float, break_days: float, low_exponent: float, high_exponent: float
) -> float:
    """Normalized integral of one broken power law over ``P +/- 0.1 d``.

    The density vanishes outside 0.1–50 d; only the bin's overlap contributes.
    """
    period = real_scalar(period_days, "scenario period", positive=True)
    half = PERIOD_PRIOR_HALF_WIDTH_DAYS
    # G21 §2.4.1 (DOI 10.3847/1538-3881/abc6af), Eq. Porb_jnt: translating
    # edge bins inward would assign positive mass arbitrarily far from the fit.
    low = max(period - half, PERIOD_PRIOR_MIN_DAYS)
    high = min(period + half, PERIOD_PRIOR_MAX_DAYS)
    if low >= high:
        return 0.0
    continuity, normalization = _period_prior_normalization(break_days, low_exponent, high_exponent)
    if high <= break_days:
        integral = (high ** (low_exponent + 1.0) - low ** (low_exponent + 1.0)) / (low_exponent + 1.0)
    elif low >= break_days:
        integral = continuity * (
            high ** (high_exponent + 1.0) - low ** (high_exponent + 1.0)
        ) / (high_exponent + 1.0)
    else:
        integral = (
            (break_days ** (low_exponent + 1.0) - low ** (low_exponent + 1.0)) / (low_exponent + 1.0)
            + continuity * (
                high ** (high_exponent + 1.0) - break_days ** (high_exponent + 1.0)
            ) / (high_exponent + 1.0)
        )
    return normalization * integral


def planet_period_prior(period_days: float) -> float:
    """G21 planet ``+/-0.1 d`` period prior, normalized over 0.1-50 d."""
    return _period_prior_interval(
        period_days,
        PLANET_PERIOD_PRIOR_BREAK_DAYS,
        PLANET_PERIOD_PRIOR_LOW_EXPONENT,
        PLANET_PERIOD_PRIOR_HIGH_EXPONENT,
    )


def eb_period_prior(period_days: float) -> float:
    """G21 eclipsing-binary ``+/-0.1 d`` period prior, normalized over 0.1-50 d."""
    return _period_prior_interval(
        period_days,
        EB_PERIOD_PRIOR_BREAK_DAYS,
        EB_PERIOD_PRIOR_LOW_EXPONENT,
        EB_PERIOD_PRIOR_HIGH_EXPONENT,
    )


def scenario_period_prior(period_days: float, planet: bool, use_2xP: bool = False) -> float:
    """Period prior for one scenario's applied model period.

    ``use_2xP`` scenarios use the bin at ``2 P_orb``. The two normalized
    period laws give neither the total astrophysical odds nor the FPP.
    """
    planet = boolean(planet, "planet")
    use_2xP = boolean(use_2xP, "use_2xP")
    period = real_scalar(period_days, "scenario period", positive=True)
    # Reject an out-of-support twin before doubling can overflow a finite input.
    if use_2xP and period >= (PERIOD_PRIOR_MAX_DAYS + PERIOD_PRIOR_HALF_WIDTH_DAYS) / 2.0:
        return 0.0
    effective = period * (2.0 if use_2xP else 1.0)
    return planet_period_prior(effective) if planet else eb_period_prior(effective)


def scenario_period_log_prior(
    period_days: float, planet: bool, use_2xP: bool = False, *,
    planet_to_eb_occurrence: float = 1.0,
) -> float:
    """Natural-log period weight, optionally including intrinsic occurrence odds.

    Use a finite positive planet-to-close-binary ratio (dimensionless), e.g.
    ``G21_FGKM_OCCURRENCE_ODDS_LOW`` for the literature sensitivity arm. Apply
    it to every planet scenario, including planets on other hosts. The ratio
    changes normalization only; it does not change radius, eclipse geometry,
    companion/background occurrence, or introduce support where ln Z is -inf.
    """
    mass = scenario_period_prior(period_days, planet=planet, use_2xP=use_2xP)
    odds = real_scalar(planet_to_eb_occurrence, "planet-to-EB occurrence odds", positive=True)
    if mass == 0.0:
        return -math.inf
    log_period = math.log(mass)
    return log_period + math.log(odds) if planet and odds != 1.0 else log_period
