"""Companion orbits: hierarchical stability and the projected-separation laws."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from scipy.special import ndtri as _standard_normal_ppf

from trex.foundation.constants import Msun, au, G, pi, SECONDS_PER_DAY
from trex.foundation._validation import real_array, real_scalar, unit_quantiles
from trex.populations._parameters import (
    WINTERS_2019_M_DWARF_MINIMUM_MASS_SOLAR,
    WINTERS_2019_M_DWARF_MAXIMUM_MASS_SOLAR,
    WINTERS_2019_LOG10_SEPARATION_MEAN_AU,
    WINTERS_2019_LOG10_SEPARATION_STANDARD_DEVIATION_DEX,
    MOE2017_PRIMARY_MASS_CALIBRATION_MINIMUM_SOLAR,
)


# Mardling & Aarseth (2001), MNRAS 321, 398, Eq. 90,
# DOI ``10.1046/j.1365-8711.2001.03974.x``: a
# hierarchical triple is stable when the outer periastron exceeds
#   R_p^crit / a_in = C [(1 + q_out)(1 + e_out)/(1 - e_out)^(1/2)]^(2/5)
#                     (1 - 0.3 i / pi),
# with C = 2.8 determined empirically, q_out = M_out / M_in the outer-to-inner
# mass ratio, e_out the outer eccentricity and i the mutual inclination
# (radians).  The criterion has no inner mass-ratio or eccentricity dependence;
# Vynatheya et al. (2022, MNRAS 516, 4146, DOI 10.1093/mnras/stac2540, Eq. 2, with Mardling as
# coauthor) quotes the formula verbatim.  In TREX's bound-companion scenarios
# the drawn companion is the outer body and the observed planet or eclipsing
# pair is the inner binary.  Neither outer eccentricity nor mutual inclination
# is drawn: TREX assumes e_out = i = 0 (circular, prograde coplanar).
# G21 assumes circular orbits, not zero mutual inclination. This is not the
# least restrictive MA01 form: i = pi lowers the period threshold by 0.7**1.5.
MARDLING_AARSETH_2001_STABILITY_COEFFICIENT = 2.8
MARDLING_AARSETH_2001_INCLINATION_FACTOR_PER_RADIAN = 0.3


def companion_hierarchical_stability_supported(
    log_period_days,
    observed_period_days,
    inner_binary_mass_solar,
    outer_companion_mass_solar,
    outer_eccentricity=0.0,
    mutual_inclination_rad=0.0,
    array_module=np,
):
    """Whether each drawn companion period is dynamically stable (MA01 Eq. 90).

    The mask compares the outer companion orbit (drawn period, drawn companion
    mass) with the observed inner orbit (fixed period, inner binary total mass
    -- the host mass for a planet host, the host plus secondary mass for an
    eclipsing pair; the planet's own mass is not part of any G21 scenario
    prior and is negligible against the host's).  With Kepler's third law
    using both masses the period form of the criterion is

      P_out >= P_in [C (1+q_out)^(2/5) (1+e_out)^(2/5) (1-e_out)^(-6/5)
                    (1 - 0.3 i/pi)]^(3/2) (M_in / (M_in + M_out))^(1/2),

    which at e_out = i = 0 reduces to
    ``P_out >= P_in 2.8^(3/2) (1 + q_out)^(1/10)``.  Concrete-input validation
    raises only on the numpy path; the JAX call site passes traced scalars
    produced by already-validating samplers through the identical arithmetic.

    Args:
        log_period_days: log10 of the drawn outer companion period [days].
        observed_period_days: Observed (effective) inner period [days].
        inner_binary_mass_solar: Inner binary total mass [Msun].
        outer_companion_mass_solar: Drawn companion mass [Msun].
        outer_eccentricity: Outer orbit eccentricity; 0 in production.
        mutual_inclination_rad: Mutual inclination [rad]; 0 in production.
        array_module: ``numpy`` or the JAX ``jnp`` module for traced calls.

    Returns:
        Boolean support mask with the broadcasted input shape.
    """
    module = array_module
    if module is np:
        log_period_days = real_array(log_period_days, "outer log periods")
        inner_binary_mass_solar = real_array(inner_binary_mass_solar, "inner binary masses")
        outer_companion_mass_solar = real_array(outer_companion_mass_solar, "outer companion masses")
        observed_period_days = real_scalar(observed_period_days, "observed period", positive=True)
        outer_eccentricity = real_scalar(outer_eccentricity, "outer eccentricity")
        mutual_inclination_rad = real_scalar(mutual_inclination_rad, "mutual inclination")
        if (
            not math.isfinite(float(observed_period_days))
            or observed_period_days <= 0.0
            or not math.isfinite(float(outer_eccentricity))
            or not 0.0 <= outer_eccentricity < 1.0
            or not math.isfinite(float(mutual_inclination_rad))
            or not 0.0 <= mutual_inclination_rad <= pi
        ):
            raise ValueError(
                "hierarchical stability requires a finite positive observed period, "
                "0 <= outer eccentricity < 1 and 0 <= mutual inclination <= pi"
            )
        if (
            np.any(inner_binary_mass_solar <= 0.0)
            or np.any(outer_companion_mass_solar <= 0.0)
        ):
            raise ValueError(
                "hierarchical stability requires finite periods and positive masses"
            )
    log_period = module.asarray(log_period_days, dtype=float)
    inner = module.asarray(inner_binary_mass_solar, dtype=float)
    outer = module.asarray(outer_companion_mass_solar, dtype=float)
    q_out = outer / inner
    critical_axis_ratio = (
        MARDLING_AARSETH_2001_STABILITY_COEFFICIENT
        * module.power(1.0 + q_out, 0.4)
        * module.power(1.0 + outer_eccentricity, 0.4)
        * module.power(1.0 - outer_eccentricity, -1.2)
        * (1.0 - MARDLING_AARSETH_2001_INCLINATION_FACTOR_PER_RADIAN * mutual_inclination_rad / pi)
    )
    total_mass = inner + outer
    minimum_log_period = (
        module.log10(observed_period_days)
        + 1.5 * module.log10(critical_axis_ratio)
        + 0.5 * (module.log10(inner) - module.log10(total_mass))
    )
    return log_period >= minimum_log_period


# Dupuy & Liu (2011), ApJ 733, 122, DOI
# ``10.1088/0004-637X/733/2/122``, Appendix A/Table 6: for very low-mass
# binaries the median semi-major axis / projected separation is 1.16 (68.3%
# interval 0.84--1.97), an ensemble statistical conversion, not a per-system
# conditional orbit. Retained for callers of the historical conversion only;
# the population model draws an independent orientation instead.
DUPUY_LIU_2011_MEDIAN_SEMIMAJOR_AXIS_OVER_PROJECTED_SEPARATION = 1.16


def companion_log_period_from_log_projected_separation(
    total_mass_solar, log_projected_separation_au, array_module=np
):
    """Convert a projected separation to log10 orbital period [days].

    The Dupuy & Liu (2011) median semi-major-axis factor converts the
    projected separation to a physical axis, and Kepler's third law uses the
    total pair mass, matching Giacalone et al. (2021) Sect. 2.4.3 step 3
    ("the masses of the target and simulated secondary").  The projected
    separation argument stays the quantity the Winters et al. (2019) sample
    actually measured.
    """
    if array_module is np:
        log_projected_separation_au = real_array(log_projected_separation_au, "log projected separations")
    return _companion_log_period_from_log_separation(
        total_mass_solar,
        array_module.asarray(log_projected_separation_au, dtype=float)
        + math.log10(DUPUY_LIU_2011_MEDIAN_SEMIMAJOR_AXIS_OVER_PROJECTED_SEPARATION),
        array_module=array_module,
    )


def sample_companion_log_projected_separation(x: np.ndarray, M_s: float) -> np.ndarray:
    """Sample the Winters et al. (2019) log10 projected separation [AU].

    This is the measured M-dwarf quantity (Sect. 5.4/Fig. 16): a Gaussian in
    log10 projected separation, mean log10(20 AU), sigma 1.16 dex. Retained
    as the fitted marginal, not the population's orbit generator.
    Finite real quantiles must lie in (0,1), primary mass in [0.075,0.60]
    Msun; invalid inputs raise ValueError. Output preserves quantile shape.
    """
    u = unit_quantiles(x, "companion separation quantiles", open_endpoints=True)
    M_s = real_scalar(M_s, "primary mass", positive=True)
    if (
        not math.isfinite(M_s)
        or M_s < WINTERS_2019_M_DWARF_MINIMUM_MASS_SOLAR
        or M_s > WINTERS_2019_M_DWARF_MAXIMUM_MASS_SOLAR
    ):
        raise ValueError(
            "Winters et al. (2019) projected separation requires a primary mass "
            "of at least 0.075 and at most 0.60 solar masses"
        )
    return (
        WINTERS_2019_LOG10_SEPARATION_MEAN_AU
        + WINTERS_2019_LOG10_SEPARATION_STANDARD_DEVIATION_DEX * _standard_normal_ppf(u)
    )


def winters_log_semimajor_axis_parameters() -> Tuple[float, float]:
    """Moment-matched log10(a/AU) for circular, isotropic Winters binaries.

    For u uniform on [0,1], s/a = sqrt(1-u**2). Its log10 mean is
    (ln 2 - 1)/ln 10 and variance (1 - pi**2/12)/(ln 10)**2. Assuming
    log(a) is normal matches the projected mean and variance, not its full
    Gaussian distribution: log(s/a) itself is not normal.
    """
    projection_mean = (math.log(2.0) - 1.0) / math.log(10.0)
    projection_variance = (1.0 - math.pi**2 / 12.0) / math.log(10.0)**2
    variance = WINTERS_2019_LOG10_SEPARATION_STANDARD_DEVIATION_DEX**2 - projection_variance
    if not math.isfinite(variance) or variance <= 0.0:
        raise ValueError("Winters projected-separation variance must exceed the orbital projection variance")
    return WINTERS_2019_LOG10_SEPARATION_MEAN_AU - projection_mean, math.sqrt(variance)


def sample_companion_log_semimajor_axis(x: np.ndarray, M_s: float) -> np.ndarray:
    """Draw moment-matched log10(a/AU), finite real quantiles strictly in (0,1).

    The primary mass is in [0.075,0.80] Msun; invalid values raise ValueError.
    Endpoint quantiles of the unbounded Gaussian have no finite separation.
    """
    u = unit_quantiles(x, "companion separation quantiles", open_endpoints=True)
    M_s = real_scalar(M_s, "primary mass", positive=True)
    if not WINTERS_2019_M_DWARF_MINIMUM_MASS_SOLAR <= M_s <= MOE2017_PRIMARY_MASS_CALIBRATION_MINIMUM_SOLAR:
        raise ValueError("Winters et al. (2019) M-dwarf prior requires 0.075 <= primary mass <= 0.80 solar masses")
    mean, sigma = winters_log_semimajor_axis_parameters()
    return mean + sigma * _standard_normal_ppf(u)


_KEPLER_LOG_PERIOD_CONSTANT = (
    math.log10(4.0 * pi ** 2) + 3.0 * math.log10(au)
    - math.log10(G * Msun) - 2.0 * math.log10(SECONDS_PER_DAY)
)


def _companion_log_period_from_log_separation(
    M_s: float, log_separation_au: np.ndarray, array_module=np
) -> np.ndarray:
    """Kepler period in log10 days from log10 semi-major axis [AU] and total mass [Msun]."""
    if array_module is np:
        log_separation_au = real_array(log_separation_au, "log semimajor axes")
        M_s = real_array(M_s, "total pair masses")
        if np.any(M_s <= 0):
            raise ValueError("total pair masses must be positive")
    return (3.0 * array_module.asarray(log_separation_au, dtype=float)
            - array_module.log10(M_s) + _KEPLER_LOG_PERIOD_CONSTANT) / 2.0
