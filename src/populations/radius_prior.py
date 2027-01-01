"""The planet-radius prior and its inverse."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import erfcx as _erfcx

from trex.foundation.constants import pi
from trex.foundation._validation import boolean, real_array, unit_quantiles


# Pre-computed normalisation constants for the broken power-law planet-radius
# prior of Giacalone et al. (2021, AJ, 161, 24), Sect. 2.4.2, Eqs. 10–11,
# DOI 10.3847/1538-3881/abc6af:
# breaks at 3 and 6 R_earth, range 0.5-20 R_earth, indices (0, -4, -0.5) for
# FGK dwarfs and (0, -7, -0.5) for M dwarfs.  The paper gives no numeric
# M/FGK mass boundary for this prior. Its Sect. 2.3 uses 0.63 Msun for
# stellar-property relations, corresponding roughly to 4000 K; adopting that
# threshold for the radius prior is a TREX modeling choice, not a published
# occurrence cutoff.
# NASA Exoplanet Archive PSCompPars transiting planets (TAP query) have 22
# entries with measured pl_rade > 20 R_earth among 4,832 (0.455%),
# all around hosts above 0.63 Msun; the largest nominal radius is 29.33
# R_earth.  HAT-P-67 b (2.140 R_Jup; Wang et al. 2025, AJ 169, 336,
# DOI 10.3847/1538-3881/adcec9) and TOI-1408 b (~2.2 R_Jup; Korth et al.
# 2024, ApJL 971, L28, DOI 10.3847/2041-8213/ad65fd) are well-characterized
# confirmed planets above 20 R_earth.  Above the G21 radius range TREX
# continues the upper segment to 30 R_earth with an exponential taper whose
# scale makes the FGK tail fraction equal the archive result; the M-dwarf
# branch uses the same radial taper and inherits a smaller tail fraction.
RADIUS_PRIOR_M_DWARF_MAXIMUM_MASS_SOLAR = 0.63
_R_BREAK1 = 3.0    # R_earth
_R_BREAK2 = 6.0    # R_earth
_R_G21_MAX = 20.0  # R_earth, upper end of the G21 radius range
_R_MIN = 0.5
_R_MAX = 30.0      # R_earth, upper support of the tapered tail
_R_TAIL_SCALE = 0.5407078754158212  # R_earth; gives 22/4832 FGK tail mass

# Power-law indices for M_s > 0.63 Msun
_P1_HI, _P2_HI, _P3_HI = 0.0, -4.0, -0.5
# Power-law indices for M_s <= 0.63 Msun
_P1_LO, _P2_LO, _P3_LO = 0.0, -7.0, -0.5

# Tapered-tail integrals: integral_20^R r^-0.5 exp(-(r-20)/scale) dr.
_TAIL_SQRT_PI_W = math.sqrt(pi * _R_TAIL_SCALE)
_TAIL_ERFCX_START = _erfcx(math.sqrt(_R_G21_MAX / _R_TAIL_SCALE))
_TAIL_END_WEIGHT = math.exp(-(_R_MAX - _R_G21_MAX) / _R_TAIL_SCALE)
_TAIL_ERFCX_END = _erfcx(math.sqrt(_R_MAX / _R_TAIL_SCALE))
_TAIL_ERFCX_SPAN = _TAIL_ERFCX_START - _TAIL_END_WEIGHT * _TAIL_ERFCX_END
_TAIL_SHAPE = _TAIL_SQRT_PI_W * _TAIL_ERFCX_SPAN

_A1 = _R_BREAK1 ** _P1_HI / _R_BREAK1 ** _P2_HI
_A2 = _R_BREAK2 ** _P2_HI / _R_BREAK2 ** _P3_HI
_I1 = (_R_BREAK1 ** (_P1_HI + 1) - _R_MIN ** (_P1_HI + 1)) / (_P1_HI + 1)
_I2 = _A1 * (_R_BREAK2 ** (_P2_HI + 1) - _R_BREAK1 ** (_P2_HI + 1)) / (_P2_HI + 1)
_I3 = _A2 * _A1 * (_R_G21_MAX ** (_P3_HI + 1) - _R_BREAK2 ** (_P3_HI + 1)) / (_P3_HI + 1)
_I3_TAIL = _A1 * _A2 * _TAIL_SHAPE
_NORM1 = 1.0 / (_I1 + _I2 + _I3 + _I3_TAIL)

_A3 = _R_BREAK1 ** _P1_LO / _R_BREAK1 ** _P2_LO
_A4 = _R_BREAK2 ** _P2_LO / _R_BREAK2 ** _P3_LO
_I4 = (_R_BREAK1 ** (_P1_LO + 1) - _R_MIN ** (_P1_LO + 1)) / (_P1_LO + 1)
_I5 = _A3 * (_R_BREAK2 ** (_P2_LO + 1) - _R_BREAK1 ** (_P2_LO + 1)) / (_P2_LO + 1)
_I6 = _A4 * _A3 * (_R_G21_MAX ** (_P3_LO + 1) - _R_BREAK2 ** (_P3_LO + 1)) / (_P3_LO + 1)
_I6_TAIL = _A3 * _A4 * _TAIL_SHAPE
_NORM2 = 1.0 / (_I4 + _I5 + _I6 + _I6_TAIL)


def _radius_tail_quantile(quantile: np.ndarray) -> np.ndarray:
    """Invert the normalized tapered-tail CDF by Newton iteration [R_earth]."""
    one_minus = np.maximum(1.0 - quantile, 0.0)
    positive = one_minus > 0.0
    radius = np.where(
        positive,
        _R_G21_MAX - _R_TAIL_SCALE * np.log(np.where(positive, one_minus, 1.0)),
        _R_MAX,
    )
    radius = np.clip(radius, _R_G21_MAX, _R_MAX)
    for _ in range(5):
        weight = np.exp(-(radius - _R_G21_MAX) / _R_TAIL_SCALE)
        b = np.sqrt(radius / _R_TAIL_SCALE)
        cdf = (_TAIL_ERFCX_START - weight * _erfcx(b)) / _TAIL_ERFCX_SPAN
        density = weight / (_TAIL_SQRT_PI_W * np.sqrt(radius) * _TAIL_ERFCX_SPAN)
        radius = np.clip(radius - (cdf - quantile) / density, _R_G21_MAX, _R_MAX)
    return radius


def sample_rp(x: np.ndarray, M_s: np.ndarray, flatpriors: bool = False) -> np.ndarray:
    """Sample the inverse-CDF radius prior in Giacalone et al. (2021).

    The piecewise power laws are AJ 161, 24, Sect. 2.4.2, Eqs. 10–11,
    DOI 10.3847/1538-3881/abc6af, continued above 20 R_earth with an
    exponential taper to 30 R_earth. The normalizations are defined above.

    Args:
        x: Finite real unit quantiles in [0, 1], scalar or array.
        M_s: Finite positive host masses [Msun], broadcastable with x.
        flatpriors: If True, sample uniformly in [0.5, 30] R_earth.

    Returns:
        Planet radii [R_earth], broadcast shape. Invalid inputs raise ValueError.
    """
    flatpriors = boolean(flatpriors, "flatpriors")
    x = unit_quantiles(x, "radius quantiles")
    M_s = real_array(M_s, "host masses")
    if np.any(M_s <= 0):
        raise ValueError("host masses must be positive")
    x, M_s = np.broadcast_arrays(x, M_s)

    if flatpriors:
        return x * (_R_MAX - _R_MIN) + _R_MIN
    x = x.copy()
    upper_endpoint = x == 1.0

    hi_mass = M_s > RADIUS_PRIOR_M_DWARF_MAXIMUM_MASS_SOLAR
    lo_mass = ~hi_mass

    # High-mass branch
    if np.any(hi_mass):
        m1 = hi_mass & (x <= _NORM1 * _I1)
        m2 = hi_mass & (x > _NORM1 * _I1) & (x <= _NORM1 * (_I1 + _I2))
        m3 = hi_mass & (x > _NORM1 * (_I1 + _I2)) & (x <= _NORM1 * (_I1 + _I2 + _I3))
        mtail = hi_mass & (x > _NORM1 * (_I1 + _I2 + _I3)) & ~upper_endpoint
        x[m1] = (x[m1] / _NORM1 * (_P1_HI + 1) + _R_MIN ** (_P1_HI + 1)) ** (1.0 / (_P1_HI + 1))
        x[m2] = ((x[m2] / _NORM1 - _I1) * (_P2_HI + 1) / _A1 + _R_BREAK1 ** (_P2_HI + 1)) ** (1.0 / (_P2_HI + 1))
        xx = x[m3]
        x[m3] = ((xx / _NORM1 - _I1 - _I2) * (_P3_HI + 1) / (_A1 * _A2) + _R_BREAK2 ** (_P3_HI + 1)) ** (1.0 / (_P3_HI + 1))
        if np.any(mtail):
            xt = x[mtail]
            tail_q = np.clip((xt / _NORM1 - _I1 - _I2 - _I3) / _I3_TAIL, 0.0, 1.0)
            x[mtail] = _radius_tail_quantile(tail_q)

    # Low-mass branch
    if np.any(lo_mass):
        m4 = lo_mass & (x <= _NORM2 * _I4)
        m5 = lo_mass & (x > _NORM2 * _I4) & (x <= _NORM2 * (_I4 + _I5))
        m6 = lo_mass & (x > _NORM2 * (_I4 + _I5)) & (x <= _NORM2 * (_I4 + _I5 + _I6))
        mtail = lo_mass & (x > _NORM2 * (_I4 + _I5 + _I6)) & ~upper_endpoint
        x[m4] = (x[m4] / _NORM2 * (_P1_LO + 1) + _R_MIN ** (_P1_LO + 1)) ** (1.0 / (_P1_LO + 1))
        x[m5] = ((x[m5] / _NORM2 - _I4) * (_P2_LO + 1) / _A3 + _R_BREAK1 ** (_P2_LO + 1)) ** (1.0 / (_P2_LO + 1))
        xx = x[m6]
        x[m6] = ((xx / _NORM2 - _I4 - _I5) * (_P3_LO + 1) / (_A3 * _A4) + _R_BREAK2 ** (_P3_LO + 1)) ** (1.0 / (_P3_LO + 1))
        if np.any(mtail):
            xt = x[mtail]
            tail_q = np.clip((xt / _NORM2 - _I4 - _I5 - _I6) / _I6_TAIL, 0.0, 1.0)
            x[mtail] = _radius_tail_quantile(tail_q)

    x[upper_endpoint] = _R_MAX
    return x


def radius_quantile(radius: np.ndarray, M_s: np.ndarray, flatpriors: bool = False) -> np.ndarray:
    """Radius CDF for finite real broadcast radius [R_earth]/positive mass [Msun].

    Radii outside [0.5,30] are assigned the nearest support endpoint.
    Boolean/text/nonfinite inputs or nonboolean flatpriors raise ValueError.
    """
    flatpriors = boolean(flatpriors, "flatpriors")
    radius, M_s = np.broadcast_arrays(real_array(radius, "radii"), real_array(M_s, "host masses"))
    if np.any(M_s <= 0):
        raise ValueError("host masses must be positive")
    radius = np.clip(radius, _R_MIN, _R_MAX)
    if flatpriors:
        return (radius - _R_MIN) / (_R_MAX - _R_MIN)

    def branch(values, p1, p2, p3, a1, a2, i1, i2, i3, norm):
        # Integrals of the power-law segments and tapered tail, the constants sample_rp inverts.
        result = np.empty(values.shape)
        first = values <= _R_BREAK1
        second = (~first) & (values <= _R_BREAK2)
        third = (~first) & (~second) & (values <= _R_G21_MAX)
        tail = values > _R_G21_MAX
        result[first] = norm * (values[first] ** (p1 + 1) - _R_MIN ** (p1 + 1)) / (p1 + 1)
        result[second] = norm * (i1 + a1 * (values[second] ** (p2 + 1) - _R_BREAK1 ** (p2 + 1)) / (p2 + 1))
        result[third] = norm * (i1 + i2 + a1 * a2 * (values[third] ** (p3 + 1) - _R_BREAK2 ** (p3 + 1)) / (p3 + 1))
        if np.any(tail):
            tv = values[tail]
            weight = np.exp(-(tv - _R_G21_MAX) / _R_TAIL_SCALE)
            tail_raw = a1 * a2 * _TAIL_SQRT_PI_W * (
                _TAIL_ERFCX_START - weight * _erfcx(np.sqrt(tv / _R_TAIL_SCALE))
            )
            result[tail] = norm * (i1 + i2 + i3 + tail_raw)
        return np.clip(result, 0.0, 1.0)

    high = M_s > RADIUS_PRIOR_M_DWARF_MAXIMUM_MASS_SOLAR
    result = np.empty(radius.shape)
    result[high] = branch(radius[high], _P1_HI, _P2_HI, _P3_HI, _A1, _A2, _I1, _I2, _I3, _NORM1)
    result[~high] = branch(radius[~high], _P1_LO, _P2_LO, _P3_LO, _A3, _A4, _I4, _I5, _I6, _NORM2)
    return result


def radius_density(radius: np.ndarray, M_s: np.ndarray, flatpriors: bool = False) -> np.ndarray:
    """Prior density [1/R_earth] at radii [R_earth] inside the support, for host masses [Msun]."""
    radius, M_s = np.broadcast_arrays(real_array(radius, "radii"), real_array(M_s, "host masses"))
    if boolean(flatpriors, "flatpriors"):
        return np.full(radius.shape, 1.0 / (_R_MAX - _R_MIN))
    taper = np.exp(-np.maximum(radius - _R_G21_MAX, 0.0) / _R_TAIL_SCALE)

    def branch(p1, p2, p3, a1, a2, norm):
        return norm * np.where(radius <= _R_BREAK1, radius ** p1, a1 * np.where(
            radius <= _R_BREAK2, radius ** p2, a2 * radius ** p3 * taper))

    return np.where(M_s > RADIUS_PRIOR_M_DWARF_MAXIMUM_MASS_SOLAR,
                    branch(_P1_HI, _P2_HI, _P3_HI, _A1, _A2, _NORM1), branch(_P1_LO, _P2_LO, _P3_LO, _A3, _A4, _NORM2))
