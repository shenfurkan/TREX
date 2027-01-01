"""Moe--Di Stefano mass-ratio inversion kernels, re-exported by priors."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from trex.populations._parameters import MOE2017_Q_BREAK_MID, MOE2017_Q_SLOPE_LOW, MOE2017_Q_TWIN_THRESHOLD
from trex.foundation._validation import boolean, real_array, unit_quantiles
from trex.stellar.mass_ratio_floor import RARE_COMPANION_FACTOR, rare_companion_edge


def rare_area(floor, array_module):
    """Unnormalized probability between an eclipsing floor and the edge of the rare companions."""
    power = MOE2017_Q_SLOPE_LOW + 1.0
    return RARE_COMPANION_FACTOR * (rare_companion_edge(floor, array_module) ** power - floor ** power) / power


def small_q_area(target, floor, array_module=np):
    """Area under ``q**0.3`` above the floor that holds the same quantile as ``target``.

    Rare companions keep the shape of the law and only ``RARE_COMPANION_FACTOR`` of its weight,
    so their part of the quantile axis is stretched back before the power law is inverted.
    """
    return target + array_module.minimum(target, rare_area(floor, array_module)) * (1.0 / RARE_COMPANION_FACTOR - 1.0)


def broken_power_law_coefficients(q_min: np.ndarray, p2: np.ndarray, F_twin: np.ndarray, *, eclipsing: bool = False):
    """Segment bounds and normalization of the Moe & Di Stefano (2017) Fig. 2 law.

    Returns ``(steep_lower, twin_lower, A1, A2, I1, I2, I3)`` broadcast over the
    inputs: the lower bounds of the steep and twin segments, the continuity
    factors and the unnormalized integral of each segment. The NumPy inverse
    CDF and the device background-EB integrand share this one evaluation.
    ``eclipsing`` marks floors from ``eclipsing_mass_ratio_floors``; ``I1`` then
    counts the companions below ``rare_companion_edge`` at their measured rarity.
    """
    p1 = MOE2017_Q_SLOPE_LOW
    q_break = MOE2017_Q_BREAK_MID
    q_twin = MOE2017_Q_TWIN_THRESHOLD
    q_min, p2, F_twin = np.broadcast_arrays(
        real_array(q_min, "mass-ratio floors"), real_array(p2, "mass-ratio slopes"),
        real_array(F_twin, "twin fractions"),
    )
    if np.any((q_min <= 0) | (q_min >= 1.0)):
        raise ValueError(
            "Moe & Di Stefano mass-ratio prior has no valid q support for this primary mass"
        )
    if np.any((F_twin < 0) | (F_twin >= 1)):
        raise ValueError("twin fractions must lie in [0, 1)")

    s = p2 + 1.0
    # When the support already begins above the mass-ratio break there is no
    # shallow small-q segment left, so the steep segment starts at q_min and
    # carries no continuity rescaling -- the same structure the reference
    # implementation uses for its low-mass primaries.
    has_small_q_segment = q_min < q_break
    steep_lower = np.where(has_small_q_segment, q_break, q_min)
    A1 = np.where(
        has_small_q_segment, q_break ** p1 / np.power(q_break, p2), 1.0
    )

    twin_ratio = (
        _power_law_integral(steep_lower, 1.0, s) / _power_law_integral(q_twin, 1.0, s)
    )
    A2 = 1.0 + (F_twin / (1.0 - F_twin)) * twin_ratio

    first_floor = rare_companion_edge(q_min) if eclipsing else q_min
    I1 = np.where(
        has_small_q_segment,
        (q_break ** (p1 + 1.0) - np.power(first_floor, p1 + 1.0)) / (p1 + 1.0),
        0.0,
    )
    if eclipsing:
        I1 = I1 + rare_area(q_min, np)
    # Above the twin threshold only q**p2 remains; its constant twin factor cancels.
    twin_lower = np.maximum(q_twin, q_min)
    I2 = A1 * _power_law_integral(steep_lower, twin_lower, s)
    I3 = A2 * A1 * _power_law_integral(twin_lower, 1.0, s)
    if not all(np.isfinite(item).all() for item in (A1, A2, I1, I2, I3)):
        raise ValueError("Moe & Di Stefano mass-ratio normalization is not positive")
    return steep_lower, twin_lower, A1, A2, I1, I2, I3


def _broken_power_law_mass_ratio_inverse(
    q_min: np.ndarray, p2: np.ndarray, F_twin: np.ndarray, shape: Tuple[int, ...], *, eclipsing: bool = False
):
    """Prepare the dimensionless three-segment law and return ``u -> q``.

    Finite real q_min in (0,1), finite slope p2, and F_twin in [0,1) must
    broadcast to shape. The returned callable requires finite real [0,1]
    quantiles with EXACTLY that shape. Its ``.cdf(q)`` attribute accepts finite
    real q with that shape, clipping q to [q_min,1] before integrating.
    Invalid parameters/shape/quantiles raise ValueError.
    """
    p1 = MOE2017_Q_SLOPE_LOW
    q_twin = MOE2017_Q_TWIN_THRESHOLD
    q_min, p2, F_twin = (
        np.broadcast_to(real_array(value, name), shape) for value, name in
        ((q_min, "mass-ratio floors"), (p2, "mass-ratio slopes"), (F_twin, "twin fractions"))
    )
    s = p2 + 1.0
    steep_lower, twin_lower, A1, A2, I1, I2, I3 = broken_power_law_coefficients(q_min, p2, F_twin, eclipsing=eclipsing)
    total = I1 + I2 + I3
    if np.any(total <= 0.0) or not np.all(np.isfinite(total)):
        raise ValueError("Moe & Di Stefano mass-ratio normalization is not positive")

    q_min_power = np.power(q_min, p1 + 1.0)
    I12 = I1 + I2
    A12 = A1 * A2

    def invert(u: np.ndarray) -> np.ndarray:
        u = unit_quantiles(u, "mass-ratio quantiles")
        if u.shape != shape:
            raise ValueError("mass-ratio quantiles must match the prepared host shape")
        target = u * total
        q = np.empty(u.shape, dtype=float)
        first = target <= I1
        second = (~first) & (target <= I12)
        third = ~(first | second)

        area = small_q_area(target[first], q_min[first]) if eclipsing else target[first]
        q[first] = np.power(
            area * (p1 + 1.0) + q_min_power[first],
            1.0 / (p1 + 1.0),
        )
        q[second] = _power_law_inverse(
            steep_lower[second], (target[second] - I1[second]) / A1[second], s[second]
        )
        q[third] = _power_law_inverse(
            twin_lower[third],
            (target[third] - I1[third] - I2[third]) / A12[third],
            s[third],
        )
        # NUMERICAL_GUARD: the exact inverse CDF never returns less than q_min, but
        # its power and log evaluations can round a quantile at the floor to a value
        # an ulp below it. Such a value is the floor itself, not a draw outside the
        # support, so it is returned as the floor.
        np.maximum(q, q_min, out=q)
        q[u == 0] = q_min[u == 0]
        q[u == 1] = 1.0
        if not np.isfinite(q).all() or np.any(q > 1):
            raise ValueError("mass-ratio inverse is unrepresentable on its support")
        return q

    def cdf(q: np.ndarray) -> np.ndarray:
        """The exact inverse of ``invert``: quantile of ``q``, clipped to the support."""
        q = real_array(q, "mass ratios")
        if q.shape != shape:
            raise ValueError("mass ratios must match the prepared host shape")
        q = np.clip(q, q_min, 1.0)
        first = q < steep_lower
        second = (~first) & (q < q_twin)
        third = ~(first | second)
        result = np.empty(shape)
        area = (np.power(q[first], p1 + 1.0) - q_min_power[first]) / (p1 + 1.0)
        if eclipsing:
            area -= np.minimum(area, rare_area(q_min[first], np) / RARE_COMPANION_FACTOR) * (1.0 - RARE_COMPANION_FACTOR)
        result[first] = area
        result[second] = I1[second] + A1[second] * _power_law_integral(steep_lower[second], q[second], s[second])
        result[third] = I12[third] + A12[third] * _power_law_integral(twin_lower[third], q[third], s[third])
        return result / total

    def density(q: np.ndarray) -> np.ndarray:
        """Prior density at mass ratios ``q``, zero outside the support."""
        q = np.asarray(q, dtype=float)
        weight = np.where(q < steep_lower, np.power(q, p1), A1 * np.power(q, p2) * np.where(q < q_twin, 1.0, A2))
        if eclipsing:
            weight = np.where((q < steep_lower) & (q < rare_companion_edge(q_min)), RARE_COMPANION_FACTOR, 1.0) * weight
        return np.where((q >= q_min) & (q <= 1.0), weight / total, 0.0)

    invert.cdf, invert.density = cdf, density
    return invert


def _power_law_integral(lower, upper, exponent: np.ndarray) -> np.ndarray:
    """Return the integral of ``q ** (exponent - 1)`` from ``lower`` to ``upper``.

    Bounds/exponents may be broadcast arrays. Evaluated as
    ``(upper**s - lower**s) / s`` but written with ``expm1``/``log``
    so it stays accurate through the removable singularity at ``s = 0``, where
    the integral is ``log(upper / lower)``.  A power-law slope of exactly -1 is
    reachable here because the slope varies continuously with orbital period.
    """
    s = np.asarray(exponent, dtype=float)
    lower_arr = np.asarray(lower, dtype=float)
    span = np.log(np.asarray(upper, dtype=float)) - np.log(lower_arr)
    scaled = np.power(lower_arr, s)
    ratio = np.where(
        s == 0.0, span, np.expm1(s * span) / np.where(s == 0.0, 1.0, s)
    )
    return scaled * ratio


def _power_law_inverse(
    lower, integral: np.ndarray, exponent: np.ndarray
) -> np.ndarray:
    """Invert ``_power_law_integral(lower, q, exponent)`` for ``q``."""
    s = np.asarray(exponent, dtype=float)
    value = np.asarray(integral, dtype=float)
    lower_arr = np.asarray(lower, dtype=float)
    log_lower = np.log(lower_arr)
    if not np.any(s == 0.0):
        # Nonzero-exponent inverse of the power-law integral above; q is dimensionless.
        scaled = value * s / np.power(lower_arr, s)
        return np.exp(log_lower + np.log1p(scaled) / s)
    scaled = np.where(
        s == 0.0,
        0.0,
        value * s / np.power(lower_arr, np.where(s == 0.0, 0.0, s)),
    )
    return np.where(
        s == 0.0,
        lower_arr * np.exp(value),
        np.exp(log_lower + np.log1p(scaled) / np.where(s == 0.0, 1.0, s)),
    )


def eb_mass_ratio_support(q, use_2xP):
    """Disjoint EB/twin support without renormalizing the full-q prior.

    Giacalone et al. (2021), AJ 161, 24, §2.4.4,
    DOI 10.3847/1538-3881/abc6af; TRICERATOPS 1.0.20 lnZ_TEB uses >=
    at the measure-zero twin boundary. q and the threshold are dimensionless.

    For the underlying short-period prior, Giacalone et al. Eq. 12 prints
    ``q**(-5.0)`` for q > 0.3. TREX uses ``q**(-0.5)`` because it follows
    the original solar-type fit of Moe & Di Stefano (2017), §9.1, Eq. 9,
    DOI 10.3847/1538-4365/aa6fb6.
    """
    use_2xP = boolean(use_2xP, "use_2xP")
    q = real_array(q, "mass ratios")
    if np.any((q <= 0) | (q > 1)):
        raise ValueError("EB mass ratios must lie in (0, 1]")
    return q >= MOE2017_Q_TWIN_THRESHOLD if use_2xP else q < MOE2017_Q_TWIN_THRESHOLD
