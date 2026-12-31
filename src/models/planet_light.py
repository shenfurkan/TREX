"""The light of a transiting planet itself, and its loss while the planet is behind its star.

A hot planet shines: near superior conjunction its reflected and thermal light disappears, and the light
curve shows a shallow second dip. How bright the planet is depends on its albedo and heat transport, which
the data do not give, so the depth of that dip is integrated out with equal weight from zero to the most a
planet of that radius and orbit can give. Light is either reflected or absorbed and radiated again, so the most
is the larger of the two extremes of Wong et al. (2021), AJ 162, 127, DOI ``10.3847/1538-3881/ac0c7d``, Eqs. 1-2:
a white sphere, whose geometric albedo is 2/3, and a black day side that keeps its heat. The planets whose
eclipse TESS has measured lie below it. For a cool or small planet it is far below the noise and the likelihood
is that of a dark planet.

The dip enters the model linearly, so the integral over its depth is a Gaussian one and is exact here; no
scenario gains a sampled parameter. Every function takes ``xp`` (NumPy or ``jax.numpy``) and works per element.
"""

from __future__ import annotations

import math

import numpy as np

from trex.stellar_light.passband import TESS_BAND_TEMPERATURE_MIN_K, _tess_band_log_blackbody_flux

# Cowan & Agol (2011), ApJ 729, 54, DOI 10.1088/0004-637X/729/1/54, Eq. 4 with zero Bond albedo and recirculation.
DAYSIDE_TEMPERATURE_FACTOR = (2.0 / 3.0) ** 0.25
# Geometric albedo of a sphere that scatters all light evenly.
WHITE_SPHERE_GEOMETRIC_ALBEDO = 2.0 / 3.0
# NUMERICAL_POLICY: below this width of the exponent the Gaussian form loses digits and 16 nodes are exact to 1e-6.
_QUADRATURE_WIDTH = 0.3
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(16)
_NODES, _WEIGHTS = 0.5 * (_NODES + 1.0), 0.5 * _WEIGHTS


def maximum_planet_light(radius_ratio, a_rs, ecc, argp_deg, host_teff_k, xp=np):
    """The most light a planet can give near superior conjunction, as a fraction of its host's TESS-band light."""
    distance = a_rs * (1.0 - ecc ** 2) / (1.0 - ecc * xp.sin(xp.radians(argp_deg)))
    dayside = host_teff_k * DAYSIDE_TEMPERATURE_FACTOR / xp.sqrt(distance)
    log_temperature, log_flux = (xp.asarray(column) for column in _tess_band_log_blackbody_flux())
    brightness = xp.exp(xp.interp(xp.log(dayside), log_temperature, log_flux)
                        - xp.interp(xp.log(host_teff_k), log_temperature, log_flux))
    # A day side below the coolest tabulated temperature gives no light worth counting in this band.
    thermal = xp.where(dayside >= TESS_BAND_TEMPERATURE_MIN_K, brightness, 0.0)
    return radius_ratio ** 2 * xp.maximum(WHITE_SPHERE_GEOMETRIC_ALBEDO / distance ** 2, thermal)


def hidden_planet_fraction(separation, radius_ratio, planet_in_front, xp=np):
    """Share of a uniform planet disc behind its star: the overlap area of two circles.

    ``separation`` and ``radius_ratio`` are in stellar radii; the planet is the smaller disc.
    """
    k = radius_ratio
    d = xp.clip(separation, xp.abs(1.0 - k), 1.0 + k)
    planet_half_angle = xp.arccos(xp.clip((d ** 2 + k ** 2 - 1.0) / (2.0 * d * k), -1.0, 1.0))
    star_half_angle = xp.arccos(xp.clip((d ** 2 + 1.0 - k ** 2) / (2.0 * d), -1.0, 1.0))
    kite = 0.5 * xp.sqrt(xp.maximum((1.0 + k - d) * (d + k - 1.0) * (d - k + 1.0) * (d + k + 1.0), 0.0))
    overlap = (k ** 2 * planet_half_angle + star_half_angle - kite) / (math.pi * k ** 2)
    return xp.where(planet_in_front, 0.0, overlap)


def light_log_factor(slope, curvature, xp=np):
    """``ln`` of the mean of ``exp(slope x - curvature x**2 / 2)`` over x from 0 to 1, for ``curvature >= 0``."""
    if xp is np:
        from scipy.special import log_ndtr
    else:
        from jax.scipy.special import log_ndtr
    width = xp.sqrt(curvature)
    narrow = width < _QUADRATURE_WIDTH
    exponent = xp.expand_dims(slope, -1) * _NODES - 0.5 * xp.expand_dims(curvature, -1) * _NODES ** 2
    peak = xp.max(exponent, axis=-1)
    nodes = peak + xp.log(xp.sum(_WEIGHTS * xp.exp(exponent - xp.expand_dims(peak, -1)), axis=-1))
    safe = xp.where(narrow, 1.0, width)
    lower, upper = -slope / safe, safe - slope / safe
    # The difference of two normal integrals is taken in the tail where it keeps its digits.
    near, far = xp.where(lower > 0.0, -lower, upper), xp.where(lower > 0.0, -upper, lower)
    near, far = log_ndtr(near), log_ndtr(far)
    gaussian = (0.5 * (slope / safe) ** 2 + 0.5 * math.log(2.0 * math.pi) - xp.log(safe)
                + near + xp.log1p(-xp.exp(far - near)))
    return xp.where(narrow, nodes, gaussian)


def likelihood_with_light(log_likelihood, model, dip, xp=np):
    """``log_likelihood(model - x * dip)`` averaged over x from 0 to 1, for a likelihood Gaussian in the model.

    Three evaluations fix the parabola, so any fixed noise covariance or integrated baseline is kept.
    """
    dark, middle, full = (log_likelihood(model - x * dip) for x in (0.0, 0.5, 1.0))
    curvature = xp.maximum(4.0 * (2.0 * middle - dark - full), 0.0)
    return dark + light_log_factor(full - dark + 0.5 * curvature, curvature, xp)
