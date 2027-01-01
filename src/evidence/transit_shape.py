"""The coordinates in which the learned proposal sees a body that crosses its star.

A light curve fixes the light the body takes and its speed across the disc, and hardly anything else.
In the prior's own quantiles those are separate pieces: every star the scenario can draw, and every
companion whose light dilutes the transit, puts the same depth at another radius or mass-ratio
quantile, and the periastron angle is cut at 0 = 360 degrees. A proposal learned there can miss pieces without a sign. Only the proposal uses these
coordinates; prior, likelihood and integral stay on the unit cube, and ``forward`` returns the exact
density of the change.
"""

from __future__ import annotations

import numpy as np
from scipy.special import betainc
from scipy.stats import beta

from trex.evidence.nested_population import _BoundCompanionPopulation
from trex.foundation.constants import Rearth, Rsun
from trex.foundation.physical_constants import POGSON_FLUX_EXPONENT
from trex.populations._parameters import MOE2017_LOGPERIOD_DOMAIN_MIN_DAYS, MOE2017_LOGPERIOD_MAX_DAYS
from trex.populations.companion_priors import companion_law_quantile, sample_companion_log_period, sample_q_companion
from trex.populations.priors import KIPPING_2013_ECCENTRICITY_BETA_A as _A
from trex.populations.priors import KIPPING_2013_ECCENTRICITY_BETA_B as _B
from trex.populations.priors import host_mass_ratio_inverse_cdf, sample_ecc
from trex.populations.radius_prior import radius_density, radius_quantile, sample_rp
from trex.stellar_light.passband import tess_surface_brightness_ratio
from trex.stellar.mass_ratio_floor import MOE2017_Q_DOMAIN_MINIMUM_PRIMARY_MASS_SOLAR
from trex.stellar.stellar_relations import (
    STELLAR_RELATIONS_MASS_MAX_SOLAR, STELLAR_RELATIONS_MASS_MIN_SOLAR, stellar_relations)


def _companion_mass(points, host_mass):
    """Mass [Msun] of the bound companion each point draws, inside the stellar relation's domain."""
    ratio = np.ones(len(points))
    for mass in np.unique(host_mass[host_mass >= MOE2017_Q_DOMAIN_MINIMUM_PRIMARY_MASS_SOLAR]):
        rows = np.flatnonzero(host_mass == mass)
        solar_type, quantile = companion_law_quantile(points[rows, 4], mass)
        if solar_type.any():
            # The likelihood rejects periods outside the law's domain.
            period = np.clip(sample_companion_log_period(quantile[solar_type], mass),
                             MOE2017_LOGPERIOD_DOMAIN_MIN_DAYS, MOE2017_LOGPERIOD_MAX_DAYS)
            ratio[rows[solar_type]] = sample_q_companion(points[rows[solar_type], 5], mass, period)
        if not solar_type.all():
            ratio[rows[~solar_type]] = sample_q_companion(points[rows[~solar_type], 5], mass, None)
    return np.clip(ratio * host_mass, STELLAR_RELATIONS_MASS_MIN_SOLAR, STELLAR_RELATIONS_MASS_MAX_SOLAR)


class TransitShape:
    """One integrand: a planet or a star that crosses the target, a companion or a background star."""

    def __init__(self, base, measure, n_dimensions):
        self.base, self.measure, self.planet = base, measure, hasattr(base, "occultor_radius_ratio")
        # A planet's free eccentricity fits its speed to any star, so the star is drawn from its measure and each gets
        # its share of the draws. A close pair is nearly circular: there the transit chooses the star, and it is learned.
        fixed = base.prior_coordinates + ((n_dimensions - 1,) if self.planet and measure is not None else ())
        self.learned = [i for i in range(n_dimensions) if i not in fixed]

    @classmethod
    def of(cls, integrand):
        """The shape coordinates of this integrand, or None where the target's properties are continuous."""
        base, measure = getattr(integrand, "base", integrand), getattr(integrand, "measure", None)
        if not hasattr(base, "prior_coordinates") or (measure is not None and measure.marginals is not None):
            return None
        return cls(base, measure, integrand.n_dimensions)

    def _star(self, points):
        """Mass [Msun] of the crossed star, radius [Rsun] of a disc as bright as it that gives all the light in the
        image, and the speed over the star's disc on a circle, up to a constant."""
        population, row = self.base.population, None
        if self.measure is None:
            mass, radius = (np.full(len(points), float(v)) for v in (self.base.host_mass, self.base.host_radius))
        else:
            row = self.measure.indices(points[:, -1])
            mass, radius = self.measure.values["mass_solar"][row], self.measure.values["radius_solar"][row]
        share = 1.0
        if population is not None:
            if isinstance(population, _BoundCompanionPopulation):
                teff = population.host_teff if row is None else self.measure.values["teff_k"][row]
                other_mass = _companion_mass(points, mass)
                other_radius, other_teff = stellar_relations(other_mass)
                light = (other_radius / radius) ** 2 * tess_surface_brightness_ratio(other_teff, teff)
            else:
                star = np.minimum((points[:, 4] * population.mass_solar.size).astype(int), population.mass_solar.size - 1)
                other_mass, other_radius = population.mass_solar[star], population.radius_solar[star]
                magnitude, target = (
                    (population.tess_mag, population.target_tess_mag) if population.selection_mag is None
                    else (population.selection_mag, population.selection_depth_mag))
                light = 10.0 ** (POGSON_FLUX_EXPONENT * (magnitude[star] - target))
            share = (light if self.base.hosted else 1.0) / (1.0 + light)
            if self.base.hosted:
                mass, radius = other_mass, other_radius
        height = np.clip(points[:, 3], np.finfo(float).tiny, 1.0)
        return mass, radius / np.sqrt(share), np.cbrt(mass) / (radius * np.sqrt(height * (2.0 - height)))

    @staticmethod
    def _ratio_law(mass):
        # The likelihood rejects lighter hosts; the law itself starts here.
        return host_mass_ratio_inverse_cdf(np.maximum(mass, MOE2017_Q_DOMAIN_MINIMUM_PRIMARY_MASS_SOLAR))

    def _size(self, quantile, mass, radius):
        """Log size of the crossing body relative to the disc, and the log of its slope in the prior quantile.

        A stellar companion is measured by its mass: below a solar mass radii follow masses closely, and
        unlike the radius relation the mass has one inverse.
        """
        if self.planet:
            size = sample_rp(quantile, mass, self.base.use_flat_priors)
            slope = 1.0 / (size * radius_density(size, mass, self.base.use_flat_priors))
            return np.log(size * (Rearth / Rsun) / radius), np.log(slope)
        law = self._ratio_law(mass)
        ratio = law(quantile)
        return np.log(ratio * mass / radius), -np.log(ratio * law.density(ratio))

    def _size_quantile(self, size, mass, radius):
        if self.planet:
            return radius_quantile(np.exp(size) * radius * (Rsun / Rearth), mass, self.base.use_flat_priors)
        law, ratio = self._ratio_law(mass), np.exp(size) * radius / mass
        quantile = law.cdf(ratio)
        return np.where(law.density(ratio) > 0.0, quantile, np.nan)

    def forward(self, points):
        """The learned coordinates of cube points and the log density of the change of variables."""
        mass, radius, speed = self._star(points)
        seen = points.copy()
        seen[:, 0], log_density = self._size(points[:, 0], mass, radius)
        angle = 2.0 * np.pi * points[:, 2]
        if self.planet:
            ecc = sample_ecc(points[:, 1], planet=True, P_orb=self.base.period_days)
            circle = np.sqrt(1.0 - ecc ** 2)
            seen[:, 1] = ecc * np.cos(angle) / circle
            seen[:, 2] = np.log(speed * (1.0 + ecc * np.sin(angle)) / circle)
            with np.errstate(divide="ignore"):
                log_density += np.log(2.0 * np.pi * ecc / circle ** 3) - beta.logpdf(ecc, _A, _B)
        else:
            # Most pairs are nearly circular: their quantile spreads over a disc of even density, without a peak.
            seen[:, 1], seen[:, 2] = np.sqrt(points[:, 1]) * np.cos(angle), np.sqrt(points[:, 1]) * np.sin(angle)
            log_density += np.log(np.pi)
        return seen[:, self.learned], log_density

    def inverse(self, seen, points):
        """Cube points of learned coordinates, over cube ``points`` that keep the others; NaN where there is none."""
        points = points.copy()
        points[:, self.learned] = seen
        first = points[:, :3].copy()
        points[:, 0] = np.nan
        inside = np.flatnonzero(np.all((points[:, 3:] > 0.0) & (points[:, 3:] < 1.0), axis=1))
        mass, radius, speed = self._star(points[inside])
        points[inside, 0] = self._size_quantile(first[inside, 0], mass, radius)
        x, y = first[inside, 1], first[inside, 2]
        if self.planet:
            across = np.exp(y) / speed
            circle = 2.0 * across / (1.0 + x ** 2 + across ** 2)
            x, y = x * circle, across * circle - 1.0
        points[inside, 1] = betainc(_A, _B, np.minimum(np.hypot(x, y), 1.0)) if self.planet else x ** 2 + y ** 2
        points[inside, 2] = np.arctan2(y, x) / (2.0 * np.pi) % 1.0
        return points
