"""The transiting-planet unit-cube integrand of the nested evidence."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from trex.foundation.constants import Msun, Rearth, Rsun
from trex.foundation.errors import NumericalLikelihoodError
from trex.models.likelihoods import lnL_TP, prepare_observations
from trex.models.orbital_mechanics import semi_major_axis_cgs
from trex.models.planet_light import maximum_planet_light
from trex.populations.priors import sample_ecc, sample_inc, sample_rp, sample_w
from trex.evidence.mc_population import _host_grid_coefficients
from trex.evidence.mc_scenario import _geometric_transit_mask
from trex.evidence.nested_controls import _HOSTED_N_DIMENSIONS, _validate_scalar
from trex.evidence.nested_background_population import UnresolvedPopulation, _BackgroundStarPopulation
from trex.evidence.nested_population import _BoundCompanionPopulation
from trex.populations.companion_orbits import companion_hierarchical_stability_supported
from trex.foundation._validation import unit_quantiles
from trex.evidence.nested_integrands import _hosted_draw, _prior_coordinates, _reject_out_of_prior, _transit_band_low


class _TransitingPlanetIntegrand:
    """Prior transform and likelihood for one transiting-planet integral.

    A plain object rather than a pair of closures: with a worker pool
    attached, dynesty evolves points through ``pool.map``, which pickles both
    the callable and its arguments, and a closure over the caller's scope
    would not travel to a worker process.  Every field is plain data or a
    numpy array for the same reason.

    ``hosted`` selects the population-*hosted* slots (``STP``/``BTP``): the
    drawn unresolved source is the host star, the target's flux dilutes the
    event through ``companion_is_host=True``, and the radius prior, orbit
    geometry, and host atmosphere are resolved per draw exactly as
    ``_eval_scenario`` resolves them for those slots.
    """

    prior_coordinates = property(_prior_coordinates)

    def __init__(
        self,
        *,
        time: np.ndarray,
        flux: np.ndarray,
        sigma: "np.ndarray | float",
        period_days: float,
        host_mass: float,
        host_radius: float,
        u1: float,
        u2: float,
        exptime_days: float,
        bin_integration_days: float,
        nsamples: int,
        use_flat_priors: bool,
        population: "Optional[UnresolvedPopulation]",
        n_dimensions: int,
        hosted: bool = False,
        target_feh: Optional[float] = None,
        host_teff_k: Optional[float] = None,
        stellar_light=None,
        baseline_likelihood=None,
        joint_observations=None,
    ) -> None:
        self.time = time
        self.flux = flux
        self.sigma = sigma
        self.period_days = period_days
        self.host_mass = host_mass
        self.host_radius = host_radius
        self.u1 = u1
        self.u2 = u2
        self.exptime_days = exptime_days
        self.bin_integration_days = bin_integration_days
        self.nsamples = nsamples
        # One bound integrand owns one observation set: validate it and build
        # the exposure/phase-bin grid here, not on every draw.
        # Joint observations own their per-dataset exposure and validate their own
        # data in ``evaluate``; the single-light-curve grid exists only without them.
        self.prepared = None if joint_observations is not None else prepare_observations(
            time, flux, sigma, exptime_days, nsamples=nsamples,
            bin_integration_days=bin_integration_days)
        if self.prepared is not None:
            self.time, self.flux, self.sigma = self.prepared.time, self.prepared.flux, self.prepared.sigma
        self.use_flat_priors = use_flat_priors
        self.population = population
        self.n_dimensions = n_dimensions
        self.hosted = bool(hosted)
        self.target_feh = None if target_feh is None else _validate_scalar(
            target_feh, "target_feh", positive=False)
        self.stellar_light = stellar_light
        self.baseline_likelihood = baseline_likelihood
        self.joint_observations = joint_observations
        if joint_observations is not None:
            self.jax_unit_integrand = None
        from trex.stellar_light.inputs import require_same_population_model

        require_same_population_model(population, stellar_light)
        self.host_teff = host_teff_k
        self.host_component = None
        if stellar_light is not None and not hosted:
            self.host_component = stellar_light.prepare_component(
                host_teff_k, host_mass, host_radius, target_feh, stellar_light.target_av_mag)
            self.u1, self.u2 = float(self.host_component.u1), float(self.host_component.u2)
        if self.hosted:
            # The host is the drawn source; every geometric quantity is
            # resolved per point by ``_host_geometry``.
            self.a_cm = 0.0
            self.a_rs = 0.0
        else:
            self.a_cm = semi_major_axis_cgs(period_days, host_mass * Msun)
            self.a_rs = self.a_cm / (host_radius * Rsun)

    def _host_geometry(self, host_mass: float, host_radius: float) -> Tuple[float, float]:
        """Return ``(a_cm, a_rs)`` for one resolved host, as production does."""
        a_cm = semi_major_axis_cgs(self.period_days, host_mass * Msun)
        return a_cm, a_cm / (host_radius * Rsun)

    def occultor_radius_ratio(self, R_p: float, host_radius: Optional[float] = None) -> float:
        radius = self.host_radius if host_radius is None else host_radius
        return R_p * Rearth / (radius * Rsun)

    def jax_unit_integrand(self, *, device):
        """Native likelihood callback for defensive importance refinement.

        Photometry is already host-normalized fractional flux/errors at TDB
        days from conjunction. The explicit caller owns the device lease.
        Fixed-host, bound-companion and background populations have native paths.
        Scalar priors/likelihoods and the production estimator remain unchanged.
        """
        from trex.evidence._jax_unit_integrand import FixedHostPlanetUnitIntegrand

        if isinstance(self.population, _BoundCompanionPopulation):
            from trex.evidence._jax_bound_unit_integrand import BoundPopulationUnitIntegrand

            return BoundPopulationUnitIntegrand(self, device=device, planet=True)
        if isinstance(self.population, _BackgroundStarPopulation):
            from trex.evidence._jax_background_unit_integrand import BackgroundPlanetUnitIntegrand

            return BackgroundPlanetUnitIntegrand(self, device=device)
        return FixedHostPlanetUnitIntegrand(self, device=device)

    def prior_transform(self, unit_point: np.ndarray) -> np.ndarray:
        point = unit_quantiles(unit_point, "planet unit point")
        if point.shape != (self.n_dimensions,):
            raise ValueError("planet unit point does not match the scenario dimensions")
        if self.hosted:
            draw = _hosted_draw(self, point[_HOSTED_N_DIMENSIONS:])
            host_mass = float(draw.mass_solar)
            host_radius = float(draw.radius_solar)
            _, a_rs = self._host_geometry(host_mass, host_radius)
        else:
            host_mass = self.host_mass
            host_radius = self.host_radius
            a_rs = self.a_rs
        R_p = float(
            sample_rp(
                np.array([point[0]]),
                np.array([host_mass]),
                flatpriors=self.use_flat_priors,
            )[0]
        )
        ecc = float(
            sample_ecc(np.array([point[1]]), planet=True, P_orb=self.period_days)[0]
        )
        argp = float(sample_w(np.array([point[2]]))[0])
        band_low = _transit_band_low(
            self.occultor_radius_ratio(R_p, host_radius), ecc, argp, a_rs
        )
        x_inc = band_low + float(point[3]) * (1.0 - band_low)
        inc = float(sample_inc(np.array([x_inc]))[0])
        hosted = np.array([R_p, ecc, argp, inc])
        if self.population is None:
            return hosted
        return np.concatenate((hosted, point[_HOSTED_N_DIMENSIONS:]))

    def log_likelihood(self, parameters: np.ndarray) -> float:
        values = np.asarray(parameters, dtype=float)
        if values.shape != (self.n_dimensions,):
            raise ValueError("planet parameters do not match the scenario dimensions")
        if not np.all(np.isfinite(values)):
            raise NumericalLikelihoodError("planet integrand received non-finite parameters")
        R_p, ecc, argp, inc = values[:_HOSTED_N_DIMENSIONS]
        if _reject_out_of_prior(ecc, argp, inc) or R_p <= 0.0:
            return float("-inf")
        if self.hosted:
            draw = _hosted_draw(self, values[_HOSTED_N_DIMENSIONS:])
            if not draw.supported:
                return float("-inf")
            host_mass = float(draw.mass_solar)
            host_radius = float(draw.radius_solar)
            if not (
                math.isfinite(host_mass)
                and host_mass > 0.0
                and math.isfinite(host_radius)
                and host_radius > 0.0
            ):
                return float("-inf")
            # Shared Mardling & Aarseth (2001) Eq. 90 mask: the drawn companion
            # is the inner binary here (hosting the planet), the target is the
            # outer body.
            if draw.log_period_days is not None and not companion_hierarchical_stability_supported(
                draw.log_period_days, self.period_days, host_mass, self.host_mass
            ):
                return float("-inf")
            a_cm, a_rs = self._host_geometry(host_mass, host_radius)
            u1_value, u2_value = self.u1, self.u2
            if self.stellar_light is None:
                host_u1, host_u2 = _host_grid_coefficients(
                    np.array([float(draw.teff_k)]), np.array([host_mass]), np.array([host_radius]),
                    draw.mh_dex if draw.mh_dex is not None else self.target_feh, scenario="hosted-TP")
                u1_value, u2_value = float(host_u1[0]), float(host_u2[0])
            companion_fluxratio = float(draw.flux_fraction)
            companion_is_host = True
        else:
            host_mass = self.host_mass
            host_radius = self.host_radius
            a_cm, a_rs = self.a_cm, self.a_rs
            u1_value, u2_value = self.u1, self.u2
            if isinstance(self.population, _BoundCompanionPopulation):
                population_draw = self.population.resolve(values[_HOSTED_N_DIMENSIONS:])
                if not population_draw.supported:
                    return float("-inf")
                # Shared MA01 Eq. 90 mask: the target hosts the planet (inner
                # binary) and the drawn companion is the outer body.
                if not companion_hierarchical_stability_supported(
                    population_draw.log_period_days, self.period_days,
                    self.host_mass, population_draw.mass_solar,
                ):
                    return float("-inf")
                companion_fluxratio = float(population_draw.flux_fraction)
            else:
                population_draw = (None if self.population is None else
                                   self.population.resolve(values[_HOSTED_N_DIMENSIONS:]))
                if population_draw is not None and not population_draw.supported:
                    return float("-inf")
                companion_fluxratio = 0.0 if population_draw is None else float(population_draw.flux_fraction)
            companion_is_host = False
        occultor_rs = self.occultor_radius_ratio(R_p, host_radius)
        band_factor = 1.0 - _transit_band_low(occultor_rs, ecc, argp, a_rs)
        if band_factor <= 0.0:
            return float("-inf")
        b = abs(a_rs * math.cos(math.radians(inc)))
        if not bool(
            _geometric_transit_mask(
                np.array([b]), np.array([occultor_rs]), np.array([ecc]),
                np.array([argp]), np.array([a_rs]),
            )[0]
        ):
            return float("-inf")
        if self.joint_observations is not None:
            population_draw = draw if self.hosted else population_draw
            lnL = self.joint_observations.evaluate(
                host_mass=host_mass, host_radius=host_radius,
                host_teff=float(draw.teff_k) if self.hosted else self.host_teff,
                host_metallicity=(draw.mh_dex if self.hosted and draw.mh_dex is not None else self.target_feh),
                host_av=draw.av_mag if self.hosted else None,
                period_days=self.period_days, inc_deg=inc, a_cm=a_cm,
                ecc=ecc, argp_deg=argp, planet_radius=R_p, companion_is_host=companion_is_host,
                dataset_dilutions=(None if population_draw is None else dict(population_draw.dataset_dilutions)),
            )
            return lnL + math.log(band_factor)
        angular_options = {}
        if self.stellar_light is not None:
            component = self.host_component
            if self.hosted:
                component = self.stellar_light.prepare_component(
                    float(draw.teff_k), host_mass, host_radius,
                    draw.mh_dex if draw.mh_dex is not None else self.target_feh, draw.av_mag)
            u1_value, u2_value = float(component.u1), float(component.u2)
            if component.angular_profile is not None:
                angular_options["angular_profile"] = component.angular_profile
        host_teff = draw.teff_k if self.hosted else self.host_teff
        lnL = lnL_TP(
            self.time, self.flux, self.sigma, R_p, self.period_days, inc,
            a_cm, host_radius, u1_value, u2_value, self.exptime_days,
            ecc=ecc, argp_deg=argp, companion_fluxratio=companion_fluxratio,
            companion_is_host=companion_is_host,
            nsamples=self.nsamples,
            bin_integration_days=self.bin_integration_days,
            prepared=self.prepared,
            planet_light=(0.0 if host_teff is None else float(
                maximum_planet_light(occultor_rs, a_rs, ecc, argp, float(host_teff)))),
            **({"baseline_likelihood": self.baseline_likelihood} if self.baseline_likelihood is not None else {}),
            **angular_options,
        )
        if not math.isfinite(lnL):
            raise NumericalLikelihoodError("planet likelihood returned a non-finite value on supported geometry")
        return lnL + math.log(band_factor)
