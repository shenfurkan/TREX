"""Native joint-observation integrand for a background or foreground star population."""

from __future__ import annotations

import numpy as np

from trex.accelerators import _jax_models as models
from trex.evidence._jax_joint_unit_integrand import _positive
from trex.evidence._jax_eb_unit_integrand import _stellar_geometry_from_splines, _stellar_splines_on_device
from trex.evidence._jax_unit_integrand import (
    UnitIntegrandEvaluation,
    _inverse_planet_eccentricity,
    _planet_radius_quantile,
)
from trex.foundation import physical_constants as physical
from trex.foundation.constants import Msun, Rearth, Rsun
from trex.models.orbital_mechanics import semi_major_axis_cgs, transit_cosine_limit
from trex.populations import priors
from trex.populations import radius_prior
from trex.populations.mass_ratio_priors import broken_power_law_coefficients
from trex.stellar.mass_ratio_floor import eclipsing_mass_ratio_floors
from trex.stellar import stellar_relations as stellar
from trex.stellar_light.native import NativeStellarLight
from trex.evidence._jax_joint_population_integrand import (
    _JointPopulationStreams,
    _axis_from_mass,
    _inclination,
    _joint_population_geometry,
    _mass_ratio_inverse,
    _transit_band_low,
)


class JointBackgroundPopulationUnitIntegrand:
    """Joint ``D*``/``B*`` density: one drawn background row per band's stream.

    Every retained population row stays present; the discrete uniform table
    measure and uniform-area separation are the single-band background
    twin's. The per-dataset dilution is the drawn star's native-band
    magnitude against that dataset's target magnitude, precomputed per row;
    the hosted atmosphere is that row's own temperature, composition and
    extinction. Background stars are not bound: no hierarchical-stability
    mask applies.
    """

    def __init__(self, reference, *, device, planet):
        joint = getattr(reference, "joint_observations", None)
        if joint is None:
            raise ValueError("the native joint population callback requires joint_observations")
        _joint_population_geometry(reference)
        population = reference.population
        if population.n_dimensions != 2 or reference.n_dimensions != 6:
            raise ValueError("joint background population requires four orbit and two population dimensions")
        if not population.datasets:
            raise ValueError("joint background scenarios require dataset-bound population magnitudes")
        rows = joint.likelihood.observations.observations
        if tuple(dataset.dataset_id for dataset in population.datasets) != tuple(
                row.dataset_id for row in rows):
            raise ValueError("background population datasets must match the observation set order")
        self.device = device
        self.planet = bool(planet)
        self.hosted = bool(reference.hosted)
        self.period_days = _positive(
            reference.period_days if planet else reference.effective_period,
            "period_days" if planet else "effective_period")
        self.use_2xP = bool(getattr(reference, "use_2xP", False))
        self.use_flat_priors = bool(getattr(reference, "use_flat_priors", False))
        if not planet:
            self.eccentricity_limit, self.eccentricity_exponent = (
                priors.binary_eccentricity_transform_parameters(self.period_days))
        self.log_occurrence_weight = float(population.log_occurrence_weight)
        self.field_radius_arcsec = float(population.field_radius_arcsec)
        selection = np.asarray(population.selection_mag, dtype=np.float64)
        masses = np.asarray(population.mass_solar, dtype=np.float64)
        radii = np.asarray(population.radius_solar, dtype=np.float64)
        temperatures = np.asarray(population.teff_k, dtype=np.float64)
        metallicity = np.asarray(population.mh_dex, dtype=np.float64)
        if (selection.ndim != 1 or not selection.size or any(
                values.shape != selection.shape for values in (
                    masses, radii, temperatures, metallicity))):
            raise ValueError("background population columns must be matching one-dimensional arrays")
        if any(not np.isfinite(values).all() or np.any(values <= 0.0)
               for values in (masses, radii, temperatures)):
            raise ValueError("background masses, radii and temperatures must be finite and positive")
        self.star_count = int(selection.size)
        # The imaging contrast is the retained selection-band magnitude
        # difference, never a fraction-to-ratio reconstruction.
        contrasts = selection - float(population.selection_depth_mag)
        fractions, fraction_valid = [], []
        for dataset in population.datasets:
            values = np.asarray(population.band_magnitudes[dataset.band], dtype=np.float64)
            valid = np.asarray(population.band_valid[dataset.band], dtype=bool)
            if values.shape != selection.shape or valid.shape != selection.shape:
                raise ValueError("background band magnitudes must align with the retained stars")
            delta = values - float(dataset.target_magnitude)
            with np.errstate(over="ignore"):
                ratio = np.power(10.0, physical.POGSON_FLUX_EXPONENT * delta)
            fractions.append(np.where(np.isposinf(ratio), 1.0, ratio / (1.0 + ratio)))
            fraction_valid.append(valid & np.isfinite(values))
        if self.hosted:
            if population.av_mag is None:
                raise ValueError("hosted joint background scenarios require retained A_V per row")
            extinction = np.asarray(population.av_mag, dtype=np.float64)
            if extinction.shape != selection.shape or not np.isfinite(extinction).all():
                raise ValueError("background A_V must be finite and row aligned")
            axes = semi_major_axis_cgs(self.period_days, masses * Msun) / (radii * Rsun)
            high_mass = masses > radius_prior.RADIUS_PRIOR_M_DWARF_MAXIMUM_MASS_SOLAR
            q_masses = masses
            domain = masses >= priors.MOE2017_Q_DOMAIN_MINIMUM_PRIMARY_MASS_SOLAR
        else:
            if reference.host_teff is None or reference.target_feh is None:
                raise ValueError("diluting joint background scenarios require the scene host atmosphere")
            extinction = None
            axes = np.full(selection.shape, semi_major_axis_cgs(
                self.period_days, reference.host_mass * Msun) / (reference.host_radius * Rsun))
            high_mass = np.full(selection.shape, bool(
                reference.host_mass > radius_prior.RADIUS_PRIOR_M_DWARF_MAXIMUM_MASS_SOLAR))
            q_masses = np.full(selection.shape, float(reference.host_mass))
            domain = np.full(selection.shape, bool(
                reference.host_mass >= priors.MOE2017_Q_DOMAIN_MINIMUM_PRIMARY_MASS_SOLAR))
        # The q prior's domain floor applies to the drawn row and to a fixed
        # target alike, exactly as the single-band background twin computes it.
        q_masses = np.maximum(q_masses, priors.MOE2017_Q_DOMAIN_MINIMUM_PRIMARY_MASS_SOLAR)
        q_floor = eclipsing_mass_ratio_floors(q_masses)
        coefficients = broken_power_law_coefficients(
            q_floor, np.full(q_floor.shape, priors.MOE2017_Q_SLOPE_HIGH),
            np.full(q_floor.shape, priors.MOE2017_TWIN_FRACTION), eclipsing=True)
        (_lower, _twin_lower, a1, a2, i1, i2, i3) = coefficients
        self.rows = tuple(models.jax.device_put(value, device) for value in (
            masses, radii, temperatures, metallicity,
            np.zeros(1) if extinction is None else extinction, axes, high_mass, contrasts,
            q_floor, _lower, a1, a2, i1, i2, i3, domain))
        self.fractions = tuple(models.jax.device_put(value, device) for value in fractions)
        self.fraction_valid = tuple(models.jax.device_put(value, device) for value in fraction_valid)
        self.photon_light = NativeStellarLight(reference.stellar_light, device)
        self.stellar_splines = _stellar_splines_on_device(device)
        self.streams = _JointPopulationStreams(
            joint, hosted=self.hosted, target_teff=reference.host_teff,
            target_mass=reference.host_mass, target_radius=reference.host_radius,
            target_feh=reference.target_feh, period_days=self.period_days,
            stellar_splines=self.stellar_splines, device=device)
        self.measured_curve = bool(population.measured_curve)
        if self.measured_curve:
            curve = population.contrast_curve
            self.curve = tuple(models.jax.device_put(value, device) for value in (
                curve.separations, curve.contrasts))

    def _index(self, point):
        # Row of the discrete uniform table measure; the clip only states the
        # [0, star_count) range that u < 1 already implies in float64.
        jnp = models.jnp
        return jnp.minimum(jnp.floor(point[4] * self.star_count), self.star_count - 1).astype(jnp.int32)

    def _orbit(self, point):
        """The drawn row's parameters and support terms, unconditionally."""
        jnp = models.jnp
        index = self._index(point)
        (masses, radii, temperatures, metallicity, extinction, axes, high_mass,
         contrasts, q_floor, steep_lower, a1, a2, i1, i2, i3, domain) = self.rows
        support = jnp.asarray(True)
        for valid in self.fraction_valid:
            support = support & valid[index]
        if self.hosted:
            host_mass, host_radius, host_teff = masses[index], radii[index], temperatures[index]
            host_metallicity, host_av = metallicity[index], extinction[index]
        else:
            host_mass, host_radius, host_teff = (
                self.streams.target_mass, self.streams.target_radius, self.streams.target_teff)
            host_metallicity, host_av = self.streams.target_feh, None
        if self.planet:
            radius_earth = _planet_radius_quantile(point[0], high_mass[index], self.use_flat_priors)
            ecc = _inverse_planet_eccentricity(point[1])
            argp = point[2] * physical.FULL_TURN_DEGREES
            k = radius_earth * Rearth / (host_radius * Rsun)
            axis = axes[index]
            band_low = _transit_band_low(k, ecc, argp, axis)
            inc = _inclination(band_low, point[3])
            parameters = jnp.stack((radius_earth, ecc, argp, inc))
            # A planet host adds no secondary light; the retained magnitude
            # difference is the whole imaging contrast.
            pair_contrast = contrasts[index]
        else:
            support = support & domain[index]
            q = _mass_ratio_inverse(point[0], q_floor[index], steep_lower[index],
                                    a1[index], a2[index], i1[index], i2[index], i3[index])
            ecc = self.eccentricity_limit * point[1] ** self.eccentricity_exponent
            argp = point[2] * physical.FULL_TURN_DEGREES
            support = support & (
                (q >= priors.MOE2017_Q_TWIN_THRESHOLD) if self.use_2xP
                else (q < priors.MOE2017_Q_TWIN_THRESHOLD))
            secondary_mass = q * host_mass
            support = support & (
                (secondary_mass >= stellar.STELLAR_RELATIONS_MASS_MIN_SOLAR)
                & (secondary_mass <= stellar.STELLAR_RELATIONS_MASS_MAX_SOLAR))
            secondary_radius, secondary_teff = _stellar_geometry_from_splines(
                self.stellar_splines, secondary_mass)
            # Same transform-only fallback as the scalar EB when the secondary
            # leaves the stellar relation; the likelihood rejects the draw.
            k = jnp.where(jnp.isfinite(secondary_radius), secondary_radius, host_radius) / host_radius
            axis = _axis_from_mass(host_mass * (1.0 + q), self.period_days, host_radius)
            band_low = _transit_band_low(k, ecc, argp, axis)
            inc = _inclination(band_low, point[3])
            parameters = jnp.stack((q, ecc, argp, inc))
            # The imaging contrast is the row's retained magnitude difference,
            # pair-corrected on the EB slots as the single-band background
            # twin does; no fainter requirement applies to background stars.
            secondary_ratio = self.photon_light.pair_ratio(
                host_teff, host_mass, host_radius, secondary_teff, secondary_mass,
                secondary_radius, host_metallicity,
                host_av if self.hosted else self.photon_light.target_av_mag)
            correction = jnp.log1p(secondary_ratio) / (
                jnp.log(10.0) * physical.POGSON_FLUX_EXPONENT)
            pair_contrast = contrasts[index] + (correction if self.hosted else -correction)
        if self.measured_curve:
            separations, values = self.curve
            separation = self.field_radius_arcsec * jnp.sqrt(jnp.maximum(point[5], 0.0))
            limit = jnp.interp(separation, separations, values, left=jnp.nan, right=jnp.nan)
            support = support & ~(jnp.isfinite(limit) & (pair_contrast < limit))
        return parameters, support, k, axis, ecc, argp, inc, host_teff, host_mass, host_radius, host_metallicity, host_av

    def prior_transform(self, unit_point):
        """Map the unit cube to the scalar integrand's parameter vector."""
        jnp = models.jnp
        point = jnp.asarray(unit_point, dtype=jnp.float64)
        if point.shape != (6,):
            raise ValueError("joint background population point must have shape (6,)")
        parameters, *_rest = self._orbit(point)
        return jnp.concatenate((parameters, point[4:]))

    def evaluate(self, unit_point):
        """Return the joint log density and numerical validity on the unit cube."""
        jax, jnp = models.jax, models.jnp
        point = jnp.asarray(unit_point, dtype=jnp.float64)
        if point.shape != (6,):
            raise ValueError("joint background population point must have shape (6,)")
        zero = UnitIntegrandEvaluation(jnp.asarray(-jnp.inf, dtype=jnp.float64), jnp.asarray(True))
        failure = UnitIntegrandEvaluation(jnp.asarray(jnp.nan, dtype=jnp.float64), jnp.asarray(False))

        def on_cube(_unused):
            (parameters, support, k, axis, ecc, argp, inc, host_teff, host_mass,
             host_radius, host_metallicity, host_av) = self._orbit(point)
            band_factor = 1.0 - _transit_band_low(k, ecc, argp, axis)
            impact = jnp.abs(axis * jnp.cos(jnp.radians(inc)))
            support = support & ((band_factor > 0.0)
                                 & (impact <= axis * transit_cosine_limit(k, ecc, argp, axis, jnp))
                                 & (axis * (1.0 - ecc) >= 1.0 + k))

            def on_support(_unused):
                index = self._index(point)
                fractions = tuple(fraction[index] for fraction in self.fractions)
                predictions, valid = self.streams.predictions(
                    planet=self.planet, parameters=parameters, axis=axis,
                    host_teff=host_teff, host_mass=host_mass, host_radius=host_radius,
                    host_metallicity=host_metallicity,
                    host_av=host_av if self.hosted else None,
                    fractions=fractions)
                value = self.streams.joint.density(predictions) + jnp.log(band_factor)
                valid = valid & jnp.isfinite(value)
                return UnitIntegrandEvaluation(jnp.where(valid, value, jnp.nan), valid)

            return jax.lax.cond(
                jnp.isfinite(parameters).all(),
                lambda _unused: jax.lax.cond(support, on_support, lambda _unused: zero, None),
                lambda _unused: failure, None,
            )

        return jax.lax.cond(
            jnp.isfinite(point).all(),
            lambda _unused: jax.lax.cond(
                jnp.all((point >= 0.0) & (point < 1.0)), on_cube, lambda _unused: zero, None),
            lambda _unused: failure, None,
        )
