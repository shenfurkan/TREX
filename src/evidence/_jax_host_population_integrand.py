"""Native characterized-host callbacks for unresolved bound and background populations.

The fixed-host population twins bind the target primary's mass, radius and Teff
from the scene.  A characterized target grid adds one unit-cube coordinate that
selects a retained stellar node, so every population law, occurrence weight,
limb-darkening coefficient and host geometry is indexed by that node.  The
scalar counterpart is :class:`trex.evidence.host_measure.CharacterizedHostIntegrand`.
"""

import copy
import math

import numpy as np

from trex.accelerators import _jax_models as models
from trex.populations import priors
from trex.populations import radius_prior
from trex.populations.companion_priors import (
    _companion_frequency_by_law,
    _m_dwarf_mass_ratio_inverse,
    _moe2017_period_inverse_cdf,
)
from trex.populations.companion_orbits import (
    _companion_log_period_from_log_separation,
    companion_hierarchical_stability_supported,
)
from trex.populations.mass_ratio_priors import broken_power_law_coefficients
from trex.stellar.mass_ratio_floor import _stellar_mass_ratio_floors, eclipsing_mass_ratio_floors
from trex.foundation import physical_constants as physical
from trex.foundation.constants import Msun, Rearth, Rsun
from trex.foundation.physical_constants import FULL_TURN_DEGREES, MILLIARCSECONDS_PER_ARCSECOND
from trex.stellar import stellar_relations as stellar
from trex.stellar_light import passband as bandpass
from trex.models.orbital_mechanics import transit_cosine_limit
from trex.evidence._jax_bound_unit_integrand import (
    BoundPopulationUnitIntegrand,
    _mass_ratio,
    _ratio_coefficients,
)
from trex.evidence._jax_background_unit_integrand import BackgroundPlanetUnitIntegrand
from trex.evidence._jax_background_eb_integrand import BackgroundEclipsingPairUnitIntegrand
from trex.evidence._jax_eb_unit_integrand import _stellar_geometry_from_splines
from trex.evidence._jax_unit_integrand import (
    UnitIntegrandEvaluation,
    _evaluate_view,
    _inverse_planet_eccentricity,
    _planet_log_likelihood,
    _planet_radius_quantile,
    _quadratic_disc_flux,
)
from trex.models.planet_light import maximum_planet_light


def _node_index(point, cdf):
    jnp = models.jnp
    return jnp.minimum(jnp.searchsorted(cdf, point[-1], side="left"), cdf.shape[0] - 1)


def _host_arrays(measure, device):
    values = measure.values
    hosts = tuple(
        models.jax.device_put(np.asarray(values[name], dtype=np.float64), device)
        for name in ("mass_solar", "radius_solar", "teff_k")
    )
    u1, u2 = measure.coefficients()
    coefficients = (
        models.jax.device_put(np.asarray(u1, dtype=np.float64), device),
        models.jax.device_put(np.asarray(u2, dtype=np.float64), device),
    )
    cdf = models.jax.device_put(np.asarray(measure.cdf, dtype=np.float64), device)
    return cdf, hosts, coefficients


class CharacterizedBoundPopulationUnitIntegrand(BoundPopulationUnitIntegrand):
    """Bound-companion native callback over a discrete target stellar grid."""

    def __init__(self, reference, measure, *, device, planet):
        if measure.marginals is not None:
            raise ValueError("characterized bound-population native callback requires a discrete grid")
        super().__init__(reference, device=device, planet=planet)
        self.measure = measure
        self.grid_cdf, (self.node_mass, self.node_radius, self.node_teff), (
            self.node_u1, self.node_u2) = _host_arrays(measure, device)
        masses = np.asarray(measure.values["mass_solar"], dtype=np.float64)
        radii = np.asarray(measure.values["radius_solar"], dtype=np.float64)
        unique_masses, mass_index = np.unique(masses, return_inverse=True)
        floors = _stellar_mass_ratio_floors(masses)
        m_rates = np.empty(unique_masses.size, dtype=np.float64)
        s_rates = np.empty(unique_masses.size, dtype=np.float64)
        for index, mass in enumerate(unique_masses):
            m_dwarf, solar = _companion_frequency_by_law(float(mass))
            m_rates[index], s_rates[index] = m_dwarf, solar
        occurrences = m_rates[mass_index] + s_rates[mass_index]
        if np.any(occurrences <= 0.0) or not np.all(np.isfinite(occurrences)):
            raise ValueError("characterized bound-population grid has a primary without companion support")
        self.node_log_occurrence = models.jax.device_put(np.log(occurrences), device)
        self.node_mass_ratio_floor = models.jax.device_put(floors, device)
        self.node_m_dwarf_rate = models.jax.device_put(m_rates[mass_index], device)
        self.node_solar_rate = models.jax.device_put(s_rates[mass_index], device)
        self._all_solar = bool(np.all(m_rates[mass_index] == 0.0) and np.all(s_rates[mass_index] > 0.0))
        self._all_m_dwarf = bool(np.all(s_rates[mass_index] == 0.0) and np.all(m_rates[mass_index] > 0.0))
        self.mass_index = models.jax.device_put(mass_index.astype(np.int32), device)
        if self._all_m_dwarf:
            grid = np.zeros(1)
            cumulative_rows = np.zeros((unique_masses.size, 1))
        else:
            grids = {}
            for index, (mass, solar_rate) in enumerate(zip(unique_masses, s_rates)):
                if solar_rate > 0.0:
                    grids[index] = _moe2017_period_inverse_cdf(float(mass))
            if len({grid.tobytes() for grid, _ in grids.values()}) != 1:
                raise ValueError("Moe period grids differ between characterized host nodes")
            grid = grids[min(grids)][0]
            placeholder = grids[min(grids)][1]
            cumulative_rows = np.stack([
                grids[index][1] if index in grids else placeholder
                for index in range(unique_masses.size)
            ])
        self.period_grid = models.jax.device_put(grid, device)
        self.period_cumulative = models.jax.device_put(cumulative_rows, device)
        self.node_axis_planet = None
        if planet:
            period_days = float(reference.period_days)
            axis = (physical.GRAVITATIONAL_CONSTANT_CGS * masses * Msun
                    * (period_days * physical.SECONDS_PER_DAY) ** 2
                    / (4.0 * math.pi ** 2)) ** (1.0 / 3.0) / (radii * Rsun)
            self.node_axis_planet = models.jax.device_put(axis, device)
            self.node_high_mass = models.jax.device_put(
                masses > radius_prior.RADIUS_PRIOR_M_DWARF_MAXIMUM_MASS_SOLAR, device)
        else:
            q_masses = np.maximum(masses, priors.MOE2017_Q_DOMAIN_MINIMUM_PRIMARY_MASS_SOLAR)
            q_floor = eclipsing_mass_ratio_floors(q_masses)
            lower, _twin_lower, a1, a2, i1, i2, i3 = broken_power_law_coefficients(
                q_floor, np.full(q_floor.shape, priors.MOE2017_Q_SLOPE_HIGH),
                np.full(q_floor.shape, priors.MOE2017_TWIN_FRACTION), eclipsing=True)
            self.node_q_rows = tuple(models.jax.device_put(value, device) for value in (
                q_floor, lower, a1, a2, i1, i2, i3))
        self.n_dimensions = 4 + 3 + 1

    def _host(self, point):
        node = _node_index(point, self.grid_cdf)
        return node, self.node_mass[node], self.node_radius[node], self.node_teff[node]

    def _by_law(self, solar_type, solar_value, m_dwarf_value):
        return models.jnp.where(solar_type, solar_value(), m_dwarf_value())

    def _resolve(self, point):
        jax, jnp = models.jax, models.jnp
        node, host_mass, host_radius, host_teff = self._host(point)
        population = self.population
        if self._all_solar:
            solar_type = jnp.asarray(True)
            quantile = point[4]
            mass_index = self.mass_index[node]
            period_or_separation = jnp.interp(
                quantile, self.period_cumulative[mass_index], self.period_grid)
            period_supported = (
                (period_or_separation >= priors.MOE2017_LOGPERIOD_DOMAIN_MIN_DAYS)
                & (period_or_separation <= priors.MOE2017_LOGPERIOD_MAX_DAYS)
            )
        elif self._all_m_dwarf:
            solar_type = jnp.asarray(False)
            quantile = point[4]
            period_or_separation = self._m_dwarf_separation(quantile)
            period_supported = jnp.asarray(True)
        else:
            m_rate = self.node_m_dwarf_rate[node]
            s_rate = self.node_solar_rate[node]
            both = (m_rate > 0.0) & (s_rate > 0.0)
            denominator = jnp.where(both, m_rate + s_rate, 1.0)
            share = jnp.where(both, s_rate / denominator, 1.0)
            chosen = point[4] < share
            quantile = jnp.where(
                both,
                jnp.where(chosen, point[4] / share, (point[4] - share) / (1.0 - share)),
                point[4],
            )
            solar_type = jnp.where(s_rate > 0.0, jnp.where(both, chosen, True), False)
            mass_index = self.mass_index[node]
            period_or_separation = jnp.where(
                solar_type,
                jnp.interp(quantile, self.period_cumulative[mass_index], self.period_grid),
                self._m_dwarf_separation(quantile),
            )
            period_supported = (
                ((period_or_separation >= priors.MOE2017_LOGPERIOD_DOMAIN_MIN_DAYS)
                 & (period_or_separation <= priors.MOE2017_LOGPERIOD_MAX_DAYS))
                | ~solar_type
            )
        fallback = (host_mass, host_radius, host_teff, jnp.asarray(0.0), jnp.asarray(False),
                    jnp.asarray(jnp.nan), jnp.asarray(jnp.nan), jnp.asarray(jnp.nan))

        def in_period(_unused):
            def m_dwarf_q():
                return _m_dwarf_mass_ratio_inverse(
                    point[5], self.node_mass_ratio_floor[node], jnp
                )

            def solar_q():
                slope = priors.MOE2017_Q_SLOPE_HIGH + priors.MOE2017_Q_SLOPE_HIGH_PERIOD_GRADIENT_PER_DEX * jnp.maximum(
                    period_or_separation - priors.MOE2017_Q_SLOPE_HIGH_PERIOD_BREAK_LOGDAYS, 0.0)
                short_twin = priors.MOE2017_TWIN_FRACTION + priors.MOE2017_TWIN_FRACTION_MASS_COEFFICIENT * jnp.log10(host_mass)
                cutoff = jnp.where(
                    host_mass <= priors.MOE2017_TWIN_CUTOFF_PRIMARY_MASS_BREAK_SOLAR,
                    priors.MOE2017_TWIN_CUTOFF_LOGPERIOD_INTERCEPT + priors.MOE2017_TWIN_CUTOFF_LOGPERIOD_MASS_SLOPE_PER_SOLAR_MASS * host_mass,
                    priors.MOE2017_TWIN_CUTOFF_LOGPERIOD_MASSIVE_DAYS,
                )
                span = cutoff - priors.MOE2017_TWIN_PLATEAU_LOGPERIOD_DAYS
                plateau = period_or_separation < priors.MOE2017_TWIN_PLATEAU_LOGPERIOD_DAYS
                twin = jnp.where(plateau, short_twin, jnp.where(
                    period_or_separation < cutoff,
                    short_twin * (1.0 - (period_or_separation - priors.MOE2017_TWIN_PLATEAU_LOGPERIOD_DAYS) / jnp.where(span > 0.0, span, 1.0)),
                    0.0,
                ))
                twin = jnp.where(span > 0.0, twin, jnp.where(plateau, short_twin, 0.0))
                return _mass_ratio(point[5], _ratio_coefficients(host_mass, slope, twin))

            if self._all_solar:
                mass = solar_q() * host_mass
            elif self._all_m_dwarf:
                mass = m_dwarf_q() * host_mass
            else:
                mass = jnp.where(solar_type, solar_q(), m_dwarf_q()) * host_mass
            projection = jnp.sqrt((1.0 - point[6]) * (1.0 + point[6]))

            def solar_log_axis():
                axis = jnp.cbrt(priors.G * (host_mass + mass) * Msun * (10.0 ** period_or_separation * priors.SECONDS_PER_DAY) ** 2 / (4.0 * math.pi ** 2))
                return jnp.log10(axis / priors.au)

            if self._all_solar:
                log_period = period_or_separation
                log_axis = solar_log_axis()
            elif self._all_m_dwarf:
                log_period = _companion_log_period_from_log_separation(
                    host_mass + mass, period_or_separation, array_module=jnp)
                log_axis = period_or_separation
            else:
                log_period = jnp.where(
                    solar_type, period_or_separation,
                    _companion_log_period_from_log_separation(host_mass + mass, period_or_separation, array_module=jnp),
                )
                log_axis = jnp.where(solar_type, solar_log_axis(), period_or_separation)
            separation = 10.0 ** log_axis * projection * population.parallax_mas / MILLIARCSECONDS_PER_ARCSECOND
            in_domain = ((mass >= stellar.STELLAR_RELATIONS_MASS_MIN_SOLAR)
                         & (mass <= stellar.STELLAR_RELATIONS_MASS_MAX_SOLAR)
                         & jnp.isfinite(log_period) & (separation <= population.outer_arcsec))

            def retained_mass(_unused):
                radius, teff = _stellar_geometry_from_splines(self.stellar_splines, mass)
                if self.photon_light is not None:
                    ratio = self.photon_light.pair_ratio(
                        host_teff, host_mass, host_radius,
                        teff, mass, radius, self.host_metallicity, self.photon_light.target_av_mag)
                else:
                    log_temperature, log_flux = self.band_table
                    ratio = (radius / host_radius) ** 2 * jnp.exp(
                        jnp.interp(jnp.log(teff), log_temperature, log_flux)
                        - jnp.interp(jnp.log(host_teff), log_temperature, log_flux)
                    )
                fraction = ratio / (1.0 + ratio)
                contrast = jnp.log10(ratio) / physical.POGSON_FLUX_EXPONENT
                support = separation <= population.outer_arcsec
                if self.photon_light is None:
                    support = support & (
                        (teff >= bandpass.TESS_BAND_TEMPERATURE_MIN_K)
                        & (teff <= bandpass.TESS_BAND_TEMPERATURE_MAX_K)
                        & (host_teff >= bandpass.TESS_BAND_TEMPERATURE_MIN_K)
                        & (host_teff <= bandpass.TESS_BAND_TEMPERATURE_MAX_K)
                    )
                limit = jnp.asarray(jnp.nan)
                if population.measured_curve:
                    separations, values = self.curve
                    limit = jnp.interp(separation, separations, values, left=jnp.nan, right=jnp.nan)
                if self.planet:
                    fainter = (contrast >= 0.0) | ((self.photon_light is not None) & ~jnp.isfinite(contrast))
                    support = support & fainter & ~(jnp.isfinite(limit) & (contrast < limit))
                return mass, radius, teff, fraction, support, limit, log_period, contrast

            return jax.lax.cond(in_domain, retained_mass, lambda _unused: fallback, None)

        return jax.lax.cond(period_supported, in_period, lambda _unused: fallback, None)

    def _view(self, point):
        jnp = models.jnp
        node, host_mass, host_radius, host_teff = self._host(point)
        mass, radius, teff, fraction, support, limit, log_period, companion_contrast = self._resolve(point)
        view = copy.copy(self.base)
        clamped = jnp.asarray(False)
        if not self.hosted:
            view.host_mass, view.host_radius, view.host_teff = host_mass, host_radius, host_teff
            if self.photon_light is None:
                view.u_coeffs = jnp.stack((self.node_u1[node], self.node_u2[node]))
            if self.planet:
                view.a_rs = self.node_axis_planet[node]
                view.high_mass_radius_prior = self.node_high_mass[node]
            else:
                view.q_floor, view.steep_lower, view.a1, view.a2, view.i1, view.i2, view.i3 = (
                    row[node] for row in self.node_q_rows)
                view.s = priors.MOE2017_Q_SLOPE_HIGH + 1.0
        if self.hosted:
            view.host_mass, view.host_radius, view.host_teff = mass, radius, teff
            if self.photon_light is None:
                atmosphere = copy.copy(self.stellar)
                atmosphere.host_mass = mass
                view.u_coeffs, grid_valid, clamped = atmosphere.secondary_grid(1.0, radius, teff)
                support = support & grid_valid
            if self.planet:
                view.a_rs = (physical.GRAVITATIONAL_CONSTANT_CGS * mass * Msun
                             * (view.period_days * physical.SECONDS_PER_DAY) ** 2
                             / (4.0 * math.pi ** 2)) ** (1.0 / 3.0) / (radius * Rsun)
                view.high_mass_radius_prior = mass > radius_prior.RADIUS_PRIOR_M_DWARF_MAXIMUM_MASS_SOLAR
            else:
                q_mass = jnp.maximum(mass, priors.MOE2017_Q_DOMAIN_MINIMUM_PRIMARY_MASS_SOLAR)
                coefficients = _ratio_coefficients(
                    q_mass, priors.MOE2017_Q_SLOPE_HIGH, priors.MOE2017_TWIN_FRACTION, eclipsing=True)
                view.q_floor, view.steep_lower, view.a1, view.a2, view.i1, view.i2, view.i3, view.s = coefficients
                support = support & (mass >= priors.MOE2017_Q_DOMAIN_MINIMUM_PRIMARY_MASS_SOLAR)
        view.companion_fluxratio, view.companion_is_host = fraction, self.hosted
        if not self.planet:
            q = view.prior_transform(point[:4])[0]
            secondary_radius, secondary_teff = view.secondary_geometry(q)
            secondary = view.secondary_flux_ratio(q, secondary_radius, secondary_teff)
            correction = jnp.log1p(secondary) / (jnp.log(10.0) * physical.POGSON_FLUX_EXPONENT)
            contrast = companion_contrast + (correction if self.hosted else -correction)
            fainter = (contrast >= 0.0) | ((self.photon_light is not None) & ~jnp.isfinite(contrast))
            support = support & fainter & ~(jnp.isfinite(limit) & (contrast < limit))
            inner_binary_mass = (mass if self.hosted else host_mass) * (1.0 + q)
            outer_mass = host_mass if self.hosted else mass
            support = support & companion_hierarchical_stability_supported(
                log_period, self.base.period_days, inner_binary_mass, outer_mass,
                array_module=jnp,
            )
        else:
            inner_binary_mass = mass if self.hosted else host_mass
            outer_mass = host_mass if self.hosted else mass
            support = support & companion_hierarchical_stability_supported(
                log_period, self.base.period_days, inner_binary_mass, outer_mass,
                array_module=jnp,
            )
        return view, support, clamped

    def evaluate(self, unit_point, selected=None):
        jax, jnp = models.jax, models.jnp
        point = jnp.asarray(unit_point, dtype=jnp.float64)
        if point.shape != (self.n_dimensions,):
            raise ValueError(f"bound population point must have shape ({self.n_dimensions},)")
        zero = UnitIntegrandEvaluation(jnp.asarray(-jnp.inf), jnp.asarray(True), jnp.asarray(False))
        failure = UnitIntegrandEvaluation(jnp.asarray(jnp.nan), jnp.asarray(False), jnp.asarray(False))

        def on_cube(_unused):
            view, support, clamped = self._view(point)
            node = _node_index(point, self.grid_cdf)

            def retained(_unused):
                result = _evaluate_view(view, point[:4], selected)
                shifted = result.log_integrand + self.node_log_occurrence[node]
                return result._replace(
                    log_integrand=shifted,
                    grid_boundary_clamped=result.grid_boundary_clamped | clamped,
                )

            return jax.lax.cond(support, retained, lambda _unused: zero, None)

        return jax.lax.cond(jnp.isfinite(point).all(),
                            lambda _unused: jax.lax.cond(
                                jnp.all((point >= 0.0) & (point < 1.0)), on_cube,
                                lambda _unused: zero, None),
                            lambda _unused: failure, None)


class CharacterizedBackgroundPlanetUnitIntegrand(BackgroundPlanetUnitIntegrand):
    """Background-diluted target-planet callback over a discrete target grid."""

    def __init__(self, reference, measure, *, device):
        if measure.marginals is not None:
            raise ValueError("characterized background native callback requires a discrete grid")
        super().__init__(reference, device=device)
        if self.hosted:
            raise ValueError("characterized background planet callback requires the target host")
        if self.photon_light is not None:
            raise ValueError("characterized background callback currently requires the reference light model")
        self.measure = measure
        self.grid_cdf, (self.node_mass, self.node_radius, self.node_teff), (
            self.node_u1, self.node_u2) = _host_arrays(measure, device)
        masses = np.asarray(measure.values["mass_solar"], dtype=np.float64)
        radii = np.asarray(measure.values["radius_solar"], dtype=np.float64)
        axis = (physical.GRAVITATIONAL_CONSTANT_CGS * masses * Msun
                * (self.period_days * physical.SECONDS_PER_DAY) ** 2
                / (4.0 * math.pi ** 2)) ** (1.0 / 3.0) / (radii * Rsun)
        self.node_axis = models.jax.device_put(axis, device)
        self.node_high_mass = models.jax.device_put(
            masses > radius_prior.RADIUS_PRIOR_M_DWARF_MAXIMUM_MASS_SOLAR, device)
        self.n_dimensions = 6 + 1

    def _axis_and_radius(self, point):
        node = _node_index(point, self.grid_cdf)
        return self.node_axis[node], self.node_radius[node]

    def prior_transform(self, unit_point):
        jnp = models.jnp
        point = jnp.asarray(unit_point, dtype=jnp.float64)
        if point.shape != (7,):
            raise ValueError("characterized background TP point must have shape (7,)")
        node = _node_index(point, self.grid_cdf)
        radius = _planet_radius_quantile(
            point[0], self.node_high_mass[node], self.flat_radius_prior)
        ecc = _inverse_planet_eccentricity(point[1])
        argp = point[2] * FULL_TURN_DEGREES
        host_radius = self.node_radius[node]
        k = radius * Rearth / (host_radius * Rsun)
        axis = self.node_axis[node]
        low = 1.0 - jnp.minimum(transit_cosine_limit(k, ecc, argp, axis, jnp), 1.0)
        quantile = low + point[3] * (1.0 - low)
        norm = 1.0 / (math.cos(0.0) - math.cos(math.radians(90.0)))
        inc = jnp.degrees(jnp.arccos(1.0 - quantile / norm))
        return jnp.concatenate((jnp.stack((radius, ecc, argp, inc)), point[4:]))

    def evaluate(self, unit_point, selected=None):
        jax, jnp = models.jax, models.jnp
        point = jnp.asarray(unit_point, dtype=jnp.float64)
        if point.shape != (7,):
            raise ValueError("characterized background TP point must have shape (7,)")
        zero = UnitIntegrandEvaluation(jnp.asarray(-jnp.inf), jnp.asarray(True), jnp.asarray(False))
        failure = UnitIntegrandEvaluation(jnp.asarray(jnp.nan), jnp.asarray(False), jnp.asarray(False))

        def on_cube(_unused):
            parameters = self.prior_transform(point)
            radius, ecc, argp, inc = parameters[:4]
            node = _node_index(point, self.grid_cdf)
            host_radius = self.node_radius[node]
            index = self._index(point)
            _masses, _radii, _axes, _coefficients, fractions, contrasts, clamped = self.rows
            k = radius * Rearth / (host_radius * Rsun)
            axis = self.node_axis[node]
            band = jnp.minimum(transit_cosine_limit(k, ecc, argp, axis, jnp), 1.0)
            support = ((band > 0.0) & (jnp.abs(jnp.cos(jnp.radians(inc))) <= transit_cosine_limit(k, ecc, argp, axis, jnp))
                       & (axis * (1.0 - ecc) >= 1.0 + k))
            if self.measured_curve:
                separations, values = self.curve
                separation = self.field_radius_arcsec * jnp.sqrt(point[5])
                limit = jnp.interp(separation, separations, values, left=jnp.nan, right=jnp.nan)
                support = support & ~(jnp.isfinite(limit) & (contrasts[index] < limit))

            def on_support(_unused):
                coefficients = jnp.stack((self.node_u1[node], self.node_u2[node]))
                model, valid, hidden = self._exposures(lambda time: _quadratic_disc_flux(
                    time, self.period_days, k, axis, ecc, argp, inc, coefficients, with_hidden=True), selected)
                companion_flux = fractions[index] / (1.0 - fractions[index])
                model = (model + companion_flux) / (1.0 + companion_flux)
                dip = hidden / (1.0 + companion_flux) * maximum_planet_light(k, axis, ecc, argp, self.node_teff[node], jnp)
                likelihood = _planet_log_likelihood(self.baseline, self.flux, self.sigma, model, dip)
                value = likelihood + jnp.log(band)
                valid = valid & jnp.isfinite(value)
                return UnitIntegrandEvaluation(jnp.where(valid, value, jnp.nan), valid, clamped[index])

            return jax.lax.cond(jnp.isfinite(parameters).all(),
                                lambda _unused: jax.lax.cond(support, on_support, lambda _unused: zero, None),
                                lambda _unused: failure, None)

        return jax.lax.cond(jnp.isfinite(point).all(),
                            lambda _unused: jax.lax.cond(jnp.all((point >= 0.0) & (point < 1.0)), on_cube, lambda _unused: zero, None),
                            lambda _unused: failure, None)


class CharacterizedBackgroundEclipsingPairUnitIntegrand(BackgroundEclipsingPairUnitIntegrand):
    """Background-diluted target-EB callback over a discrete target grid."""

    def __init__(self, reference, measure, *, device):
        if measure.marginals is not None:
            raise ValueError("characterized background native callback requires a discrete grid")
        super().__init__(reference, device=device)
        if self.hosted:
            raise ValueError("characterized background EB callback requires the target host")
        if self.base.photon_light is not None:
            raise ValueError("characterized background callback currently requires the reference light model")
        self.measure = measure
        self.grid_cdf, (self.node_mass, self.node_radius, self.node_teff), (
            self.node_u1, self.node_u2) = _host_arrays(measure, device)
        masses = np.asarray(measure.values["mass_solar"], dtype=np.float64)
        q_masses = np.maximum(masses, priors.MOE2017_Q_DOMAIN_MINIMUM_PRIMARY_MASS_SOLAR)
        q_floor = eclipsing_mass_ratio_floors(q_masses)
        lower, _twin_lower, a1, a2, i1, i2, i3 = broken_power_law_coefficients(
            q_floor, np.full(q_floor.shape, priors.MOE2017_Q_SLOPE_HIGH),
            np.full(q_floor.shape, priors.MOE2017_TWIN_FRACTION), eclipsing=True)
        self.node_q = tuple(models.jax.device_put(value, device) for value in (
            q_floor, lower, a1, a2, i1, i2, i3))
        self.n_dimensions = 6 + 1

    def _view(self, point):
        node = _node_index(point, self.grid_cdf)
        index = self.background._index(point)
        view = copy.copy(self.base)
        view.host_mass = self.node_mass[node]
        view.host_radius = self.node_radius[node]
        view.host_teff = self.node_teff[node]
        view.u_coeffs = models.jnp.stack((self.node_u1[node], self.node_u2[node]))
        view.q_floor, view.steep_lower, view.a1, view.a2, view.i1, view.i2, view.i3 = (
            row[node] for row in self.node_q)
        view.companion_fluxratio = self.background.rows[4][index]
        view.companion_is_host = False
        domain = self.node_mass[node] >= priors.MOE2017_Q_DOMAIN_MINIMUM_PRIMARY_MASS_SOLAR
        return view, domain, self.background.rows[6][index]

    def prior_transform(self, unit_point):
        jnp = models.jnp
        point = jnp.asarray(unit_point, dtype=jnp.float64)
        if point.shape != (7,):
            raise ValueError("characterized background EB point must have shape (7,)")
        view, _domain, _clamped = self._view(point)
        return jnp.concatenate((view.prior_transform(point[:4]), point[4:]))

    def evaluate(self, unit_point, selected=None):
        jax, jnp = models.jax, models.jnp
        point = jnp.asarray(unit_point, dtype=jnp.float64)
        if point.shape != (7,):
            raise ValueError("characterized background EB point must have shape (7,)")
        zero = UnitIntegrandEvaluation(jnp.asarray(-jnp.inf), jnp.asarray(True), jnp.asarray(False))
        failure = UnitIntegrandEvaluation(jnp.asarray(jnp.nan), jnp.asarray(False), jnp.asarray(False))

        def on_cube(_unused):
            view, supported, clamped = self._view(point)
            if self.background.measured_curve:
                separations, values = self.background.curve
                separation = self.background.field_radius_arcsec * jnp.sqrt(point[5])
                limit = jnp.interp(separation, separations, values, left=jnp.nan, right=jnp.nan)
                q = view._mass_ratio(point[0])
                radius, teff = view.secondary_geometry(q)
                secondary = view.secondary_flux_ratio(q, radius, teff)
                correction = jnp.log1p(secondary) / (jnp.log(10.0) * physical.POGSON_FLUX_EXPONENT)
                contrast = self.background.rows[5][self.background._index(point)] - correction
                supported = supported & ~(jnp.isfinite(limit) & (contrast < limit))

            def retained(_unused):
                result = _evaluate_view(view, point[:4], selected)
                return result._replace(grid_boundary_clamped=result.grid_boundary_clamped | clamped)

            return jax.lax.cond(supported, retained, lambda _unused: zero, None)

        return jax.lax.cond(jnp.isfinite(point).all(),
                            lambda _unused: jax.lax.cond(jnp.all((point >= 0.0) & (point < 1.0)), on_cube, lambda _unused: zero, None),
                            lambda _unused: failure, None)
