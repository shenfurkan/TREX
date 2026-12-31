"""Device-native fixed-host TP unit-cube integrand.

This is the integral defined by ``_TransitingPlanetIntegrand``: retained
Giacalone radius priors, Kipping eccentricity prior, isotropic transit-band
change of variables, detached-orbit support, and the unnormalized fixed-sigma
Gaussian likelihood. Production importance refinement can use this callback;
population scenarios use their own adapters.

Sources: Giacalone et al. (2021), AJ 161, 24, DOI
``10.3847/1538-3881/abc6af``; Kipping (2013), MNRAS 434, L51,
DOI ``10.1093/mnrasl/slt075``; Winn (2010), *Exoplanets*, ed. S. Seager,
University of Arizona Press, pp. 55–77, Eq. 7; preprint DOI
``10.48550/arXiv.1001.2010``;
Agol et al. (2020), AJ 159, 123, DOI
``10.3847/1538-3881/ab4fee``. Coefficients come from the retained priors, not
new fitted approximations. The radius-prior M/FGK switch is the shared
``priors.RADIUS_PRIOR_M_DWARF_MAXIMUM_MASS_SOLAR`` (G21's 0.63 Msun).

Times/exposure/bin widths are TDB days relative to conjunction, radius is in
Earth/solar radii as named, angles are degrees, semimajor axis is in stellar
radii, flux/errors are fractional, and log integrands are in nats. The input
photometry is already renormalized by the scenario caller. A numerical failure
returns NaN with an explicit validity flag, never physical zero support.
Evaluations use no host callbacks and no eccentricity cutoff; reductions are float64 and the
per-node orbit and quadratic disc follow ``TREX_MC_PRECISION``.
"""

import math
from typing import NamedTuple

import numpy as np

from trex.accelerators import _jax_models as models
from trex.runtime import _jax_runtime
from trex.models.orbital_mechanics import transit_cosine_limit
from trex.models.planet_light import hidden_planet_fraction, likelihood_with_light, maximum_planet_light
from trex.populations import priors
from trex.populations import radius_prior
from trex.foundation._numerics import _per_bin_two_box_quadrature, _two_box_convolution_quadrature, exposure_widths, phase_bin_widths
from trex.foundation.constants import Rearth, Rsun


class UnitIntegrandEvaluation(NamedTuple):
    """Log integral density and numerical validity, separate from physical support."""

    log_integrand: object
    numerically_valid: object
    grid_boundary_clamped: object = False


def _photometry_on_device(reference, device):
    """Validate/retain fractional photometry and TDB-day quadrature at setup."""
    if isinstance(reference.nsamples, (bool, np.bool_)) or not isinstance(reference.nsamples, (int, np.integer)) or reference.nsamples < 1:
        raise ValueError("nsamples must be a positive integer")
    time = np.asarray(reference.time, dtype=np.float64)
    flux = np.asarray(reference.flux, dtype=np.float64)
    sigma = np.asarray(reference.sigma, dtype=np.float64)
    if time.ndim != 1 or time.size == 0 or flux.shape != time.shape:
        raise ValueError("time and flux must be matching non-empty one-dimensional arrays")
    if sigma.ndim > 1 or (sigma.ndim == 1 and sigma.shape != time.shape):
        raise ValueError("sigma must be a scalar or match the time array")
    if not (np.isfinite(time).all() and np.isfinite(flux).all()
            and np.isfinite(sigma).all() and (sigma > 0.0).all()):
        raise ValueError("photometry must be finite with positive sigma")
    if not np.isfinite([reference.u1, reference.u2]).all():
        raise ValueError("host limb-darkening coefficients must be finite")
    widths = phase_bin_widths(reference.bin_integration_days, time.size)
    exposure = exposure_widths(reference.exptime_days, widths)
    if isinstance(widths, np.ndarray):
        offsets, weights = _per_bin_two_box_quadrature(widths, exposure)
    elif widths > 0.0:
        offsets, weights = _two_box_convolution_quadrature(widths, exposure)
    else:
        nodes = int(reference.nsamples)
        offsets = exposure * ((np.arange(nodes) + 0.5) / nodes - 0.5)
        weights = np.full(nodes, 1.0 / nodes)
    grid = time[:, None] + (offsets if offsets.ndim == 2 else offsets[None, :])
    arrays = (grid.reshape(-1), weights, flux, sigma,
              np.asarray([reference.u1, reference.u2], dtype=np.float64))
    return tuple(models.jax.device_put(value, device) for value in arrays)


def _quadratic_flux_delta(u_coeffs, separation, radius_ratio):
    """Float64 F−1 in occulted-star radii, with NaN for invalid inputs."""
    from trex.accelerators._analytic_limb_dark import quadratic_disc_flux

    return quadratic_disc_flux(u_coeffs[0], u_coeffs[1], separation, radius_ratio)[0]


def _float32_flux_delta(g, separation, radius_ratio):
    """F−1 from Greens-basis coefficients ``g`` under float32 model precision.

    The Monte Carlo's float32 kernel. It differs from the float64 analytic one by
    1e-8 at the 99th percentile for planets and by 3e-7 of the eclipse depth for
    binaries. Invalid inputs give NaN, as the analytic one does.
    """
    from trex.accelerators._limb_dark_quadrature import quadratic_limb_dark_deficit_from_coefficients

    jnp = models.jnp
    delta = quadratic_limb_dark_deficit_from_coefficients(g, separation, radius_ratio, dtype=jnp.float32, order=20)
    return jnp.where(jnp.isfinite(separation) & jnp.isfinite(radius_ratio) & (radius_ratio > 0.0), delta, jnp.nan)


def _disc_flux(separation, radius_ratio, u_coeffs, front, *, angular_profile=None):
    """Normalized instantaneous disc flux for one occultation member.

    The back-side member uses the finite outer-contact limit of the analytic
    quadratic flux. A tabulated angular profile still maps the raw finite
    separation; the back-side result is discarded by the front mask. Exact
    disjoint/full-disc limits replace finite ray quadrature values without
    hiding invalid profiles or geometry.

    ``separation`` is in units of the occulted body's radius and ``front``
    marks the occultor in front of it. The returned flux is 1.0 where the
    occultor is behind; geometric zero support is a finite 1.0, while a
    non-finite input propagates through the caller's validity flag.
    """
    jnp = models.jnp
    if angular_profile is None and _jax_runtime.MONTE_CARLO_PRECISION == "float32":
        from trex.accelerators._limb_dark_quadrature import quadratic_limb_dark_coefficients

        delta = _float32_flux_delta(quadratic_limb_dark_coefficients(u_coeffs),
                                    jnp.where(front, separation, 1.0 + radius_ratio), radius_ratio)
    elif angular_profile is None:
        # The fixed-order quadrature error is visible to importance adaptation.
        delta = _quadratic_flux_delta(u_coeffs, jnp.where(front, separation, 1.0 + radius_ratio), radius_ratio)
    else:
        from trex.stellar_light.occultation import occulted_fraction

        # Map finite working sets, preserving every orbital/exposure/bin sample.
        delta = -models.jax.lax.map(
            lambda d: occulted_fraction(d, radius_ratio, *angular_profile, xp=jnp),
            separation, batch_size=32)
        limits = jnp.where(separation <= radius_ratio - 1.0, -1.0,
                           jnp.where(separation >= 1.0 + radius_ratio, 0.0, delta))
        delta = jnp.where(jnp.isfinite(delta), limits, delta)
    return jnp.where(front, 1.0 + delta, 1.0)


def _disc_flux_pair(separation, radius_ratio, primary_u, secondary_u,
                    primary_profile, secondary_profile, front):
    """Normalized instantaneous disc fluxes for both eclipsing-pair members.

    ``front`` marks the secondary in front of the primary. Only the occulted
    member is evaluated; the other member's flux is exactly 1.0. The quadratic
    path uses the shared pair selection; equal-shape tabulated profiles select
    their active member per node in the same ring quadrature and contact
    limits. Mixed or mismatched profiles keep the independent calls so their
    validation and argument semantics are unchanged.
    """
    jnp = models.jnp
    if primary_profile is None and secondary_profile is None and _jax_runtime.MONTE_CARLO_PRECISION == "float32":
        from trex.accelerators._limb_dark_quadrature import quadratic_limb_dark_coefficients

        coefficients = jnp.where(front[..., None], quadratic_limb_dark_coefficients(primary_u),
                                 quadratic_limb_dark_coefficients(secondary_u))
        delta = _float32_flux_delta(coefficients, jnp.where(front, separation, separation / radius_ratio),
                                    jnp.where(front, radius_ratio, 1.0 / radius_ratio))
        return 1.0 + jnp.where(front, delta, 0.0), 1.0 + jnp.where(front, 0.0, delta)
    if primary_profile is None and secondary_profile is None:
        from trex.accelerators import _jax_orbits

        primary_delta, secondary_delta = _jax_orbits._quadratic_pair_delta(
            separation, radius_ratio, primary_u, secondary_u, front,
            disc_kernel=_quadratic_flux_delta, vectorized=True)
        return 1.0 + primary_delta, 1.0 + secondary_delta
    if (primary_profile is None or secondary_profile is None
            or len(primary_profile) != 2 or len(secondary_profile) != 2
            or any(getattr(a, "shape", None) != getattr(b, "shape", None)
                   or getattr(a, "dtype", None) != getattr(b, "dtype", None)
                   for a, b in zip(primary_profile, secondary_profile))):
        return (_disc_flux(separation, radius_ratio, primary_u, front,
                           angular_profile=primary_profile),
                _disc_flux(separation / radius_ratio, 1.0 / radius_ratio,
                           secondary_u, ~front, angular_profile=secondary_profile))
    from trex.stellar_light.occultation import occulted_fraction

    primary_mu, primary_intensity = primary_profile
    secondary_mu, secondary_intensity = secondary_profile

    def node(args):
        distance, is_front = args
        selected_d = jnp.where(is_front, distance, distance / radius_ratio)
        selected_ratio = jnp.where(is_front, radius_ratio, 1.0 / radius_ratio)
        mu = jnp.where(is_front, primary_mu, secondary_mu)
        intensity = jnp.where(is_front, primary_intensity, secondary_intensity)
        delta = -occulted_fraction(selected_d, selected_ratio, mu, intensity, xp=jnp)
        limits = jnp.where(selected_d <= selected_ratio - 1.0, -1.0,
                           jnp.where(selected_d >= 1.0 + selected_ratio, 0.0, delta))
        delta = jnp.where(jnp.isfinite(delta), limits, delta)
        return (jnp.where(is_front, 1.0 + delta, 1.0),
                jnp.where(is_front, 1.0, 1.0 + delta))

    primary, secondary = models.jax.lax.map(
        node, (separation.reshape(-1), front.reshape(-1)), batch_size=32)
    return primary.reshape(front.shape), secondary.reshape(front.shape)


def _planet_log_likelihood(baseline, observed, sigma, model, dip):
    """ln L of a planet model averaged over its own light; ``dip`` is None for a planet kept dark."""
    def likelihood(curve):
        return baseline(curve) if baseline is not None else -0.5 * models.jnp.sum((observed - curve) ** 2 / sigma ** 2)

    return likelihood(model) if dip is None else likelihood_with_light(likelihood, model, dip, models.jnp)


def _quadratic_disc_flux(time, period_days, radius_ratio, a_rs, ecc, argp, inc, u_coeffs, t0_days=0.0,
                         *, angular_profile=None, with_hidden=False):
    """Full eccentric TDB orbit with the explicit quadratic or tabulated disc.

    Orbit geometry comes from the single owner ``_jax_orbits._sky_geometry``,
    the same mean-anomaly, sky-projection and front-side convention the Monte
    Carlo paths use; the former inline copy is gone. Returned values are
    instantaneous normalized fluxes at the supplied times (exposure/bin
    integration remains the caller's contract). ``valid`` is false only for a
    non-finite geometry or flux, never for a finite geometric zero. ``with_hidden`` also
    returns the share of the occulting body's own disc behind the star.
    """
    from trex.accelerators import _jax_orbits

    jnp = models.jnp
    separation, front = _jax_orbits._sky_geometry(
        time, period_days, a_rs, inc, ecc, argp, t0_days,
        single_precision=angular_profile is None and _jax_runtime.MONTE_CARLO_PRECISION == "float32")
    flux = _disc_flux(separation, radius_ratio, u_coeffs, front, angular_profile=angular_profile)
    # A finite separation implies finite sin/cos(f) and sky coordinates here:
    # the separation is built from them, so this retains the former checks.
    valid = jnp.isfinite(separation).all() & jnp.isfinite(flux).all()
    if with_hidden:
        return flux, valid, hidden_planet_fraction(separation, radius_ratio, front, jnp)
    return flux, valid


def _inverse_planet_eccentricity(probability):
    """Device form of ``priors._planet_eccentricity``, the Kipping (2013) Beta inverse.

    Cubic Hermite interpolation of logit e on logit x from exact ``betaincinv`` nodes,
    within 2e-12 relative across both tails, with the exact power law below the table.
    For 512 points, 64 incomplete-beta bisections took 5.6 s versus 1.7 ms
    for interpolation on one GPU. x = 0 is exactly e = 0;
    a probability outside [0, 1) returns NaN as a numerical failure.
    """
    jax, jnp = models.jax, models.jnp
    values, slopes = (jnp.asarray(column) for column in priors._planet_eccentricity_table())
    step, limit = priors._ECCENTRICITY_LOGIT_STEP, priors._ECCENTRICITY_LOGIT_LIMIT
    positive = jnp.where(probability > 0.0, probability, 0.5)
    logit_x = jnp.log(positive) - jnp.log1p(-positive)
    place = (jnp.maximum(logit_x, -limit) + limit) / step
    index = jnp.clip(jnp.floor(place).astype(int), 0, values.size - 2)
    t = place - index
    logit_e = ((1.0 + 2.0 * t) * (1.0 - t) ** 2 * values[index] + t * t * (3.0 - 2.0 * t) * values[index + 1]
               + step * t * (1.0 - t) * ((1.0 - t) * slopes[index] - t * slopes[index + 1]))
    tail = jnp.exp((jnp.log(positive) + priors._ECCENTRICITY_LOWER_TAIL_LOG) / priors.KIPPING_2013_ECCENTRICITY_BETA_A)
    result = jnp.where(probability > 0.0, jnp.where(logit_x < -limit, tail, jax.scipy.special.expit(logit_e)), 0.0)
    return jnp.where((probability >= 0.0) & (probability < 1.0), result, jnp.nan)


def _planet_radius_tail_quantile(quantile):
    """Invert the normalized tapered-tail CDF by Newton iteration [R_earth]."""
    jnp = models.jnp
    erfcx = models.jax.scipy.special.erfcx
    one_minus = jnp.maximum(1.0 - quantile, 0.0)
    positive = one_minus > 0.0
    radius = jnp.where(
        positive,
        radius_prior._R_G21_MAX - radius_prior._R_TAIL_SCALE * jnp.log(jnp.where(positive, one_minus, 1.0)),
        priors._R_MAX,
    )
    radius = jnp.clip(radius, radius_prior._R_G21_MAX, priors._R_MAX)
    for _ in range(5):
        weight = jnp.exp(-(radius - radius_prior._R_G21_MAX) / radius_prior._R_TAIL_SCALE)
        b = jnp.sqrt(radius / radius_prior._R_TAIL_SCALE)
        cdf = (radius_prior._TAIL_ERFCX_START - weight * erfcx(b)) / radius_prior._TAIL_ERFCX_SPAN
        density = weight / (radius_prior._TAIL_SQRT_PI_W * jnp.sqrt(radius) * radius_prior._TAIL_ERFCX_SPAN)
        radius = jnp.clip(radius - (cdf - quantile) / density, radius_prior._R_G21_MAX, priors._R_MAX)
    return radius


def _planet_radius_quantile(quantile, high_mass, flat):
    """Retained radius inverse CDF with a scalar or per-draw host branch."""
    jnp = models.jnp
    if flat:
        return quantile * (priors._R_MAX - radius_prior._R_MIN) + radius_prior._R_MIN
    values = []
    for p1, p2, p3, a1, a2, i1, i2, i3, tail, norm in (
        (radius_prior._P1_HI, radius_prior._P2_HI, radius_prior._P3_HI, radius_prior._A1, radius_prior._A2,
         radius_prior._I1, radius_prior._I2, radius_prior._I3, radius_prior._I3_TAIL, radius_prior._NORM1),
        (radius_prior._P1_LO, radius_prior._P2_LO, radius_prior._P3_LO, radius_prior._A3, radius_prior._A4,
         radius_prior._I4, radius_prior._I5, radius_prior._I6, radius_prior._I6_TAIL, radius_prior._NORM2),
    ):
        first = (quantile / norm * (p1 + 1) + radius_prior._R_MIN ** (p1 + 1)) ** (1.0 / (p1 + 1))
        second = ((quantile / norm - i1) * (p2 + 1) / a1 + radius_prior._R_BREAK1 ** (p2 + 1)) ** (1.0 / (p2 + 1))
        third = ((quantile / norm - i1 - i2) * (p3 + 1) / (a1 * a2)
                 + radius_prior._R_BREAK2 ** (p3 + 1)) ** (1.0 / (p3 + 1))
        tail_break = norm * (i1 + i2 + i3)
        tail_q = jnp.clip((quantile / norm - i1 - i2 - i3) / tail, 0.0, 1.0)
        tail_radius = _planet_radius_tail_quantile(tail_q)
        result = jnp.where(quantile <= norm * i1, first,
                           jnp.where(quantile <= norm * (i1 + i2), second,
                                     jnp.where(quantile <= tail_break, third, tail_radius)))
        result = jnp.where(quantile == 1.0, priors._R_MAX, result)
        values.append(jnp.where((quantile >= 0.0) & (quantile <= 1.0), result, jnp.nan))
    return jnp.where(high_mass, values[0], values[1])


class DrawnHostWindows:
    """Contact windows of a kernel whose ``_view`` draws the host and gives the orbit to a fixed-host kernel."""

    # Finding the rows draws the host a second time, which costs a graphics card more than the rows it saves.
    window_on_card = False

    @property
    def window_is_eb(self):
        return self.base.window_is_eb

    def window_metadata(self):
        return self.base.window_metadata()

    def window_bounds(self, unit_point):
        """Device orbital geometry of the drawn host for the conservative contact windows."""
        point = models.jnp.asarray(unit_point, dtype=models.jnp.float64)
        return self._view(point)[0].window_bounds(point[:4])

    def evaluate_selected_rows(self, unit_point, row_indices, row_mask):
        """Evaluate only host-selected observation rows; inactive rows carry the exact baseline."""
        return self.evaluate(unit_point, (row_indices, row_mask))


def _evaluate_view(view, orbit_point, selected):
    return view.evaluate(orbit_point) if selected is None else view.evaluate_selected_rows(orbit_point, *selected)


class _PlanetRows:
    """Observation rows of a planet kernel, their exposure averages and contact windows."""

    # Two conjunctions matter: the transit, and the planet's own light behind its star.
    window_is_eb = True

    def _place_rows(self, reference, device):
        self.time, self.weights, self.flux, self.sigma, self.u_coeffs = _photometry_on_device(reference, device)
        self.observation_time = np.asarray(reference.time, dtype=np.float64)
        self.exptime_days = reference.exptime_days
        self.nsamples = int(reference.nsamples)
        weights_host = np.asarray(self.weights, dtype=np.float64)
        if weights_host.ndim == 1:
            row_weights = np.full(self.observation_time.size,
                                  float(np.sum(weights_host, dtype=np.float64)),
                                  dtype=np.float64)
        else:
            row_weights = np.sum(weights_host, axis=-1, dtype=np.float64)
        self.row_weights = models.jax.device_put(
            models.jnp.asarray(row_weights, dtype=models.jnp.float64), device)
        self._window_meta = None
        self._window_meta_ready = False

    def window_metadata(self):
        """Observation rows and per-row quadrature offsets for host-side culling."""
        if not hasattr(self, "_window_meta_ready"):
            return None
        if not self._window_meta_ready:
            from trex.accelerators import _kepler_culling as culling

            self._window_meta = culling._observation_window_set(
                self.observation_time, np.asarray(self.time, dtype=np.float64),
                np.asarray(self.weights, dtype=np.float64), self.nsamples,
                self.exptime_days, self.period_days)
            if self._window_meta is not None and self.photon_light is None:
                u1, u2 = (float(value) for value in np.asarray(self.u_coeffs, dtype=np.float64))
                if not (math.isfinite(u1) and math.isfinite(u2)) or (6.0 - 2.0 * u1 - u2) / 6.0 == 0.0:
                    self._window_meta = None
            self._window_meta_ready = True
        return self._window_meta

    def _exposures(self, flux_at, selected=None):
        """Exposure averages (flux, valid, hidden light) of the curves ``flux_at`` gives at a set of times.

        ``selected`` holds the rows near contact and their mask; every other row is out of eclipse.
        """
        jnp = models.jnp
        n_nodes = self.weights.shape[-1]
        if selected is None:
            flux, valid, hidden = flux_at(self.time)
            flux, hidden = (jnp.sum(curve.reshape(-1, n_nodes) * self.weights, axis=1) for curve in (flux, hidden))
            return flux, valid, hidden
        rows, mask = jnp.asarray(selected[0], dtype=jnp.int32), jnp.asarray(selected[1], dtype=jnp.bool_)
        n_obs = self.observation_time.size
        flux, valid, hidden = flux_at(self.time.reshape((n_obs, n_nodes))[rows].reshape(-1))
        weights = self.weights if self.weights.ndim == 1 else self.weights[rows]
        place = jnp.where(mask, rows, n_obs)

        def on_every_row(curve, elsewhere):
            near = jnp.sum(curve.reshape((-1, n_nodes)) * weights, axis=1)
            every = jnp.concatenate((elsewhere, jnp.zeros((1,), dtype=jnp.float64)))
            return every.at[place].set(jnp.where(mask, near, 0.0))[:n_obs]

        return on_every_row(flux, self.row_weights), valid, on_every_row(hidden, jnp.zeros_like(self.row_weights))


class FixedHostPlanetUnitIntegrand(_PlanetRows):
    """JIT/vmap-safe TP evaluation on one explicitly selected device.

    Construct outside JIT from the actual scalar integrand after its caller's
    photometry normalization. The caller owns device leases and batching.
    This object draws no RNG and changes no estimator/reduction policy.
    """

    def __init__(self, reference, *, device):
        if reference.hosted or reference.population is not None:
            raise NotImplementedError("JAX population TP integrands are not implemented")
        if reference.n_dimensions != 4:
            raise ValueError("the fixed-host TP unit cube has exactly four dimensions")
        if not models.HAS_JAX_TREX:
            raise RuntimeError("JAX/jaxoplanet is required for the native TP integrand")
        jax = models.jax
        if not jax.config.jax_enable_x64:
            raise RuntimeError("the native TP integrand requires JAX float64")
        for name in ("period_days", "host_mass", "host_radius", "a_rs"):
            value = getattr(reference, name)
            if (isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, float, np.integer, np.floating))
                    or not math.isfinite(value) or value <= 0.0):
                raise ValueError(f"{name} must be finite and positive")
        self.device = device
        self._place_rows(reference, device)
        self.baseline = (None if reference.baseline_likelihood is None
                         else reference.baseline_likelihood.on_device(device))
        self.period_days = float(reference.period_days)
        self.host_radius = float(reference.host_radius)
        self.a_rs = float(reference.a_rs)
        self.flat_radius_prior = bool(reference.use_flat_priors)
        self.high_mass_radius_prior = reference.host_mass > radius_prior.RADIUS_PRIOR_M_DWARF_MAXIMUM_MASS_SOLAR
        self.companion_fluxratio = 0.0
        self.companion_is_host = False
        self.photon_light = None
        self.host_teff = reference.host_teff
        if getattr(reference, "stellar_light", None) is not None:
            from trex.stellar_light.native import NativeStellarLight
            self.photon_light = NativeStellarLight(reference.stellar_light, device)
            self.host_mass = reference.host_mass
            self.host_metallicity, self.host_av_mag = reference.target_feh, reference.stellar_light.target_av_mag

    def _radius(self, quantile):
        """Earth-radius inverse CDF with the scalar path's coefficients/order."""
        return _planet_radius_quantile(quantile, self.high_mass_radius_prior, self.flat_radius_prior)

    def _band_low(self, radius_ratio, ecc, argp):
        jnp = models.jnp
        return 1.0 - jnp.minimum(transit_cosine_limit(radius_ratio, ecc, argp, self.a_rs, jnp), 1.0)

    def prior_transform(self, unit_point):
        """Map four [0,1) quantiles to R_earth, e, omega_deg, i_deg."""
        jnp = models.jnp
        point = jnp.asarray(unit_point, dtype=jnp.float64)
        if point.shape != (4,):
            raise ValueError("the fixed-host TP unit point must have shape (4,)")
        radius = self._radius(point[0])
        ecc = _inverse_planet_eccentricity(point[1])
        argp = point[2] * priors.FULL_TURN_DEGREES
        radius_ratio = radius * Rearth / (self.host_radius * Rsun)
        band_low = self._band_low(radius_ratio, ecc, argp)
        quantile = band_low + point[3] * (1.0 - band_low)
        norm = 1.0 / (math.cos(0.0) - math.cos(math.radians(90.0)))
        inc = jnp.degrees(jnp.arccos(1.0 - quantile / norm))
        return jnp.stack((radius, ecc, argp, inc))

    def _disc_parameters(self):
        jnp = models.jnp
        profile, profile_valid = None, jnp.asarray(True)
        coefficients = self.u_coeffs
        if self.photon_light is not None:
            component, profile_valid = self.photon_light.prepare_component(
                self.host_teff, self.host_mass, self.host_radius, self.host_metallicity, self.host_av_mag)
            profile, coefficients = component.angular_profile, jnp.stack((component.u1, component.u2))
        return coefficients, profile, profile_valid

    def _dilute_model(self, value):
        def diluted(model):
            host_fraction = self.companion_fluxratio if self.companion_is_host else 1.0 - self.companion_fluxratio
            return host_fraction * model + (1.0 - host_fraction)

        return models.jax.lax.cond(
            models.jnp.logical_or(self.companion_fluxratio > 0.0, self.companion_is_host),
            diluted, lambda model: model, value)

    def _light_dip(self, hidden, radius_ratio, ecc, argp):
        """Light lost while a planet as bright as it can be is behind its star; None without a host temperature."""
        if self.host_teff is None:
            return None
        jnp = models.jnp
        host = self.companion_fluxratio if self.companion_is_host else 1.0 - self.companion_fluxratio
        return host * hidden * maximum_planet_light(radius_ratio, self.a_rs, ecc, argp, jnp.asarray(self.host_teff), jnp)

    def _flux_model(self, radius_ratio, ecc, argp, inc, selected=None):
        """Full eccentric orbit and selected disc, no host callbacks/cutoff."""
        jnp = models.jnp
        coefficients, profile, profile_valid = self._disc_parameters()
        model, valid, hidden = self._exposures(lambda time: _quadratic_disc_flux(
            time, self.period_days, radius_ratio, self.a_rs, ecc, argp, inc, coefficients,
            angular_profile=profile, with_hidden=True), selected)
        model = self._dilute_model(model)
        return (model, valid & profile_valid & jnp.isfinite(model).all(),
                self._light_dip(hidden, radius_ratio, ecc, argp))

    def evaluate(self, unit_point, selected=None):
        """Return log density/validity; structural zero is -inf, failure is NaN.

        Finite points outside [0,1) have zero prior density. Nonfinite inputs
        and failed supported model evaluations must stop/defer any future
        estimator; they must not be accumulated as zero likelihood.
        """
        jax, jnp = models.jax, models.jnp
        point = jnp.asarray(unit_point, dtype=jnp.float64)
        if point.shape != (4,):
            raise ValueError("the fixed-host TP unit point must have shape (4,)")

        def on_cube(_unused):
            parameters = self.prior_transform(point)
            radius, ecc, argp, inc = parameters
            radius_ratio = radius * Rearth / (self.host_radius * Rsun)
            band_factor = 1.0 - self._band_low(radius_ratio, ecc, argp)
            impact = jnp.abs(self.a_rs * jnp.cos(jnp.radians(inc)))
            supported = ((band_factor > 0.0) & (impact <= self.a_rs * transit_cosine_limit(radius_ratio, ecc, argp, self.a_rs, jnp))
                         & (self.a_rs * (1.0 - ecc) >= 1.0 + radius_ratio))

            def on_support(_unused):
                model, valid, dip = self._flux_model(radius_ratio, ecc, argp, inc, selected)
                likelihood = _planet_log_likelihood(self.baseline, self.flux, self.sigma, model, dip)
                value = likelihood + jnp.log(band_factor)
                valid = valid & jnp.isfinite(value)
                return UnitIntegrandEvaluation(jnp.where(valid, value, jnp.nan), valid)

            return jax.lax.cond(
                jnp.isfinite(parameters).all(),
                lambda _unused: jax.lax.cond(supported, on_support, lambda _unused: zero, None),
                lambda _unused: failure, None,
            )

        zero = UnitIntegrandEvaluation(jnp.asarray(-jnp.inf, dtype=jnp.float64), jnp.asarray(True))
        failure = UnitIntegrandEvaluation(jnp.asarray(jnp.nan, dtype=jnp.float64), jnp.asarray(False))
        return jax.lax.cond(
            jnp.isfinite(point).all(),
            lambda _unused: jax.lax.cond(jnp.all((point >= 0.0) & (point < 1.0)), on_cube, lambda _unused: zero, None),
            lambda _unused: failure, None,
        )

    def window_bounds(self, unit_point):
        """Device orbital geometry for the conservative contact windows."""
        jnp = models.jnp
        point = jnp.asarray(unit_point, dtype=jnp.float64)
        if point.shape != (4,):
            raise ValueError("the fixed-host TP unit point must have shape (4,)")
        radius, ecc, argp, _inc = self.prior_transform(point)
        radius_ratio = radius * Rearth / (self.host_radius * Rsun)
        return jnp.stack((ecc, argp, jnp.asarray(self.a_rs, dtype=jnp.float64), radius_ratio))

    def evaluate_selected_rows(self, unit_point, row_indices, row_mask):
        """Evaluate only host-selected observation rows; inactive rows carry the exact baseline."""
        return self.evaluate(unit_point, (row_indices, row_mask))
