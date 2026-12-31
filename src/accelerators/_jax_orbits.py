"""JAX Keplerian orbit and transit geometry.

Batched device forms of the CPU batman reference in ``trex.models.likelihoods``.
Times are days, angles degrees, radii and separations in units of the
occulted body's radius, fluxes normalized to unity. Arithmetic is float64, except the
per-node solution of ``_geometry_near_conjunction``.

Sources:

- Mandel & Agol (2002), ApJ 580, L171, DOI 10.1086/345520 (quadratic limb-darkened occultation).
- Agol et al. (2020), AJ 159, 123, DOI 10.3847/1538-3881/ab4fee (jaxoplanet's occultation kernel).
- Kreidberg (2015), PASP 127, 1161, DOI 10.1086/683602 (batman, the CPU reference matched here).
- Winn (2010), in *Exoplanets*, ed. S. Seager, Univ. Arizona Press, pp. 55-77, Eq. 5,
  arXiv:1001.2010 (sky-projected separation).
- Murray & Correia (2010), in *Exoplanets*, ed. S. Seager, Univ. Arizona Press (Keplerian orbits).
"""
from __future__ import annotations

from typing import Tuple

from trex.accelerators._analytic_limb_dark import quadratic_disc_flux
from trex.accelerators._limb_dark_quadrature import (
    quadratic_limb_dark_coefficients,
    quadratic_limb_dark_curve,
    quadratic_limb_dark_deficit_from_coefficients,
)
from trex.runtime._jax_runtime import jax, jnp, core_limb_dark
from trex.accelerators._kepler_culling import _mean_anomaly, contact_windows, in_contact_window
from trex.foundation.constants import Rearth, Rsun
from trex.models.planet_light import hidden_planet_fraction
from jaxoplanet.core.kepler import kepler as _device_kepler


def _verified_disc_delta(u_coeffs, separation, radius_ratio):
    """Fractional flux change from the verified Mandel-Agol kernel, no-overlap = 0.

    The scalar reference (``quadratic_limb_dark_flux``) and every native evidence
    callback evaluate this same elliptic solution, checked against an independent
    overlap integral at 1e-10 in ``test_analytic_limb_dark.py``. The eclipsing-pair
    batch uses it because a deep, near-contact eclipse amplifies a model
    difference: jaxoplanet's ``core_limb_dark`` differs from it by up to 1.4e-7
    in flux, which at TESS eclipsing-binary signal-to-noise is a 0.07-0.17 nat
    evidence shift -- the size of the measured Monte Carlo/nested and CPU/GPU
    offsets. A finite separation at or beyond outer contact is an exact zero
    deficit, so the infinite no-overlap sentinel maps there instead of to NaN.
    Shallow planet transits keep the faster batch kernel; their measured
    difference is one to two orders smaller and no estimator comparison failed.
    """
    finite = jnp.where(jnp.isfinite(separation), separation, 1.0 + radius_ratio)
    delta = quadratic_disc_flux(u_coeffs[0], u_coeffs[1], finite, radius_ratio)[0]
    return jnp.where(jnp.isfinite(separation), delta, 0.0)


def _kepler_true_anomaly(M: jnp.ndarray, ecc: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """sin(f), cos(f) from the mean anomaly; tracer-safe, branch-free, float64.

    Kepler's equation E - e sin E = M is solved by jaxoplanet's device solver,
    the same one ``trex.evidence._jax_unit_integrand`` already uses for the
    nested native path: a cubic starting approximation refined by one
    fourth-order Householder step, with no convergence loop and no iteration
    count to justify. The replaced local form seeded four Halley steps from a
    second-order series in e, whose start is far below the periastron root as
    e -> 1, so its accuracy over the near-unity tail the Kipping (2013) and
    Moe & Di Stefano (2017) priors admit was not established.

    ``M`` is any finite real: sin f and cos f are periodic in E and the solver
    reduces the mean anomaly modulo one turn before solving. ``ecc`` is in
    [0, 1); colliding periastra are removed before either native path sees a
    draw (``marginal_likelihoods._geometric_transit_mask``). Accuracy in
    ``sin f``/``cos f`` and in the resulting sky separation is measured against
    an independent bisection solution in
    ``tests/trex/accelerators/test_jax_kepler_domain.py``.
    """
    return _device_kepler(M, ecc)


def _mean_anomaly_at(time, period_days, ecc, argp_deg, t0_days=0.0):
    """Mean anomaly at a time, with ``t0_days`` at inferior conjunction.

    The same convention as :func:`_sky_geometry`: at ``t0_days`` the argument
    of latitude theta = omega + f is pi/2 (mid-transit), Winn (2010) Eq. 5.
    """
    return (_mean_anomaly(0.5 * jnp.pi - jnp.radians(argp_deg), ecc)
            + (2.0 * jnp.pi / period_days) * (time - t0_days))


def _sky_geometry(time, period_days, a_rs, inc_deg, ecc, argp_deg, t0_days, *, single_precision=False):
    """Sky separation in host radii and whether the orbiting body is in front.

    ``t0_days`` is mid-transit (inferior conjunction), where the argument of
    latitude theta = omega + f is pi/2. Batman's convention, Winn (2010) Eq. 5.
    ``single_precision`` selects :func:`_geometry_near_conjunction`.
    """
    M = _mean_anomaly_at(time, period_days, ecc, argp_deg, t0_days)
    solve = _geometry_near_conjunction if single_precision else _geometry_from_mean_anomaly
    return solve(M, a_rs, inc_deg, ecc, argp_deg)


def _geometry_from_mean_anomaly(M, a_rs, inc_deg, ecc, argp_deg):
    argp_rad = jnp.radians(argp_deg)
    inc_rad = jnp.radians(inc_deg)
    sin_f, cos_f = _kepler_true_anomaly(M, ecc)
    sin_argp, cos_argp = jnp.sin(argp_rad), jnp.cos(argp_rad)
    sin_theta = sin_argp * cos_f + cos_argp * sin_f
    cos_theta = cos_argp * cos_f - sin_argp * sin_f
    r = a_rs * (1.0 - jnp.square(ecc)) / (1.0 + ecc * cos_f)
    d = r * jnp.sqrt(jnp.square(cos_theta) + jnp.square(sin_theta) * jnp.square(jnp.cos(inc_rad)))
    # +Z points to the observer; Z > 0 puts the orbiting body in front of the host.
    return d, r * sin_theta * jnp.sin(inc_rad) > 0.0


def _conjunction_state(sign, a_rs, ecc, argp):
    """Orbit at theta = sign * pi/2: M, sin E, cos E, 1 - e cos E and the sky expansion.

    With x = E - E0 and h = 1 - cos x, the along-track coordinate is
    A sin x + B h and the line-of-sight one W0 + G sin x + D h, in host radii.
    """
    sin_w, cos_w, eta = jnp.sin(argp), jnp.cos(argp), jnp.sqrt((1.0 - ecc) * (1.0 + ecc))
    denominator = 1.0 + ecc * sign * sin_w
    sin_e, cos_e = eta * sign * cos_w / denominator, (ecc + sign * sin_w) / denominator
    return (_mean_anomaly(sign * 0.5 * jnp.pi - argp, ecc), sin_e, cos_e, 1.0 - ecc * cos_e,
            -a_rs * (cos_w * sin_e + eta * sin_w * cos_e), a_rs * (eta * sin_w * sin_e - cos_w * cos_e),
            a_rs * (eta * cos_w * cos_e - sin_w * sin_e), -a_rs * (sin_w * cos_e + eta * cos_w * sin_e),
            sign * a_rs * jnp.square(eta) / denominator)


def _geometry_near_conjunction(M, a_rs, inc_deg, ecc, argp_deg):
    """The geometry of :func:`_geometry_from_mean_anomaly` with float32 work per node.

    A float32 separation loses a_rs * 6e-8 to cancellation, up to 1e-2 host radii at
    high eccentricity. The two conjunctions are therefore solved once per draw in
    float64, and each node solves Kepler's equation for its difference x = E - E0
    from the nearer one, which float32 carries with full relative precision: near a
    transit the separation is within 1e-6 host radii of float64 for e < 0.9. A GPU's
    float64 rate is 1/32 of its float32 rate or less.
    """
    single = jnp.float32
    argp = jnp.radians(argp_deg)
    near, far = (_conjunction_state(sign, a_rs, ecc, argp) for sign in (1.0, -1.0))

    def wrap(angle):
        return angle - 2.0 * jnp.pi * jnp.round(angle / (2.0 * jnp.pi))

    e = jnp.asarray(ecc, dtype=single)
    sin_f, cos_f = _kepler_true_anomaly(jnp.asarray(wrap(M), dtype=single), e)
    front = (jnp.asarray(jnp.sin(argp), dtype=single) * cos_f
             + jnp.asarray(jnp.cos(argp), dtype=single) * sin_f) > 0.0
    delta = jnp.asarray(wrap(M - jnp.where(front, near[0], far[0])), dtype=single)
    sin_e, cos_e, slope, A, B, G, D, W0 = (
        jnp.where(front, jnp.asarray(n, dtype=single), jnp.asarray(f, dtype=single))
        for n, f in zip(near[1:], far[1:]))
    # The direct float32 solution only starts the iteration.
    eta = jnp.asarray(jnp.sqrt((1.0 - ecc) * (1.0 + ecc)), dtype=single)
    x = jnp.arctan2(eta * sin_f * cos_e - (e + cos_f) * sin_e, (e + cos_f) * cos_e + eta * sin_f * sin_e)
    # |x - delta| <= 2e < pi on the turn delta was wrapped to.
    x = x + single(2.0 * jnp.pi) * jnp.round((delta - x) / single(2.0 * jnp.pi))
    for _ in range(2):  # Halley steps of x - e (sin E - sin E0) = delta
        sin_x, versine, square = jnp.sin(x), 2.0 * jnp.square(jnp.sin(0.5 * x)), jnp.square(x)
        lag = jnp.where(square < 0.25,  # x - sin x without cancellation
                        x * square / 6.0 * (1.0 - square / 20.0 * (1.0 - square / 42.0 * (1.0 - square / 72.0))),
                        x - sin_x)
        residual = slope * x + e * (cos_e * lag + sin_e * versine) - delta
        first = slope + e * (cos_e * versine + sin_e * sin_x)
        second = e * (sin_e * (1.0 - versine) + cos_e * sin_x)
        x = x - residual * first / (jnp.square(first) - 0.5 * residual * second)
    sin_x, versine = jnp.sin(x), 2.0 * jnp.square(jnp.sin(0.5 * x))
    along = A * sin_x + B * versine
    across = (W0 + G * sin_x + D * versine) * jnp.asarray(jnp.cos(jnp.radians(inc_deg)), dtype=single)
    d = jnp.asarray(jnp.sqrt(jnp.square(along) + jnp.square(across)), dtype=jnp.float64)
    return d, front & (jnp.sin(jnp.radians(inc_deg)) > 0.0)


def _contact_geometry(time, period, a_rs, inc_deg, ecc, argp_deg, t0, ratio, *, secondary, single_precision):
    """Solve only necessary geometry on the actual quadrature nodes, not bin centres."""
    M = _mean_anomaly_at(time, period, ecc, argp_deg, t0)
    p0, pw, s0, sw = contact_windows(ecc, argp_deg, a_rs, ratio, period, 0.0)
    # A small angular roundoff allowance protects an endpoint computed by a
    # different sequence of arithmetic than the Kepler solution.
    margin = 64 * jnp.finfo(M.dtype).eps * (1.0 + jnp.abs(M))
    active = in_contact_window(M, p0 - margin, pw + 2 * margin)
    if secondary:
        active |= in_contact_window(M, s0 - margin, sw + 2 * margin)
    physical = (jnp.isfinite(inc_deg) & jnp.isfinite(ratio) & (ratio > 0)
                & jnp.isfinite(a_rs) & (a_rs > 0) & jnp.isfinite(ecc) & (ecc >= 0) & (ecc < 1)
                & jnp.isfinite(period) & (period > 0) & jnp.isfinite(argp_deg))
    valid = physical & jnp.isfinite(M)

    def solve(_):
        geometry = _geometry_near_conjunction if single_precision else _geometry_from_mean_anomaly
        return geometry(jnp.where(active, M, 0.0), a_rs, inc_deg, ecc, argp_deg)

    d, front = jax.lax.cond(jnp.any(active & valid), solve,
                            lambda _: (jnp.zeros_like(M), jnp.zeros_like(M, dtype=bool)), None)
    valid &= ~active | jnp.isfinite(d)
    return jnp.where(active, d, jnp.inf), front, valid


def _jax_batman_sky_separation(
    time: jnp.ndarray,
    period_days: jnp.ndarray,
    a_rs: jnp.ndarray,
    inc_deg: jnp.ndarray,
    ecc: jnp.ndarray,
    argp_deg: jnp.ndarray,
    t0_days: jnp.ndarray,
) -> jnp.ndarray:
    """Occultation separation in host radii; infinite when the body is behind the host.

    Batman's finite far-side sentinel (100) is not enough for an EB secondary,
    whose occultor radius 1/k exceeds 99 when k < 0.0101; jaxoplanet's kernel
    treats an infinite separation as no overlap.
    """
    d, front = _sky_geometry(time, period_days, a_rs, inc_deg, ecc, argp_deg, t0_days)
    return jnp.where(front | ~jnp.isfinite(d), d, jnp.inf)


def _quadratic_pair_delta(separation, radius_ratio, primary_u, secondary_u, front, *, disc_kernel,
                          vectorized=False):
    """Return the two float64 fractional flux changes at the given nodes.

    ``separation`` is in primary radii; +inf denotes no overlap. ``front``
    marks the secondary in front of the primary and has the same node shape.
    ``radius_ratio`` is secondary to primary and must be positive. Callers
    own validity checks and exposure integration. ``vectorized`` selects a
    kernel that accepts the stacked two-row coefficient array; the default
    evaluates one coefficient pair per node, which jaxoplanet's kernel needs.
    """
    # Only the far disc can lose flux. Select its coefficients and radius frame
    # before quadrature so each node evaluates the occultation only once.
    coefficients = jnp.where(front.reshape(-1, 1), primary_u, secondary_u)
    distance = jnp.where(front, separation, separation / radius_ratio)
    ratio = jnp.where(front, radius_ratio, 1.0 / radius_ratio)
    if vectorized:
        # No vmap here: the analytic kernel contains a while loop, and JAX
        # cannot transform a vmap of one under checkify.
        delta = disc_kernel(coefficients.T, distance.ravel(), ratio.ravel()).reshape(front.shape)
    else:
        delta = jax.vmap(disc_kernel)(coefficients, distance.ravel(), ratio.ravel()).reshape(front.shape)
    return jnp.where(front, delta, 0.0), jnp.where(front, 0.0, delta)


def _exposure_grid(time, exptime_days, nsamples):
    """Midpoint sub-exposure times, shape (n_time, nsamples), or the times themselves."""
    if nsamples <= 1:
        return time
    offsets = (jnp.arange(nsamples, dtype=time.dtype) + 0.5) / nsamples - 0.5
    sub_offsets = exptime_days * offsets
    return time[:, None] + sub_offsets[None, :]


def _exposure_mean(delta, nsamples):
    return jnp.mean(delta, axis=-1) if nsamples > 1 else delta


def _jax_transit(
    time: jnp.ndarray,
    period_days: float,
    rp_rs: float,
    a_rs: float,
    inc_deg: float,
    u1: float,
    u2: float,
    exptime_days: float,
    ecc: float = 0.0,
    argp_deg: float = 90.0,
    nsamples: int = 20,
    t0_days: float = 0.0,
    compute_dtype=None,
    with_hidden: bool = False,
) -> jnp.ndarray:
    """Evaluate quadratic Mandel-Agol flux with numerical Keplerian supersampling.

    ``with_hidden`` also returns the share of the planet's disc that is behind the star.
    """
    dtype = jnp.float64 if compute_dtype is None else compute_dtype
    single_precision = compute_dtype is not None and dtype != jnp.float64
    geometry_dtype = jnp.float64 if single_precision else dtype
    t_grid = _exposure_grid(
        jnp.asarray(time, dtype=geometry_dtype),
        jnp.asarray(exptime_days, dtype=geometry_dtype), nsamples)
    radius = jnp.asarray(rp_rs, dtype=geometry_dtype)
    d, front, valid = _contact_geometry(
        t_grid, jnp.asarray(period_days, dtype=geometry_dtype),
        jnp.asarray(a_rs, dtype=geometry_dtype),
        jnp.asarray(inc_deg, dtype=geometry_dtype),
        jnp.asarray(ecc, dtype=geometry_dtype),
        jnp.asarray(argp_deg, dtype=geometry_dtype),
        jnp.asarray(t0_days, dtype=geometry_dtype),
        radius, secondary=with_hidden, single_precision=single_precision,
    )
    if single_precision:
        delta = quadratic_limb_dark_curve(
            jnp.stack((jnp.asarray(u1, dtype=dtype), jnp.asarray(u2, dtype=dtype))),
            jnp.where(front, d, jnp.asarray(jnp.inf, dtype=geometry_dtype)),
            radius, dtype=dtype)
    else:
        delta = core_limb_dark(
            jnp.array([u1, u2], dtype=jnp.float64), jnp.where(front, d, jnp.inf), radius)
    flux = 1.0 + _exposure_mean(
        jnp.where(valid, delta, jnp.asarray(jnp.nan, dtype=jnp.float64
                                            if single_precision else dtype)), nsamples)
    if not with_hidden:
        return flux
    return flux, _exposure_mean(hidden_planet_fraction(d, radius, front, jnp), nsamples)


def _jax_secondary_eclipse_phase(ecc: jnp.ndarray, argp_deg: jnp.ndarray) -> jnp.ndarray:
    """Secondary-eclipse phase, the device form of ``orbital_mechanics.secondary_eclipse_phase``."""
    argp = jnp.radians(argp_deg)
    transit = _mean_anomaly(0.5 * jnp.pi - argp, ecc)
    occultation = _mean_anomaly(1.5 * jnp.pi - argp, ecc)
    return (occultation - transit) % (2.0 * jnp.pi) / (2.0 * jnp.pi)


def _simulate_tp_jax(
    time: jnp.ndarray,
    R_p_earth: float,
    P_orb: float,
    inc_deg: float,
    a_cm: float,
    R_s_solar: float,
    u1: float,
    u2: float,
    exptime_days: float,
    ecc: float = 0.0,
    argp_deg: float = 90.0,
    companion_fluxratio: float = 0.0,
    companion_is_host: bool = False,
    nsamples: int = 20,
    compute_dtype=None,
    planet_light=None,
) -> jnp.ndarray:
    """Simulate a transiting planet light curve using JAX with third-light dilution.

    With ``planet_light``, a fraction of the host's light, the light lost while a planet that bright is
    behind its star is returned as well.
    """
    dtype = jnp.float64 if compute_dtype is None else compute_dtype
    single_precision = compute_dtype is not None and dtype != jnp.float64
    geometry_dtype = jnp.float64 if single_precision else dtype

    def cast_geometry(value):
        return jnp.asarray(value, dtype=geometry_dtype)

    r_p = cast_geometry(R_p_earth)
    period = cast_geometry(P_orb)
    inc = cast_geometry(inc_deg)
    axis = cast_geometry(a_cm)
    host_radius = cast_geometry(R_s_solar)
    u1_value = cast_geometry(u1)
    u2_value = cast_geometry(u2)
    exposure = cast_geometry(exptime_days)
    ecc_value = cast_geometry(ecc)
    argp = cast_geometry(argp_deg)
    companion = cast_geometry(companion_fluxratio)
    rp_rs = r_p * Rearth / (host_radius * Rsun)
    a_rs = axis / (host_radius * Rsun)
    flux = _jax_transit(
        cast_geometry(time), period, rp_rs, a_rs, inc, u1_value, u2_value,
        exposure, ecc_value, argp, nsamples, t0_days=cast_geometry(0.0),
        compute_dtype=compute_dtype, with_hidden=planet_light is not None)
    if planet_light is not None:
        flux, hidden = flux
    host = jnp.where(companion_is_host, companion, 1.0 - companion)
    model = jnp.where(jnp.logical_or(companion > 0.0, companion_is_host), host * flux + (1.0 - host), flux)
    return model if planet_light is None else (model, host * planet_light * hidden)


def _simulate_eb_jax(
    time: jnp.ndarray,
    R_EB_solar: float,
    EB_fluxratio: float,
    P_orb: float,
    inc_deg: float,
    a_cm: float,
    R_s_solar: float,
    u1: float,
    u2: float,
    exptime_days: float,
    ecc: float = 0.0,
    argp_deg: float = 90.0,
    companion_fluxratio: float = 0.0,
    companion_is_host: bool = False,
    nsamples: int = 20,
    *,
    u1_EB: float,
    u2_EB: float,
    secondary_to_host_flux_ratio=None,
    compute_dtype=None,
) -> jnp.ndarray:
    """Simulate an eclipsing binary light curve using JAX (primary + secondary eclipse).

    The primary eclipse is the EB star (radius ratio k = R_EB / R_s) crossing
    the host. The secondary eclipse is the same orbit seen from the EB star: in
    EB radii the host's radius is 1/k and every separation is the primary one
    divided by k, and the host is in front exactly when the EB star is behind.
    The CPU reference gets the same geometry from a second batman orbit with
    a/k, omega + 180 deg and mid-eclipse at the secondary phase; here the Kepler
    solution is shared. ``k`` must be positive: zero gives a non-finite model,
    which the batch scheduler records as a numerical failure.
    """
    dtype = jnp.float64 if compute_dtype is None else compute_dtype
    single_precision = compute_dtype is not None and dtype != jnp.float64
    geometry_dtype = jnp.float64 if single_precision else dtype

    def cast(value):
        return jnp.asarray(value, dtype=dtype)

    def cast_geometry(value):
        return jnp.asarray(value, dtype=geometry_dtype)

    radius_eb = cast_geometry(R_EB_solar)
    host_radius = cast_geometry(R_s_solar)
    k = radius_eb / host_radius
    axis = cast_geometry(a_cm)
    a_rs = axis / (host_radius * Rsun)
    exposure = cast_geometry(exptime_days)
    t_grid = _exposure_grid(cast_geometry(time), exposure, nsamples)
    d, eb_in_front, valid = _contact_geometry(
        t_grid, cast_geometry(P_orb), a_rs, cast_geometry(inc_deg),
        cast_geometry(ecc), cast_geometry(argp_deg), cast_geometry(0.0), k,
        secondary=True, single_precision=single_precision,
    )
    if single_precision:
        g_primary = quadratic_limb_dark_coefficients(
            jnp.stack((cast_geometry(u1), cast_geometry(u2))))
        g_secondary = quadratic_limb_dark_coefficients(
            jnp.stack((cast_geometry(u1_EB), cast_geometry(u2_EB))))
        distance = jnp.where(eb_in_front, d, d / k)
        ratio = jnp.where(eb_in_front, k, 1.0 / k)
        g_nodes = jnp.where(eb_in_front[..., None], g_primary, g_secondary)
        selected_delta = quadratic_limb_dark_deficit_from_coefficients(
            g_nodes, distance, ratio, dtype=dtype, order=20)
        primary_delta = jnp.where(eb_in_front, selected_delta, 0.0)
        secondary_delta = jnp.where(eb_in_front, 0.0, selected_delta)
    else:
        primary_delta, secondary_delta = _quadratic_pair_delta(
            d, k, jnp.stack((cast(u1), cast(u2))), jnp.stack((cast(u1_EB), cast(u2_EB))),
            eb_in_front, disc_kernel=_verified_disc_delta,
        )
    primary_flux = 1.0 + _exposure_mean(
        jnp.where(valid, primary_delta, jnp.nan), nsamples)
    secondary_flux = 1.0 + _exposure_mean(
        jnp.where(valid, secondary_delta, jnp.nan), nsamples)
    weight_dtype = jnp.float64 if single_precision else dtype
    companion = jnp.asarray(companion_fluxratio, dtype=weight_dtype)

    if secondary_to_host_flux_ratio is None:
        eb_fluxratio = jnp.asarray(EB_fluxratio, dtype=weight_dtype)
        companion_ratio = companion / (1.0 - companion)
        secondary = eb_fluxratio / (1.0 - eb_fluxratio)
        host = jnp.where(companion_is_host, companion_ratio, 1.0)
        other = jnp.where(companion_is_host, 1.0, companion_ratio)
        total = host + secondary + other
        weights = host / total, secondary / total, other / total
    else:
        secondary_ratio = jnp.asarray(secondary_to_host_flux_ratio, dtype=weight_dtype)
        host = jnp.where(companion_is_host, companion, 1.0 - companion)
        secondary = secondary_ratio * host
        total = 1.0 + secondary
        weights = host / total, secondary / total, (1.0 - host) / total
    model = weights[0] * primary_flux + weights[1] * secondary_flux + weights[2]
    # Invalid radius ratios must remain failures, not diluted flat curves.
    failure = (jnp.asarray(jnp.nan, dtype=jnp.float64) if single_precision
               else cast(jnp.nan))
    return jnp.where((k > 0.0) & jnp.isfinite(k), model, failure)
