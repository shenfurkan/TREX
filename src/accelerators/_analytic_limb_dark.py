"""Analytic quadratic limb-darkening occultation flux in float64 JAX.

Conventions
-----------
``u1`` and ``u2`` are ``gamma1`` and ``gamma2`` of Mandel & Agol (2002) in the
radiative law ``I(mu) = 1 - u1 (1 - mu) - u2 (1 - mu)^2`` with
``mu = sqrt(1 - r^2)``. Separations and radii are in units of the occulted
star's radius. ``quadratic_disc_flux`` returns the flux deficit ``F - 1`` for
the flux normalized to the unobscured star, so a transit is negative; this is
the sign convention used by TREX's occultation kernels.

Sources
-------
- Mandel, K. & Agol, E. (2002), ApJ 580, L171, DOI 10.1086/345520,
  Section 4 "Quadratic Limb Darkening" and Table 1.
- Bulirsch, R. (1969), Numer. Math. 13, 266, DOI 10.1007/BF02165405,
  Sections 1-2 (the general complete elliptic integral ``cel``).
"""

from __future__ import annotations

from functools import partial
from typing import Tuple

from trex.accelerators._jax_runtime import jax, jnp

__all__ = ["cel", "quadratic_disc_flux"]

# AGM budget of ``cel``. See its docstring for the a-priori argument:
# nine steps escape the smallest positive float64 complementary modulus, six
# further quadratic steps take the relative gap below 1e-16, and three extra
# steps absorb the rounding those inequalities neglect.
_CEL_STEPS = 18
_CEL_RELATIVE_GAP = 1.0e-15


@partial(jax.jit, static_argnames=("n_steps",))
def _cel_with_steps(kc, p, a, b, n_steps: int):
    """Bulirsch's ``cel`` with an explicit AGM budget; see :func:`cel`.

    ``n_steps`` caps the number of AGM steps. The public entry point fixes it
    at ``_CEL_STEPS``; the tests double it to measure self-convergence. The
    first step whose relative gap meets ``_CEL_RELATIVE_GAP`` is the retained
    result, and the loop leaves as soon as every element has reached it: the
    remaining steps cannot change a retained candidate, while a 1e6-draw batch
    otherwise pays the full budget on elements that converged in the first few
    steps. ``n_steps`` stays as the termination bound for an input the budget
    itself cannot resolve.
    """
    values = tuple(jnp.asarray(value) for value in (kc, p, a, b))
    dtype = jnp.result_type(*values)
    if not jnp.issubdtype(dtype, jnp.floating):
        dtype = jnp.float64
    kc, p, a, b = (jnp.asarray(value, dtype=dtype) for value in values)
    relative_gap = (
        _CEL_RELATIVE_GAP if dtype == jnp.float64
        else 8.0 * float(jnp.finfo(dtype).eps)
    )

    # The p <= 0 Cauchy-principal-value branch of Bulirsch's algorithm is not
    # implemented, so p == 0 (logarithmic singularity) and every non-finite or
    # out-of-domain argument are reported as NaN rather than a finite value.
    valid = (
        jnp.isfinite(kc) & jnp.isfinite(p) & jnp.isfinite(a) & jnp.isfinite(b)
        & (kc > 0.0) & (kc <= 1.0) & (p > 0.0)
    )

    modulus = jnp.where(valid, kc, 1.0)
    scale = jnp.broadcast_to(jnp.sqrt(jnp.where(p > 0.0, p, 1.0)), modulus.shape)
    initial = (jnp.broadcast_to(a, modulus.shape), b / scale, scale, jnp.ones_like(modulus),
               modulus, modulus, jnp.full_like(modulus, jnp.nan), jnp.zeros_like(modulus, dtype=bool),
               jnp.asarray(0, dtype=jnp.int32))

    def duplicate(state):
        current, weight, scale, arithmetic, product, modulus, result, done, steps = state
        previous = current
        current = weight / scale + current
        ratio = product / scale
        weight = 2.0 * (previous * ratio + weight)
        scale = ratio + scale
        previous_mean = arithmetic
        arithmetic = modulus + arithmetic
        converged = jnp.abs(1.0 - modulus / previous_mean) <= relative_gap
        candidate = 0.5 * jnp.pi * (current * arithmetic + weight) / (
            arithmetic * (arithmetic + scale)
        )
        result = jnp.where(converged & ~done, candidate, result)
        done = done | converged
        modulus = 2.0 * jnp.sqrt(product)
        product = modulus * arithmetic
        return current, weight, scale, arithmetic, product, modulus, result, done, steps + 1

    def unresolved(state):
        # An element that already retained its candidate is finished whatever
        # the remaining steps would compute; the step bound keeps termination.
        return jnp.logical_not(jnp.all(state[7])) & (state[8] < n_steps)

    # A compact loop keeps the several moments in an inlined scenario kernel compilable.
    *_, result, _done, _steps = jax.lax.while_loop(unresolved, duplicate, initial)
    return jnp.where(valid, result, jnp.nan)


def cel(kc, p, a, b):
    """Bulirsch's general complete elliptic integral, float64 and branch-free.

    ``cel(kc, p, a, b)`` evaluates

    .. math::

        \\int_0^{\\pi/2}
        \\frac{a\\cos^2 t + b\\sin^2 t}
             {(\\cos^2 t + p\\sin^2 t)\\sqrt{\\cos^2 t + kc^2\\sin^2 t}}\\,dt

    with ``kc`` the complementary modulus and ``p`` the integral's parameter
    (Bulirsch 1969, Numer. Math. 13, 266, DOI 10.1007/BF02165405, Sections 1-2;
    the recurrences below are his published arithmetic-geometric-mean
    algorithm with a fixed loop count and no data-dependent exit).

    Special cases used by callers: ``cel(kc, 1, 1, 1) = K(k)`` and
    ``cel(kc, 1, 1, kc^2) = E(k)`` with ``k^2 = 1 - kc^2``, and
    ``cel(kc, 1 - n, 1, 1)`` is the complete third-kind integral
    ``Pi(n, k) = int dt / ((1 - n sin^2 t) sqrt(1 - k^2 sin^2 t))``, the sign
    convention in which Mandel & Agol (2002) Table 1 states its ``Pi``
    arguments.

    Domain: ``kc`` in (0, 1] and ``p >= 0``. ``p == 0`` is the integrand's
    logarithmic singularity and is reported as NaN, never as a silently finite
    value; ``p < 0`` needs the Cauchy principal value, which this module does
    not use and does not implement. Any non-finite argument, ``kc <= 0`` or
    ``kc > 1`` also returns NaN. Inside the domain the intermediate products
    overflow float64 only for parameters below roughly 1e-300, where the
    integral itself is ~1e161; ``quadratic_disc_flux`` always calls ``cel``
    with ``p >= 1``.

    Cost and accuracy: the AGM is run for at most ``_CEL_STEPS`` = 18 steps
    per lane and leaves as soon as every lane has retained its first converged
    candidate. Over the whole positive float64 domain the
    complementary modulus obeys ``kc' = 2 sqrt(kc * em) >= 2 sqrt(kc)`` because
    the mean ``em`` starts at 1 and only grows, i.e.
    ``log2 kc' >= 1 + log2 kc / 2``. From the smallest positive float64
    ``kc = 5e-324`` (``log2 kc = -1074``) that bound reaches ``kc >= 1`` after
    nine steps; once modulus and mean are within a factor two of each other
    each step contracts the relative gap quadratically (``e' ~ e^2 / 4``), so
    six further steps take a gap of 1 below 1e-16. Fifteen steps therefore
    bound the relative gap over the complete float64 ``kc`` domain and the
    budget keeps three spare steps. If a pathological input defeats the
    budget, the returned value stays NaN instead of a finite wrong number.
    """
    return _cel_with_steps(kc, p, a, b, _CEL_STEPS)


def _cel_k_moment_pi(kc, p_pi, b_moment, b_pi):
    """Evaluate the K, moment and Pi ``cel`` calls on one shared AGM sequence.

    All three calls share ``kc``, ``a = 1`` and the dtype, so the modulus,
    arithmetic mean, product and convergence step are identical; only each
    integral's scale and moment state differ. Validity is tracked per call.
    """
    values = tuple(jnp.asarray(value) for value in (kc, p_pi, b_moment, b_pi))
    dtype = jnp.result_type(*values)
    if not jnp.issubdtype(dtype, jnp.floating):
        dtype = jnp.float64
    kc, p_pi, b_moment, b_pi = (
        jnp.asarray(value, dtype=dtype) for value in values
    )
    kc, p_pi, b_moment, b_pi = jnp.broadcast_arrays(kc, p_pi, b_moment, b_pi)
    relative_gap = (
        _CEL_RELATIVE_GAP if dtype == jnp.float64
        else 8.0 * float(jnp.finfo(dtype).eps)
    )

    shared = jnp.isfinite(kc) & (kc > 0.0) & (kc <= 1.0)
    valid_k = shared
    valid_moment = shared & jnp.isfinite(b_moment)
    valid_pi = (
        shared & jnp.isfinite(p_pi) & jnp.isfinite(b_pi) & (p_pi > 0.0)
    )
    b_moment = jnp.where(valid_moment, b_moment, 1.0)
    b_pi = jnp.where(valid_pi, b_pi, 1.0)
    scale_pi = jnp.sqrt(jnp.where(valid_pi, p_pi, 1.0))

    modulus = jnp.where(shared, kc, 1.0)
    scale_ke = jnp.ones_like(modulus)
    initial = (
        jnp.ones_like(modulus), jnp.ones_like(modulus),
        jnp.ones_like(modulus), b_moment / scale_ke,
        jnp.ones_like(modulus), b_pi / scale_pi,
        scale_ke, scale_pi, jnp.ones_like(modulus),
        modulus, modulus,
        jnp.full_like(modulus, jnp.nan),
        jnp.full_like(modulus, jnp.nan),
        jnp.full_like(modulus, jnp.nan),
        jnp.zeros_like(modulus, dtype=bool),
        jnp.asarray(0, dtype=jnp.int32),
    )

    def duplicate(state):
        (current_k, weight_k, current_moment, weight_moment,
         current_pi, weight_pi, scale_ke, scale_pi, arithmetic, product,
         modulus, result_k, result_moment, result_pi, done, steps) = state

        previous_k = current_k
        current_k = weight_k / scale_ke + current_k
        previous_moment = current_moment
        current_moment = weight_moment / scale_ke + current_moment
        ratio_ke = product / scale_ke
        weight_k = 2.0 * (previous_k * ratio_ke + weight_k)
        weight_moment = 2.0 * (previous_moment * ratio_ke + weight_moment)
        scale_ke = ratio_ke + scale_ke

        previous_pi = current_pi
        current_pi = weight_pi / scale_pi + current_pi
        ratio_pi = product / scale_pi
        weight_pi = 2.0 * (previous_pi * ratio_pi + weight_pi)
        scale_pi = ratio_pi + scale_pi

        previous_mean = arithmetic
        arithmetic = modulus + arithmetic
        converged = jnp.abs(1.0 - modulus / previous_mean) <= relative_gap
        candidate_k = 0.5 * jnp.pi * (current_k * arithmetic + weight_k) / (
            arithmetic * (arithmetic + scale_ke)
        )
        candidate_moment = 0.5 * jnp.pi * (
            current_moment * arithmetic + weight_moment
        ) / (arithmetic * (arithmetic + scale_ke))
        candidate_pi = 0.5 * jnp.pi * (current_pi * arithmetic + weight_pi) / (
            arithmetic * (arithmetic + scale_pi)
        )
        newly = converged & ~done
        result_k = jnp.where(newly, candidate_k, result_k)
        result_moment = jnp.where(newly, candidate_moment, result_moment)
        result_pi = jnp.where(newly, candidate_pi, result_pi)
        done = done | converged
        modulus = 2.0 * jnp.sqrt(product)
        product = modulus * arithmetic
        return (
            current_k, weight_k, current_moment, weight_moment,
            current_pi, weight_pi, scale_ke, scale_pi, arithmetic, product,
            modulus, result_k, result_moment, result_pi, done, steps + 1,
        )

    def unresolved(state):
        return jnp.logical_not(jnp.all(state[-2])) & (state[-1] < _CEL_STEPS)

    *_, result_k, result_moment, result_pi, _done, _steps = jax.lax.while_loop(
        unresolved, duplicate, initial
    )
    return (
        jnp.where(valid_k, result_k, jnp.nan),
        jnp.where(valid_moment, result_moment, jnp.nan),
        jnp.where(valid_pi, result_pi, jnp.nan),
    )


@jax.jit
def quadratic_disc_flux(u1, u2, separation, radius_ratio) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Quadratic limb-darkened occultation of a star by an opaque disk.

    Evaluates the Mandel & Agol (2002) analytic light curve (ApJ 580, L171,
    DOI 10.1086/345520, Section 4 and Table 1) for the radiative law
    ``I(mu) = 1 - u1 (1 - mu) - u2 (1 - mu)^2`` with
    ``mu = sqrt(1 - r^2)``, ``gamma1 = u1`` and ``gamma2 = u2``.

    Parameters
    ----------
    u1, u2 : array_like
        Limb-darkening coefficients. They must be finite; ``u1 + u2 <= 1`` and
        ``u1, u2 >= 0`` are the caller's physical contract (it makes
        ``I(mu) >= 0``, hence ``Omega = 1 - u1/3 - u2/6 >= 2/3``). The
        coefficients are not clipped: outside that contract the algebraic
        continuation is returned and may be unphysical.
    separation : array_like
        Sky-projected center-to-center distance in stellar radii; its absolute
        value is used, as in the batman and jaxoplanet kernels.
    radius_ratio : array_like
        Occulting radius in stellar radii; values above one are the
        eclipsing-binary secondary case and are fully supported.

    Returns
    -------
    (delta_flux, valid) : tuple of arrays
        ``delta_flux = F - 1`` for the normalized flux ``F`` (negative during
        occultation), float64, and a boolean mask. ``valid`` is False and
        ``delta_flux`` NaN when any argument is non-finite,
        ``radius_ratio <= 0``, ``Omega == 0`` (no unocculted flux to
        normalize by, e.g. ``u1 = 3, u2 = 0``) or the evaluated flux is not
        finite; a NaN is never returned with ``valid`` True. The geometric
        no-overlap and complete-coverage results are *valid* exact zeros and
        exact minus ones, never NaN.

    Exact limits (returned by short circuit, not by the elliptic forms):
    ``separation >= 1 + radius_ratio`` gives exactly ``0.0``;
    ``radius_ratio >= 1`` and ``separation <= radius_ratio - 1`` gives exactly
    ``-1.0``. The boundary rows ``separation == 1 + radius_ratio`` and
    ``separation == |1 - radius_ratio|`` are finite and equal the one-sided
    limits: the outer one is the zero above; the inner one is ``lambda5`` for
    ``radius_ratio < 1`` (with the ``p -> 1`` limit ``-1.0``), and the exact
    full-coverage ``-1.0`` for ``radius_ratio >= 1``.

    Adopted relations
    -----------------
    ``F = 1 - [(1 - c2) lambda_e + c2 (lambda_d + (2/3) Theta(p - z))
    - c4 eta_d] / Omega`` with ``c2 = u1 + 2 u2``, ``c4 = -u2``,
    ``Theta`` the Heaviside step, ``z = |separation|``, ``p = radius_ratio``
    and ``Omega = 1 - u1/3 - u2/6`` (Section 4, immediately after the
    intensity law). Section 4 prints the denominator as ``(4 Omega)^{-1}`` with
    ``Omega = sum c_n/(n + 4)``; for the quadratic law that sum equals
    ``(1 - u1/3 - u2/6)/4``, so ``(4 Omega)^{-1}`` is ``1/Omega`` as written
    here, and the direct area integral in the tests reproduces this normalised
    form.

    ``lambda_e = [p^2 kappa0 + kappa1 - sqrt(4 z^2 - (1 + z^2 - p^2)^2)/2] / pi``
    with ``kappa0 = arccos[(p^2 + z^2 - 1)/(2 p z)]`` and
    ``kappa1 = arccos[(1 - p^2 + z^2)/(2 z)]`` (Equation 1).

    Table 1, with ``a = (z - p)^2``, ``b = (z + p)^2``, ``q = p^2 - z^2`` and
    ``Pi`` evaluated as ``cel(kc, 1 - n, 1, 1)``:

    - ``lambda1 = [((1 - b)(2b + a - 3) - 3 q (b - 2)) K(k)
      + 4 p z (z^2 + 7 p^2 - 4) E(k) - 3 (q/a) Pi((a - 1)/a, k)] /
      (9 pi sqrt(p z))`` with ``k^2 = (1 - a)/(b - a)`` (cases II and VIII).
    - ``lambda2 = 2 [ (1 - 5z^2 + p^2 + q^2) K(1/k)
      + (1 - a)(z^2 + 7p^2 - 4) E(1/k) - 3 (q/a) Pi((a - b)/a, 1/k)] /
      (9 pi sqrt(1 - a))`` (cases III and IX).
    - ``lambda3 = 1/3 + 16p (2p^2 - 1) E(m) / (9 pi)
      - (1 - 4p^2)(3 - 8p^2) K(m) / (9 pi p)`` with ``m = 1/(2p)`` (case VII).
    - ``lambda4 = 1/3 + 2 [4 (2p^2 - 1) E(m) + (1 - 4p^2) K(m)] / (9 pi)``
      with ``m = 2p`` (case V).
    - ``lambda5 = 2 arccos(1 - 2p) / (3 pi)
      - 4 sqrt(p (1 - p)) (3 + 2p - 8p^2) / (9 pi)`` (case IV).
    - ``lambda6 = -(2/3)(1 - p^2)^(3/2)`` (case X).
    - ``eta1 = [kappa1 + 2 eta2 kappa0
      - (1 + 5p^2 + z^2) sqrt((1 - a)(b - 1))/4] / (2 pi)`` (cases II, VII,
      VIII) and ``eta2 = p^2 (p^2 + 2 z^2)/2`` (cases III, IV, V, IX, X).

    Three readings of the retained text are stated because the printed rows are
    not self-consistent there. (i) ``lambda5`` is printed without the
    ``sqrt(p (1 - p))`` factor, which would give ``-4/(3 pi)`` at ``p -> 0``
    and contradict the case VI value ``1/3 - 4/(9 pi)`` at ``p = 1/2``; the
    factor is restored, which is the continuous limit of the case III/IV row
    and gives ``lambda5(1) = 2/3``, the ``p -> 1`` case X limit
    ``lambda6 + 2/3``. (ii) The modulus arguments printed as ``E(2k)`` in ``lambda4`` and
    ``E(1/(2k))`` in ``lambda3`` are read as the moduli ``2p`` and ``1/(2p)``:
    at ``z = p`` the printed ``k`` equals ``1/(2p)``, and only ``2p < 1`` for
    ``p < 1/2`` (respectively ``1/(2p) < 1`` for ``p > 1/2``) keeps the row
    real, which is exactly the case V / case VII domain; both rows then
    reproduce ``lambda2`` and ``lambda1`` at ``z = p`` term by term, including
    the ``0 * K(1)`` limit at ``p = 1/2`` that reproduces the case VI value.
    (iii) The ``Pi`` terms are evaluated as ``cel(kc, 1 - n, 1, 1)``; this is
    the mapping under which both ``z -> p`` limits of ``lambda1`` and
    ``lambda2`` differ from the case V/VII rows by exactly the ``2/3`` of the
    Heaviside term, i.e. under which the flux is continuous across ``z = p``.
    The case XI row ``(lambda, eta) = (1, 1)`` is not used: the exact ``-1.0``
    of full coverage comes from the short circuit, and the closed form itself
    reaches ``-1.0`` at that boundary with ``eta = 1/2``. Near contact the
    factorizations and full-coverage guard mirror the scalar reference in
    ``trex.models.transit_flux``.

    The tangent rows are evaluated in closed form rather than as the limiting
    elliptic expressions: at ``z = 1 - p`` with ``p < 1`` the sum
    ``lambda_d + (2/3) Theta`` equals ``lambda5`` for every ``p < 1`` (the
    table prints that row only for ``p < 1/2``, where the Heaviside term
    vanishes; the ``p > 1/2`` continuation is fixed by continuity at
    ``p = 1/2`` and ``p = 1``), and at ``z = p`` the sum equals ``lambda4``,
    the case VI constant or ``lambda3`` for ``p < 1/2``, ``p == 1/2`` and
    ``p > 1/2`` respectively, with ``eta2``, ``3/32`` or ``eta1``. The exact
    limits are also used within the scalar reference's 1e-14 contact guard
    because the generic formula is singular there after rounding.

    No custom JVP is registered: TREX has no gradient use for this kernel.
    """
    values = tuple(jnp.asarray(value) for value in (u1, u2, separation, radius_ratio))
    dtype = jnp.result_type(*values)
    if not jnp.issubdtype(dtype, jnp.floating):
        dtype = jnp.float64
    u1, u2, separation, radius_ratio = (
        jnp.asarray(value, dtype=dtype) for value in values)
    contact_tolerance = 1e-12 if dtype == jnp.float64 else 8.0 * float(jnp.finfo(dtype).eps)

    valid = (
        jnp.isfinite(u1) & jnp.isfinite(u2) & jnp.isfinite(separation)
        & jnp.isfinite(radius_ratio) & (radius_ratio > 0.0)
    )
    # Absolute separation, as in the batman and jaxoplanet kernels; the invalid
    # placeholders keep the unselected branch finite instead of propagating inf.
    z = jnp.abs(separation)
    p = jnp.where(valid, radius_ratio, 1.0)

    gap = z - p
    a, b, p2 = gap**2, (z + p)**2, p**2
    b_minus_one = (z - (1.0 - p)) * (z + p + 1.0)
    one_minus_a = ((p + 1.0) - z) * (z - (p - 1.0))
    q = -gap * (p + z)
    outside = z >= 1.0 + p
    # Match the scalar full-coverage limit at conjunction residue.
    complete = (p >= 1.0) & (z <= p - 1.0 + contact_tolerance)
    concentric = (z == 0.0) & (p < 1.0)

    # Factored contact distances retain the small gaps lost in 1 - a or b - 1.
    span = jnp.where(z * p > 0.0, 4.0 * z * p, 1.0)
    body_radius2 = jnp.where(a > 0.0, a, 1.0)
    one_minus_a_safe = jnp.where(one_minus_a > 0.0, one_minus_a, 1.0)
    limb = z > 1.0 - p
    kc2 = jnp.clip(jnp.where(limb, b_minus_one / span, -b_minus_one / one_minus_a_safe), 0.0, 1.0)
    kc = jnp.sqrt(kc2)
    k, moment, pi = _cel_k_moment_pi(
        kc,
        jnp.where(limb, 1.0, b) / body_radius2,
        jnp.where(limb, 0.0, kc2),
        jnp.where(limb, 0.0, 1.0),
    )
    gap_safe = jnp.where(gap != 0.0, gap, 1.0)
    # The scalar rearrangement cancels the divergent K and Pi terms analytically.
    lambda1 = one_minus_a * (
        b_minus_one * (2.0 * moment - k)
        + (3.0 * q - 2.0 * one_minus_a) * moment + 3.0 * (z + p) / gap_safe * pi
    ) / (9.0 * jnp.pi * jnp.sqrt(span / 4.0))
    lambda2 = 2.0 / (9.0 * jnp.pi * jnp.sqrt(one_minus_a_safe)) * (
        (1.0 - 5.0 * z**2 + p2 + q**2) * k
        + one_minus_a * (z**2 + 7.0 * p2 - 4.0) * moment
        - 3.0 * (q / body_radius2) * pi
    )

    # The finite contact formula avoids assigning a zero modulus to a CEL call.
    small = p < 0.5
    modulus = jnp.where(small, 2.0 * p, 0.5 / p)
    m = modulus**2
    tangent = cel(jnp.sqrt((1.0 - modulus) * (1.0 + modulus)), 1.0,
                  jnp.where(small, m - 3.0, 1.0 - 3.0 * m),
                  jnp.where(small, (1.0 - m) * (2.0 * m - 3.0), m - 1.0))
    lambda_tangent = jnp.where(p == 0.5, 1.0 / 3.0 - 4.0 / (9.0 * jnp.pi),
                               1.0 / 3.0 + jnp.where(small, 2.0, 4.0 * p) * tangent / (9.0 * jnp.pi))
    lambda5 = (
        2.0 / (3.0 * jnp.pi) * jnp.arccos(jnp.clip(1.0 - 2.0 * p, -1.0, 1.0))
        - 4.0 / (9.0 * jnp.pi) * jnp.sqrt(jnp.maximum(p * (1.0 - p), 0.0))
        * (3.0 + 2.0 * p - 8.0 * p2)
    )
    lambda_centre = -(2.0 / 3.0) * jnp.expm1(1.5 * jnp.log1p(-p2))
    lambda_sum = jnp.where(limb, lambda1, lambda2) + jnp.where(z < p, 2.0 / 3.0, 0.0)
    tangent_tolerance = 1e-14 if dtype == jnp.float64 else contact_tolerance * (1.0 + p + z)
    lambda_sum = jnp.where(jnp.abs(gap) < tangent_tolerance, lambda_tangent, lambda_sum)
    lambda_sum = jnp.where(concentric, lambda_centre, lambda_sum)
    lambda_sum = jnp.where(
        (p < 1.0) & (jnp.abs(z - (1.0 - p)) < tangent_tolerance), lambda5, lambda_sum)

    # atan2 retains the contact angle; the large-occultor series avoids subtracting O(p^3) terms.
    lens = jnp.sqrt(jnp.maximum(0.0, one_minus_a * b_minus_one))
    d0 = 2.0 * p2 - q - 1.0
    k0, k1 = jnp.arctan2(lens, d0), jnp.arctan2(lens, 1.0 - q)
    shape = 1.0 + 5.0 * p2 + z**2
    eta2 = 0.5 * p2 * (p2 + 2.0 * z**2)
    large = p >= 8.0
    x = lens / jnp.where(large, d0, 1.0)
    series = 0.0
    for n in range(9, 0, -1):
        series = (-1)**(n + 1) / (2 * n + 1) + x**2 * series
    remainder = d0 * x**3 * series
    area = jnp.where(large, k1 + ((1.0 + q) * k0 - remainder) / 2.0, p2 * k0 + k1 - lens / 2.0)
    radial = jnp.where(large, k1 + ((4.0 * p2 + 1.0 - q**2) * k0 - shape * remainder) / 4.0,
                       k1 + 2.0 * eta2 * k0 - shape * lens / 4.0)
    lambda_e = jnp.where(limb, area / jnp.pi, p2)
    eta_d = jnp.where(limb, radial / (2.0 * jnp.pi), eta2)

    c2 = u1 + 2.0 * u2
    c4 = -u2
    # Keep exact zero normalization when XLA contracts reciprocals with subtraction.
    omega = (6.0 - 2.0 * u1 - u2) / 6.0
    # Omega is the unocculted disc flux; Omega == 0 (e.g. u1 = 3, u2 = 0) has
    # no normalized flux at all, so it is invalid rather than a division by 0.
    valid = valid & (omega != 0.0)
    omega_safe = jnp.where(omega != 0.0, omega, 1.0)
    blocked = ((1.0 - c2) * lambda_e + jnp.where(c2 != 0.0, c2 * lambda_sum, 0.0) - c4 * eta_d) / omega_safe

    delta_flux = jnp.where(outside, 0.0, jnp.where(complete, -1.0, -blocked))
    # Final guard so no residual non-finite value is ever reported as valid.
    valid = valid & jnp.isfinite(delta_flux)
    return jnp.where(valid, delta_flux, jnp.nan), valid

