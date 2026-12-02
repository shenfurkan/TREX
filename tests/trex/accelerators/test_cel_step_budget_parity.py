"""The converging AGM may leave early; it may not move a production value.

``_cel_with_steps`` retains the first step whose relative gap meets
``_CEL_RELATIVE_GAP`` and now leaves once every lane has done so instead of
running the whole budget. The reference below is the retired fixed-budget
recurrence; its candidate subexpression is the one the early form retains.
A fixed-trip-count loop and a data-dependent one are not unrolled identically
by XLA, so an intermediate can be reassociated by an ulp; the elliptical
integral is therefore compared at a few-ulp bound, and the guarantee that
matters is asserted bit-for-bit one level up: every scenario log integrand is
unchanged (see the last test).
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("jax.numpy")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from tests.fixtures.synthetic_observations import (  # noqa: E402
    synthetic_trex_background_integrand_population,
    synthetic_trex_eb_integrand_case,
    synthetic_trex_tp_integrand_case,
)
from trex.accelerators._analytic_limb_dark import (  # noqa: E402
    _CEL_RELATIVE_GAP,
    _CEL_STEPS,
    _cel_with_steps,
)
from trex.accelerators._native_unit_batch import NativeUnitCubeBatch  # noqa: E402
from trex.evidence import nested_evidence as nested  # noqa: E402

# XLA's unroll decision is not part of the contract; the measured spread between
# the two loop forms is a few float64 ulps and never a branch or candidate change.
_ULP_TOLERANCE = 1.0e-14


@partial(jax.jit, static_argnames=("n_steps",))
def fixed_budget_cel(kc, p, a, b, n_steps: int):
    """The retired form: always execute ``n_steps`` AGM steps."""
    dtype = jnp.float64
    kc, p, a, b = (jnp.asarray(value, dtype=dtype) for value in (kc, p, a, b))
    valid = (
        jnp.isfinite(kc) & jnp.isfinite(p) & jnp.isfinite(a) & jnp.isfinite(b)
        & (kc > 0.0) & (kc <= 1.0) & (p > 0.0)
    )
    modulus = jnp.where(valid, kc, 1.0)
    scale = jnp.broadcast_to(jnp.sqrt(jnp.where(p > 0.0, p, 1.0)), modulus.shape)
    initial = (jnp.broadcast_to(a, modulus.shape), b / scale, scale, jnp.ones_like(modulus),
               modulus, modulus, jnp.full_like(modulus, jnp.nan), jnp.zeros_like(modulus, dtype=bool))

    def duplicate(_, state):
        current, weight, scale, arithmetic, product, modulus, result, done = state
        previous = current
        current = weight / scale + current
        ratio = product / scale
        weight = 2.0 * (previous * ratio + weight)
        scale = ratio + scale
        previous_mean = arithmetic
        arithmetic = modulus + arithmetic
        converged = jnp.abs(1.0 - modulus / previous_mean) <= _CEL_RELATIVE_GAP
        candidate = 0.5 * jnp.pi * (current * arithmetic + weight) / (
            arithmetic * (arithmetic + scale)
        )
        result = jnp.where(converged & ~done, candidate, result)
        done = done | converged
        modulus = 2.0 * jnp.sqrt(product)
        product = modulus * arithmetic
        return current, weight, scale, arithmetic, product, modulus, result, done

    *_, result, _done = jax.lax.fori_loop(0, n_steps, duplicate, initial)
    return jnp.where(valid, result, jnp.nan)


def _production_arguments(count=2048):
    """``(kc, p, a, b)`` in the domain ``quadratic_disc_flux`` constructs.

    ``cel`` receives ``p = 1`` for the ``K``/``E``/``Pi`` rows and
    ``(z + r)^2 / (z - r)^2 >= 1`` for the body row, so ``p >= 1`` is the
    production domain. The panel adds the complementary-modulus edges the AGM
    branches on plus non-finite and out-of-domain controls.
    """
    rng = np.random.default_rng(20261202)
    edge = np.array([1.0, np.nextafter(1.0, 0.0), 5e-324, 1e-300, 0.0, -1.0,
                     2.0, np.nan, np.inf, -np.inf, 0.5])
    kc = np.concatenate((rng.uniform(1e-12, 1.0, count), edge))
    p = np.concatenate((np.exp(rng.uniform(0.0, 6.0, count)), np.full(edge.size, 1.0)))
    a = np.concatenate((rng.uniform(-4.0, 4.0, count), np.full(edge.size, 1.0)))
    b = np.concatenate((rng.uniform(-4.0, 4.0, count), np.full(edge.size, 1.0)))
    p[-1], a[-1], b[-1] = 0.5, 0.0, 1.0
    return kc, p, a, b


def test_production_domain_cel_matches_the_fixed_step_reference():
    kc, p, a, b = _production_arguments()
    actual = np.asarray(_cel_with_steps(kc, p, a, b, _CEL_STEPS))
    expected = np.asarray(fixed_budget_cel(kc, p, a, b, _CEL_STEPS))
    np.testing.assert_array_equal(
        np.isnan(actual), np.isnan(expected),
        err_msg="early-exit AGM changed which production inputs report non-convergence")
    finite = np.isfinite(expected)
    assert finite.any(), "the panel must exercise convergent arguments"
    np.testing.assert_allclose(
        actual[finite], expected[finite], rtol=_ULP_TOLERANCE, atol=0.0,
        err_msg="early-exit AGM moved a retained elliptic value in the production domain",
    )


def test_public_cel_domain_matches_the_fixed_step_reference():
    """``p < 1`` has no production caller; it must still agree to a few ulps."""
    rng = np.random.default_rng(11)
    kc = np.concatenate((rng.uniform(1e-12, 1.0, 512), np.array([1.0, 5e-324, 1e-12])))
    p = np.concatenate((rng.uniform(1e-6, 1.0, 512), np.array([1.0, 1.0, 1.0])))
    a = np.concatenate((rng.uniform(-2.0, 2.0, 512), np.array([1.0, 1.0, 1.0])))
    b = np.concatenate((rng.uniform(-2.0, 2.0, 512), np.array([1.0, 1.0, 1.0])))
    actual = np.asarray(_cel_with_steps(kc, p, a, b, _CEL_STEPS))
    expected = np.asarray(fixed_budget_cel(kc, p, a, b, _CEL_STEPS))
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    finite = np.isfinite(expected)
    assert finite.any()
    np.testing.assert_allclose(
        actual[finite], expected[finite], rtol=_ULP_TOLERANCE, atol=1.0e-15,
        err_msg="early-exit AGM moved a public-domain elliptic value by more than a few ulps",
    )


def _scenarios():
    background = nested.background_star_population(
        synthetic_trex_background_integrand_population(), simulated_area_sq_deg=1.0,
        target_tess_mag=10.0, resolution_limit_arcsec=1.0)
    return {
        "TP": nested._TransitingPlanetIntegrand(
            **synthetic_trex_tp_integrand_case(), host_mass=1.0, host_radius=1.0,
            bin_integration_days=0.0, nsamples=3, use_flat_priors=False,
            population=None, n_dimensions=4),
        "EB": nested._EclipsingPairIntegrand(
            **synthetic_trex_eb_integrand_case(2.0), host_mass=1.0, host_radius=1.0,
            bin_integration_days=0.0, nsamples=3, population=None, n_dimensions=4,
            target_feh=0.0),
        "DTP": nested._TransitingPlanetIntegrand(
            **synthetic_trex_tp_integrand_case(), host_mass=1.0, host_radius=1.0,
            bin_integration_days=0.0, nsamples=3, use_flat_priors=False,
            population=background, n_dimensions=4 + background.n_dimensions),
    }


def _evaluate(reference, points):
    return np.asarray(NativeUnitCubeBatch(reference, points)(slice(None)), dtype=float)


@pytest.mark.parametrize("scenario", ("TP", "EB", "DTP"))
def test_scenario_log_integrand_is_bit_identical_with_the_retired_agm(monkeypatch, scenario):
    """Every production family keeps the exact log density it had before the change."""
    reference = _scenarios()[scenario]
    rng = np.random.default_rng(20261202)
    points = np.concatenate((rng.uniform(size=(48, reference.n_dimensions)),
                             np.full((3, reference.n_dimensions), 0.5)))
    if scenario == "EB":
        # Reach the twin mass-ratio branch and both eccentricity tails.
        points[16:32, 0] = 0.9 + 0.1 * points[16:32, 0]
        points[32:48, 1] = 0.9 + 0.1 * points[32:48, 1]
    jax.clear_caches()
    try:
        actual = _evaluate(reference, points)

        def retired(kc, p, a, b, n_steps):
            return fixed_budget_cel(kc, p, a, b, n_steps)

        import trex.accelerators._analytic_limb_dark as module

        monkeypatch.setattr(module, "_cel_with_steps", retired)
        jax.clear_caches()
        expected = _evaluate(reference, points)
    finally:
        monkeypatch.undo()
        jax.clear_caches()
    supported = np.isfinite(expected)
    assert supported.any(), f"the {scenario} panel must include supported points"
    np.testing.assert_array_equal(
        np.isnan(actual), np.isnan(expected),
        err_msg=f"{scenario}: numerical-failure pattern changed with the AGM loop form")
    np.testing.assert_array_equal(
        np.isneginf(actual), np.isneginf(expected),
        err_msg=f"{scenario}: structural-zero pattern changed with the AGM loop form")
    np.testing.assert_array_equal(
        actual[supported], expected[supported],
        err_msg=f"{scenario}: log integrand changed with the AGM loop form")
