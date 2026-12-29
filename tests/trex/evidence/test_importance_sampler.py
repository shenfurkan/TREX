"""Defensive importance proposal families, execution backends and recovery."""

import itertools
import math
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import stats
from scipy.special import ndtr, ndtri

from trex.accelerators import _jax_devices, _jax_models as models
from trex.evidence import evidence_escalation as escalation
from trex.evidence import mc_importance as stage
from trex.evidence import nested_controls as controls
from trex.evidence import nested_evidence as nested
from trex.evidence import nested_routes
from trex.evidence import nested_importance as importance
from trex.evidence import importance_proposal
from trex.evidence.mc_scenario import MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE


def _refine_gaussian(posterior, seed):
    # Each face is ten standard deviations from the centre, so log Z is zero to 1e-20.
    def log_likelihood(point):
        z = (point - 0.5) / 0.05
        return float(-0.5 * np.sum(z**2) - z.size * math.log(0.05 * math.sqrt(2.0 * math.pi)))

    weights = np.full(len(posterior), 1.0 / len(posterior))
    return nested._run_importance_sampler(
        _identity_transform, log_likelihood, [(posterior, weights)],
        n_dimensions=3, random_seed=seed, n_jobs=1, n_draws=20_000,
    )


def test_importance_refinement_errors_cover_independent_seed_scatter():
    posterior = np.random.default_rng(20261013).normal(0.5, 0.05, size=(4000, 3))
    results = [_refine_gaussian(posterior, seed) for seed in range(8)]
    errors = np.array([result.log_evidence_error for result in results])
    values = np.array([result.log_evidence for result in results])
    assert np.all(errors < 0.02)
    assert np.all(np.abs(values) <= 4.0 * errors)
    assert 0.5 <= np.std(values, ddof=1) / np.mean(errors) <= 2.0
    assert all(result.n_draws == 20_000 for result in results)
    assert all(result.effective_sample_size >= MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE for result in results)


def test_importance_refinement_detects_a_proposal_missing_the_posterior():
    posterior = np.random.default_rng(3).normal(0.1, 0.02, size=(2000, 3))
    result = _refine_gaussian(posterior, seed=1)
    assert result.effective_sample_size < MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE


def _gaussian_scenario(mode, width):
    """A 2-D unit-cube native callback carrying the same normal density as the scalar reference."""
    class Gaussian:
        n_dimensions = 2
        time = np.zeros(9)
        nsamples = 1

        def jax_unit_integrand(self, *, device):
            from trex.evidence._jax_unit_integrand import UnitIntegrandEvaluation

            jnp = models.jnp
            centre = jnp.asarray(mode, dtype=jnp.float64)
            scale = jnp.asarray(width, dtype=jnp.float64)
            normalizer = jnp.asarray(-np.log(2.0*np.pi*width**2), dtype=jnp.float64)

            class Native:
                def evaluate(self, point):
                    value = -0.5*jnp.sum(((point-centre)/scale)**2) + normalizer
                    return UnitIntegrandEvaluation(value, jnp.isfinite(value))

            return Native()

    return Gaussian()


@pytest.mark.skipif(not models.HAS_JAX_TREX, reason="JAX is unavailable")
def test_cpu_native_stage_batches_the_same_float64_estimator(monkeypatch):
    """No accelerator: the scenario callback runs batched on the CPU device.

    The scalar and native backends execute the same estimator on the same
    proposal draws, so each scenario's evidence must agree far inside the
    0.1-nat integration bar and the record must name the CPU backend.
    """
    mode, width = np.array([0.31, 0.72]), 0.02

    def log_likelihood(point):
        return float(-0.5*np.sum(((point-mode)/width)**2) - np.log(2.0*np.pi*width**2))

    rng = np.random.default_rng(21)
    pilot = rng.normal(mode, width, (controls._IMPORTANCE_CENTRES, 2))
    posteriors = [(pilot, np.full(controls._IMPORTANCE_CENTRES, 1.0/controls._IMPORTANCE_CENTRES))]
    monkeypatch.setattr(controls, "_IMPORTANCE_ADAPTATION_DRAWS", 5_000)
    monkeypatch.setattr(controls, "_IMPORTANCE_ADAPTATION_ROUNDS", 2)
    token = stage.native_stage.set(("test-stage", "identity", stage.stage_controls()))
    try:
        scalar = nested._run_importance_sampler(
            lambda point: point, log_likelihood, posteriors,
            n_dimensions=2, random_seed=3, n_jobs=1, n_draws=4_000)
        native = nested._run_importance_sampler(
            lambda point: point, log_likelihood, posteriors,
            n_dimensions=2, random_seed=3, n_jobs=1, n_draws=4_000,
            cpu_native_integrand=_gaussian_scenario(mode, width))
    finally:
        stage.native_stage.reset(token)
    assert scalar.execution_provenance["backend"] == "scalar-cpu"
    assert native.execution_provenance["backend"] == "jax-native-cpu"
    assert native.log_evidence == pytest.approx(0.0, abs=0.05)
    assert native.log_evidence == pytest.approx(scalar.log_evidence, abs=1e-6)
    assert native.effective_sample_size == pytest.approx(scalar.effective_sample_size, rel=1e-9)
    assert native.n_likelihood_calls == scalar.n_likelihood_calls
    # The native pipeline reports its observed depth; the host-only arm reports
    # exactly one block of host and no device pipeline.
    native_provenance = native.execution_provenance
    assert native_provenance["proposal"] == "kernel-mixture"
    assert native_provenance["likelihood_seconds"] > 0.0
    assert native_provenance["proposal_density_seconds"] >= 0.0
    assert native_provenance["blocks_in_flight_max"] >= 1
    assert 1.0 <= native_provenance["blocks_in_flight_mean"] <= native_provenance["blocks_in_flight_max"]
    assert native_provenance["blocks_capacity_max"] >= native_provenance["blocks_in_flight_max"]
    assert 0.0 < native_provenance["blocks_in_flight_utilization_mean"] <= 1.0
    assert native_provenance["block_pipeline_waves"] >= 1
    assert native_provenance["proposal_density_points"] >= native_provenance["estimation_likelihood_calls"]
    assert native_provenance["proposal_density_centre_terms"] >= native_provenance["proposal_density_points"]
    scalar_provenance = scalar.execution_provenance
    assert scalar_provenance["proposal"] == "kernel-mixture"
    assert scalar_provenance["blocks_in_flight_max"] is None
    assert scalar_provenance["blocks_in_flight_mean"] is None
    assert scalar_provenance["blocks_capacity_max"] is None
    assert scalar_provenance["blocks_in_flight_utilization_mean"] is None


def test_scenarios_without_a_native_callback_keep_the_scalar_stage(monkeypatch):
    class ScalarOnly:
        baseline_likelihood = object()

    class Native:
        baseline_likelihood = object()

        def jax_unit_integrand(self, *, device):
            raise AssertionError("capability selection must not execute the callback")

    monkeypatch.setattr(models, "HAS_JAX_TREX", True)
    assert nested_routes._cpu_refinement_integrand(ScalarOnly()) is None
    assert nested_routes._native_refinement_integrand(ScalarOnly()) is None
    candidate = Native()
    assert nested_routes._cpu_refinement_integrand(candidate) is candidate
    monkeypatch.setattr(models, "HAS_JAX_TREX", False)
    assert nested_routes._cpu_refinement_integrand(candidate) is None


@pytest.mark.skipif(not models.HAS_JAX_TREX, reason="JAX is unavailable")
def test_a_paused_stage_cannot_resume_across_integrand_backends(monkeypatch, tmp_path):
    """Scalar and native log-likelihood values are one estimate; never mix them on resume."""
    mode, width = np.array([0.31, 0.72]), 0.02

    def log_likelihood(point):
        return float(-0.5*np.sum(((point-mode)/width)**2) - np.log(2.0*np.pi*width**2))

    rng = np.random.default_rng(21)
    pilot = rng.normal(mode, width, (controls._IMPORTANCE_CENTRES, 2))
    posteriors = [(pilot, np.full(controls._IMPORTANCE_CENTRES, 1.0/controls._IMPORTANCE_CENTRES))]
    monkeypatch.setattr(controls, "_IMPORTANCE_ADAPTATION_DRAWS", 2_000)
    monkeypatch.setattr(controls, "_IMPORTANCE_ADAPTATION_ROUNDS", 1)
    captured = []
    monkeypatch.setattr(importance, "_checkpoint_identity", lambda value: captured.append(value) or "identity")
    token = stage.native_stage.set(("test-stage", "identity", stage.stage_controls()))
    try:
        for integrand in (None, _gaussian_scenario(mode, width)):
            with pytest.raises(nested.NestedCheckpointPaused):
                with nested.nested_checkpoint(tmp_path / "pending", deadline=0.0):
                    nested._run_importance_sampler(
                        lambda point: point, log_likelihood, posteriors,
                        n_dimensions=2, random_seed=3, n_jobs=1, n_draws=4_000,
                        cpu_native_integrand=integrand)
    finally:
        stage.native_stage.reset(token)
    assert captured[0][-1] == "scalar-cpu" and captured[1][-1] == "jax-native"


def _identity_transform(point):
    return point


def _checkpoint_gaussian(point):
    return float(-0.5*np.sum(((point - np.array([0.31, 0.72]))/0.02)**2) - np.log(2*np.pi*0.02**2))


@pytest.mark.parametrize("seed", [3, 7, 11])
def test_scalar_only_scenario_runs_the_real_refinement_when_jax_is_installed(monkeypatch, seed):
    class ScalarOnly:
        n_dimensions = 2
        time = np.zeros(9)
        nsamples = 1
        prior_transform = staticmethod(_identity_transform)
        log_likelihood = staticmethod(_checkpoint_gaussian)

    monkeypatch.setattr(models, "HAS_JAX_TREX", True)
    monkeypatch.setattr(_jax_devices, "_usable_jax_devices", lambda: [object()])
    monkeypatch.setattr(importance, "_IMPORTANCE_CENTRES", 32)
    monkeypatch.setattr(importance_proposal, "_IMPORTANCE_CENTRES", 32)
    monkeypatch.setattr(controls, "_IMPORTANCE_ADAPTATION_DRAWS", 2048)
    monkeypatch.setattr(controls, "_IMPORTANCE_ADAPTATION_ROUNDS", 1)
    sampler = nested._run_importance_sampler
    monkeypatch.setattr(nested_routes, "_run_importance_sampler",
                        lambda *args, **kwargs: sampler(*args, n_draws=4096, **kwargs))
    pilot = np.random.default_rng(21).normal([.31, .72], .02, (128, 2))
    posteriors = [(pilot, np.full(128, 1/128))]
    token = stage.native_stage.set(("test-stage", "identity", stage.stage_controls()))
    try:
        result = nested._integrate(ScalarOnly(), SimpleNamespace(random_seed=seed, n_jobs=1), "synthetic", 2, posteriors)
    finally:
        stage.native_stage.reset(token)
    # A narrow, normalized Gaussian has negligible mass outside the unit cube.
    assert result.log_evidence == pytest.approx(0., abs=.1)
    assert result.execution_provenance["backend"] == "scalar-cpu"


@pytest.mark.skipif(not models.HAS_JAX_TREX, reason="JAX is unavailable")
@pytest.mark.parametrize("stage_active", [False, True], ids=["nested-posterior", "mc-pilot"])
@pytest.mark.parametrize("first_native", [False, True], ids=["scalar-first", "native-first"])
def test_partial_importance_resume_refuses_another_integrand_model(monkeypatch, tmp_path, stage_active, first_native):
    """Real retained values may resume on the same model, never a different one."""
    from trex.accelerators import _native_unit_batch

    monkeypatch.setattr(importance, "_IMPORTANCE_CENTRES", 32)
    monkeypatch.setattr(importance_proposal, "_IMPORTANCE_CENTRES", 32)
    monkeypatch.setattr(importance, "_IMPORTANCE_EVALUATION_CHUNK", 8)
    monkeypatch.setattr(controls, "_IMPORTANCE_ADAPTATION_ROUNDS", 0)
    monkeypatch.setattr(_native_unit_batch, "evaluation_block", lambda count, _size: min(count, 8))
    rng = np.random.default_rng(21)
    pilot = rng.normal([0.31, 0.72], 0.02, (64, 2))
    posteriors = [(pilot, np.full(64, 1/64))]
    native = _gaussian_scenario(np.array([0.31, 0.72]), 0.02)
    token = stage.native_stage.set(("test-stage", "identity", stage.stage_controls()) if stage_active else None)

    def run(use_native):
        return nested._run_importance_sampler(
            _identity_transform, _checkpoint_gaussian, posteriors,
            n_dimensions=2, random_seed=3, n_jobs=1, n_draws=128,
            cpu_native_integrand=native if use_native else None,
        )

    try:
        reference = run(first_native)
        ticks = iter([0.0, 0.0, 0.0, 2.0])
        monkeypatch.setattr(importance, "_monotonic", lambda: next(ticks, 2.0))
        prefix = tmp_path / "pending"
        with pytest.raises(nested.NestedCheckpointPaused):
            with nested.nested_checkpoint(prefix, deadline=1.0):
                run(first_native)
        import json

        cursor = json.loads(
            (prefix.with_suffix(".importance-blocks") / "cursor.json").read_text(encoding="utf-8"))
        assert 0 < cursor["count"] < 128
        assert sum(block["count"] for block in cursor["blocks"]) == cursor["count"]
        monkeypatch.setattr(importance, "_monotonic", lambda: 0.0)
        with pytest.raises(ValueError, match="importance checkpoint inputs do not match"):
            with nested.nested_checkpoint(prefix, deadline=1.0):
                run(not first_native)
        if first_native:
            with monkeypatch.context() as revised, pytest.raises(ValueError, match="importance checkpoint inputs do not match"):
                revised.setattr(importance, "_NATIVE_UNIT_LIKELIHOOD_VERSION", "different-quadratic-kernel")
                with nested.nested_checkpoint(prefix, deadline=1.0):
                    run(first_native)
        with nested.nested_checkpoint(prefix, deadline=1.0):
            resumed = run(first_native)
        assert resumed.log_evidence == pytest.approx(reference.log_evidence, abs=1e-12)
        assert resumed.effective_sample_size == pytest.approx(reference.effective_sample_size, abs=1e-10)
        assert resumed.n_likelihood_calls == reference.n_likelihood_calls
    finally:
        stage.native_stage.reset(token)


def test_probit_gaussian_draws_fill_the_cube_and_its_density_normalizes():
    """Complete support and the exact Jacobian: the defensive mixture integrates to one."""
    rng = np.random.default_rng(41)
    samples = rng.beta(2.0, 5.0, (50_000, 1))
    mixture = importance_proposal._probit_mixture(samples, np.full(50_000, 1.0/50_000))
    draws, inside = importance_proposal._probit_draws(mixture, np.random.default_rng(42), 20_000, 1)
    assert inside.size == 20_000 and np.all((draws > 0.0) & (draws < 1.0))
    # Integrate in probit coordinates: x = Phi(z), dx = phi(z) dz. A uniform-x
    # grid under-resolves the integrable growth of the Gaussian near x = 1;
    # the change of variables is exact and avoids that quadrature artefact.
    z = np.linspace(-7.5, 7.5, 15_001)
    density = np.exp(importance_proposal._probit_log_density(mixture, ndtr(z)[:, None]))
    weight = np.exp(-0.5*z**2)/math.sqrt(2.0*math.pi)
    # The defensive mixture is 0.1 * prior + 0.9 * Gaussian and must normalize.
    # This trapezoid is an independent numerical oracle (it never reuses the
    # fit's log_norm); dz = 1e-3 and ndtri(ndtr(z)) rounding keep the error
    # below the declared 5e-4 bound.
    assert np.trapezoid(density*weight, z) == pytest.approx(1.0, abs=5e-4)


def test_probit_fit_refuses_weighted_boundary_samples():
    with pytest.raises(ValueError, match="strictly inside"):
        importance_proposal._probit_mixture(np.array([[0.0], [0.5], [1.0]]), np.full(3, 1.0/3.0))
    # A zero-weight boundary sample cannot influence the fit.
    mixture = importance_proposal._probit_mixture(np.array([[0.0], [0.5], [1.0]]), np.array([0.0, 1.0, 0.0]))
    np.testing.assert_allclose(mixture["mean"], [0.0], atol=1e-15)


@pytest.mark.parametrize("z,prior_draw,outcome", [
    ([-10., -1., 0., 1.], .5, [0, 1, 2, 3]),
    # ndtr rounds these onto the float64 cube boundary: a zero contribution
    # that keeps its slot in n_draws, exactly like a kernel draw outside it.
    ([8.3, 0.], .5, [1]),
    ([-40.], .5, []),
    ([np.nan], .5, "raises"),
    ([np.inf], .5, "raises"),
    ([], 0., []),
    ([], 1., []),
    ([], np.nan, []),
])
def test_probit_draws_neither_clip_nor_redraw(z, prior_draw, outcome):
    # -10 remains representable under ndtr but the old +/-8.2 clip moved it.
    gaussian = bool(z)
    count = len(z) if gaussian else 1
    randoms = iter((np.full(count, float(gaussian)), np.full((count, 1), prior_draw)))
    normals = iter((np.asarray(z).reshape((-1, 1)),))
    rng = SimpleNamespace(random=lambda shape: next(randoms),
                          standard_normal=lambda shape: next(normals).reshape(shape))
    mixture = {"mean": np.zeros(1), "chol": np.eye(1)}
    if outcome == "raises":
        with pytest.raises(ArithmeticError, match="nonfinite Gaussian coordinate"):
            importance_proposal._probit_draws(mixture, rng, count, 1)
    else:
        draws, inside = importance_proposal._probit_draws(mixture, rng, count, 1)
        assert draws.shape == (count, 1)
        if gaussian:
            np.testing.assert_array_equal(draws[:, 0], ndtr(z))
        np.testing.assert_array_equal(inside, np.asarray(outcome, dtype=int))
    assert next(randoms, None) is None and next(normals, None) is None


def test_single_weight_probit_fit_stays_proper():
    mixture = importance_proposal._probit_mixture(np.array([[0.25], [0.7]]), np.array([1.0, 0.0]))
    # One atom has zero covariance plus the documented 1e-10 ridge.
    np.testing.assert_allclose(mixture["chol"], [[1e-5]], rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(mixture["mean"], [ndtri(0.25)], atol=1e-14)
    points = np.linspace(np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0), 101)[:, None]
    assert np.all(np.isfinite(importance_proposal._probit_log_density(mixture, points)))


def test_probit_adaptation_refits_a_normalized_tempered_sample(monkeypatch):
    rng = np.random.default_rng(71)
    points = rng.random((20_000, 1))
    log_weights = -0.5*((points[:, 0] - 0.3)/0.05)**2
    weights = np.exp(log_weights - log_weights.max())
    weights /= weights.sum()
    monkeypatch.setattr(controls, "_IMPORTANCE_ADAPTATION_DRAWS", 4_000)
    monkeypatch.setattr(controls, "_IMPORTANCE_ADAPTATION_ROUNDS", 1)
    timings = {"proposal_density_seconds": 0.0, "likelihood_seconds": 0.0}
    samples, adapted, passes = importance._adapt_proposal(
        points, weights, lambda x: -0.5*((x[:, 0] - 0.3)/0.05)**2, rng,
        timings=timings, proposal="probit-gaussian",
    )
    assert len(passes) == 1 and passes[0]["likelihood_calls"] == 4_000
    assert passes[0]["exponent"] is not None and 0.0 <= passes[0]["exponent"] <= 1.0
    assert adapted.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.all((samples > 0.0) & (samples < 1.0))
    # Tempered draws stay on the synthetic mode; 0.02 is five posterior widths,
    # far above the weighted-mean Monte Carlo error of this pass.
    assert np.average(samples, axis=0, weights=adapted) == pytest.approx(0.3, abs=0.02)
    assert set(timings) == {"proposal_density_seconds", "likelihood_seconds"}
    assert timings["proposal_density_seconds"] > 0.0 and timings["likelihood_seconds"] > 0.0


def test_both_proposal_families_recover_a_known_one_dimensional_evidence():
    rate = 3.0
    truth = math.log(1.0 - math.exp(-rate))
    rng = np.random.default_rng(51)
    # Exact unit-cube posterior draws: F(x) = (1 - exp(-rate x)) / (1 - exp(-rate)).
    pilot = -np.log1p(-rng.random(4_000)*(1.0 - math.exp(-rate)))/rate
    posteriors = [(pilot[:, None], np.full(pilot.size, 1.0/pilot.size))]

    def log_likelihood(point):
        return math.log(rate) - rate*point[0]

    results = {
        name: nested._run_importance_sampler(
            lambda point: point, log_likelihood, posteriors, n_dimensions=1,
            random_seed=17, n_jobs=1, n_draws=40_000, proposal=name)
        for name in ("kernel-mixture", "probit-gaussian")
    }
    for result in results.values():
        # Four reported standard errors plus 0.01 nat: the reported error is the
        # sample error of the importance weights, 4 sigma is the predeclared
        # Monte Carlo bound, and the floor covers the analytic value's rounding.
        assert abs(result.log_evidence - truth) <= 4.0*result.log_evidence_error + 0.01
    assert results["kernel-mixture"].n_centres == controls._IMPORTANCE_CENTRES
    assert results["probit-gaussian"].n_centres == 1
    assert results["kernel-mixture"].execution_provenance["proposal"] == "kernel-mixture"
    assert results["probit-gaussian"].execution_provenance["proposal"] == "probit-gaussian"


def test_both_proposal_families_recover_a_known_correlated_rectangle_evidence():
    mode, sd, correlation, amplitude = np.array([0.35, 0.62]), np.array([0.06, 0.10]), 0.75, 0.2
    covariance = np.array([[sd[0]**2, correlation*sd[0]*sd[1]],
                           [correlation*sd[0]*sd[1], sd[1]**2]])
    # scipy's Genz rectangle probability carries a default 1e-5 absolute
    # tolerance; the 0.01-nat floor below is three orders of magnitude larger.
    rectangle = float(stats.multivariate_normal(mean=mode, cov=covariance).cdf(
        np.ones(2), lower_limit=np.zeros(2)))
    truth = math.log(amplitude*rectangle)
    inverse = np.linalg.inv(covariance)
    normalizer = -math.log(2.0*math.pi) - 0.5*math.log(np.linalg.det(covariance))

    def log_likelihood(point):
        delta = point - mode
        return math.log(amplitude) + normalizer - 0.5*delta @ inverse @ delta

    rng = np.random.default_rng(52)
    proposed = rng.multivariate_normal(mode, covariance, 8_000)
    pilot = proposed[np.all((proposed > 0.0) & (proposed < 1.0), axis=1)]
    posteriors = [(pilot, np.full(len(pilot), 1.0/len(pilot)))]
    results = {
        name: nested._run_importance_sampler(
            lambda point: point, log_likelihood, posteriors, n_dimensions=2,
            random_seed=18, n_jobs=1, n_draws=20_000, proposal=name)
        for name in ("kernel-mixture", "probit-gaussian")
    }
    for result in results.values():
        assert math.isfinite(result.log_evidence)
        assert abs(result.log_evidence - truth) <= 4.0*result.log_evidence_error + 0.01


def test_single_probit_gaussian_is_only_a_limitation_on_a_bimodal_target():
    """Limitation control, not validation: one Gaussian cannot represent two modes."""
    modes, width, n = np.array([0.25, 0.75]), 0.01, 20_000
    rng = np.random.default_rng(61)
    pilot = np.where(rng.integers(0, 2, n) == 0,
                     rng.normal(modes[0], width, n), rng.normal(modes[1], width, n))
    posteriors = [(pilot[:, None], np.full(n, 1.0/n))]
    normalizer = math.log(width*math.sqrt(2.0*math.pi)*2.0)

    def log_likelihood(point):
        # Two equal normalized modes fully inside the cube: ln Z is zero.
        return float(np.logaddexp.reduce(-0.5*((modes - point[0])/width)**2) - normalizer)

    result = nested._run_importance_sampler(
        lambda point: point, log_likelihood, posteriors, n_dimensions=1,
        random_seed=19, n_jobs=1, n_draws=40_000, proposal="probit-gaussian")
    # The defensive 0.1 prior component bounds the weights, so a misspecified
    # single Gaussian stays unbiased with a larger variance. 0.1 nats is loose.
    assert math.isfinite(result.log_evidence)
    assert abs(result.log_evidence) <= 0.1
    assert 0.0 < result.maximum_weight_share <= 1.0
    assert 0.0 < result.effective_sample_size <= result.n_draws
    mixture = importance_proposal._probit_mixture(pilot[:, None], posteriors[0][1])
    draws, inside = importance_proposal._probit_draws(mixture, np.random.default_rng(62), 20_000, 1)
    assert inside.size == 20_000 and np.all((draws > 0.0) & (draws < 1.0))


def test_non_default_proposal_changes_the_checkpoint_identity_only(monkeypatch, tmp_path):
    captured = []
    monkeypatch.setattr(importance, "_checkpoint_identity", lambda value: captured.append(value) or "identity")
    posteriors = [(np.linspace(0.2, 0.8, 16)[:, None], np.full(16, 1.0/16))]

    def attempt(**kwargs):
        with pytest.raises(nested.NestedCheckpointPaused):
            with nested.nested_checkpoint(tmp_path / "pending", deadline=0.0):
                nested._run_importance_sampler(
                    lambda point: point, lambda point: 0.0, posteriors,
                    n_dimensions=1, random_seed=2, n_jobs=1, n_draws=16, **kwargs)

    attempt()
    attempt(proposal="probit-gaussian")
    assert captured[0][-1] == "scalar-cpu"
    assert captured[1][-3:] == ("scalar-cpu", "probit-gaussian", "unclipped-ndtr-v1")
    assert len(captured[1]) == len(captured[0]) + 2


def test_unknown_proposal_family_is_refused_before_any_draw():
    with pytest.raises(ValueError, match="proposal must be one of"):
        nested._run_importance_sampler(
            lambda point: point, lambda point: 0.0, [],
            n_dimensions=1, random_seed=1, n_jobs=1, n_draws=8, proposal="kde")
    with pytest.raises(ValueError, match="proposal must be one of"):
        importance._adapt_proposal(
            np.full((4, 1), 0.5), np.full(4, 0.25), None, np.random.default_rng(1),
            timings={}, proposal="kde")


def test_importance_provenance_times_the_two_host_phases_without_changing_lnz(monkeypatch):
    """Counters observe the same calls: two different clock readings give bitwise equal evidence."""
    rate = 3.0
    truth = math.log(1.0 - math.exp(-rate))
    rng = np.random.default_rng(53)
    pilot = -np.log1p(-rng.random(2_000)*(1.0 - math.exp(-rate)))/rate
    posteriors = [(pilot[:, None], np.full(pilot.size, 1.0/pilot.size))]

    def log_likelihood(point):
        return math.log(rate) - rate*point[0]

    monkeypatch.setattr(importance, "_IMPORTANCE_CENTRES", 64)
    monkeypatch.setattr(importance_proposal, "_IMPORTANCE_CENTRES", 64)
    monkeypatch.setattr(controls, "_IMPORTANCE_ADAPTATION_DRAWS", 2_000)
    monkeypatch.setattr(controls, "_IMPORTANCE_ADAPTATION_ROUNDS", 1)

    def run():
        return nested._run_importance_sampler(
            lambda point: point, log_likelihood, posteriors, n_dimensions=1,
            random_seed=17, n_jobs=1, n_draws=20_000)

    ticks = itertools.count(0.0, 0.125)
    monkeypatch.setattr(importance, "_perf_counter", lambda: next(ticks))
    monkeypatch.setattr(importance_proposal, "_perf_counter", lambda: next(ticks))
    measured = run()
    monkeypatch.setattr(importance, "_perf_counter", lambda: 0.0)
    monkeypatch.setattr(importance_proposal, "_perf_counter", lambda: 0.0)
    frozen = run()
    # The clock lives only in the counters; every draw, weight and reduction is identical.
    assert measured.log_evidence == frozen.log_evidence
    assert measured.effective_sample_size == frozen.effective_sample_size
    assert measured.log_evidence == pytest.approx(truth, abs=0.1)
    provenance = measured.execution_provenance
    assert provenance["likelihood_seconds"] > 0.0
    assert provenance["proposal_density_seconds"] > 0.0
    assert provenance["proposal"] == "kernel-mixture"
    # A host-only run has no native pipeline; missing is reported, never a fake depth of one.
    assert provenance["blocks_in_flight_max"] is None
    assert provenance["blocks_in_flight_mean"] is None
    assert frozen.execution_provenance["likelihood_seconds"] == 0.0
    assert frozen.execution_provenance["proposal_density_seconds"] == 0.0


_MIXTURE_CENTRES = np.array([0.3, 0.7])
_MIXTURE_SIGMA = 0.03


def _mixture_pilot(trapped, n=2_000, seed=82):
    """Pilot posterior: the known target mixture, or only its first mode when trapped."""
    rng = np.random.default_rng(seed)
    picks = np.zeros(n, dtype=int) if trapped else rng.integers(0, 2, n)
    x = rng.normal(_MIXTURE_CENTRES[picks], _MIXTURE_SIGMA)[:, None]
    return [(x, np.full(n, 1.0/n))]


def _mixture_log_evidence():
    """Exact ln Z of two equal normalized Gaussians wholly inside the unit cube."""
    mass = stats.norm.cdf((1.0 - _MIXTURE_CENTRES)/_MIXTURE_SIGMA) - stats.norm.cdf(
        -_MIXTURE_CENTRES/_MIXTURE_SIGMA)
    return math.log(0.5*mass.sum())


def _mixture_log_likelihood(point):
    x = point[0]
    return float(np.logaddexp.reduce(
        -math.log(2.0) - 0.5*((x - _MIXTURE_CENTRES)/_MIXTURE_SIGMA)**2
        - math.log(_MIXTURE_SIGMA*math.sqrt(2.0*math.pi))))


@pytest.mark.parametrize("proposal", ["kernel-mixture", "probit-gaussian"])
@pytest.mark.parametrize("trapped", [False, True], ids=["known-mixture", "trapped-mode"])
def test_known_mixture_and_trapped_mode_controls_hold_for_both_proposals(monkeypatch, proposal, trapped):
    """Reduced-size controls: both families must meet the evidence bar on a known target.

    ``known-mixture`` supplies a pilot that covers both modes; ``trapped-mode``
    supplies a pilot that covers only one, so only the defensive prior can see
    the second. The truth is analytic, not another run of either proposal.
    """
    monkeypatch.setattr(importance, "_IMPORTANCE_CENTRES", 128)
    monkeypatch.setattr(importance_proposal, "_IMPORTANCE_CENTRES", 128)
    monkeypatch.setattr(controls, "_IMPORTANCE_ADAPTATION_DRAWS", 2_000)
    monkeypatch.setattr(controls, "_IMPORTANCE_ADAPTATION_ROUNDS", 2)
    result = nested._run_importance_sampler(
        lambda point: point, _mixture_log_likelihood, _mixture_pilot(trapped),
        n_dimensions=1, random_seed=83, n_jobs=1, n_draws=20_000, proposal=proposal)
    assert abs(result.log_evidence - _mixture_log_evidence()) <= 0.1
    assert result.log_evidence_error <= 0.1
    assert result.effective_sample_size >= escalation.MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE
    assert result.execution_provenance["proposal"] == proposal


class _DensityFailure(RuntimeError):
    """Raised inside the proposal-density worker to prove the error crossing."""


def test_proposal_density_thread_reproduces_the_probit_log_density_bit_for_bit():
    rng = np.random.default_rng(31)
    samples = rng.beta(2.0, 5.0, (2_000, 2))
    mixture = importance_proposal._probit_mixture(samples, np.full(2_000, 1.0/2_000))
    points = rng.uniform(1e-6, 1.0 - 1e-6, (500, 2))

    expected = importance_proposal._proposal_log_density("probit-gaussian", mixture, points)
    density = importance._ProposalDensity("probit-gaussian", mixture, points).start()
    values = density.result()

    # Off the critical path must mean the identical float64 array, not a refit.
    np.testing.assert_array_equal(values, expected)
    assert density.compute_seconds > 0.0


def test_proposal_density_worker_error_reaches_the_caller(monkeypatch):
    def fail(_proposal, _mixture, _points):
        raise _DensityFailure("proposal density failed")

    monkeypatch.setattr(importance_proposal, "_proposal_log_density", fail)
    rng = np.random.default_rng(32)
    samples = rng.beta(2.0, 5.0, (16, 1))
    mixture = importance_proposal._probit_mixture(samples, np.full(16, 1.0/16))

    with pytest.raises(_DensityFailure) as raised:
        importance._ProposalDensity(
            "probit-gaussian", mixture, rng.uniform(1e-6, 1.0 - 1e-6, (8, 1))).start().result()
    assert str(raised.value) == "proposal density failed"


def test_a_failing_likelihood_stage_does_not_wait_for_the_density_thread(monkeypatch):
    samples = np.linspace(0.2, 0.8, 16)[:, None]
    weights = np.full(16, 1.0/16)
    entered, release = threading.Event(), threading.Event()
    state = {}

    def blocked_density(_proposal, _mixture, points):
        state["thread"] = threading.current_thread()
        entered.set()
        release.wait(30)
        return np.zeros(len(points))

    def failing_evaluate(_points):
        assert entered.wait(30)
        raise _DensityFailure("likelihood stage failed")

    monkeypatch.setattr(importance_proposal, "_proposal_log_density", blocked_density)
    monkeypatch.setattr(controls, "_IMPORTANCE_ADAPTATION_DRAWS", 64)
    monkeypatch.setattr(controls, "_IMPORTANCE_ADAPTATION_ROUNDS", 1)
    try:
        with pytest.raises(_DensityFailure, match="likelihood stage failed"):
            importance._adapt_proposal(
                samples, weights, failing_evaluate, np.random.default_rng(33),
                timings={"proposal_density_seconds": 0.0, "likelihood_seconds": 0.0},
                proposal="probit-gaussian")
        assert not release.is_set()
        worker = state["thread"]
        assert worker.is_alive() and worker.daemon
    finally:
        release.set()
        if "thread" in state:
            state["thread"].join(30)
