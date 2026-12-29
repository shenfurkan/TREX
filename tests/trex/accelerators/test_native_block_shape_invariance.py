"""Execution block size must not move a likelihood beyond its precision's rounding.

The ordered-block scheduler pads to a compiled block, so a draw's kernel shape
follows the queue it landed in. XLA does not promise bitwise agreement across
batch shapes, so the registered invariant is bounded agreement: the same unit
point, and the same seeded refinement, stay within 1e-12 nats of the
default-shape result in float64, and within the float32 kernel's own rounding
in the default precision. These checks cover the transiting-planet,
eclipsing-pair and unresolved-background scenarios; they are metamorphic
(same inputs, execution-only change) and invent no expected science.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("jax.numpy")

from tests.fixtures.synthetic_observations import (  # noqa: E402
    synthetic_trex_background_integrand_population,
    synthetic_trex_eb_integrand_case,
    synthetic_trex_tp_integrand_case,
)
from trex.accelerators import _jax_models as models  # noqa: E402
from trex.runtime import _jax_runtime
from trex.accelerators._jax_batch import contiguous_range, evaluation_block  # noqa: E402
from trex.accelerators._native_unit_batch import NativeUnitCubeBatch  # noqa: E402
from trex.evidence import nested_controls as controls  # noqa: E402
from trex.evidence import nested_evidence as nested  # noqa: E402
from trex.evidence import nested_importance as importance  # noqa: E402

_TOLERANCE_NATS = 1.0e-12
# Relative and absolute: a float32 residual carries about 1e-7 of lnL, and the kernel's
# quadrature is within 2e-5 nat of the analytic flux.
_PRECISION_TOLERANCE = {"float64": (_TOLERANCE_NATS, _TOLERANCE_NATS), "float32": (1.0e-6, 2.0e-5)}


def _background_population():
    return nested.background_star_population(
        synthetic_trex_background_integrand_population(), simulated_area_sq_deg=1.0,
        target_tess_mag=10.0, resolution_limit_arcsec=1.0)


def _scenarios():
    background = _background_population()
    tp = nested._TransitingPlanetIntegrand(
        **synthetic_trex_tp_integrand_case(), host_mass=1.0, host_radius=1.0,
        bin_integration_days=0.0, nsamples=3, use_flat_priors=False,
        population=None, n_dimensions=4)
    eb = nested._EclipsingPairIntegrand(
        **synthetic_trex_eb_integrand_case(2.0), host_mass=1.0, host_radius=1.0,
        bin_integration_days=0.0, nsamples=3, population=None, n_dimensions=4,
        target_feh=0.0)
    dtp = nested._TransitingPlanetIntegrand(
        **synthetic_trex_tp_integrand_case(), host_mass=1.0, host_radius=1.0,
        bin_integration_days=0.0, nsamples=3, use_flat_priors=False,
        population=background, n_dimensions=4 + background.n_dimensions)
    return {"TP": tp, "EB": eb, "DTP": dtp}


def _panel(n_dimensions):
    rng = np.random.default_rng(20261202)
    uniform = rng.uniform(size=(24, n_dimensions))
    probes = np.full((3, n_dimensions), 0.5)
    probes[0, 0] = 0.0
    probes[1, 0] = np.nextafter(1.0, 0.0)
    probes[2, -1] = 0.0
    return np.concatenate((uniform, probes))


def _evaluate(reference, points, block):
    from trex.accelerators import _native_unit_batch

    with pytest.MonkeyPatch.context() as patch:
        if block is not None:
            patch.setattr(_native_unit_batch, "evaluation_block", lambda count, _size: min(count, block))
        return np.asarray(NativeUnitCubeBatch(reference, points)(slice(None)), dtype=float)


def test_evaluation_block_depends_only_on_the_data_shape_and_draw_count():
    """The compiled granule is a pure function; no runtime plan can change it."""
    assert evaluation_block(10_000, 1_200) == evaluation_block(10_000, 1_200) == 1024
    assert evaluation_block(40, 1_200) == 40, "a batch below one block is its own block, unpadded"
    assert evaluation_block(4096, 1_200) == 1024, "a larger batch uses the power-of-two cap"
    assert evaluation_block(1, 1_200) == 1
    assert evaluation_block(100_000, 1) == 16384, "the draw cap bounds the granule"
    assert contiguous_range(slice(7, 19), 32) == (7, 19)
    assert contiguous_range(slice(7, 7), 32) == (7, 7)
    with pytest.raises(ValueError, match="contiguous"):
        contiguous_range(slice(0, 32, 2), 32)


@pytest.mark.parametrize("precision", _PRECISION_TOLERANCE)
@pytest.mark.parametrize("scenario", ("TP", "EB", "DTP"))
def test_native_block_shape_keeps_a_unit_point_value_within_rounding(scenario, precision, monkeypatch):
    monkeypatch.setattr(_jax_runtime, "MONTE_CARLO_PRECISION", precision)
    models.jax.clear_caches()
    rtol, atol = _PRECISION_TOLERANCE[precision]
    reference = _scenarios()[scenario]
    points = _panel(reference.n_dimensions)
    full = _evaluate(reference, points, None)
    for block in (1, 5, 8):
        blocked = _evaluate(reference, points, block)
        np.testing.assert_array_equal(
            np.isnan(blocked), np.isnan(full),
            err_msg=f"{scenario} block={block}: numerical-failure pattern changed")
        np.testing.assert_array_equal(
            np.isneginf(blocked), np.isneginf(full),
            err_msg=f"{scenario} block={block}: structural-zero pattern changed")
        finite = np.isfinite(full)
        assert finite.any(), f"{scenario} panel must include supported points"
        np.testing.assert_allclose(
            blocked[finite], full[finite], rtol=rtol, atol=atol,
            err_msg=f"{scenario} block={block}: log integrand moved with the block shape")
    models.jax.clear_caches()


@pytest.mark.skipif(not models.HAS_JAX_TREX, reason="JAX is unavailable")
def test_importance_evidence_stays_within_1e_12_across_execution_block_sizes(monkeypatch, tmp_path):
    """The same seed, draws and proposal at two block sizes give one lnZ and ESS."""
    from trex.accelerators import _native_unit_batch

    monkeypatch.setattr(controls, "_IMPORTANCE_ADAPTATION_ROUNDS", 0)
    monkeypatch.setattr(controls, "_IMPORTANCE_CENTRES", 64)
    scene = _scenarios()["TP"]
    rng = np.random.default_rng(5)
    candidates = rng.uniform(size=(256, scene.n_dimensions))
    values = np.asarray([scene.log_likelihood(scene.prior_transform(point)) for point in candidates])
    supported = np.flatnonzero(np.isfinite(values))
    assert supported.size >= 16, "the synthetic scene must offer supported pilot points"
    pilots = candidates[supported[:16]]
    posteriors = [(pilots, np.full(len(pilots), 1.0 / len(pilots)))]
    arguments = dict(n_dimensions=scene.n_dimensions, random_seed=17, n_jobs=1, n_draws=256,
                     cpu_native_integrand=scene)

    default = importance._run_importance_sampler(
        scene.prior_transform, scene.log_likelihood, posteriors, **arguments)
    with monkeypatch.context() as patch:
        patch.setattr(_native_unit_batch, "evaluation_block", lambda count, _size: min(count, 4))
        blocked = importance._run_importance_sampler(
            scene.prior_transform, scene.log_likelihood, posteriors, **arguments)
    assert default.n_likelihood_calls == blocked.n_likelihood_calls
    assert abs(default.log_evidence - blocked.log_evidence) <= _TOLERANCE_NATS, (
        f"lnZ moved with the execution block size: {default.log_evidence!r} vs {blocked.log_evidence!r}")
    assert abs(default.effective_sample_size - blocked.effective_sample_size) <= (
        _TOLERANCE_NATS * max(1.0, abs(default.effective_sample_size)))
    models.jax.clear_caches()
