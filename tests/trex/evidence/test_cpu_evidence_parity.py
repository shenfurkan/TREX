"""Fixed-draw CPU evidence parity for the quadratic EB likelihood."""

import numpy as np
import pytest

from tests.fixtures.synthetic_observations import (
    synthetic_trex_background_integrand_population,
    synthetic_trex_tp_integrand_case,
)
from trex.accelerators import _jax_models as models
from trex.accelerators import _jax_orbits
from trex.evidence import _jax_unit_integrand, mc_importance, nested_controls, nested_importance
from trex.evidence.marginal_likelihoods import calc_target_evidences, compute_fpp_nfpp
from trex.evidence.scenario_table import SCENARIO_EB
from trex.evidence.nested_integrands import _EclipsingPairIntegrand
from trex.foundation.constants import Rsun
from trex.models.flux_calibration import renorm_flux_to_host


# Fixed-draw float64 receipt. The EB entries use the detached eccentricity prior
# of Moe & Di Stefano (2017), DOI 10.3847/1538-4365/aa6fb6, Eq. 3. The
# eclipsing-pair slots were re-recorded when the batch moved to the verified
# Mandel-Agol kernel shared with this scalar reference. Folded x2P entries
# include both orbital aliases, matching the scalar folded model. The planet
# slots were re-recorded when the radius prior gained its tail from 20 to 30
# R_earth, which moves every inverse-CDF radius draw. The EB and EBx2P slots were
# re-recorded when the companions of 0.075 to 0.1 Msun joined the mass-ratio law;
# without them every slot keeps its earlier value to 1e-6.
_MC_REFERENCE = (
    -5.019657092218493, -14.875039569779172, -11.19699990597818,
    -6.660219059073381, -15.680961579215456, -14.68406795444524,
    -8.843818409377239, -11.655807485330453, -11.27046293962875,
    -16.87288895177129, -25.266900189117624, -23.706753257789504,
    -19.168581815923506, -23.386010282546625, -23.501085910799134,
    -7.44687921145223, -12.256058404833468, -11.76816556081454,
)


# The receipt and the kernel counts are those of the float64 model.
pytestmark = pytest.mark.usefixtures("float64_model")


def _synthetic_evidences(monkeypatch):
    scene = synthetic_trex_tp_integrand_case()
    centres, ess, fallback = {}, {}, {}
    n_draws, seed = 256, 1729
    target_fraction = 0.8
    token = mc_importance.pilot_seed.set(seed)
    try:
        lnz, status = calc_target_evidences(
            **scene, depth_ppm=1000.0, depth_sigma_ppm=100.0, duration_days=1 / 12,
            duration_sigma_days=0.003, M_s_Msun=1.0, R_s_Rsun=1.0, target_feh=0.0,
            target_teff_k=5750.0, target_aperture_flux_fraction=target_fraction, n_draws=n_draws,
            random_seed=seed, target_tess_mag=11.0, plx=10.0, resolution_limit_arcsec=1.0,
            background_population=synthetic_trex_background_integrand_population(),
            background_area_sq_deg=0.1, nsamples=3, ess_out=ess, importance_centres_out=centres,
            jax_fallback_out=fallback, nearby_stars=[{
                "source_id": "synthetic-neighbor", "M_s": 0.6, "R_s": 0.6,
                "aperture_flux_fraction": 0.2,
            }],
        )
    finally:
        mc_importance.pilot_seed.reset(token)
    assert status == "ok" and not fallback, (status, fallback)

    # Use the actual MC pilot and target-relative flux frame. The reduced
    # budget exercises numerical parity, without asking the stage to adopt it.
    eb_scene = dict(scene)
    eb_scene["effective_period"] = eb_scene.pop("period_days")
    eb_scene["flux"], eb_scene["sigma"] = renorm_flux_to_host(scene["flux"], scene["sigma"], target_fraction)
    reference = _EclipsingPairIntegrand(
        **eb_scene, host_mass=1.0, host_radius=1.0, target_feh=0.0,
        bin_integration_days=0.0, nsamples=3, population=None, n_dimensions=4,
    )
    points = np.asarray(centres[SCENARIO_EB], dtype=float)
    weights = np.full(len(points), 1 / len(points))
    monkeypatch.setattr(nested_controls, "_IMPORTANCE_ADAPTATION_DRAWS", n_draws)
    token = mc_importance.native_stage.set(("synthetic", "same-draw-parity", {}))
    try:
        def refine(cpu_native_integrand):
            return nested_importance._run_importance_sampler(
                reference.prior_transform, reference.log_likelihood, [(points, weights)],
                n_dimensions=4, random_seed=seed, n_jobs=1, n_draws=n_draws,
                cpu_native_integrand=cpu_native_integrand,
            )

        scalar, refined = refine(None), refine(reference)
    finally:
        mc_importance.native_stage.reset(token)
    assert refined.execution_provenance["backend"] == "jax-native-cpu", refined.execution_provenance
    assert refined.n_draws == n_draws, (refined.n_draws, n_draws)
    def summarize(log_evidence):
        final = lnz.copy()
        final[SCENARIO_EB] = log_evidence
        fpp, nfpp, _, normalized = compute_fpp_nfpp(final, period_days=scene["period_days"])
        assert normalized == "ok", f"expected normalized probabilities, got {normalized}"
        return log_evidence, fpp, nfpp

    return lnz, summarize(scalar.log_evidence), summarize(refined.log_evidence)


def test_cpu_mc_matches_fixed_draw_reference_and_native_refinement_matches_scalar(monkeypatch):
    with models.jax.default_device(models.jax.devices("cpu")[0]):
        lnz, expected, actual = _synthetic_evidences(monkeypatch)
    np.testing.assert_array_less(
        np.abs(lnz - _MC_REFERENCE), 1e-6,
        err_msg=f"MC scenario lnZ (nats): expected {_MC_REFERENCE}, got {lnz}",
    )
    np.testing.assert_array_less(
        np.abs(np.subtract(actual, expected)), 1e-6,
        err_msg=f"(refined EB lnZ, FPP, NFPP): expected {expected}, got {actual}",
    )


def test_native_eb_traces_one_quadratic_disc_kernel(monkeypatch):
    """Count the real kernel calls while tracing the production CPU integrand."""
    scene = synthetic_trex_tp_integrand_case()
    scene["effective_period"] = scene.pop("period_days")
    reference = _EclipsingPairIntegrand(
        **scene, host_mass=1.0, host_radius=1.0, target_feh=0.0,
        bin_integration_days=0.0, nsamples=3, population=None, n_dimensions=4,
    )
    native = reference.jax_unit_integrand(device=models.jax.devices("cpu")[0])
    calls = []
    original = _jax_unit_integrand._quadratic_flux_delta

    def record(*args):
        calls.append(args[1].shape)
        return original(*args)

    monkeypatch.setattr(_jax_unit_integrand, "_quadratic_flux_delta", record)
    with models.jax.default_device(models.jax.devices("cpu")[0]):
        models.jax.make_jaxpr(models.jax.vmap(native.evaluate))(np.full((2, 4), 0.5))
    assert len(calls) == 1, f"native CPU EB: expected one quadratic disc calculation per node, traced {calls}"


def test_mc_eb_traces_one_quadratic_disc_kernel(monkeypatch):
    """The MC EB batch now shares the verified Mandel-Agol kernel with the reference.

    The batch previously used jaxoplanet's approximate kernel, which differs by up
    to 1.4e-7 in flux and produced a 0.07-0.17 nat evidence offset against the
    scalar estimator. This test pins one disc evaluation per quadrature node for
    the shared kernel, so the two paths cannot diverge by a duplicated call.
    """
    calls = []
    original = _jax_orbits._verified_disc_delta

    def record(*args):
        calls.append(args[1].shape)
        return original(*args)

    monkeypatch.setattr(_jax_orbits, "_verified_disc_delta", record)
    scene = synthetic_trex_tp_integrand_case()
    period = scene["period_days"]
    time = np.concatenate([scene["time"], scene["time"] + 0.5 * period])
    flux = np.tile(scene["flux"], 2)
    inv_sigma_sq = np.tile(scene["sigma"] ** -2, 2)
    ones = np.ones(2)
    zeros = np.zeros(2)

    def evaluate(radii):
        # Trace the same batch body even if an earlier test compiled the JIT.
        return models._batch_lnL_EB_jit.__wrapped__(
            time, flux, inv_sigma_sq, radii, 0.2 * ones, period, 89.0 * ones,
            8.0 * Rsun * ones, ones, scene["u1"] * ones, scene["u2"] * ones, 0.2 * ones, 0.1 * ones,
            scene["exptime_days"], zeros, zeros, zeros, companion_is_host=False, nsamples=3,
        )

    with models.jax.default_device(models.jax.devices("cpu")[0]):
        models.jax.make_jaxpr(evaluate)(np.array([0.3, 0.4]))
    assert len(calls) == 1, f"MC CPU EB: expected one quadratic disc calculation per node, traced {calls}"
