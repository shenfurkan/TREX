"""The 10-D SEB refinement handoff uses the same weights with or without MC screening."""

import numpy as np

from tests.fixtures.synthetic_observations import synthetic_trex_eb_integrand_case
from tests.trex.evidence.test_characterized_native import distribution
from trex.accelerators import _jax_models as models
from trex.evidence import mc_importance, mc_scenario


def test_screened_jax_mc_reproduces_full_grid_seb_pilot(monkeypatch):
    scene = synthetic_trex_eb_integrand_case(2.0)
    scene["period_days"] = scene.pop("effective_period")
    scene["sigma"] *= 4.0
    seed = 1729
    # Fit several screening waves into a reduced run without changing the cutoff.
    monkeypatch.setattr(mc_scenario, "_SCREEN_STEP_DRAWS", 32)

    def run(audit):
        centres, ess, fallback = [], [], []
        pilot_token = mc_importance.pilot_seed.set(seed)
        audit_token = mc_scenario.draw_audit.set(audit)
        try:
            lnz = mc_scenario._eval_scenario(
                **scene, M_s_Msun=1.0, R_s_Rsun=1.0, target_teff_k=5772.0, target_feh=0.0,
                n_draws=2048, is_planet=False, is_EB=True, use_2xP=False,
                companion_is_host=True, bound_companion="hosted", plx_mas=50.0,
                resolution_limit_arcsec=1.0, nsamples=1, rng=np.random.default_rng(seed),
                ldc_scenario="SEB", host_distribution=distribution(True), ess_out=ess,
                jax_fallback_out=fallback, importance_centres_out=centres,
            )
        finally:
            mc_scenario.draw_audit.reset(audit_token)
            mc_importance.pilot_seed.reset(pilot_token)
        assert not fallback, f"expected native float64 JAX likelihood; fallback: {fallback}"
        points = np.asarray(centres)
        expected_shape = (1, mc_importance.stage_controls()["centres"], 10)
        assert points.shape == expected_shape, f"expected {expected_shape} SEB pilot, got {points.shape}; ESS: {ess}"
        return lnz, points[0]

    with models.jax.default_device(models.jax.devices("cpu")[0]):
        audit = {"SEB": {}}
        expected_z, expected_points = run(audit)
        actual_z, actual_points = run(None)
    assert audit["SEB"]["likelihood_grid"] == "full", f"expected full-grid reference, got {audit}"
    assert abs(actual_z - expected_z) < 1e-6, f"MC lnZ: expected {expected_z}, got {actual_z}"
    changed = np.count_nonzero(np.any(actual_points != expected_points, axis=1))
    assert changed == 0, f"expected identical SEB pilot centres, got {changed} changed ordered rows"
