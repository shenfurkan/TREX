"""Likelihood parity with the float64 scalar integrand, per model precision, at refinement points."""

import numpy as np
import pytest

from tests.fixtures.synthetic_observations import (
    synthetic_trex_background_integrand_population,
    synthetic_trex_eb_integrand_case,
    synthetic_trex_tp_integrand_case,
)
from tests.trex.evidence.test_characterized_native import distribution
from trex.accelerators import _jax_models as models
from trex.runtime import _jax_runtime
from trex.accelerators._native_unit_batch import NativeUnitCubeBatch
from trex.evidence import nested_evidence as nested
from trex.evidence.evidence_escalation_calls import _target_plan_entry
from trex.evidence.host_measure import CharacterizedHostIntegrand
from trex.evidence.scenario_table import _SCENARIO_NAMES


# Use the fixed-seed relevant points that produced the largest old error in each scenario.
_CONTACT_POINTS = {
    "TP": 900, "EB": 1906, "EBx2P": 1074, "PTP": 620, "PEB": 1809, "PEBx2P": 1202,
    "STP": 834, "SEB": 243, "SEBx2P": 159, "DTP": 1430, "DEB": 624, "DEBx2P": 1234,
    "BTP": 640, "BEB": 743, "BEBx2P": 435, "NTP": 351, "NEB": 1409, "NEBx2P": 1351,
    "NTP-grid": 1068, "NTP-continuous": 834,
}


@pytest.fixture(scope="module")
def scenario_populations():
    return {
        "bound": nested.bound_companion_population(1., 1., 50., resolution_limit_arcsec=1.),
        "background": nested.background_star_population(
            synthetic_trex_background_integrand_population(), simulated_area_sq_deg=1.,
            target_tess_mag=10., resolution_limit_arcsec=1.,
        ),
    }


# The float32 orbit and limb-darkening quadrature differ from the float64 flux by about
# 1e-7 of the eclipse depth; at these contact points that is at most 1.7e-4 nat per draw.
@pytest.mark.parametrize("precision, tolerance", [("float64", 1e-10), ("float32", 2e-4)])
@pytest.mark.parametrize("scenario", _CONTACT_POINTS)
def test_cpu_native_occultation_matches_the_scalar_integrand_at_the_same_unit_points(
        scenario, precision, tolerance, scenario_populations, monkeypatch):
    monkeypatch.setattr(_jax_runtime, "MONTE_CARLO_PRECISION", precision)
    neighbor = scenario.startswith("N")
    if neighbor:
        planet, twin = scenario.startswith("NTP"), scenario == "NEBx2P"
        population, hosted, flat_priors = None, False, False
    else:
        index = next(index for index, name in _SCENARIO_NAMES.items() if name == scenario)
        plan = _target_plan_entry(index)
        planet, twin = plan["kind"] == "tp", plan["use_2xP"]
        population = scenario_populations.get(plan["hosted"] or plan["population"])
        hosted, flat_priors = bool(plan["hosted"]), plan["use_flat_priors"]
    scene = synthetic_trex_tp_integrand_case() if planet else synthetic_trex_eb_integrand_case(4. if twin else 2.)
    host_size = .8 if neighbor else 1.
    if neighbor:
        scene["flux"], scene["sigma"] = nested.renorm_flux_to_host(scene["flux"], scene["sigma"], .2)
    common = dict(scene, host_mass=host_size, host_radius=host_size, nsamples=3, bin_integration_days=0.,
                  population=population, n_dimensions=4 + (population.n_dimensions if population else 0),
                  hosted=hosted, target_feh=0.)
    scalar = (nested._TransitingPlanetIntegrand(**common, use_flat_priors=flat_priors) if planet
              else nested._EclipsingPairIntegrand(**common, use_2xP=twin))
    if "-" in scenario:
        scalar = CharacterizedHostIntegrand(scalar, distribution(scenario == "NTP-continuous"))
    points = np.random.default_rng(20261128).uniform(size=(2048, scalar.n_dimensions))
    if twin:
        # Sample the narrow high-mass-ratio branch as well as the broad branch.
        points[1024:, 0] = .9 + .1 * points[1024:, 0]
    points = points[[_CONTACT_POINTS[scenario]]]
    expected = np.asarray([scalar.log_likelihood(scalar.prior_transform(point)) for point in points])
    try:
        with models.jax.default_device(models.jax.devices("cpu")[0]):
            actual = NativeUnitCubeBatch(scalar, points)(slice(0, len(points)))
    finally:
        # The compiled scenario-specific executables should not accumulate across cases.
        models.jax.clear_caches()
    assert np.isfinite(expected).all(), f"expected a supported {scenario} point, got {expected}"
    np.testing.assert_allclose(actual, expected, rtol=0., atol=tolerance, err_msg=f"{scenario} lnL (nat)")
