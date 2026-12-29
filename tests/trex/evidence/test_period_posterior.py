"""Delta and mixture controls for the supplied-period-posterior evidence path."""

import math

import numpy as np
import pytest

from trex.evidence.marginal_likelihoods import (
    N_NEIGHBOR_SCENARIOS,
    N_TARGET_SCENARIOS,
    compute_fpp_nfpp,
)
from trex.evidence.scenario_table import scenario_period_log_priors
from trex.evidence.period_posterior import (
    compute_fpp_nfpp_period_marginal,
    marginalize_period_evidences,
    photometry_identity,
)


def _evidences():
    count = N_TARGET_SCENARIOS + N_NEIGHBOR_SCENARIOS
    lnZ = np.full(count, -100.0)
    lnZ[0] = -0.4
    lnZ[1] = -1.7
    lnZ[N_TARGET_SCENARIOS] = -2.3
    return lnZ


def test_scalar_and_equal_per_point_uncertainty_bind_the_same_photometry():
    time = np.array([-0.1, 0.0, 0.1])
    flux = np.array([1.0, 0.99, 1.0])
    sigma = 0.002
    per_point = photometry_identity(time, flux, np.full_like(flux, sigma))

    scalar = photometry_identity(time, flux, sigma)

    assert scalar == per_point, f"scalar uncertainty changed photometry identity: {scalar!r}"


def test_delta_period_posterior_reproduces_the_fixed_period_path_exactly():
    lnZ = _evidences()
    period = 3.2
    fixed_values = lnZ + scenario_period_log_priors(period, lnZ.size)
    marginalized, record = marginalize_period_evidences(lnZ[None, :], [period], [0.0])

    np.testing.assert_array_equal(marginalized, fixed_values)
    assert record["n_periods"] == 1
    assert record["scenarios_without_period_prior_support"] == []

    fixed = compute_fpp_nfpp(lnZ, period_days=period)
    marginal = compute_fpp_nfpp_period_marginal(lnZ[None, :], [period], [0.0])
    assert marginal[3] == fixed[3] == "ok"
    assert marginal[0] == fixed[0]
    assert marginal[1] == fixed[1]
    np.testing.assert_array_equal(marginal[2], fixed[2])


def test_mixture_matches_an_independent_explicit_state_normalization():
    lnZ = _evidences()
    periods = [1.5, 3.2, 11.0]
    log_weights = [-0.3, -0.1, -0.7]
    evidence_grid = np.vstack([lnZ for _ in periods])
    marginalized, record = marginalize_period_evidences(evidence_grid, periods, log_weights)

    # Independent normalization over the joint (period, scenario) states.
    normalized = np.asarray(log_weights) - np.logaddexp.reduce(log_weights)
    joint = np.vstack([
        normalized[index] + lnZ + scenario_period_log_priors(period, lnZ.size)
        for index, period in enumerate(periods)
    ])
    total_log_evidence = np.logaddexp.reduce(joint.ravel())
    expected = np.exp(joint - total_log_evidence)
    expected_probabilities = expected.sum(axis=0)

    fpp, nfpp, probs, status, marginal_record = compute_fpp_nfpp_period_marginal(
        evidence_grid, periods, log_weights
    )
    assert status == "ok" and marginal_record["status"] == "ok"
    np.testing.assert_allclose(probs, expected_probabilities, rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(
        marginalized,
        np.logaddexp.reduce(joint, axis=0),
        rtol=1e-13,
        atol=0.0,
    )
    assert fpp == pytest.approx(1.0 - expected_probabilities[[0, 3, 9]].sum(), abs=1e-14)
    assert nfpp == pytest.approx(expected_probabilities[N_TARGET_SCENARIOS:].sum(), abs=1e-14)
    assert record["period_prior_applied_per_period"] is True


def test_delta_at_a_period_that_unsupports_2p_scenarios_stays_prior_unsupported():
    lnZ = _evidences()
    fixed = compute_fpp_nfpp(lnZ, period_days=50.07)
    marginal = compute_fpp_nfpp_period_marginal(lnZ[None, :], [50.07], [0.0])
    assert fixed[3] == "prior-unsupported"
    assert marginal[3] == "prior-unsupported"
    assert math.isnan(marginal[0]) and math.isnan(marginal[1])
    assert marginal[4]["scenarios_without_period_prior_support"]


def test_an_unsupported_period_with_negligible_weight_does_not_change_the_delta():
    lnZ = _evidences()
    marginalized, _ = marginalize_period_evidences(
        lnZ[None, :].repeat(2, axis=0), [3.2, 60.0], [0.0, -50.0]
    )
    fixed_values = lnZ + scenario_period_log_priors(3.2, lnZ.size)
    np.testing.assert_allclose(marginalized, fixed_values, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize(
    "periods,weights,message",
    [
        ([], [], "nonempty"),
        ([1.0, 2.0], [0.0], "matching"),
        ([1.0, -2.0], [0.0, 0.0], "positive"),
        ([1.0, 2.0], [0.0, math.inf], "finite"),
        ([1.0, 2.0], [0.0, math.nan], "finite"),
    ],
)
def test_invalid_period_posteriors_are_refused(periods, weights, message):
    with pytest.raises(ValueError, match=message):
        marginalize_period_evidences(np.zeros((len(periods), N_TARGET_SCENARIOS)), periods, weights)


def test_evidence_matrix_shape_and_nonfinite_positive_values_are_refused():
    lnZ = _evidences()
    with pytest.raises(ValueError, match="period, scenario"):
        marginalize_period_evidences(lnZ, [3.2], [0.0])
    bad = lnZ.copy()
    bad[0] = math.nan
    with pytest.raises(ValueError, match="finite or negative infinity"):
        marginalize_period_evidences(bad[None, :], [3.2], [0.0])
