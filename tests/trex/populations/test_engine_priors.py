"""Exact inverse-CDF controls for the public prior samplers."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import beta

from trex.populations.priors import (
    KIPPING_2013_ECCENTRICITY_BETA_A,
    KIPPING_2013_ECCENTRICITY_BETA_B,
    MOE2017_Q_DOMAIN_MINIMUM_PRIMARY_MASS_SOLAR,
    sample_ecc,
    sample_inc,
    sample_q,
    sample_rp,
)


def test_sample_rp_flat_quantiles_are_the_uniform_inverse_cdf():
    quantiles = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    masses = np.ones(quantiles.size)
    np.testing.assert_allclose(sample_rp(quantiles, masses, True), 0.5 + 29.5 * quantiles,
                               rtol=0, atol=1e-12)


def test_sample_inc_is_the_isotropic_cosine_inverse_cdf():
    quantiles = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    expected = np.degrees(np.arccos(1.0 - quantiles))
    np.testing.assert_allclose(sample_inc(quantiles), expected, rtol=0, atol=1e-12)
    # Non-default bounds: cos i uniform on [cos(upper), cos(lower)].
    lower, upper = 10.0, 120.0
    expected = np.degrees(np.arccos(
        np.cos(np.radians(lower))
        - quantiles * (np.cos(np.radians(lower)) - np.cos(np.radians(upper)))))
    np.testing.assert_allclose(sample_inc(quantiles, lower, upper), expected, rtol=0, atol=1e-12)
    with pytest.raises(ValueError):
        sample_inc(quantiles, lower=120.0, upper=10.0)


def test_planet_eccentricity_matches_the_kipping_2013_beta_inverse_cdf():
    # Kipping (2013), MNRAS 434, L51, DOI 10.1093/mnrasl/slt075, Beta(0.867, 3.030).
    quantiles = np.array([0.01, 0.1, 0.5, 0.9, 0.99])
    expected = beta.ppf(quantiles, KIPPING_2013_ECCENTRICITY_BETA_A,
                        KIPPING_2013_ECCENTRICITY_BETA_B)
    # The cubic Hermite table in logit space has O((1/256)^4/384) interpolation error.
    np.testing.assert_allclose(sample_ecc(quantiles, True, 5.0), expected, rtol=1e-8, atol=1e-12)
    assert sample_ecc(np.array([0.0]), True, 5.0)[0] == 0.0


@pytest.mark.parametrize("planet, period_days", [(True, 5.0), (False, 5.0), (False, 20.0)])
def test_sample_ecc_is_deterministic_for_supplied_draws(planet, period_days):
    draws = np.array([0.01, 0.2, 0.5, 0.9])
    np.testing.assert_array_equal(
        sample_ecc(draws, planet=planet, P_orb=period_days),
        sample_ecc(draws, planet=planet, P_orb=period_days),
    )


@pytest.mark.parametrize(("draws", "message"), [
    (np.array([-0.1]), r"must lie in \[0, 1\]"),
    (np.array([1.0]), r"must be finite values in \[0, 1\)"),
    (np.array([np.nan]), "finite real numbers"),
])
def test_sample_ecc_rejects_invalid_draws(draws, message):
    with pytest.raises(ValueError, match=message):
        sample_ecc(draws, planet=True, P_orb=5.0)


def test_sample_q_endpoints_follow_the_stellar_mass_ratio_support():
    quantiles = np.array([0.0, 0.1, 0.5, 0.9, 1.0])
    q = sample_q(quantiles, M_s=1.0)
    assert q[0] == pytest.approx(0.1, rel=0, abs=1e-12)
    assert q[-1] == pytest.approx(1.0, rel=0, abs=1e-12)
    assert np.all(np.diff(q) > 0.0)


def test_sample_q_rejects_primary_mass_without_valid_moe_domain():
    with pytest.raises(ValueError, match="no valid q support"):
        sample_q(
            np.array([0.5]),
            M_s=MOE2017_Q_DOMAIN_MINIMUM_PRIMARY_MASS_SOLAR - 1e-6,
        )
