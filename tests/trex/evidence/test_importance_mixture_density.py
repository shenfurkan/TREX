"""Float64 density parity for repeated defensive proposal centres."""

import numpy as np
from scipy.stats import multivariate_normal

from trex.evidence import nested_importance as importance
from trex.evidence import importance_proposal


def test_blocked_centre_accumulation_preserves_the_mixture_of_local_kernels(monkeypatch):
    rng = np.random.default_rng(29)
    samples = rng.random((24, 3))
    weights = np.full(24, 1.0 / 24.0)
    monkeypatch.setattr(importance, "_IMPORTANCE_CENTRES", 300)
    monkeypatch.setattr(importance_proposal, "_IMPORTANCE_CENTRES", 300)
    monkeypatch.setattr(importance.controls, "_IMPORTANCE_KERNEL_NEIGHBOURS", 12)
    mixture = importance_proposal._kernel_mixture(samples, weights, rng)
    points = rng.random((11, 3))
    factors = mixture["chol"] @ mixture["shapes"][mixture["kernel_of"]]
    assert len(np.unique(np.linalg.det(factors).round(12))) > 1, "expected kernels of different shapes"
    grouped = np.mean([multivariate_normal.pdf(points, centre, factor @ factor.T)
                       for centre, factor in zip(mixture["centres"], factors)], axis=0)
    fraction = importance._IMPORTANCE_DEFENSIVE_FRACTION
    expected = np.log(fraction + (1.0 - fraction) * grouped)
    # Seven centres per block crosses the 300-centre mixture many times; the
    # online log-sum must still reproduce every centre and its multiplicity.
    monkeypatch.setattr(importance_proposal, "_MIXTURE_CENTRE_BLOCK", 7)
    np.testing.assert_allclose(
        importance_proposal._mixture_log_density(mixture, points), expected, rtol=0.0, atol=2e-13,
        err_msg="blocked centre evaluation changed the mixture density",
    )


def test_grouped_density_matches_the_repeated_gaussian_mixture(monkeypatch):
    samples = np.array([[0.8, 0.6], [0.1, 0.7], [0.4, 0.2]])
    weights = np.array([0.5, 0.125, 0.375])
    count = 8
    monkeypatch.setattr(importance, "_IMPORTANCE_CENTRES", count)
    monkeypatch.setattr(importance_proposal, "_IMPORTANCE_CENTRES", count)
    mixture = importance_proposal._kernel_mixture(samples, weights, np.random.default_rng(19))

    # Systematic positions allocate exactly 4, 1, and 3 centres in input order.
    repeated = np.repeat(samples, [4, 1, 3], axis=0)
    np.testing.assert_array_equal(mixture["centres"], repeated, err_msg="RNG picks index the original centres")
    unique_count = len(mixture["centre_terms"])
    assert unique_count == 3, f"expected three density kernels for eight centres, got {unique_count}"

    points = np.vstack([samples, [0.55, 0.5], [0.05, 0.05]])
    covariance = np.cov(samples.T, aweights=weights) * count ** (-2.0 / (samples.shape[1] + 4))
    repeated_density = np.mean([multivariate_normal.pdf(points, centre, covariance) for centre in repeated], axis=0)
    fraction = importance._IMPORTANCE_DEFENSIVE_FRACTION
    expected = np.log(fraction + (1.0 - fraction) * repeated_density)
    np.testing.assert_allclose(
        importance_proposal._mixture_log_density(mixture, points), expected, rtol=0.0, atol=2e-13,
        err_msg="log density must preserve each repeated centre's share of the original mixture",
    )
