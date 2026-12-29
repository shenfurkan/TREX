"""Compare imaging arms through the real Monte Carlo evidence sampler."""

import numpy as np
import pytest

from tests.fixtures.synthetic_observations import (
    synthetic_trex_background_integrand_population,
    synthetic_trex_tp_integrand_case,
)
from trex.evidence.marginal_likelihoods import compare_contrast_curve_fpp
from trex.evidence.scenario_table import SCENARIO_BTP, SCENARIO_TP
from trex.populations.companion_imaging import ContrastCurve


def test_comparison_changes_only_the_curve_and_exposes_an_unresolved_arm():
    observation = synthetic_trex_tp_integrand_case()
    curve = ContrastCurve([1e-6, 2.0], [7.0, 7.0], band_id="TESS", source="synthetic")
    comparison = compare_contrast_curve_fpp(
        curve, **observation, depth_ppm=1000.0, M_s_Msun=1.0, R_s_Rsun=1.0,
        target_teff_k=5750.0, target_feh=0.0, target_aperture_flux_fraction=1.0,
        plx=50.0, target_tess_mag=10.0, resolution_limit_arcsec=2.0,
        background_population=synthetic_trex_background_integrand_population(),
        background_area_sq_deg=1.0, n_draws=128, random_seed=17, nsamples=1,
    )
    constrained, control = comparison["with_contrast"], comparison["without_contrast"]
    assert constrained["lnZ"][SCENARIO_TP] == control["lnZ"][SCENARIO_TP], "imaging must not change the TP draw"
    assert np.isfinite(control["lnZ"][SCENARIO_BTP]), "the unconditioned background planet arm has support"
    assert np.isneginf(constrained["lnZ"][SCENARIO_BTP]), "the curve reaches every background star in this scene"
    assert constrained["status"] == "degenerate_evidence", constrained["status"]
    assert (constrained["fpp"], constrained["nfpp"], comparison["delta_fpp"]) == (None, None, None)


def test_a_curve_that_excludes_no_fainter_background_star_is_exactly_neutral():
    """A zero-magnitude limit cannot exclude a background star fainter than the target."""
    observation = synthetic_trex_tp_integrand_case()
    curve = ContrastCurve([1e-6, 2.0], [0.0, 0.0], band_id="TESS", source="synthetic-neutral")
    comparison = compare_contrast_curve_fpp(
        curve, **observation, depth_ppm=1000.0, M_s_Msun=1.0, R_s_Rsun=1.0,
        target_teff_k=5750.0, target_feh=0.0, target_aperture_flux_fraction=1.0,
        plx=50.0, target_tess_mag=10.0, resolution_limit_arcsec=2.0,
        background_population=synthetic_trex_background_integrand_population(),
        background_area_sq_deg=1.0, n_draws=128, random_seed=17, nsamples=1,
    )
    constrained, control = comparison["with_contrast"], comparison["without_contrast"]
    np.testing.assert_array_equal(constrained["lnZ"], control["lnZ"])
    assert constrained["status"] == control["status"]
    # An unresolved arm still has no FPP; a converged pair must be exactly equal
    # because the neutral curve changed no scenario evidence.
    if constrained["status"] == "ok":
        assert comparison["delta_fpp"] == 0.0
        assert constrained["fpp"] == control["fpp"]
    else:
        assert comparison["delta_fpp"] is None


def test_comparison_refuses_cross_band_contrasts():
    curve = ContrastCurve([0.1, 2.0], [1.0, 3.0], band_id="J", source="synthetic")
    with pytest.raises(ValueError, match="declared TESS band"):
        compare_contrast_curve_fpp(curve, resolution_limit_arcsec=2.0, n_draws=128, random_seed=17)


def test_comparison_refuses_tess_curve_against_j_band_background():
    curve = ContrastCurve([0.1, 2.0], [1.0, 3.0], band_id="TESS", source="synthetic")
    population = synthetic_trex_background_integrand_population()
    population.update(selection_band="J", selection_depth_mag=9.0,
                      band_magnitudes={"J": np.array([10.5, 10.0, 12.0])},
                      band_valid={"J": np.ones(3, dtype=bool)})
    with pytest.raises(ValueError, match="requires TESS-band background contrasts"):
        compare_contrast_curve_fpp(
            curve, **synthetic_trex_tp_integrand_case(), depth_ppm=1000.0,
            M_s_Msun=1.0, R_s_Rsun=1.0, target_teff_k=5750.0, target_feh=0.0,
            target_aperture_flux_fraction=1.0, plx=50.0, target_tess_mag=10.0,
            background_population=population, background_area_sq_deg=1.0,
            resolution_limit_arcsec=2.0, n_draws=128, random_seed=17, nsamples=1,
        )
