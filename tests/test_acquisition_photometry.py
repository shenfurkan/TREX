"""TICv8 G -> T conversion follows Stassun et al. (2019) Sect. 2.3.1 domain by domain."""

import math

import pytest

from trex.acquisition.photometry import (
    GAIA_RP_TESS_OFFSET_95_PERCENT,
    GAIA_RP_TESS_OFFSET_MAG,
    GAIA_RP_TESS_RELATION,
    GAIA_RP_TESS_SCENARIO_HALF_WIDTH_MAG,
    STASSUN_2019_G_TO_T_COEFFS,
    gaia_tess_conditioning,
    tess_magnitude_from_gaia_photometry,
)


def test_zero_color_gives_the_polynomial_constant():
    tess, relation = tess_magnitude_from_gaia_photometry(10.0, 12.0, 12.0)
    assert relation == "stassun2019-eq1" and tess == pytest.approx(10.0 + STASSUN_2019_G_TO_T_COEFFS.c0, abs=1e-12)


@pytest.mark.parametrize("bp, rp, relation", [
    # 0.4 is exactly twice 0.2 in binary floating point, so this BP - RP is the
    # literal bound -0.2. Rebuilding the color as 10.0 + (-0.2) - 10.0 gives
    # -0.1999999999999993, i.e. not the bound being tested.
    (0.2, 0.4, "stassun2019-eq1-tic-extrapolated"),
    (13.5, 10.0, "stassun2019-eq1-tic-extrapolated"),
    (15.9, 10.0, "stassun2019-eq1-tic-extrapolated"),
    (9.0, 10.0, "stassun2019-eq2-no-valid-color"),
    (16.0, 10.0, "stassun2019-eq2-no-valid-color"),
    (17.0, 10.0, "stassun2019-eq2-no-valid-color"),
])
def test_interval_bounds_are_exclusive(bp, rp, relation):
    tess, label = tess_magnitude_from_gaia_photometry(10.0, bp, rp)
    assert label == relation
    if relation.endswith("no-valid-color"):
        assert tess == pytest.approx(10.0 - 0.430, abs=1e-12)


@pytest.mark.parametrize("bp, rp", [(None, 9.0), (9.0, float("nan")), (True, 9.0), ("x", 9.0)])
def test_missing_color_uses_the_solar_color_offset(bp, rp):
    assert tess_magnitude_from_gaia_photometry("10.5", bp, rp) == (pytest.approx(10.07), "stassun2019-eq2-no-valid-color")


def test_missing_g_uses_measured_g_rp_and_refuses_without_either():
    for g in (None, True, False, math.inf, "nan", ""):
        assert tess_magnitude_from_gaia_photometry(g, 10.0, None) == (None, None)
        assert tess_magnitude_from_gaia_photometry(g, None, 18.37) == (
            pytest.approx(18.37 + GAIA_RP_TESS_OFFSET_MAG, abs=1e-12), GAIA_RP_TESS_RELATION)
    # A measured G keeps the Eq. (1)/Eq. (2) path even when G_RP is present.
    assert tess_magnitude_from_gaia_photometry(10.0, None, 18.37) == (
        pytest.approx(10.0 - 0.430, abs=1e-12), "stassun2019-eq2-no-valid-color")

    rp, rp_error = 19.485897064208984, 0.2806749123656872
    tmag, error, inputs = gaia_tess_conditioning(
        {"phot_g_mean_mag": None, "phot_rp_mean_mag": rp, "phot_rp_mean_mag_error": rp_error})
    assert tmag == pytest.approx(rp + GAIA_RP_TESS_OFFSET_MAG, abs=1e-12)
    assert error == pytest.approx(rp_error, abs=1e-12)
    assert inputs["relation"] == GAIA_RP_TESS_RELATION
    assert inputs["rp_mag"] == pytest.approx(rp, abs=1e-12)
    assert inputs["rp_error"] == pytest.approx(rp_error, abs=1e-12)
    assert inputs["rp_tess_offset_mag"] == pytest.approx(GAIA_RP_TESS_OFFSET_MAG, abs=1e-12)
    assert inputs["relation_scenario_half_width_mag"] == pytest.approx(
        GAIA_RP_TESS_SCENARIO_HALF_WIDTH_MAG, abs=1e-12)
    assert inputs["relation_95_percent_interval_mag"] == pytest.approx(
        list(GAIA_RP_TESS_OFFSET_95_PERCENT), abs=1e-12)
    with pytest.raises(ValueError, match="needs a measured G, or G_RP"):
        gaia_tess_conditioning({"phot_g_mean_mag": None, "phot_rp_mean_mag": None})
    with pytest.raises(ValueError, match="positive measured G_RP uncertainty"):
        gaia_tess_conditioning({"phot_g_mean_mag": None, "phot_rp_mean_mag": rp})


def test_colourless_conditioning_keeps_the_measured_error_and_records_the_scenario_width():
    """Eq. (2)'s 0.6 mag is a scenario width, not a Gaussian sigma."""
    from trex.acquisition.photometry import STASSUN_2019_EQ2_CONSERVATIVE_ERROR_MAG, gaia_tess_conditioning

    tmag, error, inputs = gaia_tess_conditioning(
        {"phot_g_mean_mag": 18.5, "phot_g_mean_mag_error": 0.02})

    assert tmag == pytest.approx(18.5 - 0.430)
    assert error == pytest.approx(0.02)
    assert inputs["relation"] == "stassun2019-eq2-no-valid-color"
    assert inputs["relation_scenario_half_width_mag"] == pytest.approx(
        STASSUN_2019_EQ2_CONSERVATIVE_ERROR_MAG)
