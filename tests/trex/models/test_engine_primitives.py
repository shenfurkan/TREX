"""TREX stellar, photometric and orbital model primitives."""

from __future__ import annotations

import numpy as np
import pytest

from astropy import constants as const

from trex.foundation.constants import au
from trex.photometry.photometric_relations import J_Ks_to_Tmag
from trex.models.flux_calibration import companion_flux_ratio
from trex.models.flux_calibration import dilute_flux
from trex.photometry.photometric_relations import delta_mag_to_flux_ratio
from trex.models.orbital_mechanics import semi_major_axis_cgs
from trex.models.orbital_mechanics import a_over_Rs
from trex.models.orbital_mechanics import impact_parameter

# Published Stassun et al. (2018), AJ 156, 102, DOI 10.3847/1538-3881/aad050,
# Section 2.2.1.1 piecewise cubic J-Ks -> T-J coefficients, highest power first.
_STASSUN_FIRST = (1.22163, -1.74299, 1.89115, 0.0563)
_STASSUN_SECOND = (-269.372, 668.453, -545.64, 147.811)


# ============================================================================
# Funcs
# ============================================================================

def test_tmag_piecewise_boundaries_use_published_polynomials_and_reject_extrapolation():
    """Stassun (2018) defines two direct cubics; it specifies no join offset.

    The accompanying erratum (AJ 156, 183; DOI 10.3847/1538-3881/aade86)
    corrects CTL dwarf/subgiant selection, not this 2MASS-to-TESS transform.
    Therefore a test must neither require artificial continuity at
    J-Ks=0.70 nor extrapolate beyond the published [-0.1, 1.0] domain.
    """
    first_colour = 0.70
    second_colour = np.nextafter(first_colour, np.inf)
    colours = np.array([-0.1, 0.5, first_colour, second_colour, 1.0])
    J = np.zeros(colours.size)
    Ks = -colours  # exact J - Ks = colours
    expected = np.array([
        np.polyval(_STASSUN_FIRST, -0.1),
        1.22163 * 0.125 - 1.74299 * 0.25 + 1.89115 * 0.5 + 0.0563,
        np.polyval(_STASSUN_FIRST, first_colour),
        np.polyval(_STASSUN_SECOND, second_colour),
        np.polyval(_STASSUN_SECOND, 1.0),
    ])
    np.testing.assert_allclose(J_Ks_to_Tmag(J, Ks), expected, rtol=1e-14, atol=1e-14)
    for outside in (np.nextafter(-0.1, -np.inf), np.nextafter(1.0, np.inf)):
        with pytest.raises(ValueError, match="outside"):
            J_Ks_to_Tmag(np.zeros(1), -np.array([outside]))


def test_flux_helpers():
    assert companion_flux_ratio(np.array([0.5]))[0] == pytest.approx(1.0)
    diluted = dilute_flux(np.array([0.99, 0.98, 1.0]), 0.0)
    np.testing.assert_array_equal(diluted, np.array([0.99, 0.98, 1.0]))


def test_contrast_roundtrip():
    dm = np.array([1.0, 2.5, 5.0])
    fr = delta_mag_to_flux_ratio(dm)
    from trex.photometry.photometric_relations import flux_ratio_to_delta_mag
    dm_back = flux_ratio_to_delta_mag(fr)
    np.testing.assert_allclose(dm, dm_back, rtol=1e-12)


def test_keplerian():
    period_days, mass_g, radius_cm = 365.25, const.M_sun.cgs.value, const.R_sun.cgs.value
    seconds_per_day = 86400.0  # SI definition of a day
    a_expected = (const.G.cgs.value * mass_g * (period_days * seconds_per_day) ** 2 / (4 * np.pi ** 2)) ** (1 / 3)
    a = semi_major_axis_cgs(period_days, mass_g)
    assert a == pytest.approx(a_expected, rel=1e-12)
    a_rs = a_over_Rs(period_days, mass_g, radius_cm)
    assert a_rs == pytest.approx(a_expected / radius_cm, rel=1e-12)
    # 365.25 d around 1 Msun is Earth's orbit to the Julian/sidereal-year difference.
    assert abs(a / au - 1.0) < 2e-4
    # cos(90 deg) rounds at a few machine epsilons times a/R_*.
    assert impact_parameter(90.0, a_rs) == pytest.approx(0.0, abs=4 * a_rs * np.finfo(float).eps)
    assert impact_parameter(60.0, a_rs) == pytest.approx(0.5 * a_rs, rel=1e-14)
    # Winn (2010) eq. 7: eccentric conjunction separation scales by (1-e^2)/(1+e sin w).
    assert impact_parameter(60.0, a_rs, ecc=0.5, argp_deg=90.0) == pytest.approx(
        0.5 * a_rs * 0.75 / 1.5, rel=1e-14)
    with pytest.raises(ValueError):
        semi_major_axis_cgs(-1.0, mass_g)
