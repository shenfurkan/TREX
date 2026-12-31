"""Stellar relation mass domain, boundary and physical sanity controls.

Torres, Andersen & Gimenez (2010), A&ARv 18, 67,
DOI 10.1007/s00159-009-0025-1, spans 0.26-40 Msun.  The cool-dwarf branch is
the retained uncalibrated scenario grid over 0.1-0.63 Msun, continued to
0.075 Msun with Baraffe et al. (2015), A&A 577, A42,
DOI 10.1051/0004-6361/201425481, at 5 Gyr.  Out-of-domain
masses must fail closed rather than extrapolate.
"""

from __future__ import annotations

import numpy as np
import pytest

from trex.stellar.stellar_relations import (
    STELLAR_RELATIONS_CDWRF_MASS_BOUNDARY_SOLAR,
    STELLAR_RELATIONS_MASS_MAX_SOLAR,
    STELLAR_RELATIONS_HOST_MASS_MIN_SOLAR,
    STELLAR_RELATIONS_MASS_MIN_SOLAR,
    stellar_relations,
)


def test_named_mass_domain_constants_exported():
    assert STELLAR_RELATIONS_MASS_MIN_SOLAR == pytest.approx(0.075)
    assert STELLAR_RELATIONS_HOST_MASS_MIN_SOLAR == pytest.approx(0.1)
    assert STELLAR_RELATIONS_MASS_MAX_SOLAR == pytest.approx(40.0)
    assert STELLAR_RELATIONS_CDWRF_MASS_BOUNDARY_SOLAR == pytest.approx(0.63)


@pytest.mark.parametrize("mass", [0.075, 0.1, 0.3, 0.63, 1.0, 40.0])
def test_in_domain_masses_return_finite_positive_radius_and_temperature(mass):
    radii, teffs = stellar_relations(np.array([mass]))
    assert radii.shape == teffs.shape == (1,)
    assert np.isfinite(radii).all() and np.isfinite(teffs).all()
    assert radii[0] > 0.0 and teffs[0] > 0.0


def test_solar_system_analogue_and_physical_mass_ordering():
    radius, teff = stellar_relations(np.array([1.0]))
    assert 1.0 < radius[0] < 1.2
    assert 5500.0 < teff[0] < 6000.0
    masses = np.array([0.2, 0.5, 1.0, 2.0, 5.0, 10.0])
    radii, teffs = stellar_relations(masses)
    assert radii.shape == masses.shape == teffs.shape
    # Main-sequence radii and temperatures increase with mass in both branches.
    assert np.all(np.diff(radii) > 0.0)
    assert np.all(np.diff(teffs) > 0.0)


@pytest.mark.parametrize("masses", [
    np.array([0.05]),
    np.array([0.001]),
    np.array([41.0]),
    np.array([100.0]),
    np.array([0.5, 0.05]),
    np.array([-1.0]),
    np.array([0.0]),
    np.array([float("nan")]),
])
def test_out_of_domain_masses_refuse_instead_of_extrapolating(masses):
    with pytest.raises(ValueError, match="domain|finite real"):
        stellar_relations(masses)


def test_max_radii_upper_bound_still_applies_within_domain():
    radii, _ = stellar_relations(np.array([1.0]), max_radii=np.array([0.5]))
    assert radii[0] == pytest.approx(0.5)
