"""Inner-contact limit and adjacent partial rows of the occultation flux.

At exact conjunction the projected separation is a float64 residue of the
geometry (a/R_s * cos(i)), so a small positive separation must still count as
complete coverage instead of being compared with p - 1 exactly.
"""

import math

import numpy as np
import pytest


def _overlap_area_fraction(separation, radius_ratio):
    """Analytic circle-overlap area in units of the star's pi R^2.

    Uniform-disc geometry (Mandel & Agol 2002, Sec. 2): for separation d and
    occultor radius r,
    A = r^2 acos((d^2+r^2-1)/(2dr)) + acos((d^2+1-r^2)/(2d))
        - sqrt((-d+r+1)(d+r-1)(d-r+1)(d+r+1))/2.
    """
    d, r = separation, radius_ratio
    first = math.acos(max(-1.0, min(1.0, (d * d + r * r - 1.0) / (2.0 * d * r))))
    second = math.acos(max(-1.0, min(1.0, (d * d + 1.0 - r * r) / (2.0 * d))))
    radicand = max(0.0, (-d + r + 1.0) * (d + r - 1.0) * (d - r + 1.0) * (d + r + 1.0))
    return (r * r * first + second - 0.5 * math.sqrt(radicand)) / math.pi


def test_exact_conjunction_of_equal_radii_is_complete_occultation():
    from trex.models.orbital_mechanics import kepler_sky_geometry
    from trex.models.transit_flux import quadratic_limb_dark_flux, quadratic_transit_flux

    separation, front = kepler_sky_geometry(np.array([0.0]), 6.0, 13.7, 90.0)
    assert bool(front[0])
    # The defect trigger: cos(90 deg) is not zero in float64.
    assert 0.0 < float(separation[0]) < 1e-12
    # q1 = 0.36, q2 = 0.504 is a legal Kipping draw; before the guard a
    # 1e-16 separation left an order-0.08 flux residual.
    u1, u2 = 0.6048, -0.0048
    for z in (separation, np.array([1e-16]), np.array([1e-13])):
        actual = quadratic_limb_dark_flux(np.asarray(z), 1.0, u1, u2)
        assert actual[0] == 0.0, (
            f"p=1, z={float(np.asarray(z)[0]):.3e}: "
            f"expected exact complete coverage 0.0, got {actual[0]!r}"
        )
    flux = quadratic_transit_flux(np.array([0.0]), 6.0, 1.0, 13.7, 90.0, u1, u2)
    assert flux[0] == 0.0, f"p=1, b=0, P=6 d: expected 0.0, got {flux[0]!r}"


@pytest.mark.parametrize(
    "radius_ratio,separation",
    [(1.0, 1e-3), (1.2, 0.2001)],
)
def test_adjacent_partial_eclipse_is_not_treated_as_complete(radius_ratio, separation):
    from trex.models.transit_flux import quadratic_limb_dark_flux

    actual = float(quadratic_limb_dark_flux(np.array([separation]), radius_ratio, 0.0, 0.0)[0])
    expected = 1.0 - _overlap_area_fraction(separation, radius_ratio)
    assert actual > 0.0
    assert actual == pytest.approx(expected, abs=1e-12, rel=0), (
        f"p={radius_ratio}, z={separation}: expected partial flux {expected!r}, got {actual!r}"
    )
