"""The learned proposal's transit coordinates: an exact change of variables, whatever crosses the star."""

from types import SimpleNamespace

import numpy as np
import pytest

from trex.evidence import importance_proposal as proposal
from trex.evidence.nested_population import _BoundCompanionPopulation
from trex.evidence.transit_shape import TransitShape

# Two stars on either side of the mass at which the planet radius law changes.
MASSES, RADII = np.array([0.44, 1.02]), np.array([0.45, 1.25])
STARS = SimpleNamespace(marginals=None, values={"mass_solar": MASSES, "radius_solar": RADII,
                                                           "teff_k": np.array([3600.0, 5900.0])},
                        indices=lambda quantile: (np.asarray(quantile) > 0.3).astype(int))
HOST = dict(host_mass=1.02, host_radius=1.25, hosted=False, prior_coordinates=(), population=None)
PLANET = SimpleNamespace(**HOST, occultor_radius_ratio=None, use_flat_priors=False, period_days=2.7)
FLAT = SimpleNamespace(**HOST, occultor_radius_ratio=None, use_flat_priors=True, period_days=2.7)
PAIR = SimpleNamespace(**HOST, effective_period=5.3)
# A planet of the target beside a companion, a planet of that companion, and a pair among background stars.
BOUND = {"prior_coordinates": (4, 6), "population": _BoundCompanionPopulation(*[None] * 9)}
DILUTED, DILUTED_PAIR = (SimpleNamespace(**{**vars(base), **BOUND}) for base in (PLANET, PAIR))
COMPANION = SimpleNamespace(**{**vars(DILUTED), "hosted": True})
FIELD = SimpleNamespace(mass_solar=np.array([0.3, 1.1, 0.7]), radius_solar=np.array([0.3, 2.4, 0.7]),
                        tess_mag=np.array([10.2, 13.0, 15.5]), target_tess_mag=10.0, selection_mag=None)
BACKGROUND = SimpleNamespace(**{**vars(PAIR), "hosted": True, "prior_coordinates": (5,), "population": FIELD})
BEHIND = SimpleNamespace(**{**vars(PLANET), "prior_coordinates": (4, 5), "population": FIELD})


@pytest.mark.parametrize("base, stars, ndim", [
    (PLANET, STARS, 5), (PLANET, None, 4), (FLAT, STARS, 5), (PAIR, STARS, 5), (DILUTED, STARS, 8),
    (DILUTED_PAIR, STARS, 8), (COMPANION, STARS, 8), (BACKGROUND, STARS, 7), (BEHIND, STARS, 7)])
def test_transit_coordinates_invert_and_carry_their_exact_density(base, stars, ndim):
    rng = np.random.default_rng(3)
    shape = TransitShape(base, stars, ndim)
    points = 0.01 + 0.98 * rng.random((400, ndim))
    seen, log_density = shape.forward(points)

    np.testing.assert_allclose(shape.inverse(seen, points), points, rtol=0.0, atol=1e-10,
                               err_msg="the learned coordinates must lead back to the same cube point")
    step, slopes = 1e-7, np.empty((len(points), 3, 3))
    for axis in range(3):
        above, below = points.copy(), points.copy()
        above[:, axis] += step
        below[:, axis] -= step
        slopes[:, :, axis] = (shape.forward(above)[0] - shape.forward(below)[0])[:, :3] / (2.0 * step)
    np.testing.assert_allclose(np.abs(np.linalg.det(slopes)), np.exp(log_density), rtol=1e-6,
                               err_msg="the density must be the volume change of the coordinates")


@pytest.mark.parametrize("base", [PLANET, PAIR])
def test_a_proposal_learned_on_one_star_still_integrates_to_one(base):
    rng = np.random.default_rng(5)
    shape = TransitShape(base, STARS, 5)
    points = rng.random((4000, 5))
    seen = shape.forward(points)[0][:, :3]
    cloud = points[np.argsort(np.sum((seen - np.median(seen, axis=0)) ** 2, axis=1))[:1000]]
    mixture, draws, inside = proposal._draw_proposal(
        "kernel-mixture", cloud, np.full(len(cloud), 1.0 / len(cloud)), rng, 30_000, 5, (), shape)

    density = proposal._proposal_log_density("kernel-mixture", mixture, draws[inside])
    volume = np.zeros(len(draws))
    volume[inside] = np.exp(-density)
    assert abs(volume.mean() - 1.0) < 4.0 * volume.std() / np.sqrt(len(volume)), (
        "the unit cube must have volume one under the proposal's own density")
    lighter = np.mean(draws[inside, -1] < 0.3)
    assert 0.2 < lighter < 0.4, f"every star must keep its share of the draws, the lighter one got {lighter:.2f}"


def test_a_target_with_continuous_properties_keeps_the_unit_cube():
    continuous = SimpleNamespace(base=PLANET, measure=SimpleNamespace(marginals=object()), n_dimensions=7)
    assert TransitShape.of(continuous) is None
    assert TransitShape.of(SimpleNamespace(base=PAIR, measure=STARS, n_dimensions=5)).learned == [0, 1, 2, 3, 4]
    assert TransitShape.of(SimpleNamespace(base=PLANET, measure=STARS, n_dimensions=5)).learned == [0, 1, 2, 3]
