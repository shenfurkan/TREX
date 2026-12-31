"""MC-pilot importance and draw-stage parity; synthetic inputs only."""
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy import stats

from trex.accelerators import _jax_models as models
from trex.evidence import evidence_escalation as escalation
from trex.stellar import stellar_relations as trex_stellar
from trex.evidence import marginal_likelihoods as ml
from trex.evidence import mc_occultors
from trex.populations import mass_ratio_priors
from trex.evidence import mc_importance as stage
from trex.evidence import nested_controls as controls
from trex.evidence import nested_evidence as nested
from trex.evidence import nested_routes
from trex.evidence import nested_importance as importance
from trex.evidence import importance_proposal
from trex.populations import priors
from trex.evidence.mc_occultors import _distinct_rows, draw_eb_occultor, draw_planet_occultor
from tests.fixtures.synthetic_observations import synthetic_trex_tp_integrand_case
from tests.trex.evidence.test_characterized_native import distribution

CELL = 2.0**-ml._QUANTILE_BISECTION_ITERATIONS


def _bisected_quantile(sampler, values):
    """The fixed-depth bisection the closed-form windows replaced."""
    lo, hi = np.zeros(values.size), np.ones(values.size)
    for _ in range(ml._QUANTILE_BISECTION_ITERATIONS):
        mid = 0.5*(lo+hi)
        below = np.asarray(sampler(mid)) < values
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return 0.5*(lo+hi)


def _unit_points(dimensions=4, value=0.5):
    return np.full((controls._IMPORTANCE_CENTRES, dimensions), value).tolist()


def test_centres_invert_the_inclination_band_and_sort_the_background():
    logw = np.array([-np.inf, -50.0, 0.0, -50.0])
    inclination = np.array([0.9, 0.4, 0.5, 0.9])
    band_low = np.full(4, 0.25)
    occultor, ecc, argument = (np.array([0.4, 0.2, 0.3, 0.4]) * scale for scale in (1.0, 2.0, 0.5))
    magnitudes = np.array([11.0, 12.0, 10.0, 11.0])
    rows = np.array([0, 1, 2, 3])
    population = {"tess_mag": magnitudes, "resolved_match": [True, False, False, False]}
    centres = stage.make_centres(logw, occultor, ecc, argument, inclination, band_low,
                                 [(rows, np.array([0.1, 0.2, 0.7, 0.4]))], population,
                                 seed=5, scenario=("BTP", True, False), target_tess_mag=10.0)
    # Equal weights sample the three finite draws; the -inf draw is excluded. Row 2 is first
    # once resolved row 0 is excluded.
    expected = np.array([
        [0.2, 0.4, 0.1, (0.4-0.25)/0.75, 2.5/3, 0.2],
        [0.3, 0.6, 0.15, (0.5-0.25)/0.75, 0.5/3, 0.7],
        [0.4, 0.8, 0.2, (0.9-0.25)/0.75, 1.5/3, 0.4],
    ])
    matches = np.all(np.isclose(centres[:, None, :], expected[None, :, :]), axis=2)
    assert np.all(matches.sum(axis=1) == 1)
    counts = matches.sum(axis=0)
    assert counts.min() >= controls._IMPORTANCE_CENTRES // 3 - 1
    assert counts.max() <= controls._IMPORTANCE_CENTRES // 3 + 1


def test_handoff_refuses_a_changed_seed_centre_or_version():
    state = stage.make_state(7, {"0": _unit_points()}, "input")
    assert stage.validate_state(state, "input", 15) == state
    with pytest.raises(ValueError):
        stage.validate_state(state, "other-input", 15)
    with pytest.raises(ValueError):
        stage.validate_state({**state, "seed": 8}, "input", 15)
    with pytest.raises(ValueError):
        stage.validate_state({**state, "centres": {"0": _unit_points(value=0.4)}}, "input", 15)
    with pytest.raises(ValueError):
        stage.validate_state({**state, "controls": {**state["controls"], "version": "old"}}, "input", 15)


def test_bound_importance_handoff_puts_the_primary_quantile_after_companion_coordinates():
    centres = stage.make_centres(
        np.array([0.]), np.array([.1]), np.array([.2]), np.array([.3]),
        np.array([.625]), np.array([.25]),
        [(np.array([.6]), np.array([.7]), np.array([.8]))], None,
        seed=5, scenario="PTP", host_quantile=np.array([.9]),
    )
    np.testing.assert_array_equal(
        centres, np.tile([.1, .2, .3, .5, .6, .7, .8, .9], (controls._IMPORTANCE_CENTRES, 1)))
    state = stage.make_state(7, {"3": centres}, "input")
    assert stage.validate_state(state, "input", 15, 1., target_distribution=distribution(False)) == state
    with pytest.raises(ValueError, match="requires 7 unit dimensions"):
        stage.validate_state(state, "input", 15, 1.)


def test_bound_handoff_keeps_all_three_continuous_host_coordinates():
    target_grid = distribution(True)
    centres = stage.make_centres(
        np.array([0.]), np.array([.1]), np.array([.2]), np.array([.3]),
        np.array([.625]), np.array([.25]),
        [(np.array([.6]), np.array([.7]), np.array([.8]))], None,
        seed=5, scenario="SEB", host_quantile=np.array([[.15, .35, .55]]),
    )
    np.testing.assert_array_equal(
        centres, np.tile([.1, .2, .3, .5, .6, .7, .8, .15, .35, .55], (controls._IMPORTANCE_CENTRES, 1)),
    )
    state = stage.make_state(7, {"7": centres}, "input")
    actual = stage.validate_state(state, "input", 15, 1., target_distribution=target_grid)
    assert actual == state, "expected the signed 10-dimensional SEB handoff unchanged"
    old = stage.make_state(7, {"7": centres[:, :8]}, "input")
    with pytest.raises(ValueError, match="requires 10 unit dimensions, got 8"):
        stage.validate_state(old, "input", 15, 1., target_distribution=target_grid)


@pytest.mark.parametrize("mass", [0.3, 1.0])
def test_bound_handoff_requires_projection_coordinate_even_if_resigned(mass):
    # Bound periods and mass ratios cannot determine a sky projection.
    old = stage.make_state(7, {"3": _unit_points(dimensions=6)}, "input")
    with pytest.raises(ValueError, match="requires 7 unit dimensions"):
        stage.validate_state(old, "input", 15, target_mass=mass)
    new = stage.make_state(7, {"3": _unit_points(dimensions=7)}, "input")
    assert stage.validate_state(new, "input", 15, target_mass=mass) == new


def test_a_missed_mode_passes_ess_and_error_but_not_the_first_stage():
    width = 0.001
    modes = np.array([[0.25, 0.25], [0.75, 0.75]])

    def likelihood(point):
        # Two equal normalized Gaussians, so the true evidence is 1 and ln Z is 0.
        terms = -0.5*np.sum(((point-modes)/width)**2, axis=1)-np.log(2*np.pi*width**2)-np.log(2.0)
        return float(np.logaddexp.reduce(terms))

    rng = np.random.default_rng(4)
    pilot = rng.normal(modes[0], width, (500, 2))
    refined = nested._run_importance_sampler(lambda x: x, likelihood, [(pilot, np.full(500, 1/500))],
                                             n_dimensions=2, random_seed=3, n_jobs=1, n_draws=20_000)
    assert refined.log_evidence == pytest.approx(np.log(0.5), abs=0.1)
    assert refined.effective_sample_size >= 100 and refined.log_evidence_error <= 0.1
    assert escalation._mc_importance_refusal(refined, refined.log_evidence, np.log(0.5), 1000.0) is None
    assert "sits below" in escalation._mc_importance_refusal(refined, refined.log_evidence, 0.0, 1000.0)
    # Sub-floor Monte Carlo errs low: a stage above it found mass, it did not miss a mode.
    assert escalation._mc_importance_refusal(refined, refined.log_evidence, -5.0, 1000.0) is None


@pytest.fixture
def refine_mc_stage(monkeypatch, tmp_path):
    draws = 1024
    monkeypatch.setattr(controls, "_IMPORTANCE_DRAWS", draws)
    monkeypatch.setattr(controls, "_IMPORTANCE_CENTRES", 32)
    monkeypatch.setattr(importance, "_IMPORTANCE_CENTRES", 32)
    monkeypatch.setattr(importance_proposal, "_IMPORTANCE_CENTRES", 32)
    monkeypatch.setattr(controls, "_IMPORTANCE_ADAPTATION_DRAWS", 256)
    monkeypatch.setattr(controls, "_IMPORTANCE_ADAPTATION_ROUNDS", 1)
    monkeypatch.setattr(nested_routes, "_run_importance_sampler", partial(importance._run_importance_sampler, n_draws=draws))

    def refine(lnz, ess, dimensions, *, sigma, period_days):
        scene = synthetic_trex_tp_integrand_case()
        scene.update(period_days=period_days, sigma=sigma)
        rng = np.random.default_rng(21)
        centres = {str(i): rng.random((controls._IMPORTANCE_CENTRES, ndim)) for i, ndim in dimensions.items()}
        state = stage.make_state(7, centres, "input")
        with models.jax.default_device(models.jax.devices("cpu")[0]):
            return stage.run_mc_importance(
                lnZ=lnz, ess=ess, state=state, n_draws=draws, input_identity="input",
                n_jobs=1, checkpoint_directory=tmp_path / "stage",
                M_s_Msun=1., R_s_Rsun=1., plx=20., contrast_separations=None, contrast_values=None,
                resolution_limit_arcsec=1., background_population=None, background_area_sq_deg=None,
                target_tess_mag=10., bin_integration_days=0., target_aperture_flux_fraction=1.,
                target_feh=0., nsamples=3, **scene,
            )

    return refine


def test_stage_follows_probability_and_failures_keep_their_monte_carlo(refine_mc_stage):
    # An EB slot 60 nats down cannot gate or flip, but its estimate may be 42 nats low;
    # one 150 nats down is outside the margin.
    lnz = np.full(15, -np.inf)
    lnz[[0, 3, 1, 2]] = -1.0, -1.5, -60.0, -150.0
    ess = {0: 1.0, 3: 99.0, 1: 1.0, 2: 1.0}
    outcome = refine_mc_stage(lnz, ess, {0: 4, 3: 7}, sigma=.02, period_days=2.)
    attempts = outcome["attempts"]
    assert list(attempts) == ["TP", "PTP", "EB"], f"expected TP, PTP, EB in order, got {attempts}"
    assert list(outcome["records"]) == ["TP"], f"expected only accepted TP, got {attempts}"
    tp = attempts["TP"]
    assert tp["status"] == "accepted", f"expected accepted TP, got {tp}"
    assert outcome["lnZ"][0] == tp["log_evidence"] != lnz[0], f"expected refined TP evidence, got {outcome['lnZ'][0]}"
    assert outcome["ess"][0] == tp["effective_sample_size"] > ess[0], f"expected refined TP ESS, got {outcome['ess'][0]}"
    assert attempts["PTP"]["status"] == "unresolved", f"expected unresolved PTP, got {attempts['PTP']}"
    assert attempts["EB"]["reason"] == "no finite MC pilot centres", f"expected absent EB centres, got {attempts['EB']}"
    np.testing.assert_array_equal(outcome["lnZ"][1:], lnz[1:])
    assert {i: outcome["ess"][i] for i in (1, 2, 3)} == {1: 1., 2: 1., 3: 99.}, f"got ESS {outcome['ess']}"


def test_stage_orders_eb_and_2p_by_weighted_probability(refine_mc_stage):
    lnz = np.full(15, -np.inf)
    lnz[[0, 1, 2]] = 0.0, -15.55, -15.70
    ess = {0: 1000.0, 1: 1.0, 2: 1.0}
    outcome = refine_mc_stage(lnz, ess, {1: 4, 2: 4}, sigma=.0005, period_days=1.)
    # G21 §2.4.1's EB prior at 2 days outweighs the slightly larger raw 1-day EB evidence.
    attempts = outcome["attempts"]
    assert list(attempts) == ["EBx2P", "EB"], f"expected EBx2P then EB, got {attempts}"
    assert all(record["status"] == "unresolved" for record in attempts.values()), f"expected unresolved EB draws, got {attempts}"
    np.testing.assert_array_equal(outcome["lnZ"], lnz)


def _radius_ratio(host_mass, host_radius):
    inverse = priors.host_mass_ratio_inverse_cdf(host_mass)

    def ratio(variates):
        secondary = inverse(variates)*host_mass
        value = np.zeros_like(secondary)
        inside = (secondary >= ml.STELLAR_RELATIONS_MASS_MIN_SOLAR) & (secondary <= ml.STELLAR_RELATIONS_MASS_MAX_SOLAR)
        value[inside] = trex_stellar.stellar_radii_in_domain(secondary[inside])/host_radius[inside]
        return value

    return ratio


@pytest.fixture
def occultor_windows(monkeypatch):
    windows = []
    draw = mc_occultors._defensive_window_draws

    def observe(rng, count, low, high, **kwargs):
        windows.append((low, high))
        return draw(rng, count, low, high, **kwargs)

    monkeypatch.setattr(mc_occultors, "_defensive_window_draws", observe)
    return windows


@pytest.mark.parametrize("hosts", [(0.8,), (0.8, 0.5)], ids=["fixed-host", "two-hosts"])
def test_window_bounds_match_plain_bisection_for_every_draw(hosts, occultor_windows):
    rng = np.random.default_rng(9)
    n = 600
    mass = rng.choice(np.array(hosts), n)
    radius = mass**0.9
    # Repeats exercise the grouping; extremes leave the tabulated range on both sides.
    low = np.round(rng.uniform(-0.1, 1.2, n), 2)
    high = low+np.round(rng.uniform(0.0, 0.5, n), 2)
    quantiles = []
    draws = draw_eb_occultor(mass, radius, None, False, None, [], [], "EB", np.zeros(n), n, 0.5*(low+high),
                            high, low, np.random.default_rng(42), None, 0., False, quantile_out=quantiles)
    ratio = _radius_ratio(mass, radius)
    bounds = [_bisected_quantile(ratio, values) for values in (low, high)]
    assert len(occultor_windows) == 1, f"expected one batched EB window, got {len(occultor_windows)}"
    np.testing.assert_allclose(occultor_windows[0], bounds, atol=CELL, rtol=0.)
    branch_high = priors.host_mass_ratio_inverse_cdf(mass).cdf(np.full(n, priors.MOE2017_Q_TWIN_THRESHOLD))
    expected, weights = ml._defensive_window_draws(np.random.default_rng(42), n, *bounds, broad_high=branch_high)
    np.testing.assert_allclose(quantiles[0], expected, atol=CELL, rtol=0)
    np.testing.assert_allclose(draws[-1], weights, atol=0., rtol=0.)


def test_window_inverses_undo_their_samplers():
    rng = np.random.default_rng(11)
    mass = rng.uniform(0.11, 3.0, 20000)
    u = rng.random(mass.size)
    np.testing.assert_allclose(priors.radius_quantile(priors.sample_rp(u, mass), mass), u, atol=1e-11)
    q = ml.host_mass_ratio_inverse_cdf(mass)
    np.testing.assert_allclose(q.cdf(q(u)), u, atol=1e-11)


def _q_branch_integral(host_mass, use_2xP, moment, q_interval=None):
    """Independent quadrature of the adopted G21 §2.4.2 broken-power-law density.

    From 0.6 Msun up the law continues to 0.075 Msun with 3/19 of its weight below the G21 floor
    (Triaud et al. 2017, DOI 10.1051/0004-6361/201730993).
    """
    edge = max(priors.MOE2017_Q_BREAK_LOW, priors.MOE2017_Q_BREAK_LOW / host_mass)
    floor = 0.075 / host_mass if host_mass >= 0.6 else edge
    middle, twin = priors.MOE2017_Q_BREAK_MID, priors.MOE2017_Q_TWIN_THRESHOLD
    p1, p2 = priors.MOE2017_Q_SLOPE_LOW, priors.MOE2017_Q_SLOPE_HIGH
    continuity = middle ** (p1 - p2) if floor < middle else 1.0
    steep = quad(lambda q: q**p2, max(floor, middle), 1.0)[0]
    twin_base = quad(lambda q: q**p2, twin, 1.0)[0]
    boost = 1.0 + priors.MOE2017_TWIN_FRACTION / (1.0 - priors.MOE2017_TWIN_FRACTION) * steep / twin_base

    def density(q):
        if q < edge:
            return 3.0 / 19.0 * q**p1
        return q**p1 if q < middle else continuity * q**p2 * (boost if q >= twin else 1.0)

    normalizer = quad(density, floor, 1.0, points=[q for q in (edge, middle, twin) if floor < q < 1.0],
                      epsabs=1e-12, epsrel=1e-12)[0]
    low, high = (max(floor, twin), 1.0) if use_2xP else (floor, twin)
    if q_interval is not None:
        low, high = max(low, q_interval[0]), min(high, q_interval[1])
    if low >= high:
        return 0.0
    return quad(lambda q: density(q) * q**moment, low, high,
                points=[q for q in (edge, middle) if low < q < high] or None, epsabs=1e-12, epsrel=1e-12)[0] / normalizer


@pytest.mark.parametrize("use_2xP", [False, True])
@pytest.mark.parametrize("window", [None, (0.01, 0.02), (0.2, 0.8), (0.9, 1.1)],
                         ids=["no-depth", "below-stellar-floor", "ordinary-window", "twin-window"])
def test_eb_branch_proposal_preserves_prior_mass_and_moment(use_2xP, window, record_property):
    """Real draw stage: both branches retain the full-q prior, including empty EB support."""
    n = 4096
    hosts = np.array([0.105, 0.2, 1.0])
    mass = np.repeat(hosts, n)
    radius, temperature = trex_stellar.stellar_relations(mass)
    low, high = (None, None) if window is None else (np.full(mass.size, value) for value in window)
    quantiles, support = [], []
    drawn = draw_eb_occultor(
        mass, radius, np.zeros(mass.size), False, temperature, [], [], "EB",
        np.zeros(mass.size), mass.size, None if window is None else 0.5 * (low + high),
        high, low, np.random.default_rng(318), support, 0.0, use_2xP, quantile_out=quantiles,
    )
    supported, secondary_mass, log_weight = drawn[0], drawn[8], drawn[9]
    q = secondary_mass / mass
    assert np.all(priors.eb_mass_ratio_support(q[supported], use_2xP)), (
        f"expected all supported ratios in the requested twin={use_2xP} branch, got {q[supported]}"
    )
    # Pilots must retain coordinates in the full prior, not in a conditional branch.
    reproduced = priors.sample_q_host_mass_ratio(quantiles[0][supported], mass[supported])
    np.testing.assert_allclose(q[supported], reproduced, rtol=2e-15, atol=0.0)
    weights = np.where(supported, np.exp(log_weight), 0.0)
    if window is not None:
        host_radii = trex_stellar.stellar_radii_in_domain(hosts)
        window_bounds = [_bisected_quantile(_radius_ratio(hosts, host_radii), np.full(hosts.size, edge))
                         for edge in window]
    for index, host in enumerate(hosts):
        group = slice(index * n, (index + 1) * n)
        branch_mass = _q_branch_integral(host, use_2xP, 0)
        for moment in (0, 2):
            values = weights[group] * q[group]**moment
            expected = _q_branch_integral(host, use_2xP, moment)
            prior_second = _q_branch_integral(host, use_2xP, 2 * moment)
            second = branch_mass * prior_second
            if window is not None and branch_mass > 0.0:
                lower, upper = (1.0 - branch_mass, 1.0) if use_2xP else (0.0, branch_mass)
                lo, hi = np.clip([bound[index] for bound in window_bounds], lower, upper)
                if hi > lo:
                    q_interval = priors.sample_q_host_mass_ratio(np.array([lo, hi]), np.full(2, host))
                    narrow_second = _q_branch_integral(host, use_2xP, 2 * moment, q_interval)
                    broad_density = ml._DEFENSIVE_PRIOR_FRACTION / (upper - lower)
                    narrow_density = broad_density + (1.0 - ml._DEFENSIVE_PRIOR_FRACTION) / (hi - lo)
                    second = narrow_second / narrow_density + (prior_second - narrow_second) / broad_density
            # Quadrature gives E_q[(p*g/q)^2]; sampled variance misses rare dyadic-endpoint tails.
            tolerance = 6.0 * np.sqrt(max(second - expected**2, 0.0) / n) + 2e-12
            assert values.mean() == pytest.approx(expected, abs=tolerance), (
                f"host {host:g}, moment {moment}: expected {expected:g} ± {tolerance:g}, got {values.mean():g}"
            )
        expected_nonempty = branch_mass > 0.0
        assert np.all(supported[group] == expected_nonempty), (
            f"host {host:g}: expected {n if expected_nonempty else 0}/{n} supported, got {supported[group].sum()}/{n}"
        )
    if window is not None:
        expected_considered = n * sum(_q_branch_integral(host, use_2xP, 0) > 0.0 for host in hosts)
        assert support[0]["draws_considered"] == expected_considered, (
            f"expected {expected_considered} considered draws, got {support}"
        )
    else:
        assert support == [{"state": "not-requested", "draws_considered": 0}], f"expected no window, got {support}"
    original_q = priors.sample_q_host_mass_ratio(np.random.default_rng(318).random(mass.size), mass)
    record_property("full_prior_branch_fraction", float(np.mean(priors.eb_mass_ratio_support(original_q, use_2xP))))
    record_property("conditional_branch_fraction", float(np.mean(supported)))


def test_stellar_mass_inverse_undoes_the_relation_where_it_rises():
    masses = np.linspace(0.11, 30.0, 40001)
    # The relation falls by 0.11% on 0.622-0.630 solar masses, where a radius has three masses.
    masses = masses[(masses < 0.6219) | (masses > 0.6301)]
    np.testing.assert_allclose(ml.stellar_masses_of_radii(ml.stellar_radii_in_domain(masses)), masses, rtol=1e-6)


def test_planet_window_bounds_match_plain_bisection_for_every_draw(occultor_windows):
    rng = np.random.default_rng(10)
    n = 600
    mass = rng.choice(np.array([0.3, 0.8]), n)
    radius = mass**0.9
    low = np.round(rng.uniform(0.0, 0.2, n), 3)
    high = low+np.round(rng.uniform(0.0, 0.2, n), 3)
    quantiles = []
    draws = draw_planet_occultor(mass, radius, n, 0.5*(low+high), high, low, np.random.default_rng(42), None, False,
                                quantile_out=quantiles)
    scale = radius*ml.Rsun/ml.Rearth
    bounds = [_bisected_quantile(lambda x: priors.sample_rp(x, mass), values*scale) for values in (low, high)]
    assert len(occultor_windows) == 1, f"expected one batched planet window, got {len(occultor_windows)}"
    np.testing.assert_allclose(occultor_windows[0], bounds, atol=CELL, rtol=0.)
    expected, weights = ml._defensive_window_draws(np.random.default_rng(42), n, *bounds)
    np.testing.assert_allclose(quantiles[0], expected, atol=CELL, rtol=0)
    np.testing.assert_allclose(draws[-1], weights, atol=0., rtol=0.)


@pytest.mark.parametrize("columns", [
    (np.full(50, 1.0), np.arange(50.0) % 7), (np.arange(50.0) % 3, np.arange(50.0) % 4),
    (np.full(50, 2.0), np.full(50, 3.0)), (np.arange(50.0) % 3, np.where(np.arange(50) % 5 == 0, np.nan, 1.0)),
    (np.where(np.arange(50) % 2 == 0, -0.0, 0.0), np.arange(50.0) % 2)])
def test_distinct_rows_match_numpy_unique(columns):
    rows, inverse = _distinct_rows(*columns)
    expected, expected_inverse = np.unique(np.column_stack(columns), axis=0, return_inverse=True)
    np.testing.assert_array_equal(rows, expected)
    np.testing.assert_array_equal(inverse.ravel(), expected_inverse.ravel())


def test_radius_polynomials_match_the_retained_splines():
    edges = np.concatenate((trex_stellar._Mass_nodes_cdwrf, trex_stellar._Mass_nodes_Torres))
    masses = np.sort(np.concatenate((np.linspace(edges.min(), edges.max(), 20_001), edges)))
    masses = masses[(masses >= trex_stellar.STELLAR_RELATIONS_MASS_MIN_SOLAR) & (masses <= trex_stellar.STELLAR_RELATIONS_MASS_MAX_SOLAR)]
    hot = masses > trex_stellar.STELLAR_RELATIONS_CDWRF_MASS_BOUNDARY_SOLAR
    expected = np.where(hot, trex_stellar._Rad_spline_Torres(masses), trex_stellar._Rad_spline_cdwrf(masses))
    np.testing.assert_allclose(trex_stellar.stellar_radii_in_domain(masses), expected, rtol=4e-15, atol=4e-15)


def test_power_law_inverse_inverts_its_integral_with_and_without_zero_exponents():
    q = np.linspace(0.2, 0.95, 40)
    for exponent in (np.full(40, -1.3), np.where(np.arange(40) % 2 == 0, 0.0, 0.8)):
        integral = mass_ratio_priors._power_law_integral(0.1, q, exponent)
        np.testing.assert_allclose(mass_ratio_priors._power_law_inverse(0.1, integral, exponent), q, rtol=2e-13)


def test_planet_eccentricity_inverse_matches_the_beta_distribution():
    x = np.concatenate(([0.0], np.linspace(1e-9, 1-1e-9, 2001)))
    expected = stats.beta.ppf(x, priors.KIPPING_2013_ECCENTRICITY_BETA_A, priors.KIPPING_2013_ECCENTRICITY_BETA_B)
    np.testing.assert_allclose(priors.sample_ecc(x, True, 5.0), expected, rtol=2e-12)
    # The last range lies below the interpolation table, where a wrapped index once returned e near 1.
    tails = np.concatenate((2.0**-np.arange(1.0, 54.0), 1.0-2.0**-np.arange(1.0, 54.0), 10.0**-np.arange(17.0, 261.0)))
    reference = stats.beta.ppf(tails, priors.KIPPING_2013_ECCENTRICITY_BETA_A, priors.KIPPING_2013_ECCENTRICITY_BETA_B)
    np.testing.assert_allclose(priors.sample_ecc(tails, True, 5.0), reference, rtol=2e-12)


def test_handoff_identity_is_equal_across_hosts_and_bound_to_inputs(tmp_path):
    """A resume on another machine holds the same files, not the same path or SIMD build."""
    from trex.app.engine import _input_identity

    def scene(path, digest="a"*64):
        return SimpleNamespace(trilegal_cache=path, background_sha256=digest, M_s_Msun=0.45,
                               contrast_provenance=None)

    radii = np.array([0.5, 0.7])
    inputs = dict(flux=np.ones(3), background_population={"radius_solar": radii})
    reference = _input_identity(scene(tmp_path/"a.csv"), inputs, 1.0)
    # A resume must tolerate ulp differences in parsed radii.
    other_host = dict(inputs, background_population={"radius_solar": np.nextafter(radii, 1.0)})
    assert _input_identity(scene(tmp_path/"b.csv"), other_host, 1.0) == reference
    assert _input_identity(scene(tmp_path/"a.csv", "b"*64), inputs, 1.0) != reference
    assert _input_identity(scene(tmp_path/"a.csv"), dict(inputs, flux=np.full(3, 2.0)), 1.0) != reference


@pytest.mark.skipif(not models.HAS_JAX_TREX, reason="JAX is unavailable")
def test_device_eccentricity_matches_the_retained_beta_inverse():
    from trex.evidence._jax_unit_integrand import _inverse_planet_eccentricity

    x = np.concatenate(([0.0], 2.0**-np.arange(1.0, 54.0), 1.0-2.0**-np.arange(1.0, 54.0),
                        np.random.default_rng(12).random(5000)))
    found = np.asarray(models.jax.vmap(_inverse_planet_eccentricity)(x))
    np.testing.assert_allclose(found, priors.sample_ecc(x, True, 5.0), rtol=1e-13, atol=1e-300)
    # Below the table e = exp(L) with |L| up to 660, which scales double rounding to about 1.5e-13 each side.
    tail = 10.0**-np.arange(17.0, 261.0)
    found = np.asarray(models.jax.vmap(_inverse_planet_eccentricity)(tail))
    np.testing.assert_allclose(found, priors.sample_ecc(tail, True, 5.0), rtol=5e-13, atol=1e-300)
    assert np.isnan(np.asarray(models.jax.vmap(_inverse_planet_eccentricity)(np.array([-0.1, 1.0])))).all()


def test_tempering_exponent_reaches_the_target_or_stays_at_one():
    log_weights = np.array([0.0, -30.0, -30.0, -30.0, -30.0, -30.0])
    assert stage.tempering_exponent(np.zeros(6), 3.0) == 1.0
    power = stage.tempering_exponent(log_weights, 3.0)
    weights = np.exp(power*log_weights)
    assert 0.0 < power < 1.0 and weights.sum()**2/np.sum(weights**2) == pytest.approx(3.0, abs=1e-6)


def test_cpu_host_refines_instead_of_marking_scenarios_unavailable(refine_mc_stage):
    """A host without an admitted accelerator still runs the declared CPU stage."""
    lnz = np.array([-1.0])
    ess = {0: 1.0}
    outcome = refine_mc_stage(lnz, ess, {0: 4}, sigma=.02, period_days=2.)
    attempts = outcome["attempts"]
    assert list(attempts) == ["TP"], f"expected exactly one TP attempt, got {attempts}"
    assert attempts["TP"]["status"] == "accepted", f"expected accepted CPU refinement, got {attempts['TP']}"
    assert attempts["TP"]["reason"] is None, f"expected no refusal, got {attempts['TP']['reason']}"
    assert attempts["TP"]["execution_backend"] == "jax-native-cpu", f"expected CPU execution, got {attempts['TP']}"
    # The attempt provenance separates the host proposal density from likelihood
    # execution and states the observed native depth; lnZ above is unchanged.
    provenance = attempts["TP"]["execution_provenance"]
    assert provenance["proposal"] == "kernel-mixture"
    assert provenance["likelihood_seconds"] > 0.0
    assert provenance["proposal_density_seconds"] >= 0.0
    assert provenance["blocks_in_flight_max"] >= 1
    assert 1.0 <= provenance["blocks_in_flight_mean"] <= provenance["blocks_in_flight_max"]
    assert provenance["blocks_capacity_max"] >= provenance["blocks_in_flight_max"]
    assert 0.0 < provenance["blocks_in_flight_utilization_mean"] <= 1.0
    assert provenance["proposal_density_centre_terms"] >= provenance["proposal_density_points"]


def test_mc_pilot_stage_uses_the_selected_proposal(refine_mc_stage, monkeypatch):
    """The env-selected family reaches the real MC-pilot attempt and its provenance."""
    monkeypatch.setenv(controls._IMPORTANCE_PROPOSAL_ENV, "probit-gaussian")
    outcome = refine_mc_stage(np.array([-1.0]), {0: 1.0}, {0: 4}, sigma=.02, period_days=2.)
    attempt = outcome["attempts"]["TP"]
    assert attempt["execution_provenance"]["proposal"] == "probit-gaussian"
    assert attempt["n_centres"] == 1



def test_stage_scalar_integrand_recovers_a_known_unit_evidence(monkeypatch):
    """Without a native callback the stage integrates the scalar float64 likelihood.

    A normalized 2-D Gaussian wholly inside the unit cube integrates to one, so
    its evidence is exactly 0 nats; the defensive proposal is a different object.
    """
    mode, width = np.array([0.31, 0.72]), 0.02

    def log_likelihood(point):
        return float(-0.5*np.sum(((point-mode)/width)**2) - np.log(2.0*np.pi*width**2))

    rng = np.random.default_rng(21)
    pilot = rng.normal(mode, width, (controls._IMPORTANCE_CENTRES, 2))
    monkeypatch.setattr(controls, "_IMPORTANCE_ADAPTATION_DRAWS", 20_000)
    monkeypatch.setattr(controls, "_IMPORTANCE_ADAPTATION_ROUNDS", 2)
    token = stage.native_stage.set(("test-stage", "identity", stage.stage_controls()))
    try:
        refined = nested._run_importance_sampler(
            lambda point: point, log_likelihood,
            [(pilot, np.full(controls._IMPORTANCE_CENTRES, 1.0 / controls._IMPORTANCE_CENTRES))],
            n_dimensions=2, random_seed=3, n_jobs=1, n_draws=20_000, native_integrand=None)
    finally:
        stage.native_stage.reset(token)
    assert refined.log_evidence == pytest.approx(0.0, abs=0.1)
    assert refined.execution_provenance["backend"] == "scalar-cpu"
    assert refined.effective_sample_size >= 100


def test_ess_one_pilot_spreads_and_passes_reach_a_narrow_mode(monkeypatch):
    """The low-scatter control: one pilot draw dominated and the kernel covariance was singular."""
    rng = np.random.default_rng(13)
    mode, width = np.array([0.31, 0.72]), 0.002
    points = rng.random((200_000, 2))

    def log_likelihood(x):
        return -0.5*np.sum(((x-mode)/width)**2, axis=1) - np.log(2.0*np.pi*width**2)

    logw = log_likelihood(points)
    plain = np.exp(logw-np.max(logw))
    assert plain.sum()**2/np.sum(plain**2) < 200.0
    power = stage.tempering_exponent(logw, controls._IMPORTANCE_PILOT_ESS)
    weights = np.exp(power*(logw-np.max(logw)))
    weights /= weights.sum()
    monkeypatch.setattr(controls, "_IMPORTANCE_ADAPTATION_DRAWS", 20_000)
    samples, adapted, passes = importance._adapt_proposal(
        points, weights, log_likelihood, rng,
        timings={"proposal_density_seconds": 0.0, "likelihood_seconds": 0.0})
    assert passes[-1]["exponent"] == 1.0 and len(passes) <= controls._IMPORTANCE_ADAPTATION_ROUNDS
    assert np.average(samples, axis=0, weights=adapted) == pytest.approx(mode, abs=3*width)
    # Fresh draws from the frozen proposal recover the unit integral: adaptation shaped, it did not bias.
    mixture = importance_proposal._kernel_mixture(samples, adapted, rng, regularize=True)
    draws, inside = importance_proposal._mixture_draws(mixture, rng, 200_000, 2)
    log_w = log_likelihood(draws[inside]) - importance_proposal._mixture_log_density(mixture, draws[inside])
    assert np.exp(log_w).sum()/200_000 == pytest.approx(1.0, abs=0.02)


def test_stage_covers_near_scenarios_however_small_their_estimate():
    """A scenario with ESS 1 is staged even when its first-stage estimate is negligible."""
    lnZ = np.array([-112.4, -153.8, -700.0, -np.inf])
    ess = {0: 5000.0, 1: 1.0, 2: 1.0, 3: 1.0}
    assert escalation.stage_scenarios(lnZ, ess) == [1, 3]
    # No finite draws do not prove either prior support is empty.
    assert escalation.stage_scenarios(np.full(2, -np.inf), {0: 1.0, 1: 1.0}) == [0, 1]


def test_stage_outcome_survives_the_handoff_exactly():
    from trex.evidence.monte_carlo_state import _portable_importance, _restore_importance

    outcome = {"lnZ": np.array([-70.73, -np.inf]), "ess": {0: 37772.0, 1: 0.0},
               "records": {"TP": {"log_evidence": -70.73}}, "attempts": {"TP": {"status": "accepted"}}}
    state = {"mc_importance_outcome": _portable_importance(outcome)}
    restored = _restore_importance(state, 2)
    np.testing.assert_array_equal(restored["lnZ"], outcome["lnZ"])
    assert restored["ess"] == outcome["ess"] and restored["records"] == outcome["records"]
    assert _restore_importance({}, 2) is None
    with pytest.raises(ValueError, match="MC importance outcome is malformed") as caught:
        _restore_importance(state, 3)
    assert "another scenario set" in str(caught.value.__cause__)
