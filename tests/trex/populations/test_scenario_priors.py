"""Scenario priors against expectations derived outside the implementation.

Each expected value comes from the cited paper's formula, evaluated here by an
independent route (numerical quadrature or the retained TESS response read
directly), never from the production helpers under test.
"""

from importlib import resources

import numpy as np
import pytest
from astropy import constants
from scipy.integrate import quad

from trex.evidence.marginal_likelihoods import compute_fpp_nfpp, scenario_period_log_priors
from trex.populations import priors
from trex.populations import radius_prior
from trex.stellar_light import passband as trex_passband

# These checks assert structural prior-support and policy equivalence, not
# Monte Carlo precision.  One small draw shape lets every engine call reuse
# the same compiled kernels instead of paying a fresh JAX compile per test.
N_DRAWS = 8
NSAMPLES = 2


def _g21_density(period, planet):
    """G21 Sect. 2.4.1 unnormalized broken power laws, continuous at the break [P in days]."""
    if planet:  # dN/dP ~ P^1.5 below 10 d, flat above
        return period ** 1.5 if period <= 10.0 else 10.0 ** 1.5
    return 0.3 ** -4.5 * period ** 5 if period <= 0.3 else period ** 0.5  # EB: P^5 below 0.3 d, P^0.5 above


def _g21_prior_by_quadrature(period, planet):
    def integral(low, high):
        return quad(_g21_density, low, high, args=(planet,), points=[0.3, 10.0], limit=200, epsabs=0, epsrel=1e-13)[0]

    return integral(period - 0.1, period + 0.1) / integral(0.1, 50.0)


@pytest.mark.parametrize("period", [1.0, 5.0, 10.0, 20.0])
def test_g21_period_priors_match_quadrature_of_the_paper_power_laws(period):
    assert priors.planet_period_prior(period) == pytest.approx(_g21_prior_by_quadrature(period, True), rel=1e-11)
    assert priors.eb_period_prior(period) == pytest.approx(_g21_prior_by_quadrature(period, False), rel=1e-11)


def test_g21_period_bins_use_only_the_overlap_with_the_published_density():
    for planet, prior in ((True, priors.planet_period_prior), (False, priors.eb_period_prior)):
        normalizer = quad(_g21_density, 0.1, 50.0, args=(planet,), points=[0.3, 10.0])[0]
        for low, period, high in ((0.1, 0.1, 0.2), (49.9, 50.0, 50.0), (49.95, 50.05, 50.0)):
            expected = quad(_g21_density, low, high, args=(planet,))[0] / normalizer
            assert prior(period) == pytest.approx(expected, rel=1e-11), (planet, period, prior(period))
        for period in (50.1, 60.0, 6000.0):
            assert prior(period) == 0.0, (planet, period, prior(period))
            assert priors.scenario_period_log_prior(period, planet) == -np.inf


@pytest.mark.slow
def test_g21_period_support_defers_instead_of_counting_structural_zeros():
    from tests.fixtures.synthetic_observations import (
        synthetic_trex_background_integrand_population, synthetic_trex_tp_integrand_case,
    )
    from trex.evidence.marginal_likelihoods import (
        NEIGHBOR_SCENARIO_NAMES,
        calc_target_evidences,
        prior_unsupported_scenarios,
    )
    from trex.evidence.scenario_table import TARGET_SCENARIO_NAMES

    scene = synthetic_trex_tp_integrand_case()
    scene["period_days"] = 50.07
    names = (*TARGET_SCENARIO_NAMES, *NEIGHBOR_SCENARIO_NAMES)
    ess, fits = {}, {}
    lnz, status = calc_target_evidences(
        **scene, depth_ppm=1000.0, target_aperture_flux_fraction=0.8,
        M_s_Msun=1.0, R_s_Rsun=1.0, target_teff_k=5750.0, target_feh=0.0,
        n_draws=N_DRAWS, random_seed=1729, nsamples=NSAMPLES, plx=10.0, resolution_limit_arcsec=1.0,
        target_tess_mag=11.0, background_area_sq_deg=0.1,
        background_population=synthetic_trex_background_integrand_population(),
        nearby_stars=[{"source_id": "synthetic", "M_s": 0.6, "R_s": 0.6, "aperture_flux_fraction": 0.2}],
        ess_out=ess, representative_fit_out=fits,
    )
    unsupported = prior_unsupported_scenarios(scene["period_days"], lnz.size)
    expected = {2, 5, 8, 11, 14, 17}
    assert status == "prior-unsupported" and lnz.size == len(names), (status, lnz)
    assert set(unsupported) == expected
    assert [names[index] for index in sorted(unsupported)] == [
        "EBx2P", "PEBx2P", "SEBx2P", "DEBx2P", "BEBx2P", "NEBx2P"]
    for index in sorted(unsupported):
        assert np.isneginf(lnz[index]), (index, lnz[index])
        assert index not in ess, (index, ess)
        assert fits[index]["status"] == "prior-unsupported"
        assert "density is zero" in fits[index]["reason"]
        assert "0.1-100 d" in fits[index]["reason"]
    for index in set(range(lnz.size)) - expected:
        assert np.isfinite(lnz[index]), (index, lnz[index])
    before = lnz.copy()
    fpp, nfpp, probabilities, normalized = compute_fpp_nfpp(
        lnz, ess, period_days=scene["period_days"])
    assert normalized == "prior-unsupported", normalized
    assert np.isnan(fpp) and np.isnan(nfpp)
    np.testing.assert_array_equal(lnz, before)


@pytest.mark.slow
def test_status_and_evidence_do_not_depend_on_representative_fit_records():
    """Structurally unsupported periods are reported whether or not fit records are kept."""
    from tests.fixtures.synthetic_observations import (
        synthetic_trex_background_integrand_population, synthetic_trex_tp_integrand_case,
    )
    from trex.evidence.marginal_likelihoods import calc_target_evidences

    scene = synthetic_trex_tp_integrand_case()
    common = dict(
        depth_ppm=1000.0, target_aperture_flux_fraction=0.8,
        M_s_Msun=1.0, R_s_Rsun=1.0, target_teff_k=5750.0, target_feh=0.0,
        n_draws=N_DRAWS, random_seed=1729, nsamples=NSAMPLES, plx=10.0,
        resolution_limit_arcsec=1.0, target_tess_mag=11.0,
        background_area_sq_deg=0.1,
        background_population=synthetic_trex_background_integrand_population(),
    )
    for period, expected_status in ((5.0, "ok"), (30.0, "ok"), (50.07, "prior-unsupported")):
        fits: dict = {}
        with_records, status_with = calc_target_evidences(
            **{**scene, "period_days": period}, **common, representative_fit_out=fits)
        without_records, status_without = calc_target_evidences(
            **{**scene, "period_days": period}, **common)
        assert status_with == status_without == expected_status, (
            period, status_with, status_without)
        np.testing.assert_array_equal(without_records, with_records)


@pytest.mark.slow
def test_prior_unsupported_scenario_survives_a_checkpoint_resume(tmp_path):
    """A stale sampled entry must not turn a structural zero into evidence."""
    from tests.fixtures.synthetic_observations import (
        synthetic_trex_background_integrand_population, synthetic_trex_tp_integrand_case,
    )
    from trex.evidence.marginal_likelihoods import NEIGHBOR_SCENARIO_NAMES, calc_target_evidences
    from trex.evidence.scenario_table import TARGET_SCENARIO_NAMES
    from trex.evidence.monte_carlo_state import InitialMonteCarloRecovery

    scene = synthetic_trex_tp_integrand_case()
    scene["period_days"] = 50.07
    draws = N_DRAWS
    recovery = InitialMonteCarloRecovery(
        tmp_path, "prior-support-test", 1729, draws, 18, None, resume=False)
    recovery.save(
        2, lnZ=-12.0, ess=[250.0], state=[{}], fallback=[],
        fit={"scenario_index": 2, "n_draws": draws, "ln_evidence": -12.0},
        centres=[], ldc=[],
    )
    ess, fits = {}, {}
    lnz, status = calc_target_evidences(
        **scene, depth_ppm=1000.0, target_aperture_flux_fraction=0.8,
        M_s_Msun=1.0, R_s_Rsun=1.0, target_teff_k=5750.0, target_feh=0.0,
        n_draws=draws, random_seed=1729, nsamples=NSAMPLES, plx=10.0,
        resolution_limit_arcsec=1.0, target_tess_mag=11.0,
        background_area_sq_deg=0.1,
        background_population=synthetic_trex_background_integrand_population(),
        nearby_stars=[{"source_id": "synthetic", "M_s": 0.6, "R_s": 0.6,
                       "aperture_flux_fraction": 0.2}],
        ess_out=ess, representative_fit_out=fits, initial_mc_recovery=recovery,
    )
    assert status == "prior-unsupported"
    assert lnz.size == len(TARGET_SCENARIO_NAMES) + len(NEIGHBOR_SCENARIO_NAMES)
    assert np.isneginf(lnz[2]), lnz[2]
    assert 2 not in ess, ess
    assert fits[2]["status"] == "prior-unsupported"
    assert "density is zero" in fits[2]["reason"]


@pytest.mark.slow
def test_missing_background_mask_follows_g21_like_an_all_unresolved_mask():
    from tests.fixtures.synthetic_observations import (
        synthetic_trex_background_integrand_population, synthetic_trex_tp_integrand_case,
    )
    from trex.evidence.marginal_likelihoods import calc_target_evidences

    scene = synthetic_trex_tp_integrand_case()

    def evidences(population):
        fits, ess = {}, {}
        lnz, status = calc_target_evidences(
            **scene, depth_ppm=1000.0, target_aperture_flux_fraction=0.8,
            M_s_Msun=1.0, R_s_Rsun=1.0, target_teff_k=5750.0, target_feh=0.0,
            n_draws=N_DRAWS, random_seed=1729, nsamples=NSAMPLES, plx=10.0,
            resolution_limit_arcsec=1.0, target_tess_mag=11.0,
            background_area_sq_deg=0.1, background_population=population,
            representative_fit_out=fits, ess_out=ess,
        )
        return lnz, status, fits, ess

    absent = dict(synthetic_trex_background_integrand_population())
    absent.pop("unresolved_mask")
    declared = {**absent, "unresolved_mask": np.ones(np.asarray(absent["mass_solar"]).shape, dtype=bool)}
    lnz_absent, status_absent, fits_absent, _ = evidences(absent)
    lnz_declared, status_declared, _, _ = evidences(declared)
    assert status_absent == status_declared == "ok", (status_absent, status_declared)
    np.testing.assert_array_equal(lnz_absent, lnz_declared)
    for index in (9, 10, 11, 12, 13, 14):
        assert fits_absent[index]["status"] != "unavailable", fits_absent[index]


_RADIUS_MAX = 30.0
_RADIUS_TAIL_FRACTION = 22.0 / 4832.0


def _radius_tail_scale():
    """Taper scale yielding the documented 22/4832 tail mass above 20 R_earth."""
    from scipy.optimize import brentq

    def tail_fraction(scale):
        def density(radius):
            if radius <= 3.0:
                return 1.0
            if radius <= 6.0:
                return (radius / 3.0) ** -4.0
            if radius <= 20.0:
                return (6.0 / 3.0) ** -4.0 * (radius / 6.0) ** -0.5
            return ((6.0 / 3.0) ** -4.0 * (radius / 6.0) ** -0.5
                    * np.exp(-(radius - 20.0) / scale))

        total = quad(density, 0.5, 30.0, points=[3.0, 6.0, 20.0], epsabs=1e-15, epsrel=1e-12)[0]
        tail = quad(density, 20.0, 30.0, epsabs=1e-15, epsrel=1e-12)[0]
        return tail / total

    return brentq(lambda scale: tail_fraction(scale) - _RADIUS_TAIL_FRACTION, 0.01, 5.0, xtol=1e-14)


_RADIUS_TAIL_SCALE = _radius_tail_scale()


def _radius_density(radius, middle_slope):
    """Continuous G21 Eqs. 10–11 density with TREX's tapered upper tail [Earth radii]."""
    if radius <= 3.0:
        return 1.0
    if radius <= 6.0:
        return (radius / 3.0) ** middle_slope
    if radius <= 20.0:
        return (6.0 / 3.0) ** middle_slope * (radius / 6.0) ** -0.5
    return ((6.0 / 3.0) ** middle_slope * (radius / 6.0) ** -0.5
            * np.exp(-(radius - 20.0) / _RADIUS_TAIL_SCALE))


def _radius_cdf_by_quadrature(radius, middle_slope):
    if radius <= 0.5:
        return 0.0
    if radius >= _RADIUS_MAX:
        return 1.0

    def integral(upper):
        points = [point for point in (3.0, 6.0, 20.0) if 0.5 < point < upper]
        return quad(_radius_density, 0.5, upper, args=(middle_slope,), points=points)[0]

    return integral(radius) / integral(_RADIUS_MAX)


def _solar_mass_ratio_integrals():
    """Moe & Di Stefano (2017) Fig. 2 broken power law and twin excess at 1 Msun."""
    small = quad(lambda q: (q / 0.3) ** 0.3, 0.1, 0.3)[0]
    large = quad(lambda q: (q / 0.3) ** -0.5, 0.3, 1.0)[0]
    base_twins = quad(lambda q: (q / 0.3) ** -0.5, 0.95, 1.0)[0]
    excess = large * 0.30 / 0.70
    return small, large, base_twins, excess


def _solar_twin_mass_by_quadrature():
    small, large, base_twins, excess = _solar_mass_ratio_integrals()
    return (base_twins + excess) / (small + large + excess)


@pytest.mark.parametrize("radius_floor", [0.5, 6.0, 21.0])
def test_fixed_likelihood_scenario_odds_match_joint_support_integral(radius_floor):
    """Unit likelihood on prescribed support; matched geometry and no outer source."""
    period = 4.0
    planet_support = 1.0 - _radius_cdf_by_quadrature(radius_floor, -4)
    small, large, base_twins, excess = _solar_mass_ratio_integrals()
    ordinary_support = (small + large - base_twins) / (small + large + excess)
    ln_z = np.full(15, -np.inf)
    masses = np.array([planet_support, ordinary_support, 1.0 - ordinary_support])
    np.log(masses, out=ln_z[:3], where=masses > 0)
    fpp, nfpp, actual, status = compute_fpp_nfpp(ln_z, period_days=period)

    twin = _solar_twin_mass_by_quadrature()
    expected = np.array([
        _g21_prior_by_quadrature(period, True) * (1.0 - _radius_cdf_by_quadrature(radius_floor, -4)),
        _g21_prior_by_quadrature(period, False) * (1.0 - twin),
        _g21_prior_by_quadrature(2.0 * period, False) * twin,
    ])
    expected /= expected.sum()
    assert status == "ok", f"expected normalized evidence, got {status}"
    np.testing.assert_allclose(actual, np.pad(expected, (0, 12)), rtol=1e-11, atol=1e-15)
    assert fpp == pytest.approx(expected[1:].sum(), rel=1e-11), f"expected combined binary mass, got {fpp}"
    assert nfpp == 0.0, f"expected no nearby hosts, got {nfpp}"


@pytest.mark.parametrize("mass, middle_slope", [(0.63, -7), (1.0, -4)])
@pytest.mark.parametrize("flat", [False, True])
def test_numpy_and_jax_radius_transforms_match_integrated_support(mass, middle_slope, flat):
    from trex.accelerators import _jax_models as models
    from trex.evidence._jax_unit_integrand import _planet_radius_quantile

    radii = np.array([0.5, 2.0, 3.0, 4.2, 6.0, 10.0, 19.9, 20.0, 20.75, 22.0])
    quantiles = ((radii - 0.5) / (_RADIUS_MAX - 0.5) if flat else
                 np.array([_radius_cdf_by_quadrature(radius, middle_slope) for radius in radii]))
    np.testing.assert_allclose(priors.sample_rp(quantiles, mass, flat), radii, rtol=2e-12, atol=1e-14)
    with models.jax.default_device(models.jax.devices("cpu")[0]):
        native = models.jax.jit(_planet_radius_quantile, static_argnums=2)
        np.testing.assert_allclose(native(quantiles, mass > 0.63, flat), radii, rtol=2e-12, atol=1e-14)
    assert float(priors.sample_rp(1.0, mass, flat)) == _RADIUS_MAX, "upper endpoint must be 30 Earth radii"
    if not flat and mass > 0.63:
        assert 1.0 - float(priors.radius_quantile(20.0, mass)) == pytest.approx(22.0 / 4832.0, rel=1e-11)


@pytest.mark.parametrize("occurrence", [0.1, 1.0, priors.G21_FGKM_OCCURRENCE_ODDS_LOW, 30.0])
def test_occurrence_opt_in_reweights_fixed_evidence_without_reassigning_hosts(occurrence):
    period = 4.0
    # Include all six planet slots and never confuse a planet off the target with a TP.
    planet = np.arange(18) % 3 == 0
    twice = np.arange(18) % 3 == 2
    target_planet = [0, 3, 9]
    evidence = np.linspace(0.1, 0.9, 18)
    evidence[12] = 0.0  # An occurrence boost cannot restore absent planet support.
    ln_z = np.log(evidence, where=evidence > 0, out=np.full(18, -np.inf))
    stored_period = scenario_period_log_priors(period, len(evidence))
    proposed_period = np.array([
        priors.scenario_period_log_prior(period, p, double, planet_to_eb_occurrence=occurrence)
        for p, double in zip(planet, twice, strict=True)
    ])
    fpp, nfpp, probabilities, status = compute_fpp_nfpp(
        ln_z + (proposed_period - stored_period), period_days=period)

    weights = evidence * [
        _g21_prior_by_quadrature(2 * period if double else period, p) * (occurrence if p else 1.0)
        for p, double in zip(planet, twice, strict=True)
    ]
    expected = weights / weights.sum()
    assert status == "ok", f"expected normalized evidence, got {status}"
    np.testing.assert_allclose(probabilities, expected, rtol=1e-11, atol=1e-15)
    assert fpp == pytest.approx(1.0 - expected[target_planet].sum()), f"unexpected target-host FPP: {fpp}"
    assert nfpp == pytest.approx(expected[15:].sum()), f"unexpected nearby-host NFPP: {nfpp}"


@pytest.mark.parametrize("invalid", [0.0, -1.0, np.nan, np.inf, True])
def test_occurrence_odds_require_a_finite_positive_ratio(invalid):
    with pytest.raises(ValueError, match="planet-to-EB occurrence odds"):
        priors.scenario_period_log_prior(4.0, True, planet_to_eb_occurrence=invalid)


def test_moe2017_eq17_eccentricity_inverts_its_power_law_above_ten_days():
    eta = 0.6 - 0.7 / (np.log10(100.0) - 0.5)  # MDS17 Eq. 17 at P = 100 d
    x = np.linspace(0.0, 0.999, 101)
    e = priors.sample_ecc(x, planet=False, P_orb=100.0)
    np.testing.assert_allclose((e / (1.0 - (2.0 / 100.0) ** (2 / 3))) ** (1.0 + eta), x,
                               rtol=1e-13, atol=1e-15)
    # Conditioning on Eq. 3 preserves the e^-0.8 slope below the upper bound.
    short = priors.sample_ecc(x, planet=False, P_orb=5.0)
    np.testing.assert_allclose((short / (1.0 - (2.0 / 5.0) ** (2 / 3))) ** 0.2, x,
                               rtol=1e-12, atol=1e-15)


def test_moe2017_roche_lobe_limit_approaches_zero_and_one():
    # Just above 2 d, Eq. 3 has slope 1/3 per day; at 2e12 d its deficit is 1e-8.
    periods = [1.0, 2.0, 2.0 + 1e-6, 2e12]
    actual = [priors.sample_ecc(np.array([np.nextafter(1.0, 0.0)]), planet=False, P_orb=p)[0]
              for p in periods]
    np.testing.assert_array_equal(actual[:2], 0.0)
    assert actual[2] == pytest.approx(1e-6 / 3.0, rel=5e-7), actual
    assert 1.0 - actual[3] == pytest.approx(1e-8, rel=1e-7), actual


def test_moe2017_short_period_has_no_prior_mass_above_the_roche_lobe_limit():
    limit = 1.0 - (2.0 / 3.0) ** (2 / 3)
    quantiles = (np.arange(4096) + 0.5) / 4096
    eccentricities = priors.sample_ecc(quantiles, planet=False, P_orb=3.0)
    count = np.count_nonzero(eccentricities > limit)
    assert count == 0, f"{count}/{quantiles.size} above Eq. 3 bound {limit}"
    assert eccentricities.max() == pytest.approx(limit, rel=1e-3)


@pytest.mark.parametrize("period,expected", [(3.0, 0.2369), (30.0, 0.8356), (300.0, 0.9646)])
def test_moe2017_roche_bound_matches_eq3_at_three_periods(period, expected):
    # Eq. 3 as retained (binstat_ApJv3.tex:150-152): e_max = 1 - (P/2 d)^(-2/3); the
    # expected values round that closed form independently of the implementation.
    limit, _ = priors.binary_eccentricity_transform_parameters(period)
    assert limit == pytest.approx(expected, abs=5e-5), f"e_max({period} d) = {limit}"


def test_moe2017_roche_bound_never_decreases_with_period():
    periods = np.geomspace(2.0, 1e7, 1024)
    limits = np.array([priors.binary_eccentricity_transform_parameters(float(value))[0]
                       for value in periods])
    decreases = np.flatnonzero(np.diff(limits) < 0.0)
    assert decreases.size == 0, (
        f"e_max decreases at P={periods[decreases[:3]]}: limits={limits[decreases[:3]]}")
    # The metamorphic draw: the same quantile never lands on a smaller orbit.
    quantile = np.array([0.37])
    drawn = np.array([priors.sample_ecc(quantile, planet=False, P_orb=float(value))[0]
                      for value in periods])
    drops = np.flatnonzero(np.diff(drawn) < -1e-15)
    assert drops.size == 0, (
        f"the same quantile draws a smaller e at P={periods[drops[:3]]}: {drawn[drops[:3]]}")
    assert limits[0] == 0.0
    # Approach to unity, never an unphysical e = 1 draw (sample_ecc rejects x = 1).
    assert 0.9999 < limits[-1] < 1.0, limits[-1]


def test_radius_prior_switches_to_the_fgk_branch_only_above_the_m_dwarf_boundary():
    boundary = radius_prior.RADIUS_PRIOR_M_DWARF_MAXIMUM_MASS_SOLAR
    assert boundary == 0.63
    radius = np.array([6.0])
    m_dwarf = priors.radius_quantile(radius, np.array([0.45]))
    assert priors.radius_quantile(radius, np.array([boundary])) == pytest.approx(m_dwarf, rel=0, abs=0)
    assert priors.radius_quantile(radius, np.array([0.64])) != pytest.approx(m_dwarf, rel=1e-3)


def _direct_tess_photon_flux(teff):
    path = resources.files("trex").joinpath("_data", "tess-response-function-v2.0.csv")
    wavelength_nm, response = np.loadtxt(path, delimiter=",", skiprows=7, unpack=True)
    wavelength_m = wavelength_nm * 1e-9
    h, c, k = constants.h.si.value, constants.c.si.value, constants.k_B.si.value
    planck = 2 * h * c ** 2 / wavelength_m ** 5 / np.expm1(h * c / (wavelength_m * k * teff))
    return np.trapezoid(response * planck * wavelength_m / (h * c), wavelength_m)  # photon-counting band


def test_band_surface_brightness_ratio_matches_a_direct_response_integral():
    expected = _direct_tess_photon_flux(4000.0) / _direct_tess_photon_flux(6000.0)
    assert trex_passband.tess_surface_brightness_ratio(4000.0, 6000.0) == pytest.approx(expected, rel=1e-4)
    assert trex_passband.tess_surface_brightness_ratio(5000.0, 5000.0) == 1.0
    # A companion below 2000 K is faint in the band, not dark.
    for cool in (600.0, 1500.0):
        expected = _direct_tess_photon_flux(cool) / _direct_tess_photon_flux(5000.0)
        assert trex_passband.tess_surface_brightness_ratio(cool, 5000.0) == pytest.approx(expected, rel=1e-4)
    with pytest.raises(ValueError):
        trex_passband.tess_surface_brightness_ratio(400.0, 5000.0)
