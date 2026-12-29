"""Compare the target's TP, EB and EBx2P probabilities with frozen TRICERATOPS results.

The independent reference used ``lnZ_TTP`` and ``lnZ_TEB``. The comparison
normalizes the same three scenarios because unresolved companions can still
contribute to the full probability. Both resolved neighbors are too faint to
produce the observed dip. A separate synthetic scene checks the analytic change
in restricted probability after subtracting one nat from the TP log likelihood.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest


FIXTURE_PATH = Path(__file__).resolve().parents[2] / "fixtures" / "triceratops_fpp_nfpp_oracle_benchmarks.json"

# Background-hosted (D*/B*) and every resolved-neighbor scenario -- -inf
# given this fixture's scene design (see module docstring). The neighbor
# slots are structurally so (a depth-feasibility comparison against a
# fixed aperture fraction); the D*/B* slots are so for every draw the
# contrast curve covers, which is all of them at this draw budget -- see
# ``_UNCOVERED_FIELD_DRAW_BUDGET`` below. Bound-companion (P*/S*, indices
# 3-8) is deliberately excluded from this set: it is not -inf and is out
# of this oracle's comparison scope (see module docstring).
_DETERMINISTICALLY_EXCLUDED_SCENARIOS = slice(9, 21)

# The production background mask is ``isfinite(limit) & (delta_mag <
# limit)``, so a draw inside the imaging's inner working angle -- where
# ``contrast_limit_at_separation`` returns nan because the curve places no
# constraint there -- is retained rather than treated as a detection. That
# is the physically correct direction (undetectable means unexcluded, and
# retaining raises FPP rather than lowering it), but it means the D*/B*
# exclusion below is a statement about the *covered* separations, not an
# identity. Separation is drawn uniformly in area to the Gaia close-pair
# boundary, so the uncovered inner disc holds prior measure
# ``(inner / Gaia-bound) ** 2`` of every draw, and the
# assertion is a coin flip once the draw budget approaches its reciprocal.
# This bounds the expected number of uncovered draws in this test, so a
# raised draw count fails here with the reason instead of flaking.
_UNCOVERED_FIELD_DRAW_BUDGET: float = 0.01

_LOG10_TOLERANCE_K: float = 3.0


def _reject_duplicate_keys(pairs):
    """Reject ambiguous oracle objects before scenario evidence is trusted."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key: {0}".format(key))
        result[key] = value
    return result


def _parse_finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("gold-standard fixture JSON must contain finite numbers")
    return parsed


def _load_fixture(path: Path = FIXTURE_PATH) -> Dict[str, object]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(
                handle,
                parse_constant=_reject_nonfinite,
                parse_float=_parse_finite_float,
                object_pairs_hook=_reject_duplicate_keys,
            )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("oracle fixture is not strict finite JSON: {0}: {1}".format(path, exc)) from exc
    if not isinstance(payload, dict):
        raise ValueError("oracle fixture must contain an object")
    _assert_finite(payload)
    return payload


def _reject_nonfinite(token: str):
    raise ValueError("gold-standard fixture JSON must not contain {0!r}".format(token))


def _assert_finite(value: object) -> None:
    if isinstance(value, dict):
        for v in value.values():
            _assert_finite(v)
    elif isinstance(value, list):
        for v in value:
            _assert_finite(v)
    elif isinstance(value, bool) or value is None or isinstance(value, str):
        return
    elif isinstance(value, (int, float)):
        try:
            finite = math.isfinite(float(value))
        except OverflowError as exc:
            raise ValueError("gold-standard fixture contains an overflowing number") from exc
        if not finite:
            raise ValueError("gold-standard fixture must contain finite numbers")
    else:
        raise ValueError("gold-standard fixture contains an unsupported JSON value")


@pytest.mark.parametrize(
    ("content", "message"),
    (
        ('{"schema_version": 2, "oracle": {"seed": 1, "seed": 2}}', "duplicate JSON key"),
        ('{"schema_version": NaN}', "strict finite JSON"),
        ('{"schema_version": 1e999}', "strict finite JSON"),
    ),
)
def test_oracle_fixture_loader_rejects_ambiguous_or_nonfinite_json(tmp_path, content, message):
    fixture_path = tmp_path / "oracle.json"
    fixture_path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        _load_fixture(fixture_path)


def _scene_kwargs(payload: Dict[str, object], n_draws: int, random_seed: int) -> Dict[str, object]:
    scene = payload["scene"]
    target = scene["target"]
    neighbor_a = scene["neighbor_a"]
    neighbor_b = scene["neighbor_b"]
    injected = scene["injected"]

    time = np.asarray(scene["time_days"], dtype=float)
    raw_flux = np.asarray(scene["raw_flux"], dtype=float)

    background_population = {
        "tess_mag": np.array([16.0, 17.0, 18.0]),
        "mass_solar": np.array([0.5, 0.4, 0.3]),
        "logg_cgs": np.array([4.6, 4.7, 4.9]),
        "teff_k": np.array([3800.0, 3500.0, 3300.0]),
        "radius_solar": np.array([0.5, 0.4, 0.3]),
        "mh_dex": np.zeros(3),
    }

    return dict(
        time=time,
        flux=raw_flux,
        sigma=float(scene["sigma_raw"]),
        period_days=float(injected["period_days"]),
        depth_ppm=float(scene["observed_depth_ppm"]),
        M_s_Msun=float(target["M_s"]),
        R_s_Rsun=float(target["R_s"]),
        u1=float(scene["target_u1"]),
        u2=float(scene["target_u2"]),
        exptime_days=float(injected["exptime_days"]),
        target_aperture_flux_fraction=float(target["aperture_fraction"]),
        n_draws=n_draws,
        contrast_separations=np.asarray(scene["contrast_separations_arcsec"], dtype=float),
        contrast_values=np.asarray(scene["contrast_values_delta_mag"], dtype=float),
        plx=float(scene["parallax_mas"]),
        target_tess_mag=float(scene["target_tess_mag"]),
        background_population=background_population,
        background_area_sq_deg=float(scene["background_area_sq_deg"]),
        nearby_stars=[
            {
                "M_s": float(neighbor_a["M_s"]), "R_s": float(neighbor_a["R_s"]),
                "aperture_flux_fraction": float(neighbor_a["aperture_fraction"]),
            },
            {
                "M_s": float(neighbor_b["M_s"]), "R_s": float(neighbor_b["R_s"]),
                "aperture_flux_fraction": float(neighbor_b["aperture_fraction"]),
            },
        ],
        random_seed=random_seed,
        nsamples=int(injected["nsamples"]),
        target_feh=float(target["Z"]),
    )


def test_trex_background_and_neighbor_scenarios_are_excluded():
    """D*/B* and both resolved neighbors must be exact -inf, verified live here.

    Both come from production code paths that evaluate a mask rather than
    integrate a likelihood: a detection mask driven by a fixed contrast
    curve, and a depth-feasibility comparison against a fixed aperture
    fraction. The neighbor slots are structurally -inf at any draw count.
    The D*/B* slots are -inf for every draw the contrast curve covers; the
    uncovered inner working angle is retained by design (see
    ``_UNCOVERED_FIELD_DRAW_BUDGET``), so the draw budget is asserted to
    keep the expected number of uncovered draws negligible before the
    exclusion itself is checked. Bound-companion (P*/S*) is deliberately
    not checked here -- see module docstring.
    """
    from trex.evidence.marginal_likelihoods import calc_target_evidences

    payload = _load_fixture()
    scene = payload["scene"]
    separations = np.asarray(scene["contrast_separations_arcsec"], dtype=float)
    from trex.foundation.constants import GAIA_DR2_CLOSE_PAIR_RESOLUTION_ARCSEC

    uncovered_measure = (
        float(np.min(separations)) / float(GAIA_DR2_CLOSE_PAIR_RESOLUTION_ARCSEC)
    ) ** 2
    n_draws = int(_UNCOVERED_FIELD_DRAW_BUDGET / uncovered_measure)
    assert n_draws > 0, "the retained curve support must permit a nonzero bounded draw budget"
    scene_kwargs = _scene_kwargs(payload, n_draws=n_draws, random_seed=1)
    expected_uncovered_draws = n_draws * uncovered_measure
    assert expected_uncovered_draws <= _UNCOVERED_FIELD_DRAW_BUDGET, (
        "at {0} draws this scene expects {1:.3g} background draws inside the "
        "imaging's inner working angle, where the contrast curve excludes "
        "nothing; the D*/B* exclusion below is then a coin flip, not a "
        "property of the mask".format(n_draws, expected_uncovered_draws)
    )
    lnZ, status = calc_target_evidences(**scene_kwargs)

    assert status == "ok"
    assert np.all(np.isneginf(lnZ[_DETERMINISTICALLY_EXCLUDED_SCENARIOS])), lnZ.tolist()


def test_trex_nfpp_is_exactly_zero_matching_the_oracle():
    """NFPP is a deterministic zero on both sides (no neighbor scenario has weight).

    Unlike FPP, NFPP sums only the neighbor-scenario probabilities (indices
    15-20), which are exact -inf regardless of draw count or the
    bound-companion out-of-scope issue documented in the module docstring,
    so this comparison is unaffected by it and stays exact.
    """
    from trex.evidence.marginal_likelihoods import calc_target_evidences, compute_fpp_nfpp

    payload = _load_fixture()
    assert float(payload["oracle"]["expected_nfpp"]) == 0.0

    lnZ, status = calc_target_evidences(**_scene_kwargs(payload, n_draws=5000, random_seed=42))
    assert status == "ok"
    _, nfpp, _, norm_status = compute_fpp_nfpp(lnZ)
    assert norm_status == "ok"
    assert nfpp == 0.0


def _restricted_fpp(lnZ_first_three: np.ndarray) -> float:
    """FPP over just (TP, EB, EBx2P), matching exactly what the oracle computes."""
    shifted = np.exp(lnZ_first_three - np.max(lnZ_first_three))
    probs = shifted / np.sum(shifted)
    return float(probs[1] + probs[2])


def test_trex_restricted_fpp_matches_the_independent_triceratops_oracle(monkeypatch):
    """TREX's TP/EB/EBx2P-restricted evidence must agree with the oracle.

    Both sides are extreme-tail Monte Carlo estimates (the injected planet
    dominates by tens of nats), so the propagated tolerance below is wide by
    construction -- it is calibrated from each side's own measured
    uncertainty, not an arbitrary constant, and still catches a
    many-orders-of-magnitude discrepancy (a wrong formula, sign error, or
    broken normalization), which is the failure mode this test exists to
    catch. This intentionally does NOT compare TREX's full (all-21-scenario)
    FPP -- see module docstring for why that comparison is not well-posed.
    """
    from trex.evidence.marginal_likelihoods import calc_target_evidences

    _restrict_to_target_hosted_scenarios(monkeypatch)
    payload = _load_fixture()
    scenarios = payload["oracle"]["per_host_scenarios"]["target"]
    oracle_fpp = float(payload["oracle"]["expected_fpp"])
    assert oracle_fpp > 0.0
    oracle_log10_fpp = math.log10(oracle_fpp)
    se_tp = float(scenarios["TP"]["lnZ_se"])
    se_ebx2p = float(scenarios["EBx2P"]["lnZ_se"])
    # FPP here is dominated by EBx2P (see the fixture's own recorded lnZ
    # values: EBx2P is many nats above EB), so d(ln FPP)/d(lnZ_x) ~= +-1 for
    # (TP, EBx2P) is a reasonable propagation; TP's own SE is much smaller
    # than EBx2P's but is still included for completeness.
    oracle_log10_se = math.sqrt(se_tp ** 2 + se_ebx2p ** 2) / math.log(10.0)

    trex_log10_fpp: List[float] = []
    for repeat_index in range(3):
        lnZ, status = calc_target_evidences(
            **_scene_kwargs(payload, n_draws=20_000, random_seed=100 + repeat_index)
        )
        assert status == "ok"
        restricted_fpp = _restricted_fpp(lnZ[0:3])
        assert restricted_fpp > 0.0, (
            "TREX's restricted FPP underflowed to exactly zero; increase "
            "n_draws or re-derive the oracle comparison at this dominance level"
        )
        trex_log10_fpp.append(math.log10(restricted_fpp))

    trex_log10_fpp_mean = float(np.mean(trex_log10_fpp))
    trex_log10_fpp_se = (
        float(np.std(trex_log10_fpp, ddof=1)) if len(trex_log10_fpp) > 1 else 0.0
    )

    combined_se = math.sqrt(oracle_log10_se ** 2 + trex_log10_fpp_se ** 2)
    log10_diff = abs(trex_log10_fpp_mean - oracle_log10_fpp)

    assert log10_diff <= _LOG10_TOLERANCE_K * combined_se, (
        "TREX restricted FPP {0:.3e} (log10={1:.3f}) diverges from the "
        "independent triceratops oracle (log10={2:.3f}) by {3:.3f} dex, "
        "exceeding the {4:.3f}-dex tolerance "
        "(oracle_log10_se={5:.3f}, trex_log10_se={6:.3f})".format(
            10 ** trex_log10_fpp_mean, trex_log10_fpp_mean, oracle_log10_fpp,
            log10_diff, _LOG10_TOLERANCE_K * combined_se, oracle_log10_se, trex_log10_fpp_se,
        )
    )


def test_trex_target_scenario_dominates_tp_eb_ebx2p(monkeypatch):
    """Sanity floor: the injected planet must be recovered as the top of TP/EB/EBx2P."""
    from trex.evidence.marginal_likelihoods import calc_target_evidences

    _restrict_to_target_hosted_scenarios(monkeypatch)
    payload = _load_fixture()
    lnZ, status = calc_target_evidences(**_scene_kwargs(payload, n_draws=20_000, random_seed=7))

    assert status == "ok"
    assert lnZ[0] == np.max(lnZ[0:3])


# ---------------------------------------------------------------------------
# Likelihood sensitivity on an ambiguous injected scene
# ---------------------------------------------------------------------------

# The frozen fixture above pins an extreme-tail scene (restricted FPP ~ 1e-23),
# where the propagated tolerance is necessarily wide. The scene below keeps the
# frozen skeleton (solar 5800 K host on official's limb-darkening grid node,
# two resolved neighbours with aperture fractions below the transit depth, a
# delta-mag-20 contrast curve, 41 points spanning +/-0.2 d at 0.01-d cadence,
# P = 5 d, 2-min exposure, 20 supersamples) but injects a ~14.5 R_earth planet
# (~2 percent depth) at sigma = 5000 ppm, so EB/EBx2P genuinely compete with TP
# and the restricted FPP lands inside the decision region instead of the tail.
# sigma = 5000 ppm also leaves official's 1.5-sigma secondary-eclipse veto
# (D11) mostly inactive: its threshold sits at 0.75 percent depth.
_REGION_RP_EARTH: float = 14.5
_REGION_SIGMA: float = 5.0e-3
_REGION_NOISE_SEED: int = 20261117
_REGION_SEED: int = 20261117
_REGION_EXPTIME_DAYS: float = 0.001388888888888889
# Frozen-fixture scene constants reused verbatim (same file, scene section):
# official's own quadratic coefficients for this host, which is how D24 is
# matched by construction for the target-hosted scenarios compared here.
_REGION_U1: float = 0.3075
_REGION_U2: float = 0.2743

_REGION_BACKGROUND_POPULATION = {
    "tess_mag": np.array([16.0, 17.0, 18.0]),
    "mass_solar": np.array([0.5, 0.4, 0.3]),
    "logg_cgs": np.array([4.6, 4.7, 4.9]),
    "teff_k": np.array([3800.0, 3500.0, 3300.0]),
    "radius_solar": np.array([0.5, 0.4, 0.3]),
    "mh_dex": np.zeros(3),
}


def _region_scene() -> Dict[str, object]:
    """Build the ambiguous decision-region scene: deep injected transit + 5000 ppm noise."""
    from astropy import constants as const

    from tests.fixtures.independent_transit_model import (
        inclined_exposure_flux as _independent_light_curve,
        kepler_a_over_rs as _kepler_a_over_rs,
    )

    time = np.arange(-0.2, 0.2 + 0.005, 0.01)
    clean_flux = _independent_light_curve(
        time,
        5.0,
        _REGION_RP_EARTH * const.R_earth.cgs.value / const.R_sun.cgs.value,
        _kepler_a_over_rs(5.0, 1.0, 1.0),
        89.0,
        _REGION_U1,
        _REGION_U2,
        _REGION_EXPTIME_DAYS,
    )
    rng = np.random.default_rng(_REGION_NOISE_SEED)
    return dict(
        time=time,
        flux=clean_flux + rng.normal(0.0, _REGION_SIGMA, size=time.size),
        depth_ppm=float((1.0 - np.min(clean_flux)) * 1.0e6),
    )


def _region_scene_kwargs(scene: Dict[str, object], n_draws: int, random_seed: int) -> Dict[str, object]:
    """Frozen-skeleton scene kwargs for the region scene's arrays."""
    return dict(
        time=np.asarray(scene["time"], dtype=float),
        flux=np.asarray(scene["flux"], dtype=float),
        sigma=_REGION_SIGMA,
        period_days=5.0,
        depth_ppm=float(scene["depth_ppm"]),
        M_s_Msun=1.0,
        R_s_Rsun=1.0,
        u1=_REGION_U1,
        u2=_REGION_U2,
        exptime_days=_REGION_EXPTIME_DAYS,
        # 1.0 matches official's undiluted target-hosted treatment exactly
        # (D25 matched-input condition): official has no aperture-fraction
        # input for the TP/EB/EBx2P slots this comparison consumes, so any
        # target share below 1 would be a systematic TREX-only renormalization.
        target_aperture_flux_fraction=1.0,
        n_draws=n_draws,
        contrast_separations=np.array([0.01, 0.1, 1.0, 10.0]),
        contrast_values=np.array([20.0, 20.0, 20.0, 20.0]),
        plx=10.0,
        target_tess_mag=10.0,
        background_population=_REGION_BACKGROUND_POPULATION,
        background_area_sq_deg=0.1,
        nearby_stars=[
            {"M_s": 0.8, "R_s": 0.8, "aperture_flux_fraction": 0.002},
            {"M_s": 0.6, "R_s": 0.6, "aperture_flux_fraction": 0.001},
        ],
        random_seed=random_seed,
        nsamples=20,
        target_feh=0.0,
    )


def _restrict_to_target_hosted_scenarios(monkeypatch) -> None:
    """Keep the original slot indices and per-scenario seeds for TP/EB/EBx2P."""
    from trex.evidence import marginal_likelihoods as ml
    from trex.evidence import mc_target

    kept = {"TP", "EB", "EBx2P"}
    restricted = tuple(
        spec if name in kept else (*spec[:6], -math.inf, None, None)
        for name, spec in zip(ml.TARGET_SCENARIO_NAMES, mc_target.TARGET_SCENARIO_SPECS, strict=True)
    )
    monkeypatch.setattr(mc_target, "TARGET_SCENARIO_SPECS", restricted)
    monkeypatch.setattr(ml, "TARGET_SCENARIO_SPECS", restricted)


def _region_trex_evidences(scene: Dict[str, object], random_seed: int, n_draws: int) -> np.ndarray:
    from trex.evidence.marginal_likelihoods import calc_target_evidences

    lnZ, status = calc_target_evidences(
        **_region_scene_kwargs(scene, n_draws=n_draws, random_seed=random_seed)
    )
    assert status == "ok", "calc_target_evidences returned status {0!r}".format(status)
    assert np.all(np.isfinite(lnZ[0:3])), lnZ[0:3].tolist()
    return np.asarray(lnZ, dtype=float)


def test_decision_region_case_detects_a_one_nat_tp_likelihood_bias(monkeypatch):
    """Mutation sensitivity: a -1-nat TP likelihood bias must move ln FPP exactly.

    Wraps the production TP likelihood so every evaluation loses exactly one
    nat. Under the scalar reference path (forced here so both runs share one
    backend and stream) the draws, proposals and importance weights are
    unchanged, so lnZ_TP shifts by exactly -1 and the restricted ln FPP moves
    by the exact analytic amount -ln((1-f)/e + f) for restricted FPP f. That
    shift tests the response to a known bias. ``batch_lnL_TP`` is patched too (with
    the prepare-only call passed through) because the JAX routing compares
    the patched reference against the module's retained original and would
    otherwise disable the accelerator rather than shift it.
    """
    from trex.evidence import marginal_likelihoods as ml
    from trex.evidence import mc_scenario

    scene = _region_scene()
    _restrict_to_target_hosted_scenarios(monkeypatch)

    monkeypatch.setattr(mc_scenario, "HAS_JAX_TREX", False)
    monkeypatch.setattr(ml, "HAS_JAX_TREX", False)
    baseline = _region_trex_evidences(scene, _REGION_SEED, 10_000)
    original = mc_scenario.lnL_TP

    def shifted_lnL_TP(*args, **kwargs):
        return original(*args, **kwargs) - 1.0

    monkeypatch.setattr(mc_scenario, "lnL_TP", shifted_lnL_TP)
    monkeypatch.setattr(ml, "lnL_TP", shifted_lnL_TP)
    original_batch = mc_scenario.batch_lnL_TP

    def shifted_batch_lnL_TP(*args, **kwargs):
        if kwargs.get("_prepare_only"):
            return original_batch(*args, **kwargs)
        return original_batch(*args, **kwargs) - 1.0

    monkeypatch.setattr(mc_scenario, "batch_lnL_TP", shifted_batch_lnL_TP)
    monkeypatch.setattr(ml, "batch_lnL_TP", shifted_batch_lnL_TP)
    mutated = _region_trex_evidences(scene, _REGION_SEED, 10_000)

    baseline_fpp = _restricted_fpp(baseline[0:3])
    mutated_fpp = _restricted_fpp(mutated[0:3])
    assert 0.0 < baseline_fpp < 1.0, (
        "the mutation companion needs a restricted FPP strictly inside (0, 1) at "
        "10,000 draws, got {0}".format(baseline_fpp)
    )
    measured_shift = math.log(mutated_fpp) - math.log(baseline_fpp)
    expected_shift = -math.log((1.0 - baseline_fpp) / math.e + baseline_fpp)

    assert abs(measured_shift - expected_shift) < 1.0e-6, (
        "a -1-nat TP likelihood bias moved restricted ln FPP by {0:.9f} nats, "
        "expected exactly {1:.9f} (baseline FPP {2:.6e}, mutated {3:.6e}, "
        "lnZ_TP {4:.6f} -> {5:.6f}, EB/EBx2P must be unchanged at {6})".format(
            measured_shift, expected_shift, baseline_fpp, mutated_fpp,
            baseline[0], mutated[0], baseline[1:3].tolist(),
        )
    )
    assert abs((mutated[0] - baseline[0]) + 1.0) < 1.0e-6, (
        "lnZ_TP moved by {0:.9f} nats under an exactly -1-nat likelihood bias".format(
            mutated[0] - baseline[0]
        )
    )
    assert np.array_equal(mutated[1:3], baseline[1:3]), (
        "the TP-only mutation changed the EB/EBx2P evidences: {0} -> {1}".format(
            baseline[1:3].tolist(), mutated[1:3].tolist()
        )
    )
