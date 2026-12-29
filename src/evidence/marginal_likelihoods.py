"""Vectorized Monte Carlo integration for the TREX statistical vetting engine.

Implements log-evidence estimation for all 18 astrophysical scenarios
defined in Giacalone et al. (2021, AJ, 161, 24).

Architecture:
    Each scenario-dedicated function performs the same pattern:
    1. Draw ``n_draws`` samples from astrophysical priors.
    2. Compute geometric transit probability (b, a_Rs, rp_rs).
    3. For transiting draws, evaluate the Mandel-Agol likelihood.
    4. Compute lnZ = log(mean(exp(lnL + lnprior))) via _log_mean_exp.

Units, verified source, and failure boundary
---------------------------------------------
The scenario framework is Giacalone et al. (2021), AJ 161, 24,
DOI ``10.3847/1538-3881/abc6af``. Time/period/exposure
are days; flux and sigma are normalized relative flux; depth is ppm; masses and
radii are solar/Earth units as named; semimajor axis is cm; contrast separation
is arcsec; parallax is mas; and log evidence, priors, FPP/NFPP, and scenario
probabilities are dimensionless.  Geometrically impossible draws contribute
zero weight; numerical anomalies are surfaced by the normalization status.
Missing/invalid scene values or exposure is rejected.
"""

from __future__ import annotations

import math
from typing import (
    Any as Any,
    Dict as Dict,
    Mapping as Mapping,
    Optional as Optional,
    Tuple as Tuple,
)

import numpy as np

from trex.foundation.errors import TrexEvidenceUnavailableError as TrexEvidenceUnavailableError

from trex.foundation.constants import GAIA_DR2_CLOSE_PAIR_RESOLUTION_ARCSEC as GAIA_DR2_CLOSE_PAIR_RESOLUTION_ARCSEC, Msun as Msun, Rsun as Rsun, Rearth as Rearth, G as G
from trex.foundation._numerics import _log_mean_exp as _log_mean_exp, _log_weight_ess as _log_weight_ess, phase_bin_widths as phase_bin_widths
from trex.stellar_light.host_limb_darkening import load_triceratops_tess_grid as load_triceratops_tess_grid
from trex.populations.companion_imaging import imaging_log_prior as imaging_log_prior, binary_imaging_log_prior as binary_imaging_log_prior
from trex.foundation.physical_constants import FRACTION_PER_PART_PER_MILLION as FRACTION_PER_PART_PER_MILLION, MILLIARCSECONDS_PER_ARCSECOND as MILLIARCSECONDS_PER_ARCSECOND
from trex.runtime.progress import emit_progress as emit_progress
from trex.stellar.stellar_relations import stellar_relations as stellar_relations
from trex.stellar.stellar_relations import stellar_masses_of_radii as stellar_masses_of_radii
from trex.stellar.stellar_relations import stellar_radii_in_domain as stellar_radii_in_domain
from trex.models.orbital_mechanics import semi_major_axis_cgs as semi_major_axis_cgs
from trex.foundation.physical_constants import POGSON_FLUX_EXPONENT as POGSON_FLUX_EXPONENT
from trex.models.flux_calibration import renorm_flux_to_host as renorm_flux_to_host
from trex.stellar_light.passband import tess_surface_brightness_ratio as tess_surface_brightness_ratio
from trex.stellar.stellar_relations import STELLAR_RELATIONS_MASS_MIN_SOLAR as STELLAR_RELATIONS_MASS_MIN_SOLAR
from trex.stellar.stellar_relations import STELLAR_RELATIONS_MASS_MAX_SOLAR as STELLAR_RELATIONS_MASS_MAX_SOLAR
from trex.populations.priors import (
    eb_mass_ratio_support as eb_mass_ratio_support,
    radius_quantile as radius_quantile,
    sample_rp as sample_rp,
    sample_inc as sample_inc,
    sample_ecc as sample_ecc,
    sample_w as sample_w,
    scenario_period_log_prior as scenario_period_log_prior,
    sample_q_host_mass_ratio as sample_q_host_mass_ratio,
    host_mass_ratio_inverse_cdf as host_mass_ratio_inverse_cdf,
    MOE2017_Q_DOMAIN_MINIMUM_PRIMARY_MASS_SOLAR as MOE2017_Q_DOMAIN_MINIMUM_PRIMARY_MASS_SOLAR,
    MOE2017_LOGPERIOD_DOMAIN_MIN_DAYS as MOE2017_LOGPERIOD_DOMAIN_MIN_DAYS,
    MOE2017_LOGPERIOD_MAX_DAYS as MOE2017_LOGPERIOD_MAX_DAYS,
    companion_log_separation_au as companion_log_separation_au,
    companion_population_frequency as companion_population_frequency,
    background_population_expectation as background_population_expectation,
    sample_companion_log_period as sample_companion_log_period,
    sample_companion_log_projected_separation as sample_companion_log_projected_separation,
    sample_companion_log_semimajor_axis as sample_companion_log_semimajor_axis,
    _companion_log_period_from_log_separation as _companion_log_period_from_log_separation,
    companion_log_period_from_log_projected_separation as companion_log_period_from_log_projected_separation,
    companion_hierarchical_stability_supported as companion_hierarchical_stability_supported,
    sample_q_companion as sample_q_companion,
    WINTERS_2019_M_DWARF_MAXIMUM_MASS_SOLAR as WINTERS_2019_M_DWARF_MAXIMUM_MASS_SOLAR,
)
from trex.models.likelihoods import lnL_TP as lnL_TP, lnL_EB as lnL_EB
from trex.accelerators._jax_models import HAS_JAX_TREX as HAS_JAX_TREX, batch_lnL_TP as batch_lnL_TP, batch_lnL_EB as batch_lnL_EB

from trex.evidence.mc_proposals import _window_quantile as _window_quantile
from trex.evidence.mc_proposals import _defensive_window_draws as _defensive_window_draws
from trex.evidence.mc_proposals import _per_draw_values as _per_draw_values
from trex.evidence.mc_proposals import _proposal_support_state as _proposal_support_state
from trex.evidence.mc_population import _host_grid_coefficients as _host_grid_coefficients
from trex.evidence.mc_population import _draw_bound_companion as _draw_bound_companion
from trex.evidence.mc_population import _draw_background_star as _draw_background_star
from trex.evidence.mc_scenario import _scenario_stages as _scenario_stages
from trex.evidence.mc_scenario import _eval_scenario as _eval_scenario
from trex.evidence.mc_scenario import _geometric_transit_mask as _geometric_transit_mask
from trex.evidence.mc_scenario import _ScenarioOverlap as _ScenarioOverlap
from trex.evidence.mc_scenario import MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE as MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE
# Historical re-exports: these controls moved to the Monte Carlo owner modules,
# and callers that imported them from here keep that path.
from trex.evidence.mc_scenario import _JAX_MAX_SUPPORTED_ECCENTRICITY as _JAX_MAX_SUPPORTED_ECCENTRICITY
from trex.evidence.mc_scenario import _PROPOSAL_COVERAGE_SIGMA as _PROPOSAL_COVERAGE_SIGMA
from trex.evidence.mc_scenario import _PROPOSAL_GEOMETRY_SPAN as _PROPOSAL_GEOMETRY_SPAN
from trex.evidence.mc_scenario import _record_jax_batch_fallback as _record_jax_batch_fallback
from trex.evidence.mc_scenario import _warn_jax_batch_fallback as _warn_jax_batch_fallback
from trex.evidence.mc_proposals import _DEFENSIVE_PRIOR_FRACTION as _DEFENSIVE_PRIOR_FRACTION
from trex.evidence.mc_proposals import _QUANTILE_BISECTION_ITERATIONS as _QUANTILE_BISECTION_ITERATIONS
from trex.evidence.scenario_table import _SCENARIO_NAMES as _SCENARIO_NAMES
from trex.evidence.scenario_table import N_NEIGHBOR_SCENARIOS as N_NEIGHBOR_SCENARIOS
from trex.evidence.scenario_table import N_TARGET_SCENARIOS as N_TARGET_SCENARIOS
from trex.evidence.scenario_table import NEIGHBOR_SCENARIO_NAMES as NEIGHBOR_SCENARIO_NAMES
from trex.evidence.scenario_table import TARGET_SCENARIO_SPECS as TARGET_SCENARIO_SPECS
from trex.evidence.scenario_table import _period_weighted_evidences as _period_weighted_evidences
from trex.evidence.scenario_table import prior_unsupported_scenarios as prior_unsupported_scenarios
from trex.evidence.scenario_table import scenario_period_log_priors as scenario_period_log_priors
from trex.evidence.mc_target import resolved_neighbor_host as resolved_neighbor_host
from trex.evidence.mc_target import calc_target_evidences as calc_target_evidences
from trex.evidence.scenario_table import (
    SCENARIO_TP as SCENARIO_TP,
    SCENARIO_EB as SCENARIO_EB,
    SCENARIO_EBX2P as SCENARIO_EBX2P,
    SCENARIO_PTP as SCENARIO_PTP,
    SCENARIO_PEB as SCENARIO_PEB,
    SCENARIO_PEBX2P as SCENARIO_PEBX2P,
    SCENARIO_STP as SCENARIO_STP,
    SCENARIO_SEB as SCENARIO_SEB,
    SCENARIO_SEBX2P as SCENARIO_SEBX2P,
    SCENARIO_DTP as SCENARIO_DTP,
    SCENARIO_DEB as SCENARIO_DEB,
    SCENARIO_DEBX2P as SCENARIO_DEBX2P,
    SCENARIO_BTP as SCENARIO_BTP,
    SCENARIO_BEB as SCENARIO_BEB,
    SCENARIO_BEBX2P as SCENARIO_BEBX2P,
    SCENARIO_NTP_OFFSET as SCENARIO_NTP_OFFSET,
    SCENARIO_NEB_OFFSET as SCENARIO_NEB_OFFSET,
    SCENARIO_NEBX2P_OFFSET as SCENARIO_NEBX2P_OFFSET,
    TARGET_SCENARIO_NAMES as TARGET_SCENARIO_NAMES,
)


# NUMERICAL_POLICY: routing allowance on the realized normalized mass of
# sub-floor scenarios, not a bound on their true evidence or on FPP error.
# ESS alone cannot distinguish missed support from genuinely negligible support.
# An arbitrary underestimate of evidence can turn a tiny realized probability
# into a dominant true probability after renormalization.
# The registered value remains one tenth of FPP_THRESHOLD in diagnostics;
# this convention does not guarantee that an FPP threshold cannot be crossed.
# Production escalation replaces accepted scenario estimates, but any remaining
# sub-floor MC evidence lacks a convergence certificate. Conditional diagnostic
# estimates may still be retained under this heuristic; the claim C5 reader
# must defer an unbounded residual rather than treat its small mass as proof.
MAXIMUM_UNCONVERGED_SCENARIO_PROBABILITY: float = 1.0e-3


def degenerate_evidence_scenarios(
    lnZ: np.ndarray, effective_sample_sizes: Mapping[int, float]
) -> Dict[str, float]:
    """Return the evaluated scenarios whose evidence is not a converged integral.

    The ESS mapping identifies scenarios actually sampled. An evaluated ``-inf``
    means no finite sampled weight, not a certificate that the prior is empty.
    Structurally excluded slots have no ESS entry. Return names and failing ESS.
    """
    failures: Dict[str, float] = {}
    for index, ess in effective_sample_sizes.items():
        if index < 0 or index >= len(lnZ):
            continue
        if not np.isfinite(lnZ[index]) or not math.isfinite(ess) or ess < MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE:
            failures[_SCENARIO_NAMES.get(index, "N{0}".format(index))] = float(ess)
    return failures


def unconverged_probability_mass(
    probs: np.ndarray, effective_sample_sizes: Mapping[int, float], lnZ: np.ndarray
) -> float:
    """Sum realized dimensionless masses of finite-evidence, sub-floor scenarios.

    This direct sum over ``probs`` is an estimator-routing statistic, not a bound
    on true scenario evidence or FPP error: missed support may be arbitrarily
    underestimated. ``lnZ`` is dimensionless natural-log evidence and the ESS
    values are effective draw counts. This statistic is a routing diagnostic only.
    """
    failing = degenerate_evidence_scenarios(lnZ, effective_sample_sizes)
    if not failing:
        return 0.0
    # Sorted: the sum must not depend on ESS dict order, which differs between a GPU run and a resume.
    indices = sorted(
        index
        for index in effective_sample_sizes
        if _SCENARIO_NAMES.get(index, "N{0}".format(index)) in failing and index < len(probs)
    )
    return float(np.sum(probs[indices])) if indices else 0.0


def compute_fpp_nfpp(
    lnZ: np.ndarray,
    effective_sample_sizes: Optional[Mapping[int, float]] = None,
    *,
    period_days: Optional[float] = None,
    nested_provenance: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Tuple[float, float, np.ndarray, str]:
    """Compute dimensionless conditional FPP/NFPP by normalizing log-evidences.

    Args:
        lnZ: Dimensionless natural-log evidences per scenario (index order above).
            These are prior-free stored evidences; the G21 period scenario prior
            is applied here, exactly once, and never written back into ``lnZ``.
        effective_sample_sizes: Optional per-scenario Kish effective sample
            sizes from :func:`calc_target_evidences`. When supplied, realized
            sub-floor mass above the registered routing allowance returns
            ``degenerate_evidence`` and no FPP/NFPP. A smaller residual can retain
            conditional diagnostic estimates, not an evidence-error bound or a
            C5 convergence certificate.
        period_days: Observed transit period [days].  Supplying it applies the
            G21 Sect. 2.4.1 scenario prior to every scenario before
            normalization; omitting it reproduces the historical prior-free
            normalization for callers that do not own a period.
        nested_provenance: Accepted nested estimates replacing Monte Carlo
            entries. These scenarios have their own error record and no MC ESS.

    Returns:
        (FPP, NFPP, probs, status): Dimensionless FPP, NFPP and normalized
        probability vector, plus the diagnostic routing status.
    """
    from trex.foundation._numerics import _normalize_probabilities

    values = _period_weighted_evidences(lnZ, period_days)
    if len(values) < N_TARGET_SCENARIOS:
        raise ValueError(f"scenario vector must contain at least {N_TARGET_SCENARIOS} target scenarios")
    if (len(values) - N_TARGET_SCENARIOS) % N_NEIGHBOR_SCENARIOS:
        raise ValueError(f"each resolved neighbour needs all {N_NEIGHBOR_SCENARIOS} of its scenarios")
    if effective_sample_sizes is not None:
        missing = [int(i) for i in np.flatnonzero(np.isfinite(values)) if i not in effective_sample_sizes
                   and _SCENARIO_NAMES.get(int(i), f"N{i}") not in (nested_provenance or {})]
        if missing:
            raise ValueError(f"finite scenario evidences lack effective sample sizes at indices {missing}")
    probs, norm_status = _normalize_probabilities(values)
    # A zero period-prior density is a structural exclusion, not zero sampled
    # evidence. The remaining scenarios cannot normalize into an FPP for the
    # full scenario set, so the caller receives no number.
    prior_unsupported = prior_unsupported_scenarios(period_days, len(values))
    if prior_unsupported:
        return float("nan"), float("nan"), probs, "prior-unsupported"

    zero_sampled = bool(effective_sample_sizes is not None and any(
        0 <= index < len(values) and np.isneginf(values[index])
        for index in effective_sample_sizes
    ))
    if norm_status == "all_neginf" and zero_sampled:
        return float("nan"), float("nan"), probs, "degenerate_evidence"
    if norm_status != "ok":
        # No scenario explains the data: a failed computation, not maximal FPP,
        # so no number is returned that a consumer could publish.
        return float("nan"), float("nan"), probs, norm_status

    if effective_sample_sizes is not None:
        unconverged = degenerate_evidence_scenarios(values, effective_sample_sizes)
        # Zero observed weight supplies no upper bound; the residual test must
        # allow arbitrary positive mass instead of multiplying zero by 1e4.
        from trex.evidence.decision_residual import residual_could_flip_decision

        if unconverged and (
            unconverged_probability_mass(probs, effective_sample_sizes, values)
            > MAXIMUM_UNCONVERGED_SCENARIO_PROBABILITY
            or (zero_sampled and residual_could_flip_decision(values, effective_sample_sizes))
        ):
            # The probability vector is returned unchanged so a reviewer can see
            # the collapse, but no FPP/NFPP is derived from it.
            return float("nan"), float("nan"), probs, "degenerate_evidence"

    # FPP is the normalized mass of every retained non-planet-hosted scenario.
    # Summing that mass directly is algebraically equivalent to
    # ``1 - (P_TP + P_PTP + P_DTP)`` but preserves finite low-probability false
    # scenario mass that binary64 subtraction from unity would erase. Do not
    # clip this result: a normalization anomaly must remain observable.
    n_total = len(probs)
    planet_scenario_indices = (SCENARIO_TP, SCENARIO_PTP, SCENARIO_DTP)
    false_scenario_mask = np.ones(n_total, dtype=bool)
    false_scenario_mask[list(planet_scenario_indices)] = False
    fpp = float(np.sum(probs[false_scenario_mask]))
    nfpp = float(np.sum(probs[N_TARGET_SCENARIOS:])) if n_total > N_TARGET_SCENARIOS else 0.0

    return fpp, nfpp, probs, norm_status


def compare_contrast_curve_fpp(
    contrast_curve, *, n_draws: int, random_seed: int, resolution_limit_arcsec: float, **evidence_inputs,
) -> dict:
    """Run paired Monte Carlo FPP/NFPP diagnostics using reference TESS light.

    Collier et al. (2026), DOI 10.3847/1538-3881/aea4aa, Methods, Dual-Contrast
    Mode: evaluate the same seed with and without the measured curve. Pass the
    scientific inputs of ``calc_target_evidences``; the independent unresolved
    separation limit [arcsec] must be fixed in both arms. The curve must use
    native TESS contrasts [mag], as must the background population. Unavailable
    or degenerate arms keep their evidence and status but have no FPP/NFPP or
    paired difference.
    """
    from trex.populations.background import declared_background_selection
    from trex.populations.companion_imaging import ContrastCurve
    from trex.stellar_light.host_limb_darkening import CANONICAL_TESS_BAND_ID

    if (not isinstance(contrast_curve, ContrastCurve)
            or contrast_curve.band_id not in ("TESS", CANONICAL_TESS_BAND_ID)
            or not contrast_curve.source):
        raise ValueError("contrast comparison requires a curve with a declared TESS band and source")
    if (isinstance(random_seed, (bool, np.bool_)) or not isinstance(random_seed, (int, np.integer))
            or random_seed < 0):
        raise ValueError("contrast comparison requires a nonnegative integer seed")
    if resolution_limit_arcsec is None:
        raise ValueError("contrast comparison requires an independent unresolved separation limit")
    if (evidence_inputs.get("stellar_light") is not None
            or evidence_inputs.get("joint_observations") is not None):
        raise ValueError("contrast comparison requires the reference TESS light model")
    population = evidence_inputs.get("background_population")
    if population is not None:
        # The background prior computes its contrasts in the selection band.
        selection = declared_background_selection(
            population, target_tess_mag=evidence_inputs.get("target_tess_mag"),
        )
        if not selection.legacy_tess:
            raise ValueError("contrast comparison requires TESS-band background contrasts")
    if evidence_inputs.keys() & {
        "contrast_separations", "contrast_values", "initial_mc_recovery",
        "ess_out", "ldc_provenance", "support_state_out", "jax_fallback_out",
        "representative_fit_out", "importance_centres_out",
    }:
        raise ValueError("contrast comparison owns its curve, evidence outputs and checkpoint handling")

    arms = {}
    for label, curve in (("with_contrast", contrast_curve), ("without_contrast", None)):
        ess, fits = {}, {}
        lnz, status = calc_target_evidences(
            **evidence_inputs, n_draws=n_draws, random_seed=random_seed, ess_out=ess,
            representative_fit_out=fits,
            resolution_limit_arcsec=resolution_limit_arcsec,
            contrast_separations=None if curve is None else curve.separations,
            contrast_values=None if curve is None else curve.contrasts,
        )
        fpp = nfpp = None
        if status == "ok" and any(row.get("status") == "unavailable" for row in fits.values()):
            status = "unavailable"
        if status == "ok":
            fpp, nfpp, _, status = compute_fpp_nfpp(lnz, ess, period_days=evidence_inputs["period_days"])
        arms[label] = dict(status=status, lnZ=lnz, effective_sample_sizes=ess, scenario_fits=fits,
                           fpp=fpp if status == "ok" else None, nfpp=nfpp if status == "ok" else None)
    with_curve, without_curve = arms["with_contrast"], arms["without_contrast"]
    return dict(
        **arms, n_draws=int(n_draws), random_seed=int(random_seed), contrast_source=contrast_curve.source,
        delta_fpp=(with_curve["fpp"] - without_curve["fpp"]
                   if with_curve["status"] == without_curve["status"] == "ok" else None),
    )


__all__ = [
    "SCENARIO_TP",
    "SCENARIO_EB",
    "SCENARIO_EBX2P",
    "SCENARIO_PTP",
    "SCENARIO_PEB",
    "SCENARIO_PEBX2P",
    "SCENARIO_STP",
    "SCENARIO_SEB",
    "SCENARIO_SEBX2P",
    "SCENARIO_DTP",
    "SCENARIO_DEB",
    "SCENARIO_DEBX2P",
    "SCENARIO_BTP",
    "SCENARIO_BEB",
    "SCENARIO_BEBX2P",
    "N_TARGET_SCENARIOS",
    "N_NEIGHBOR_SCENARIOS",
    "TARGET_SCENARIO_NAMES",
    "NEIGHBOR_SCENARIO_NAMES",
    "MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE",
    "MAXIMUM_UNCONVERGED_SCENARIO_PROBABILITY",
    "calc_target_evidences",
    "compare_contrast_curve_fpp",
    "compute_fpp_nfpp",
    "prior_unsupported_scenarios",
    "scenario_period_log_priors",
    "degenerate_evidence_scenarios",
    "unconverged_probability_mass",
    "_eval_scenario",
    "_geometric_transit_mask",
]
