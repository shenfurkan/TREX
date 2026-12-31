"""TREX conditional false-positive evidence engine.

Bayesian false-positive probabilities informed by Giacalone et al. (2021, AJ,
161, 24), without a runtime dependency on ``triceratops``. Candidate-bound
aperture, bound-companion and background models differ from that implementation.

Public API
----------
``run_trex_vetting`` consumes a ``TargetScene`` and observed photometry and
returns a ``TrexResult`` with FPP, NFPP, scenario probabilities and diagnostics.

Scientific Guardrail
--------------------
Conditional scenario probabilities do not supply empirical scene-model
calibration.

Units, primary literature, and fail-closed boundary
----------------------------------------------------
The method source is Giacalone et al. (2021), AJ 161, 24,
DOI ``10.3847/1538-3881/abc6af``. ``time`` is
phase-relative days, ``flux`` and ``sigma`` are normalized relative flux,
``period_days`` and ``exptime_days`` are days, ``depth_ppm`` is ppm, stellar
mass/radius are ``M_sun``/``R_sun``, contrast separations are arcsec, contrast
is delta-mag, and FPP/NFPP/scenario probabilities are dimensionless.  A
validated scene, complete retained neighbor/contrast/TRILEGAL inputs, finite
dynamic exposure, and finite observed photometry are mandatory.  Any absent or
invalid boundary is unresolved rather than a false-positive conclusion.
"""

from __future__ import annotations

import copy
import math
import os
import time as _time
from typing import Any as Any, Callable, Mapping, Optional

import numpy as np

from trex.foundation.constants import G, Msun, Rsun
from trex.foundation.environment import read_environment
from trex.models.flux_calibration import validate_flux_uncertainty
from trex.populations.spatial_prior import neighbor_log_priors
from trex.evidence.velocity_scatter import VelocityScatter
from trex.stellar_light.host_limb_darkening import TARGET_HOST_LDC_ROLE, LimbDarkeningNode, load_triceratops_tess_grid
from trex.acquisition.target_scene import TargetScene
from trex.acquisition.gaia_constraints import require_neutral_release_constraints
from trex.evidence.diagnostics import MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE, TrexDiagnostic, TrexResult, generate_diagnostics
from trex.evidence.prior_robustness import prior_robustness
from trex.foundation.errors import TrexEvidenceUnavailableError
from trex.evidence.evidence_escalation import evidence_needs_escalation, residual_could_flip_decision, run_nested_escalation
from trex.evidence.nested_evidence import NestedCheckpointPaused, _selected_nested_estimator
from trex.evidence.mc_target import _any_orbit_fits
from trex.evidence.marginal_likelihoods import (
    _SCENARIO_NAMES,
    N_NEIGHBOR_SCENARIOS,
    N_TARGET_SCENARIOS,
    NEIGHBOR_SCENARIO_NAMES,
    calc_target_evidences,
    resolved_neighbor_host,
)
from trex.evidence.scenario_table import SCENARIO_DTP, SCENARIO_PTP, SCENARIO_TP
from trex.foundation.physical_constants import FRACTION_PER_PART_PER_MILLION, PARTS_PER_MILLION
from trex.foundation._numerics import exposure_widths, phase_bin_widths
from trex.evidence.monte_carlo_state import _monte_carlo_state_record as _monte_carlo_state_record, _publish_mc_ldc_provenance, _restore_importance as _restore_importance, _restore_monte_carlo_state as _restore_monte_carlo_state, _summarize_mc_ldc_events
from trex.evidence.monte_carlo_state import InitialMonteCarloRecovery
from trex.evidence.mc_importance import make_state as _make_mc_importance_state
from trex.evidence.importance_pilot import pilot_seed as _mc_importance_pilot_seed
from trex.evidence.mc_importance import run_mc_importance as _run_mc_importance
from trex.evidence.mc_importance import validate_state as _validate_mc_importance_state
from trex.app.diagnosis import INPUT_ADMISSION, record_engine_execution
from trex.runtime.logging import host_logger, phase_cost, resource_use
from trex.runtime.memory import configure_host_allocator, release_host_memory
from trex.runtime.jax_profile import monte_carlo_profile
from trex.foundation._validation import real_scalar
from trex.populations.companion_priors import MOE2017_PRIMARY_MASS_MAXIMUM_SOLAR
from trex.stellar.mass_ratio_floor import MOE2017_Q_BREAK_LOW


# Historical solar-analog quadratic coefficients; automatic target selection
# uses the target's grid node instead. Claret (2017), A&A 600, A30, Table 1,
# DOI 10.1051/0004-6361/201629705, supplies the TESS limb-darkening context.
_TREX_DEFAULT_U1: float = 0.4   # Claret 2017 TESS solar u1 (Kipping q-space safe)
_TREX_DEFAULT_U2: float = 0.2   # Claret 2017 TESS solar u2
# TIER 1 LITERATURE — per-scenario Monte Carlo draws for the marginal
# likelihood p(D | S_j) ~ (1/N) sum_n p(D | theta_j^(n), S_j).
# Giacalone et al. (2021, AJ, 161, 24;
# DOI 10.3847/1538-3881/abc6af), Sec. 2 "Marginal Likelihoods": N is chosen
# "high enough to produce results that are consistent between consecutive
# calculations (which we determine to be N=10^6)". The reference TRICERATOPS
# implementation uses the same N in every ``lnZ_*`` and in
# ``triceratops.calc_probs``. This production budget is not reduced for memory
# pressure; working sets adapt to the host. The engine's
# Kish effective-sample-size gate (``diagnostics``,
# ``MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE``) stays an independent check: a
# scene that is still unconverged at this N defers rather than publishing a
# seed-dependent FPP, and the remedy is a larger budget, never a smaller one.
TESS_PIXEL_ARCSEC: float = 21.0
# The NFPP limit of Giacalone et al. (2021), Sec. 4.1, 1e-3, as a likelihood ratio.
_IMAGE_DECISION_NATS: float = math.log(1000.0)
_TREX_DEFAULT_N_DRAWS: int = 1_000_000
TREX_PRODUCTION_N_DRAWS: int = _TREX_DEFAULT_N_DRAWS  # Public name for callers outside TREX.
_TREX_DEFAULT_NSAMPLES: int = 20    # sub-exposure midpoint nodes per exposure


def _target_surface_gravity_log10_cgs(scene: TargetScene) -> float:
    """Target log surface gravity [cgs] from the scene mass and radius."""
    return math.log10(
        G * scene.M_s_Msun * Msun / (scene.R_s_Rsun * Rsun) ** 2
    )


def target_limb_darkening_node(scene: TargetScene) -> LimbDarkeningNode:
    """Select the target star's own TESS limb-darkening grid node."""
    return load_triceratops_tess_grid().select(
        scene.Teff_K,
        _target_surface_gravity_log10_cgs(scene),
        scene.feh_dex,
    )


def _require_luminous_disc(u1: float, u2: float) -> None:
    """Refuse quadratic coefficients whose disc is dark or negative anywhere.

    The intensity ``1 - u1 x - u2 x^2`` with ``x = 1 - mu`` has its minimum on
    ``[0, 1]`` at an endpoint or, for negative ``u2``, at ``x = -u1 / (2 u2)``.
    """
    points = [1.0]
    if u2 < 0.0 and 0.0 < -u1 / (2.0 * u2) < 1.0:
        points.append(-u1 / (2.0 * u2))
    if (not (math.isfinite(u1) and math.isfinite(u2))
            or min(1.0 - u1 * x - u2 * x * x for x in points) < 0.0
            or 1.0 - u1 / 3.0 - u2 / 6.0 <= 0.0):
        raise ValueError(f"limb-darkening coefficients u1={u1}, u2={u2} give a stellar disc with negative brightness")


def _resolved_target_limb_darkening(
    scene: TargetScene,
    u1: Optional[float],
    u2: Optional[float],
    ldc_provenance: Optional[list],
) -> tuple:
    """Return the target coefficients and record where they came from."""
    if (u1 is None) != (u2 is None):
        raise ValueError(
            "u1 and u2 must be supplied together or left to the target "
            "atmosphere lookup"
        )
    if u1 is not None:
        _require_luminous_disc(float(u1), float(u2))
        if ldc_provenance is not None:
            ldc_provenance.append(
                {
                    "role": TARGET_HOST_LDC_ROLE,
                    "source": "caller-supplied",
                    "u1": float(u1),
                    "u2": float(u2),
                    "boundary_clamped": False,
                }
            )
        return float(u1), float(u2)
    logg_cgs = _target_surface_gravity_log10_cgs(scene)
    node = load_triceratops_tess_grid().select(
        scene.Teff_K, logg_cgs, scene.feh_dex
    )
    if ldc_provenance is not None:
        ldc_provenance.append(
            {
                "role": TARGET_HOST_LDC_ROLE,
                "source": node.source,
                "requested_teff_k": float(scene.Teff_K),
                "requested_logg_cgs": float(logg_cgs),
                "requested_metallicity_dex": float(scene.feh_dex),
                "used_teff_k": float(node.used_teff_k),
                "used_logg_cgs": float(node.used_logg_cgs),
                "used_metallicity_dex": float(node.used_metallicity_dex),
                "boundary_clamped": bool(node.boundary_clamped),
                "interpolated": bool(node.interpolated),
                "u1": float(node.u1),
                "u2": float(node.u2),
            }
        )
    return float(node.u1), float(node.u2)


def _input_identity(scene, evidence_inputs, *settings):
    """Bind an MC checkpoint to its inputs, TREX source bytes and atmosphere tables.

    The scene's `background_sha256` binds the population file. Its parsed radii and
    temperatures differ in the last bits between NumPy SIMD builds, and its path is a
    host detail, so neither enters the digest. The velocity evidence is a function of the
    scene's own Gaia fields, which do. Identical kits and inputs remain
    comparable across hosts; a source change requires fresh Monte Carlo.
    """
    from trex.evidence.nested_checkpoint import checkpoint_identity

    bound_scene = copy.copy(scene)
    bound_scene.trilegal_cache = None
    if bound_scene.contrast_provenance is not None:
        bound_scene.contrast_provenance = {
            key: value for key, value in bound_scene.contrast_provenance.items() if key not in {"source", "limitation"}
        }
    return checkpoint_identity((
        bound_scene, {key: value for key, value in evidence_inputs.items()
                      if key not in {"background_population", "velocity_scatter"}}, *settings,
    ))


def admitted_photometry(time, flux, sigma):
    """Normalize and validate photometry once for every admission caller.

    Times are phase-relative days, flux is normalized relative flux and sigma is
    a scalar or one positive per-point uncertainty. This is the engine's own
    check; ``target.calc_probs`` and the doctor call it instead of restating it.
    """
    try:
        time, flux = np.asarray(time), np.asarray(flux)
        if time.dtype.kind not in "iuf" or flux.dtype.kind not in "iuf":
            raise ValueError("photometry must contain real numbers, not boolean or text")
        time, flux = time.astype(float, copy=False), flux.astype(float, copy=False)
        if (time.ndim != 1 or time.size < 2 or flux.shape != time.shape
                or not np.isfinite(time).all() or not np.isfinite(flux).all()):
            raise ValueError(
                "photometry requires finite aligned one-dimensional phase-relative times [days] and normalized flux"
            )
        return time, flux, validate_flux_uncertainty(sigma, flux)
    except Exception as error:
        error.trex_boundary = INPUT_ADMISSION
        raise


def _resolved_random_seed(random_seed, escalation_state_in=None) -> int:
    """Resolve one run seed; resumed draws must use the retained generated seed."""
    if random_seed is None:
        if escalation_state_in is None:
            return int(np.random.SeedSequence().entropy)
        if (not isinstance(escalation_state_in, Mapping)
                or type(escalation_state_in.get("random_seed")) is not int):
            raise ValueError("resumed escalation state must retain its generated random seed")
        random_seed = escalation_state_in["random_seed"]
    if (isinstance(random_seed, (bool, np.bool_)) or not isinstance(random_seed, (int, np.integer))
            or random_seed < 0):
        raise ValueError("random_seed must be a non-negative integer or None")
    return int(random_seed)


def _joint_native_covers_scene(scene, population, nearby_stars=None,
                               joint_observations=None) -> bool:
    """Whether every joint scenario this scene can produce has a native callback.

    The native joint twins cover the fixed-host TP/EB families and the
    unresolved population slots (bound-companion ``P*``/``S*`` and
    background-star ``D*``/``B*`` through
    ``trex.evidence._jax_joint_population_integrand``), so a retained
    bound or background population no longer forces the scalar joint route.
    Two configurations still keep it: a resolved neighbour whose retained
    record carries a stellar-parameter distribution is a characterized host
    with no joint device twin, and a background population without a usable
    declared selection would defer its ``D*``/``B*`` slots per scenario
    instead of evaluating them. Admitting a native-only estimator for either
    would defer the run per scenario, so those scenes keep the scalar
    dynesty requirement instead.
    """
    if any(neighbor.get("stellar_parameter_distribution") is not None
           for neighbor in (nearby_stars or ())):
        return False
    if (population is None or scene.background_area_sq_deg is None
            or joint_observations is None):
        return True
    from trex.populations.background import declared_background_selection

    try:
        declared = declared_background_selection(
            population, datasets=joint_observations.population_datasets,
            target_tess_mag=scene.Tmag)
    except ValueError as exc:
        raise TrexEvidenceUnavailableError(
            "joint native admission could not resolve the declared background "
            "selection: " + str(exc)) from exc
    return declared.depth_mag is not None and math.isfinite(declared.depth_mag)


def prepare_vetting_inputs(
    scene, time, flux, sigma, period_days, depth_ppm, exptime_days,
    bin_integration_days=0.0, sector_weights=None, u1=None, u2=None,
    n_draws=_TREX_DEFAULT_N_DRAWS, nsamples=_TREX_DEFAULT_NSAMPLES,
    ldc_provenance=None, escalation_state_in=None, escalation_state_out=None,
    baseline=None, stellar_light=None, joint_observations=None, folding=None, native_shared_epoch=False,
):
    """The engine's canonical pre-draw admission, shared by target.calc_probs and the doctor.

    Times/exposure are days, flux/errors relative, depth ppm; no RNG or sampler
    is started here. Returned arrays and resolved scene values stay in memory.
    """
    if not isinstance(scene, TargetScene):
        raise TypeError("scene must be a validated TargetScene")
    if joint_observations is not None:
        from trex.evidence.joint_observations import ScenarioObservations, require_joint_stellar_light

        if not isinstance(joint_observations, ScenarioObservations):
            raise ValueError("joint_observations must bind a prepared observation likelihood")
        if (exptime_days is not None or baseline is not None or sector_weights
                or np.any(np.asarray(bin_integration_days) != 0)):
            raise ValueError("joint observations own their exposures, apertures and baseline priors")
        require_joint_stellar_light(joint_observations, stellar_light)
        _selected_nested_estimator()
        joint_observations.bind_scene(scene)
    for name, value in (("n_draws", n_draws), ("nsamples", nsamples)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    for name, value in (("period_days", period_days), ("depth_ppm", depth_ppm)):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
                or not math.isfinite(value) or value <= 0.0):
            raise ValueError(f"{name} must be finite and positive")
    time, flux, sigma = admitted_photometry(time, flux, sigma)
    if folding is not None and "odd_even_apart" in folding and not isinstance(folding["odd_even_apart"], bool):
        raise ValueError("folding odd_even_apart must be boolean")
    parity = (folding or {}).get("odd_even_apart")
    if native_shared_epoch or baseline is not None:
        if parity is False:
            raise ValueError("native observations cannot have stacked odd and even transits")
    elif (joint_observations is None and n_draws >= TREX_PRODUCTION_N_DRAWS
          and parity is None and np.ptp(time) <= period_days):
        raise ValueError("the observations span at most one period; specify folding.odd_even_apart "
                         "as true for separate transits or false for a curve folded on one period")
    bin_integration_days = phase_bin_widths(bin_integration_days, time.size)
    if joint_observations is None:
        exposure_widths(exptime_days, bin_integration_days)
    if not sector_weights and joint_observations is None:
        raise ValueError(
            "observed per-sector inverse-variance weights are required to apply "
            "the calibrated aperture scene"
        )
    if sector_weights and scene.sectors and set(sector_weights) != set(scene.sectors):
        raise ValueError(f"sector weights cover sectors {sorted(sector_weights)}, the scene {sorted(scene.sectors)}")
    if depth_ppm >= PARTS_PER_MILLION:
        raise ValueError("depth_ppm must be below one million")
    if baseline is not None:
        if _selected_nested_estimator() != "dynesty":
            raise TrexEvidenceUnavailableError(
                "native Gaussian baseline requires dynesty; BlackJAX baseline escalation is unsupported"
            )
        if len(sector_weights or {}) != 1:
            raise TrexEvidenceUnavailableError("native baseline needs single-sector scene dilution; no sectors are pruned")
        if not np.array_equal(baseline.time_days, time) or np.any(np.asarray(bin_integration_days) != 0):
            raise ValueError("joint baseline requires its exact unbinned native-time observations")
    if scene.feh_dex is None and "initial_feh_dex" not in (scene.target_distribution or {}):
        # Every host atmosphere needs composition; omitting scenarios would bias FPP low.
        raise ValueError("scene.feh_dex is required to evaluate every false-positive scenario")
    # Target-hosted TP/EB and diluted P*/D* need the target atmosphere, not a solar analog.
    if scene.target_distribution is not None:
        if stellar_light is not None or joint_observations is not None or u1 is not None or u2 is not None:
            raise TrexEvidenceUnavailableError("the joint target grid requires reference TESS light without fixed coefficients")
        if _selected_nested_estimator() != "dynesty":
            raise TrexEvidenceUnavailableError("target-grid population escalation requires dynesty")
        masses = np.asarray(scene.target_distribution["mass_solar"], dtype=float)
        if np.any(masses > MOE2017_PRIMARY_MASS_MAXIMUM_SOLAR):
            raise TrexEvidenceUnavailableError("target-grid support exceeds the bound-companion primary mass domain")
        if not np.any(masses > MOE2017_Q_BREAK_LOW):
            raise TrexEvidenceUnavailableError("target-grid support lacks a primary with a nonempty stellar companion mass-ratio interval")
        # These are unused constructor arguments: atmosphere is resolved per draw.
        u1 = u2 = 0.0
    elif stellar_light is None:
        u1, u2 = _resolved_target_limb_darkening(scene, u1, u2, ldc_provenance)
    else:
        if u1 is not None or u2 is not None:
            raise ValueError("selected physical stellar light cannot be mixed with overridden target coefficients")
        if stellar_light.target_av_mag is None:
            raise TrexEvidenceUnavailableError("selected physical stellar light requires the target's own A_V [mag]")
        component = stellar_light.prepare_component(
            scene.Teff_K, scene.M_s_Msun, scene.R_s_Rsun, scene.feh_dex, stellar_light.target_av_mag)
        u1, u2 = float(component.u1), float(component.u2)
        if ldc_provenance is not None:
            ldc_provenance.append(dict(role=TARGET_HOST_LDC_ROLE, source=stellar_light.model_id,
                                       u1=u1, u2=u2, boundary_clamped=False))
    if escalation_state_in is not None and escalation_state_out is not None:
        raise ValueError("escalation_state_in and escalation_state_out are mutually exclusive")
    if joint_observations is None:
        nearby_stars = scene.neighbor_dicts_for_evidence(sector_weights, (folding or {}).get("sector_weights"))
        target_aperture_flux_fraction = scene.target_aperture_flux_fraction(sector_weights)
    else:
        nearby_stars = scene.neighbor_dicts_for_evidence()
        for neighbor in nearby_stars:
            neighbor["aperture_flux_fraction"] = joint_observations.proposal_fraction(neighbor["source_id"])
            neighbor.update(scene.neighbor_dataset_limits(neighbor["source_id"]))
        target_aperture_flux_fraction = joint_observations.proposal_fraction(scene.target_source_id)
    # Missing capable hosts must refuse before any target-family draws or replay.
    least_depth_fraction = (folding or {}).get("host_depth_ppm", depth_ppm) * FRACTION_PER_PART_PER_MILLION
    preflight_ldc, hosts = [], []
    if ldc_provenance is not None:
        ldc_provenance[:] = [event for event in ldc_provenance if event.get("stage") != "scene-preflight"]
    try:
        for index, neighbor in enumerate(nearby_stars):
            host = resolved_neighbor_host(
                neighbor, scene.feh_dex, index, least_depth_fraction,
                ldc_provenance=preflight_ldc if ldc_provenance is not None else None,
                **({"stellar_light": stellar_light} if stellar_light is not None else {}),
                **({"joint_observations": joint_observations} if joint_observations is not None else {}),
            )
            hosts.append(host)
            if (scene.feh_dex is None and host is None
                    and least_depth_fraction <= neighbor["aperture_flux_fraction"]):
                raise TrexEvidenceUnavailableError(
                    f"resolved neighbor {neighbor['source_id']} lacks source-associated composition; "
                    "the experimental target composition cannot be substituted for it")
    finally:
        if ldc_provenance is not None:
            ldc_provenance.extend({**event, "stage": "scene-preflight"} for event in preflight_ldc)
    _require_hosted_image_position(scene, nearby_stars, [
        host if host is not None and _any_orbit_fits(host, period_days) else None for host in hosts])
    population = scene.background_population()
    if stellar_light is not None:
        from trex.stellar_light.inputs import background_extinction
        try:
            background_extinction(population)
        except ValueError as exc:
            raise TrexEvidenceUnavailableError(str(exc)) from exc
    if joint_observations is not None and _selected_nested_estimator() != "dynesty":
        # Only the scenario families the joint parity covers may use a
        # native-only estimator; characterized hosts and an undeclared
        # background selection keep the scalar joint route.
        if not _joint_native_covers_scene(scene, population, nearby_stars=nearby_stars,
                                          joint_observations=joint_observations):
            raise TrexEvidenceUnavailableError(
                "joint observations admit the native nested estimator only when every "
                "scenario this scene can produce has a native joint callback; this scene "
                "retains a characterized resolved host or an undeclared background "
                "selection whose scenarios keep the scalar joint likelihood")
    return (time, flux, sigma, bin_integration_days, u1, u2,
            nearby_stars, target_aperture_flux_fraction, population)


def _require_hosted_image_position(scene, nearby_stars, hosts) -> None:
    """Refuse when the difference image places the event on a star that was excluded as its host.

    The image weights enter through the hosts, so an excluded star would take the measured position with it
    and leave the target as if nothing had been measured. Within one pixel the image is too uncertain to refuse.
    """
    weights = {str(neighbor["source_id"]): neighbor.get("log_prior", 0.0) for neighbor in nearby_stars}
    hosted = {str(neighbor["source_id"]) for neighbor, host in zip(nearby_stars, hosts) if host is not None}
    separations = {str(neighbor["source_id"]): neighbor["separation_arcsec"] for neighbor in scene.resolved_neighbors}
    localization = scene.localization_evidence
    measured = (localization or {}).get("neighbor_log_likelihoods", {})
    excluded = [source for source in separations if source not in weights and source in measured]
    if excluded:
        weights.update(zip(excluded, neighbor_log_priors(
            [separations[source] for source in excluded], localization, excluded), strict=True))
    best = max(weights, key=weights.get, default=None)
    if (best is None or best in hosted or separations[best] <= TESS_PIXEL_ARCSEC
            or weights[best] - max([0.0, *(weights[source] for source in hosted)]) <= _IMAGE_DECISION_NATS):
        return
    raise TrexEvidenceUnavailableError(
        f"the difference image places the event on source {best}, {separations[best]:.1f} arcsec from the target, "
        f"{weights[best]:.1f} nats above the target, but that source was excluded as a possible host; "
        "check its classification, aperture share and allowed orbits",
        diagnostics={"image_position": {"source_id": best, "separation_arcsec": float(separations[best]),
                                        "log_likelihood_over_target": float(weights[best])}})


def _pixel_evidence(result, nearby_stars) -> dict:
    """How much of the FPP and NFPP rests on the difference image, which is not calibrated.

    The image weight is taken out of the finished probabilities, so a neighbour that the image ruled out
    keeps its unrefined Monte Carlo evidence: the values without pixels are estimates.
    """
    neighbors = list(nearby_stars or ())
    weights = np.array([neighbor.get("log_prior", 0.0) for neighbor in neighbors], dtype=float)
    if not weights.any():
        return {"status": "unavailable", "reason": "no difference-image weight on any neighbour"}
    best = int(np.argmax(weights))
    record = {"status": "available", "calibrated": False, "strongest_neighbor": {
        "source_id": str(neighbors[best]["source_id"]), "log_likelihood_over_target": float(weights[best])}}
    if result.probs is None or result.fpp is None or not math.isfinite(result.fpp):
        return record
    with np.errstate(divide="ignore"):
        logs = np.log(np.asarray(result.probs, dtype=float))
    logs[N_TARGET_SCENARIOS:] -= np.repeat(weights, N_NEIGHBOR_SCENARIOS)
    without = np.exp(logs - np.max(logs))
    without /= without.sum()
    return {**record,
            "fpp_without_pixels": float(np.delete(without, [SCENARIO_TP, SCENARIO_PTP, SCENARIO_DTP]).sum()),
            "nfpp_without_pixels": float(without[N_TARGET_SCENARIOS:].sum())}


def _velocity_evidence(result, velocity_scatter, reason) -> dict:
    """How much of the FPP rests on Gaia's velocities: the same probabilities without their weight."""
    if velocity_scatter is None:
        return {"status": "unavailable", "reason": reason}
    weights = {index: entry["velocity_log_weight"] for index, entry in enumerate(result.scenario_fits)
               if "velocity_log_weight" in entry}
    record = {**velocity_scatter.record(),
              "log_weights": {_SCENARIO_NAMES[index]: float(weight) for index, weight in weights.items()}}
    if result.probs is None or result.fpp is None or not math.isfinite(result.fpp):
        return record
    with np.errstate(divide="ignore"):
        logs = np.log(np.asarray(result.probs, dtype=float))
    for index, weight in weights.items():
        logs[index] -= weight
    without = np.exp(logs - np.max(logs))
    without /= without.sum()
    return {**record,
            "fpp_without_velocities": float(np.delete(without, [SCENARIO_TP, SCENARIO_PTP, SCENARIO_DTP]).sum())}


def _excluded_scene_scenario_records(scene, nearby_stars) -> list:
    """Declare the scenario slots of scene neighbours kept only for their flux share.

    ``neighbor_dicts_for_evidence`` removes a source with
    ``eclipse_host_eligible: false`` from the host roster while the scene keeps
    it in the aperture light budget. Those slots are appended after every
    evaluated neighbour, so an existing scenario name never moves; the scene
    index is retained separately because the evaluated list is renumbered.
    """
    resolved = list(getattr(scene, "resolved_neighbors", []) or [])
    evaluated = {str(neighbor.get("source_id")) for neighbor in nearby_stars or ()}
    records = []
    start = N_TARGET_SCENARIOS + len(nearby_stars or ()) * N_NEIGHBOR_SCENARIOS
    for scene_index, neighbor in enumerate(resolved):
        source_id = neighbor.get("source_id")
        if neighbor.get("eclipse_host_eligible", True) is not False:
            continue
        if str(source_id) in evaluated:
            continue
        records.append({
            "source_id": str(source_id),
            "parent_scene_index": scene_index,
            "indices": [
                start + N_NEIGHBOR_SCENARIOS * len(records) + offset
                for offset in range(N_NEIGHBOR_SCENARIOS)
            ],
            "status": "host-ineligible",
            "reason": neighbor.get("eclipse_host_ineligible_reason")
            or neighbor.get("stellar_parameter_unavailable_reason")
            or "the scene excludes this source as an eclipse host and states no reason",
        })
    return records


@record_engine_execution
def run_trex_vetting(
    scene: TargetScene,
    time: np.ndarray,
    flux: np.ndarray,
    sigma: "np.ndarray | float",
    period_days: float,
    depth_ppm: float,
    exptime_days: float,
    bin_integration_days: float = 0.0,
    sector_weights: Optional[Mapping[int, float]] = None,
    u1: Optional[float] = None,
    u2: Optional[float] = None,
    n_draws: int = _TREX_DEFAULT_N_DRAWS,
    random_seed: Optional[int] = None,
    progress_callback: Optional[Callable] = None,
    nsamples: int = _TREX_DEFAULT_NSAMPLES,
    ldc_provenance: Optional[list] = None,
    depth_sigma_ppm: Optional[float] = None,
    duration_days: Optional[float] = None,
    duration_sigma_days: Optional[float] = None,
    n_jobs: Optional[int] = None,
    escalation_state_in: Optional[Mapping] = None,
    escalation_state_out: Optional[dict] = None,
    escalation_checkpoint_directory: Optional[str] = None,
    escalation_wall_time_seconds: Optional[float] = None,
    escalation_deadline_monotonic: Optional[float] = None,
    resume_initial_monte_carlo: bool = False,
    baseline=None,
    stellar_light=None,
    joint_observations=None,
    release_constraints=None,
    period_posterior=None,
    folding=None,
) -> TrexResult:
    """Run a complete TREX false-positive probability calculation.

    Args:
        scene: TargetScene with source-owned stellar and neighbour properties;
            background hosts use their own simulated composition, not target's.
        time: Days from conjunction (chronological native time for baseline).
        flux: Normalised flux.
        sigma: Flux uncertainty: a scalar shared by every point (the
            TRICERATOPS convention) or one propagated value per point.
            Production callers calibrate it once from native OOT photometry
            with ``noise.calibrate_trex_noise`` before phase folding. Every
            MC/JAX/nested scenario uses that same correction; never estimate
            beta on folded times or fit a separate noise scale per scenario.
        period_days: Orbital period [days].
        depth_ppm: Transit depth [ppm].
        u1, u2: Target quadratic coefficients. Unset selects its temperature,
            CGS gravity and metallicity in the packaged TRICERATOPS TESS grid;
            both explicit values override and are recorded. No solar fallback.
            With stellar_light, its own physical products are mandatory instead.
        n_draws: Draws per scenario: Giacalone et al. 2021 N=10^6 in production;
            smaller budgets are for tests only. Working sets never reduce N.
        random_seed: Nonnegative RNG seed. None generates one seed before MC;
            escalation handoffs retain it and resume restores it.
        progress_callback: Optional callable(step, done, total).
        exptime_days: Exposure time [days]; one per point when ``bin_integration_days``
            is also per point and the bins hold sectors of different exposure times.
        bin_integration_days: Separate phase-bin averaging width [days].
        baseline: Explicit GaussianBaseline on native chronological TDB days
            from conjunction, reported aperture errors and a proper external
            nuisance prior. Raw single-sector input only; no phase-bin box.
        sector_weights: Per-sector inverse-variance weights of the retained
            cadences behind ``flux``. Required: they reduce the scene's
            calibrated per-sector aperture flux fractions onto the same
            multi-sector combination the observed curve carries.
        nsamples: Supersampling factor.
        n_jobs: Worker processes used only when nested escalation is needed.
        stellar_light: Explicit verified-domain StellarLight; None preserves
            historical physics. Own target A_V [mag] is mandatory, unsupported
            atmospheres refuse without a fallback or population-prior cut.
        escalation_state_out: Return pending escalation in this mapping using
            _monte_carlo_state_record; the caller owns durable storage.
        escalation_state_in: Restore that state without repeating MC, checking
            budget, seed, observations and full physical/noise inputs.
        escalation_checkpoint_directory: Trusted caller-owned recovery
            directory; required by the real resumable sampler. Alternatively
            ``TREX_ESCALATION_CHECKPOINT_DIRECTORY`` supplies it.
        escalation_wall_time_seconds: Operational seconds, at most 540 minutes;
            TREX_ESCALATION_WALL_SECONDS or that ceiling by default.
            Never reduces evidence budgets.
        escalation_deadline_monotonic: Earlier host-monotonic deadline [s],
            never a portable checkpoint time. A caller supplying an explicit
            random seed can retain each completed MC scenario at this boundary.
        resume_initial_monte_carlo: Reuse the checked per-scenario checkpoint
            from that directory, with the same explicit seed and draw budget.
        release_constraints: Source-scoped Gaia records. None, unavailable
            evidence, non-detections and unmatched periods are neutral. A
            matched detection refuses until its likelihood model is approved.
        folding: What the caller knows of its folded curve, as in
            ``target.bind_scene``.
        period_posterior: Optional complete
            :class:`trex.evidence.period_posterior.PeriodMeasure`.  When
            supplied, every scenario and resolved host is evaluated at every
            period hypothesis with the same draw budget and seed, then the
            prior-free evidences are marginalized with the G21 period prior
            applied once.  ``period_days`` must equal the measure's reference
            period.  The fixed-period path is unchanged when this is None.
            A same-photometry search posterior is refused; the period masses
            must be a prior-only measure or come from independent observations.

    Returns:
        TrexResult with FPP, NFPP, per-scenario probabilities, diagnostics and
        the engine's ``input_identity`` for the evaluated inputs.
    """
    configure_host_allocator()
    admission_started = _time.monotonic()
    try:
        if release_constraints is not None:
            try:
                require_neutral_release_constraints(
                    release_constraints, {scene.target_source_id, *(row["source_id"] for row in scene.resolved_neighbors)})
            except ValueError as exc:
                raise TrexEvidenceUnavailableError(str(exc)) from exc
        wall_seconds = real_scalar(
            float(read_environment("TREX_ESCALATION_WALL_SECONDS",
                                   "EXONYM_TREX_ESCALATION_WALL_SECONDS") or 540 * 60)
            if escalation_wall_time_seconds is None else escalation_wall_time_seconds,
            "escalation_wall_time_seconds", positive=True,
        )
        if escalation_deadline_monotonic is not None:
            escalation_deadline_monotonic = real_scalar(
                escalation_deadline_monotonic, "escalation_deadline_monotonic")
        native_shared_epoch = False
        if period_posterior is not None:
            from trex.evidence.period_posterior import PeriodMeasure, photometry_identity

            if not isinstance(period_posterior, PeriodMeasure):
                period_posterior = PeriodMeasure.from_mapping(period_posterior)
            native_shared_epoch = period_posterior.observations["scenario_photometry_domain"] == "native-shared-epoch"
        prepared = prepare_vetting_inputs(
            scene, time, flux, sigma, period_days, depth_ppm, exptime_days,
            bin_integration_days, sector_weights, u1, u2, n_draws, nsamples,
            ldc_provenance, escalation_state_in, escalation_state_out, baseline, stellar_light,
            **({"joint_observations": joint_observations} if joint_observations is not None else {}),
            folding=folding, native_shared_epoch=native_shared_epoch)
        explicit_seed = random_seed is not None
        if resume_initial_monte_carlo and (not explicit_seed or escalation_state_in is not None):
            raise ValueError("initial MC resume requires the original explicit seed and no escalation handoff")
        random_seed = _resolved_random_seed(random_seed, escalation_state_in)
    except Exception as error:
        error.trex_boundary = INPUT_ADMISSION
        raise
    (time, flux, sigma, bin_integration_days, u1, u2,
     nearby_stars, target_aperture_flux_fraction, population) = prepared
    if joint_observations is None:
        exptime_days = exposure_widths(exptime_days, bin_integration_days)
    excluded_scene_scenarios = _excluded_scene_scenario_records(scene, nearby_stars)
    if period_posterior is not None:
        try:
            if float(period_posterior.reference_period_days) != float(period_days):
                raise ValueError(
                    "period_days must equal the period measure's reference period; "
                    "the reference period is the phase-folded observation's own period")
            if escalation_state_in is not None or resume_initial_monte_carlo:
                raise ValueError(
                    "period-marginalized evidence cannot resume a fixed-period Monte Carlo checkpoint")
            if escalation_state_out:
                raise ValueError(
                    "period-marginalized evidence does not produce a fixed-period escalation handoff")
            period_posterior.validate(scenario_photometry=photometry_identity(
                time, flux, sigma,
                sectors=sorted(sector_weights) if sector_weights else None))
        except Exception as error:
            error.trex_boundary = INPUT_ADMISSION
            raise
    host_logger("trex.engine").info(
        "TREX inputs admitted: %d cadences, %d neighbors, %d draws per scenario",
        int(time.size), len(nearby_stars), int(n_draws),
        extra={"event": "trex.engine.admission",
               "stage": "resume" if escalation_state_in is not None else "full",
               "phase": INPUT_ADMISSION, "n_draws": int(n_draws),
               "nsamples": int(nsamples),
               "wall_seconds": _time.monotonic() - admission_started})

    # One-draw concentration is an extreme-value statistic, not a converged integral.
    scenario_ess: dict = {}
    scenario_support: dict = {}
    scenario_jax_fallbacks: dict = {}
    scenario_fits: dict = {}
    jax_profile_summary = None

    mass, radius, teff = scene.M_s_Msun, scene.R_s_Rsun, scene.Teff_K
    if scene.target_distribution is not None:
        distribution = scene.target_distribution
        # The existing fixed-host constructors need a positive starting tuple.
        # Target-dependent integrands replace it before evaluating any point.
        eligible = np.asarray(distribution["mass_solar"], dtype=float) > MOE2017_Q_BREAK_LOW
        row = int(np.argmax(np.where(eligible, distribution["weights"], 0.0)))
        mass, radius, teff = (float(distribution[name][row]) for name in ("mass_solar", "radius_solar", "teff_k"))
    folded = dict(folding or {})
    if "sector_weights" in folded:
        folded["target_shares"] = scene._point_aperture_shares(
            scene.target_aperture_flux_fractions, folded.pop("sector_weights"))
    if baseline is not None or native_shared_epoch:
        folded["odd_even_apart"] = True
    velocity_scatter, velocity_reason = VelocityScatter.from_gaia(scene.target_velocity)
    evidence_inputs = dict(
        time=time,
        flux=flux,
        sigma=sigma,
        period_days=period_days,
        depth_ppm=depth_ppm,
        M_s_Msun=mass,
        R_s_Rsun=radius,
        target_teff_k=teff,
        u1=u1,
        u2=u2,
        exptime_days=exptime_days,
        bin_integration_days=bin_integration_days,
        target_aperture_flux_fraction=target_aperture_flux_fraction,
        contrast_separations=scene.contrast_separations,
        contrast_values=scene.contrast_values,
        plx=scene.plx_mas,
        target_tess_mag=scene.Tmag,
        background_population=population,
        background_area_sq_deg=scene.background_area_sq_deg,
        nearby_stars=nearby_stars or None,
        nsamples=nsamples,
        target_feh=scene.feh_dex,
        resolution_limit_arcsec=scene.unresolved_resolution_limit_arcsec,
        **({"baseline": baseline} if baseline is not None else {}),
        **({"stellar_light": stellar_light} if stellar_light is not None else {}),
        **({"joint_observations": joint_observations} if joint_observations is not None else {}),
        **({"target_distribution": scene.target_distribution} if scene.target_distribution is not None else {}),
        **({"folded": folded} if folded else {}),
        **({"velocity_scatter": velocity_scatter} if velocity_scatter is not None else {}),
    )
    # The model precision is fixed per process and changes every likelihood, so a
    # checkpoint from the other precision is never resumed.
    from trex.runtime._jax_runtime import MONTE_CARLO_PRECISION

    input_identity = _input_identity(
        scene,
        ({**evidence_inputs, "period_measure": period_posterior.identity_payload()}
         if period_posterior is not None else evidence_inputs),
        depth_sigma_ppm, duration_days, duration_sigma_days, MONTE_CARLO_PRECISION,
    )
    # Refuse another scene's MC checkpoint before building escalation inputs.
    expected_scenarios = N_TARGET_SCENARIOS + (
        len(nearby_stars) * N_NEIGHBOR_SCENARIOS if nearby_stars else 0
    )

    checkpoint_directory = escalation_checkpoint_directory or read_environment(
        "TREX_ESCALATION_CHECKPOINT_DIRECTORY",
        "EXONYM_TREX_ESCALATION_CHECKPOINT_DIRECTORY")
    # After input validation, before Monte Carlo: an escalation that may run for hours must be resumable.
    if not checkpoint_directory:
        raise ValueError(
            "TREX requires escalation_checkpoint_directory or "
            "TREX_ESCALATION_CHECKPOINT_DIRECTORY before Monte Carlo"
        )
    deferred_escalation = False
    importance_state = None
    period_outcome = None
    phase_resources: dict = {}
    phase_start = resource_use()
    reference_row = None
    if period_posterior is not None:
        from trex.evidence.period_evidence import evaluate_period_measure
        from trex.evidence.period_posterior import photometry_identity

        period_outcome = evaluate_period_measure(
            period_posterior,
            evidence_inputs=evidence_inputs,
            n_draws=n_draws,
            random_seed=random_seed,
            progress_callback=progress_callback,
            evidence_calculator=calc_target_evidences,
            target_source_id=(scene.target_source_id if joint_observations is not None else str(scene.tic_id)),
            depth_sigma_ppm=depth_sigma_ppm,
            duration_days=duration_days,
            duration_sigma_days=duration_sigma_days,
            scenario_photometry=photometry_identity(
                time, flux, sigma,
                sectors=sorted(sector_weights) if sector_weights else None),
            checkpoint_directory=checkpoint_directory,
            input_identity=input_identity,
        )
        monte_carlo_seconds = period_outcome.wall_seconds
        phase_resources["monte_carlo"] = phase_cost(phase_start, float(monte_carlo_seconds))
        scenario_support = {}
        scenario_jax_fallbacks = {}
        if period_outcome.lnZ is None:
            diagnostics = {
                "period_marginalization": period_outcome.record,
                "period_measure": period_posterior.identity_payload(),
                "n_draws": int(n_draws),
            }
            if period_outcome.failure_kind == "numerical":
                diagnostics["numerical_failures"] = {
                    "period-row": 1,
                    **(period_outcome.record.get("numerical_failures") or {}),
                }
            elif period_outcome.failure_kind == "estimator":
                diagnostics["effective_sample_sizes"] = {
                    name: value for name, value in period_outcome.record.get(
                        "effective_sample_sizes", {}).items()}
            raise TrexEvidenceUnavailableError(
                "TREX period marginalization did not produce a complete usable support: "
                + str(period_outcome.record.get("reason")
                      or period_outcome.record.get("failed_scenarios")
                      or period_outcome.status),
                diagnostics=diagnostics,
            )
        lnZ = period_outcome.lnZ
        scenario_ess = period_outcome.effective_sample_sizes
        scenario_fits = period_outcome.scenario_fits
        reference_row = next(
            row for row in period_outcome.record["per_period"]
            if row["period_days"] == period_outcome.record["reference_period_days"]
        )
        # Runs expose the reference row at the top level; all periods keep their own events.
        mc_ldc_provenance = _summarize_mc_ldc_events(reference_row["ldc_events"])
        host_logger("trex.engine").info(
            "TREX period-marginalized Monte Carlo phase finished: %d periods, %.2f s",
            int(period_posterior.periods_days.size), float(monte_carlo_seconds),
            extra={"event": "trex.engine.phase", "phase": "monte-carlo",
                   "status": "finished", "n_draws": int(n_draws),
                   "n_periods": int(period_posterior.periods_days.size),
                   "wall_seconds": float(monte_carlo_seconds)})
    elif escalation_state_in is not None:
        restored_ldc = []
        (
            lnZ,
            scenario_ess,
            scenario_support,
            scenario_jax_fallbacks,
            scenario_fits,
            monte_carlo_seconds,
        ) = _restore_monte_carlo_state(
            escalation_state_in,
            n_draws=n_draws,
            random_seed=random_seed,
            expected_scenarios=expected_scenarios,
            input_identity=input_identity,
            ldc_provenance_out=restored_ldc,
        )
        mc_ldc_provenance = restored_ldc[0]
        importance_state = escalation_state_in.get("mc_importance")
        if importance_state is not None:
            _validate_mc_importance_state(
                importance_state, input_identity, expected_scenarios, mass,
                **({"target_distribution": scene.target_distribution} if scene.target_distribution is not None else {}))
    else:
        mc_ldc_events = []
        monte_carlo_started = _time.monotonic()
        stage_seed = int(np.random.SeedSequence(random_seed, spawn_key=(0x4D434953,)).generate_state(2, dtype=np.uint64)[0])
        centres = {}
        recovery = None
        if resume_initial_monte_carlo or explicit_seed and escalation_deadline_monotonic is not None:
            recovery = InitialMonteCarloRecovery(
                checkpoint_directory, input_identity, random_seed, n_draws, expected_scenarios,
                escalation_deadline_monotonic, resume=resume_initial_monte_carlo,
            )
        token = _mc_importance_pilot_seed.set(stage_seed if n_draws >= _TREX_DEFAULT_N_DRAWS else None)
        with monte_carlo_profile() as mc_profile:
            try:
                lnZ, _ = calc_target_evidences(
                    **evidence_inputs,
                    n_draws=n_draws,
                    random_seed=random_seed,
                    progress_callback=progress_callback,
                    ldc_provenance=mc_ldc_events,
                    ess_out=scenario_ess,
                    support_state_out=scenario_support,
                    jax_fallback_out=scenario_jax_fallbacks,
                    representative_fit_out=scenario_fits,
                    importance_centres_out=centres,
                    target_source_id=(scene.target_source_id if joint_observations is not None else str(scene.tic_id)),
                    depth_sigma_ppm=depth_sigma_ppm,
                    duration_days=duration_days,
                    duration_sigma_days=duration_sigma_days,
                    **({"initial_mc_recovery": recovery} if recovery is not None else {}),
                )
            finally:
                _mc_importance_pilot_seed.reset(token)
        jax_profile_summary = mc_profile.summary if mc_profile is not None else None
        release_host_memory(collect=True)
        monte_carlo_seconds = _time.monotonic() - monte_carlo_started
        phase_resources["monte_carlo"] = phase_cost(phase_start, monte_carlo_seconds)
        if recovery is not None:
            monte_carlo_seconds += recovery.prior_seconds
        mc_ldc_provenance = _summarize_mc_ldc_events(mc_ldc_events)
        if n_draws >= _TREX_DEFAULT_N_DRAWS:
            importance_state = _make_mc_importance_state(stage_seed, centres, input_identity)

    if period_outcome is None:
        host_logger("trex.engine").info(
            "TREX Monte Carlo phase %s: %d draws per scenario, %.2f s",
            "restored" if escalation_state_in is not None else "finished", int(n_draws),
            float(monte_carlo_seconds),
            extra={"event": "trex.engine.phase", "phase": "monte-carlo",
                   "status": "restored" if escalation_state_in is not None else "finished",
                   "n_draws": int(n_draws), **phase_resources.get("monte_carlo", {}),
                   "wall_seconds": float(monte_carlo_seconds)})

    if ldc_provenance is not None:
        _publish_mc_ldc_provenance(ldc_provenance, mc_ldc_provenance)

    observation_count = (
        None if period_outcome is not None or baseline is not None or joint_observations is not None
        else int(np.asarray(time).size))
    result = generate_diagnostics(
        lnZ,
        verbose=True,
        effective_sample_sizes=scenario_ess,
        scenario_fits=scenario_fits,
        period_days=(None if period_outcome is not None else period_days),
        shared_period_draws=period_posterior is not None and period_posterior.periods_days.size > 1,
        n_observations=observation_count,
    )
    result.input_identity = input_identity
    result.scene_excluded_scenarios = list(excluded_scene_scenarios)
    if period_outcome is not None:
        record = period_outcome.record
        result.period_marginalization = record
        # generate_diagnostics normalized the already-prior-weighted values, so
        # this is the same answer as compute_fpp_nfpp_period_marginal. Replace
        # it anyway so the period path's status, probabilities and finite
        # decision are the marginalizer's own, not a second normalization.
        result.status = period_outcome.status
        result.probs = period_outcome.probs
        # The same aggregate gate runs inside generate_diagnostics; if it saw a
        # degeneracy the marginalizer did not, fail closed rather than publish.
        if result.degenerate and result.status == "ok":
            result.status = "degenerate_evidence"
        # The reference row can be structurally unsupported for a scenario that
        # another period evaluates. Keep that reference fact, but do not let its
        # status describe a finite marginalized probability.
        for index, entry in enumerate(result.scenario_fits):
            if (entry.get("status") in {"prior-unsupported", "host-excluded", "not-evaluated"}
                    and index < len(lnZ) and np.isfinite(lnZ[index])):
                entry["reference_period_status"] = entry.pop("status")
                reference_reason = (
                    entry.get("reason")
                    or entry.get("unmet_reason")
                    or (entry.get("nested") or {}).get("reason")
                )
                if reference_reason:
                    entry["reference_period_reason"] = reference_reason
                # scenario_status_records publishes only status and reason, so a
                # non-ok consolidated status must keep a readable reason after the
                # reference-period status is renamed.
                entry["reason"] = (
                    "period-marginalized over the adopted period measure; "
                    "reference period status was {0}{1}".format(
                        entry["reference_period_status"],
                        ": " + reference_reason if reference_reason else "",
                    )
                )
                entry["status"] = "period-marginalized"
        if period_outcome.status == "ok":
            result.fpp = period_outcome.fpp
            result.nfpp = period_outcome.nfpp
        else:
            result.fpp = result.nfpp = None
            result.degenerate = period_outcome.status in (
                "anomaly", "all_neginf", "degenerate_evidence")
            result.diagnostics = [
                diagnostic for diagnostic in result.diagnostics
                if diagnostic.name not in {"fpp", "nfpp"}
            ]
            detail = record.get("scenarios_without_period_prior_support")
            if period_outcome.status == "prior-unsupported" and detail:
                message = (
                    "Period marginalization has no G21 period-prior support for: "
                    + ", ".join(detail) + ". The retained probabilities are conditional "
                    "on the supported scenarios and are not an FPP/NFPP.")
            elif period_outcome.status == "degenerate_evidence":
                message = (
                    "Period-marginalized scenario evidence did not reach the registered "
                    "effective-sample-size floor; no FPP/NFPP is derived.")
            else:
                message = "Period marginalization returned status {0}; no FPP/NFPP is derived.".format(
                    period_outcome.status)
            result.diagnostics.append(TrexDiagnostic(
                name="period-marginalization", status="fail", message=message))
        if period_posterior.periods_days.size == 1:
            # Publish the factor for audit; the adopted marginalized lnZ
            # already includes it, unlike the fixed-period diagnostics.
            result.period_prior_period_days = float(period_posterior.periods_days[0])
            from trex.evidence.scenario_table import scenario_period_log_priors as _scenario_priors

            priors = _scenario_priors(
                result.period_prior_period_days, len(result.scenario_fits))
            result.period_log_priors = {
                entry.get("diagnostic_key", "N{0}".format(index)): float(value)
                for index, (entry, value) in enumerate(zip(result.scenario_fits, priors))
            }
            for entry, value in zip(result.scenario_fits, priors):
                entry["period_log_prior"] = float(value)
                entry["period_prior"] = float(math.exp(value))
    gated = result.status == "degenerate_evidence" or (
        period_outcome is None
        and n_draws >= _TREX_DEFAULT_N_DRAWS
        and residual_could_flip_decision(lnZ, scenario_ess, period_days=period_days)
    )
    needs_escalation = False if period_outcome is not None else evidence_needs_escalation(
        lnZ, scenario_ess,
        degenerate=result.status == "degenerate_evidence",
        at_production_budget=n_draws >= _TREX_DEFAULT_N_DRAWS,
        period_days=period_days,
    )
    if escalation_state_in is not None and not needs_escalation:
        # A checkpoint is only produced for a set needing escalation; a
        # state that no longer reproduces one is inconsistent, not escalatable.
        raise ValueError(
            "escalation state does not reproduce a Monte Carlo evidence set "
            "that needs escalation"
        )
    escalation: Optional[dict] = None
    nested_escalation_seconds: Optional[float] = None
    importance_seconds: Optional[float] = None
    if needs_escalation:
        release_host_memory(collect=True)
        # Create the private run root before the importance subdirectory can create it with default parent permissions.
        os.makedirs(checkpoint_directory, mode=0o700, exist_ok=True)
        escalation_started = _time.monotonic()
        phase_start = resource_use()
        deadline = escalation_started + min(wall_seconds, 540 * 60.0)
        if escalation_deadline_monotonic is not None:
            deadline = min(deadline, float(escalation_deadline_monotonic))
        importance_directory = (os.path.join(checkpoint_directory, "mc-pilot-importance")
                                if checkpoint_directory is not None else None)
        importance = (None if escalation_state_in is None
                      else _restore_importance(escalation_state_in, expected_scenarios))
        if importance is not None:
            importance_seconds = importance.get("wall_seconds")

        refinement_inputs = {key: value for key, value in evidence_inputs.items() if key != "velocity_scatter"}
        refinement_inputs["velocity_log_weights"] = {
            index: fit["velocity_log_weight"] for index, fit in scenario_fits.items() if "velocity_log_weight" in fit}

        def run_stage():
            return _run_mc_importance(
                lnZ=lnZ, ess=scenario_ess, state=importance_state, n_draws=n_draws,
                input_identity=input_identity, n_jobs=n_jobs, checkpoint_directory=importance_directory,
                wall_time_seconds=wall_seconds, deadline_monotonic=deadline, **refinement_inputs,
            )

        if escalation_state_out is not None:
            # The Monte Carlo/escalation split point. The MC-pilot stage uses
            # whatever float64 backend this host admits -- the scalar CPU
            # integrand or an accelerator -- so it runs before the checkpoint;
            # nested sampling follows on the resume host. A pause leaves the
            # stage to that host.
            importance_paused = False
            try:
                importance = run_stage()
            except NestedCheckpointPaused:
                importance = None
                importance_paused = True
            importance_seconds = _time.monotonic() - escalation_started
            phase_resources["mc_importance"] = phase_cost(phase_start, importance_seconds)
            if importance is not None:
                # A resume skips this completed phase, so its own clock cannot recover the measurement.
                importance["wall_seconds"] = importance_seconds
            escalation_state_out.update(
                _monte_carlo_state_record(
                    lnZ=lnZ,
                    ess=scenario_ess,
                    support_state=scenario_support,
                    jax_fallbacks=scenario_jax_fallbacks,
                    scenario_fits=scenario_fits,
                    n_draws=n_draws,
                    random_seed=random_seed,
                    monte_carlo_seconds=monte_carlo_seconds,
                    input_identity=input_identity,
                    importance_state=importance_state,
                    importance_outcome=importance,
                    mc_ldc_provenance=mc_ldc_provenance,
                )
            )
            if importance_paused:
                escalation_state_out["mc_importance_paused"] = True
            escalation_state_out["session_remaining_seconds"] = max(0.0, deadline - _time.monotonic())
            deferred_escalation = True
        else:
            # At the production budget, re-integrate sub-floor scenarios with an
            # available nested integrator. Proposal-support labels are diagnostic,
            # not eligibility requirements. The substituted set must clear the
            # same aggregate gate without an unresolved nested attempt.
            try:
                if importance is None:
                    importance = run_stage()
                    importance_seconds = _time.monotonic() - escalation_started
                    phase_resources["mc_importance"] = phase_cost(phase_start, importance_seconds)
                lnZ = importance["lnZ"]
                scenario_ess = importance["ess"]
                nested_started = _time.monotonic()
                phase_start = resource_use()
                escalation = run_nested_escalation(
                    lnZ=lnZ,
                    ess=scenario_ess,
                    support_state=scenario_support,
                    escalation_budget_floor=_TREX_DEFAULT_N_DRAWS,
                    n_draws=n_draws,
                    random_seed=random_seed,
                    n_jobs=n_jobs,
                    checkpoint_directory=checkpoint_directory,
                    wall_time_seconds=wall_seconds,
                    deadline_monotonic=deadline,
                    unresolved_refinements={
                        attempt["index"]: attempt["log_evidence"] for attempt in importance["attempts"].values()
                        if attempt["status"] == "unresolved" and attempt.get("log_evidence") is not None},
                    **refinement_inputs,
                )
            except NestedCheckpointPaused as exc:
                elapsed = _time.monotonic() - escalation_started
                phase = "mc_importance" if importance is None else "nested_escalation"
                phase_seconds = elapsed if importance is None else _time.monotonic() - nested_started
                exc.diagnostics = {
                    "n_draws": int(n_draws),
                    "effective_sample_sizes": dict(result.effective_sample_sizes),
                    phase: {"paused": True, "wall_seconds": phase_seconds,
                            "checkpoint_directory": str(importance_directory if importance is None else checkpoint_directory),
                            "attempt_costs": getattr(exc, "attempt_costs", [])},
                    "phase_wall_seconds": {"monte_carlo": monte_carlo_seconds, phase: phase_seconds,
                                            **({"mc_importance": importance_seconds}
                                               if importance_seconds is not None else {})},
                    "phase_resources": {**phase_resources, phase: phase_cost(phase_start, phase_seconds)},
                }
                raise
            nested_escalation_seconds = _time.monotonic() - nested_started
            phase_resources["nested_escalation"] = phase_cost(phase_start, nested_escalation_seconds)
            if importance_seconds is not None:
                host_logger("trex.engine").info(
                    "TREX MC-pilot importance phase finished: %.2f s", importance_seconds,
                    extra={"event": "trex.engine.phase", "phase": "mc-importance",
                           "status": "finished", **phase_resources.get("mc_importance", {}),
                           "wall_seconds": float(importance_seconds)})
            host_logger("trex.engine").info(
                "TREX nested escalation phase finished: %.2f s", nested_escalation_seconds,
                extra={"event": "trex.engine.phase", "phase": "nested-escalation",
                       "status": "finished", **phase_resources["nested_escalation"]})
            if escalation["escalated"] or importance["records"]:
                lnZ = escalation["lnZ"]
                scenario_ess = escalation["remaining_ess"]
                result = generate_diagnostics(
                    lnZ,
                    verbose=True,
                    effective_sample_sizes=scenario_ess,
                    nested_provenance=escalation["records"],
                    importance_provenance=importance["records"],
                    scenario_fits=scenario_fits,
                    period_days=period_days,
                    n_observations=observation_count,
                )
                result.input_identity = input_identity
                result.scene_excluded_scenarios = list(excluded_scene_scenarios)
            # A stage that ran but substituted nothing still carries its per-scenario
            # outcome: a stage that could not refine a scenario must not look like a
            # run where refinement was unnecessary.
            if gated or escalation["escalated"] or importance["records"] or importance["attempts"]:
                result.nested_evidence_escalation = {
                    "attempted_scenarios": list(escalation["attempted_scenarios"]),
                    "escalated": [
                        _SCENARIO_NAMES.get(index, "N{0}".format(index))
                        for index in escalation["escalated"]
                    ],
                    "unmet_reason": escalation["unmet_reason"],
                    "unmet_scenarios": list(escalation["unmet_scenarios"]),
                    "unmet_reasons": dict(escalation.get("unmet_reasons", {})),
                    "numerical_failures": dict(escalation.get("numerical_failures", {})),
                    "unsubstituted_scenarios": list(escalation["unsubstituted_scenarios"]),
                    "unsubstituted_reason": escalation["unsubstituted_reason"],
                    "cap_binding": bool(escalation["cap_binding"]),
                    "random_seed": escalation.get("random_seed"),
                    "seeds": escalation.get("seeds"),
                    "attempt_costs": escalation.get("attempt_costs", []),
                    "cumulative_wall_seconds": escalation.get("cumulative_wall_seconds"),
                    "mc_importance": {"estimator": "mc-pilot-defensive-importance",
                                      "attempts": importance["attempts"]},
                }
    importance_failures = {
        name: attempt["unresolved_numerical_failures"]
        for name, attempt in ((importance or {}).get("attempts", {}) if needs_escalation else {}).items()
        if attempt.get("unresolved_numerical_failures", 0)
    }
    if importance_failures:
        result.status, result.degenerate = "degenerate_evidence", True
        result.fpp = result.nfpp = None
        for entry in result.scenario_fits:
            name = entry.get("diagnostic_key")
            if name in importance_failures:
                entry.setdefault("numerical_failures_by_stage", {})["mc-pilot-importance"] = importance_failures[name]
        result.diagnostics.insert(0, TrexDiagnostic(
            name="scenario-numerical-failure", status="fail",
            message="MC-pilot importance failed numerically: "
                    + ", ".join(f"{name}={count}" for name, count in importance_failures.items()),
        ))

    # The JAX-batch fallback records are diagnostics, not a gate input: they
    # attach whether the run published or deferred, so a report can never imply
    # the accelerator path evaluated draws it did not.
    result.jax_batch_fallbacks = {
        _SCENARIO_NAMES.get(index, "N{0}".format(index)): dict(record)
        for index, record in scenario_jax_fallbacks.items()
    }
    if jax_profile_summary is not None:
        result.jax_profile = jax_profile_summary
    # The handoff preserves initial Monte Carlo and completed MC-pilot timings.
    # A resumed MC-pilot without a completed outcome still reports this invocation only.
    result.phase_wall_seconds = {
        "monte_carlo": (
            float(monte_carlo_seconds) if monte_carlo_seconds is not None else None
        ),
        "nested_escalation": (
            float(nested_escalation_seconds)
            if nested_escalation_seconds is not None
            else None
        ),
        "nested_escalation_cumulative": (
            result.nested_evidence_escalation.get("cumulative_wall_seconds")
            if result.nested_evidence_escalation else None
        ),
    }
    if importance_seconds is not None:
        result.phase_wall_seconds["mc_importance"] = float(importance_seconds)
    result.phase_resources = phase_resources
    result.fit_evaluation = {
        **({"stellar_light": stellar_light.model_configuration()} if stellar_light is not None else {}),
        **({"noise_model": baseline.provenance()} if baseline is not None else {}),
        "exptime_days": None if exptime_days is None else np.asarray(exptime_days, dtype=float).tolist(),
        "bin_integration_days": (bin_integration_days.tolist() if isinstance(bin_integration_days, np.ndarray)
                                 else float(bin_integration_days)),
        "nsamples": int(nsamples),
        "monte_carlo_precision": MONTE_CARLO_PRECISION,
        "time_domain": "native-chronological-TDB-days-from-conjunction" if baseline is not None else "phase-relative-days-from-transit-midpoint",
        "flux_unit": "normalized-relative-aperture-flux",
        "representative_origin": "monte-carlo-max-lnL; not a posterior or nested best fit",
        **({"joint_observations": joint_observations.provenance()} if joint_observations is not None else {}),
    }
    def _finished(value: TrexResult) -> TrexResult:
        value.prior_robustness = prior_robustness(value)
        value.pixel_evidence = _pixel_evidence(value, nearby_stars)
        value.velocity_evidence = _velocity_evidence(value, velocity_scatter, velocity_reason)
        return value

    if deferred_escalation:
        result.status = "pending-escalation"
        result.fpp = result.nfpp = result.probs = None
        result.sampling_uncertainty = {"status": "unavailable", "reason": result.status}
        result.diagnostics = [TrexDiagnostic(
            name="escalation", status="info", message="Resume the retained scenario evidence before normalization.")]
        for entry in result.scenario_fits:
            entry["prob"] = float("nan")
        return _finished(result)
    if period_outcome is not None:
        if reference_row is not None:
            result.jax_batch_fallbacks = dict(reference_row["jax_batch_fallbacks"])
        result.fit_evaluation["period_marginalization"] = result.period_marginalization
        if result.status in ("ok", "prior-unsupported"):
            return _finished(result)
        diagnostics = {
            "period_marginalization": result.period_marginalization,
            "period_measure": period_posterior.identity_payload(),
            "n_draws": int(n_draws),
            "effective_sample_sizes": dict(result.effective_sample_sizes),
            "sampling_uncertainty": dict(result.sampling_uncertainty),
        }
        if result.status == "degenerate_evidence":
            diagnostics["unconverged_scenarios"] = {
                name: ess for name, ess in result.effective_sample_sizes.items()
                if not math.isfinite(ess)
                or ess < MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE}
            diagnostics["minimum_floor"] = MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE
            diagnostics["unconverged_probability_mass"] = next(
                (diagnostic.value for diagnostic in result.diagnostics
                 if diagnostic.name == "evidence-effective-sample-size"),
                None,
            )
        raise TrexEvidenceUnavailableError(
            "TREX period-marginalized scenario evidence did not converge at "
            "n_draws={0}: status={1}".format(n_draws, result.status),
            diagnostics=diagnostics,
        )
    if result.status == "degenerate_evidence" or (
        escalation is not None and escalation["unmet_scenarios"]
    ):
        # An unresolved nested attempt cannot be excused by later substitutions
        # diluting its estimated probability below the aggregate allowance.
        # Honest inability rather than a number: the evidence set failed its
        # aggregate gate or an attempted nested integration remains unresolved.
        # Raising here routes the stage through the existing unresolved-evidence
        # boundary, which records the failure and defers, instead of writing a
        # seed-dependent FPP as a measurement.
        detail = next(
            (
                diagnostic.message
                for diagnostic in result.diagnostics
                if diagnostic.name in ("scenario-input-unavailable", "scenario-numerical-failure",
                                       "evidence-effective-sample-size")
            ),
            "the scenario evidences did not reach the registered effective-sample-size floor",
        )
        if escalation is not None and escalation["unmet_scenarios"]:
            detail = escalation["unmet_reason"] or detail
        # The convergence record travels with the failure. A prose message
        # alone loses the per-scenario table, which is the measurement every
        # estimator and future budget decisions need; the caller persists it
        # into the report on deferral.
        unconverged = {
            name: ess
            for name, ess in result.effective_sample_sizes.items()
            if not math.isfinite(ess)
            or ess < MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE
        }
        unconverged_mass = next(
            (
                diagnostic.value
                for diagnostic in result.diagnostics
                if diagnostic.name == "evidence-effective-sample-size"
            ),
            None,
        )
        raise TrexEvidenceUnavailableError(
            "TREX scenario evidence did not converge at n_draws={0}: {1}".format(n_draws, detail),
            diagnostics={
                "n_draws": int(n_draws),
                "effective_sample_sizes": dict(result.effective_sample_sizes),
                "minimum_floor": MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE,
                "unconverged_scenarios": dict(
                    sorted(unconverged.items(), key=lambda item: item[1])
                ),
                "unconverged_probability_mass": unconverged_mass,
                "numerical_failures": {
                    entry["diagnostic_key"]: {
                        "count": entry.get("unresolved_numerical_failures", 0)
                                 + sum(entry.get("numerical_failures_by_stage", {}).values()),
                        "stages": {"monte-carlo": entry.get("unresolved_numerical_failures", 0),
                                   **entry.get("numerical_failures_by_stage", {})},
                        "examples": entry.get("numerical_failure_examples", []),
                    }
                    for entry in result.scenario_fits
                    if entry.get("unresolved_numerical_failures", 0) or entry.get("numerical_failures_by_stage")
                },
                "nested_escalation": result.nested_evidence_escalation,
                "supplemental_nested_evidence": result.supplemental_nested_evidence,
                "sampling_uncertainty": dict(result.sampling_uncertainty),
                "jax_batch_fallbacks": dict(result.jax_batch_fallbacks),
                "phase_wall_seconds": dict(result.phase_wall_seconds),
                "phase_resources": dict(result.phase_resources),
            },
        )
    return _finished(result)


def scenario_monte_carlo_evidence(result: TrexResult) -> list[dict[str, Any]]:
    """Return each scenario's Monte Carlo log evidence, its error and its ESS.

    The evidence is the first-stage Monte Carlo value the engine normalized
    (the neighbour occurrence prior is added where the engine added it), so a
    scenario later refined by the nested or defensive-importance stage still
    retains the Monte Carlo entry it replaced. The error is ``1/sqrt(ESS)``,
    the Monte Carlo standard error the escalation policy already uses to compare a refined
    estimate with the first-stage integral. ``result.effective_sample_sizes``
    holds the final ESS, so the first-stage ESS is read from the retained fit.
    An older result without it can use the final map only when that scenario is
    explicitly still Monte Carlo; a refined or unknown origin stays missing.

    A scenario the engine did not evaluate has no effective sample size, so its
    error stays ``None``; its log evidence stays the engine's ``-inf`` and is
    serialized by the writer as a visible string, never zero. Scenario order and
    names come from the engine's own record, not a second mapping.

    A fit record's availability ``status`` and its ``reason`` (an unsupported
    bound-companion scenario, for example) are carried verbatim on the row when
    the record carries them; their absence means the record carried none.

    ``phase_seconds`` is the scenario's measured ``draw``/``wait``/``evaluate``
    wall split, carried when the producing record has one. It says where the
    scenario's time went, not that any phase was efficient.

    ``transiting_draws``, ``finite_likelihood_draws`` and ``proposal_support``
    are the sampling evidence behind a sub-floor ESS: whether the likelihood
    occupied a tiny part of the prior volume, and whether the proposal window
    could reach that prior's support. They describe the sample; they do not
    certify that unsampled support is absent.
    """
    rows: list[dict[str, Any]] = []
    effective_sample_sizes = result.effective_sample_sizes or {}
    for entry in result.scenario_fits or []:
        name = entry.get("diagnostic_key") or entry.get("scenario")
        if not isinstance(name, str) or not name:
            continue
        evidence = entry.get("mc_ln_evidence")
        prior = entry.get("neighbor_log_prior", entry.get("velocity_log_weight"))
        if (
            isinstance(evidence, (int, float))
            and not isinstance(evidence, bool)
            and isinstance(prior, (int, float))
            and not isinstance(prior, bool)
        ):
            evidence = float(evidence) + float(prior)
        ess = entry.get("mc_effective_sample_size")
        if (ess is None and entry.get("evidence_origin") == "monte-carlo"
                and name not in (result.supplemental_nested_evidence or {})):
            ess = effective_sample_sizes.get(name)
        finite_ess = (
            isinstance(ess, (int, float))
            and not isinstance(ess, bool)
            and math.isfinite(float(ess))
            and float(ess) > 0.0
        )
        n_draws = entry.get("n_draws")
        row: dict[str, Any] = {
            "scenario": name,
            "scenario_label": entry.get("scenario"),
            "scenario_index": entry.get("scenario_index"),
            "mc_ln_evidence": (
                float(evidence)
                if isinstance(evidence, (int, float)) and not isinstance(evidence, bool)
                else None
            ),
            "mc_ln_evidence_error": 1.0 / math.sqrt(float(ess)) if finite_ess else None,
            "mc_effective_sample_size": float(ess) if finite_ess else None,
            "n_draws": int(n_draws) if isinstance(n_draws, int) and not isinstance(n_draws, bool) else None,
            "evidence_origin": entry.get("evidence_origin"),
        }
        for field in ("status", "reason", "unresolved_numerical_failures", "numerical_failure_examples",
                      "metallicity_provenance", "metallicity_unavailable_reason",
                      "host_metallicity_dex", "metallicity_treatment", "host_measure", "phase_seconds",
                      "aperture_flux_fraction", "aperture_flux_fraction_basis",
                      "transiting_draws", "finite_likelihood_draws", "proposal_support"):
            if field in entry:
                row[field] = entry[field]
        # This is the reference-period MC evidence, not the adopted marginalized
        # evidence. It has not been weighted by the observed-period prior.
        prior = entry.get("period_log_prior")
        if isinstance(prior, (int, float)) and not isinstance(prior, bool) and (
            math.isfinite(float(prior)) or prior == -math.inf
        ):
            row["period_log_prior"] = float(prior)
        rows.append(row)
    return rows


def scenario_evidence_refinement(result: TrexResult) -> list[dict[str, Any]]:
    """Return each scenario's Monte Carlo and refined evidence state.

    The Monte Carlo entry is the first-stage estimate the engine normalized
    (see :func:`scenario_monte_carlo_evidence`). ``refined_effective_sample_size``
    is the substituted estimate's ESS when a refinement stage replaced it -- the
    MC-pilot defensive importance stage or the nested router -- and ``None``
    otherwise. A nested ensemble substitution reports no Kish ESS, so its
    refined ESS stays ``None`` with that reason; its evidence and estimator are
    retained in ``supplemental_nested_evidence``. The refined log evidence is not
    repeated here because the nested records store it before their scenario prior,
    while the Monte Carlo rows include it.
    ``refinement_status`` is ``refined`` for a substituted scenario,
    ``unresolved``/``unavailable`` for a stage attempt that kept the Monte
    Carlo entry, and ``not-refined`` when no stage replaced the estimate.
    A deferred run writes its own diagnostics instead of this table; this
    record never turns a missing refinement into a zero.

    ``refinement_reason`` carries the stage's own refusal or the reason the
    scenario was not selected, so a reader can tell a scenario above the
    evidence floor from one the router left outside the decision margin.
    """
    rows: list[dict[str, Any]] = []
    effective_sample_sizes = result.effective_sample_sizes or {}
    attempts = {}
    if result.nested_evidence_escalation:
        attempts = (result.nested_evidence_escalation.get("mc_importance") or {}).get("attempts") or {}
    records = result.supplemental_nested_evidence or {}
    for row in scenario_monte_carlo_evidence(result):
        name = row["scenario"]
        refined = records.get(name)
        attempt = attempts.get(name) or {}
        refined_ess = None
        estimator = None
        if refined is not None:
            status = "refined"
            estimator = refined.get("estimator")
            if estimator == "mc-pilot-defensive-importance":
                refined_ess = refined.get("effective_sample_size")
            else:
                importance = refined.get("importance_sampling") or {}
                refined_ess = importance.get("effective_sample_size", effective_sample_sizes.get(name))
            reason = None
            if refined_ess is None:
                reason = "the substituted estimator does not report a Kish effective sample size"
        elif row.get("status") == "unavailable":
            status, reason = "unavailable", row.get("reason")
        elif attempt.get("status") == "accepted":
            # An accepted attempt is always mirrored in the records; keep the
            # attempt's own values if that record is absent.
            status = "refined"
            estimator = attempt.get("estimator")
            refined_ess = attempt.get("effective_sample_size")
            reason = None
        elif attempt:
            status = attempt.get("status") or "unresolved"
            reason = attempt.get("reason")
        else:
            status = "not-refined"
            final_ess = effective_sample_sizes.get(name)
            if isinstance(final_ess, (int, float)) and not isinstance(final_ess, bool) and math.isfinite(float(final_ess)) \
                    and float(final_ess) >= MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE:
                reason = "Monte Carlo effective sample size is at or above the evidence floor"
            elif result.nested_evidence_escalation is None:
                reason = "no evidence refinement stage ran"
            else:
                reason = "not selected by the evidence refinement router"
        rows.append({
            "scenario": name,
            "mc_ln_evidence": row["mc_ln_evidence"],
            "mc_effective_sample_size": row["mc_effective_sample_size"],
            "refined_effective_sample_size": refined_ess,
            "refinement_status": status,
            "refinement_estimator": estimator,
            "refinement_reason": reason,
        })
    return rows


def scenario_status_records(result: TrexResult) -> dict[str, dict[str, Any]]:
    """Per-scenario availability status retained from the fit records.

    Returns one entry per scenario whose fit record carries a ``status`` or
    ``reason`` (the engine records both for an unavailable scenario); ``reason``
    is included only when the record carries one. A scenario's absence here
    means no status was recorded, which evaluated scenarios and older reports
    share; it is not a claim about availability.
    """
    records: dict[str, dict[str, Any]] = {}
    for entry in result.scenario_fits or []:
        name = entry.get("diagnostic_key") or entry.get("scenario")
        if not isinstance(name, str) or not name:
            continue
        present = {key: entry[key] for key in ("status", "reason") if key in entry}
        if present:
            records[name] = present
    for excluded in getattr(result, "scene_excluded_scenarios", None) or []:
        for offset, _name in enumerate(NEIGHBOR_SCENARIO_NAMES):
            try:
                key = "N{0}".format(int(excluded["indices"][offset]))
            except (KeyError, IndexError, TypeError, ValueError):
                continue
            # Never overwrite an evaluated slot; the appended numbering keeps
            # this a disjoint record of the flux-only neighbour's slots.
            if key in records:
                continue
            records[key] = {
                "status": excluded.get("status", "host-ineligible"),
                "reason": excluded.get("reason"),
                "source_id": excluded.get("source_id"),
                "parent_scene_index": excluded.get("parent_scene_index"),
            }
    return records


def unavailable_scenario_records(result: TrexResult) -> list[dict[str, Any]]:
    """The scenarios a report's FPP excludes because their model is unavailable.

    An excluded scenario keeps its computed probability (zero for the stored
    ``-inf`` evidence) and the reason is the producing prior's own message.
    This is incomplete-model disclosure: an unmodeled population is excluded
    support, never evidence that it is absent.
    """
    return [
        {"scenario": name, "reason": record.get("reason")}
        for name, record in scenario_status_records(result).items()
        if record.get("status") in ("unavailable", "host-ineligible")
    ]


__all__ = [
    "TREX_PRODUCTION_N_DRAWS",
    "run_trex_vetting",
    "scenario_evidence_refinement",
    "scenario_monte_carlo_evidence",
    "scenario_status_records",
    "unavailable_scenario_records",
    "TargetScene",
    "TrexResult",
    "TrexEvidenceUnavailableError",
]
