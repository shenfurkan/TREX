"""MC-pilot defensive importance, before the existing nested escalation."""
from concurrent.futures import ThreadPoolExecutor, wait
import contextvars
from contextvars import ContextVar
import hashlib
import json
import math
import time

import numpy as np

from trex.evidence import evidence_escalation as escalation
from trex.evidence import nested_controls as controls
from trex.evidence.evidence_escalation_calls import _neighbor_plan_entry
from trex.evidence.host_measure import HostMeasure
from trex.evidence.mc_scenario import concurrent_scenarios
from trex.evidence.nested_checkpoint import CheckpointInputMismatch, NestedCheckpointPaused, checkpoint_identity
from trex.foundation.errors import NumericalLikelihoodError, TrexEvidenceUnavailableError


VERSION = "mc-pilot-defensive-v5"
ESTIMATOR = "mc-pilot-defensive-importance"
pilot_seed = ContextVar("trex_mc_importance_pilot_seed", default=None)
native_stage = ContextVar("trex_mc_importance_native_stage", default=None)


def stage_controls():
    return {
        "version": VERSION,
        "draws": controls._IMPORTANCE_DRAWS,
        "centres": controls._IMPORTANCE_CENTRES,
        "kernel_neighbours": controls._IMPORTANCE_KERNEL_NEIGHBOURS,
        "kernel_scale": controls._IMPORTANCE_KERNEL_SCALE,
        "wide_kernel_scale": controls._IMPORTANCE_WIDE_KERNEL_SCALE,
        "kernel_isotropy": controls._IMPORTANCE_KERNEL_ISOTROPY,
        "defensive_fraction": controls._IMPORTANCE_DEFENSIVE_FRACTION,
        "density_chunk": controls._IMPORTANCE_DENSITY_CHUNK,
        "evaluation_chunk": controls._IMPORTANCE_EVALUATION_CHUNK,
        "pilot_ess": controls._IMPORTANCE_PILOT_ESS,
        "adaptation_draws": controls._IMPORTANCE_ADAPTATION_DRAWS,
        "adaptation_rounds": controls._IMPORTANCE_ADAPTATION_ROUNDS,
        "adaptation_ess": controls._IMPORTANCE_ADAPTATION_ESS,
        "ess_floor": escalation.MINIMUM_EVIDENCE_EFFECTIVE_SAMPLE_SIZE,
        "maximum_error_nats": escalation._MAXIMUM_ENSEMBLE_STANDARD_ERROR_NATS,
    }


def tempering_exponent(log_weights, target_ess):
    """Largest weight power in [0, 1] reaching the requested Kish ESS.

    An infeasible target (more than the available draws) leaves the weights
    unchanged, rather than erasing their information with a uniform pilot.
    """
    values = np.asarray(log_weights, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("tempering requires a nonempty vector of finite log weights")
    target_ess = controls._validate_scalar(target_ess, "tempering target ESS", positive=True)
    if target_ess > values.size:
        return 1.0
    shifted = values - np.max(values)

    def kish(power):
        weights = np.exp(power * shifted)
        return weights.sum() ** 2 / np.sum(weights ** 2)

    if kish(1.0) >= target_ess:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(40):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if kish(middle) >= target_ess else (low, middle)
    return low


def make_centres(logw, occultor, eccentricity, argument, inclination, band_low,
                 population_variates, background_population, *, seed, scenario, host_quantile=None,
                 target_tess_mag=None, datasets=()):
    """Resample the draws with finite ``logw`` into the nested unit-cube coordinates."""
    logw = np.asarray(logw, dtype=float)
    finite = np.flatnonzero(np.isfinite(logw))
    if finite.size == 0:
        return None
    # Equal weights on the finite pilot support select centres from the transit geometry alone;
    # likelihood-weighted selection would depend on differences below the pilot's own noise.
    tag = int.from_bytes(hashlib.sha256(repr(scenario).encode()).digest()[:8], "little")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), tag, 0]))
    positions = (rng.random() + np.arange(controls._IMPORTANCE_CENTRES)) / controls._IMPORTANCE_CENTRES
    cumulative = np.arange(1, finite.size + 1) / finite.size
    selected = finite[np.minimum(np.searchsorted(cumulative, positions), finite.size - 1)]
    # Invert nested_integrands' transit-conditioned inclination transform; all values are unitless.
    band = np.asarray(band_low)[selected]
    if not np.isfinite(band).all() or np.any(band < 0.0) or np.any(band >= 1.0):
        raise ValueError("MC importance pilot requires a positive-width inclination band")
    unit_inc = (inclination[selected] - band) / (1.0 - band)
    columns = [occultor[selected], eccentricity[selected], argument[selected], unit_inc]
    if population_variates:
        first, *remaining = population_variates[0]
        if background_population is not None:
            from trex.populations.background import select_background_population

            selection = select_background_population(
                background_population, datasets=datasets, target_tess_mag=target_tess_mag)
            # The nested CDF ranks only selected rows, including for bare TESS
            # tables: a resolved row must not shift another star's rank.
            indices = selection.selected_indices
            order = indices[np.argsort(selection.magnitudes[indices], kind="stable")]
            rank = np.full(selection.magnitudes.size, -1, dtype=int)
            rank[order] = np.arange(order.size)
            if np.any(rank[first[selected]] < 0):
                raise ValueError("MC importance pilot drew a star outside the declared background pool")
            # The midpoint selects the same row in the magnitude-sorted prior.
            first = (rank[first[selected]] + 0.5) / order.size
        else:
            first = first[selected]
        columns.append(first)
        columns.extend(value[selected] for value in remaining)
    if host_quantile is not None:
        # CharacterizedHostIntegrand consumes the stellar quantiles last.
        extra = np.asarray(host_quantile)[selected]
        columns.extend(extra.T if extra.ndim == 2 else [extra])
    centres = np.column_stack(columns)
    if not np.isfinite(centres).all() or np.any(centres < 0) or np.any(centres > 1):
        raise ValueError("MC importance pilot has invalid unit-cube coordinates")
    return centres


def make_state(seed, centres, input_identity):
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("MC importance handoff seed must be a non-negative integer")
    if not isinstance(centres, dict):
        raise ValueError("MC importance handoff centres must be a mapping")
    normalized = {}
    for key, value in centres.items():
        if (isinstance(key, (bool, np.bool_)) or not isinstance(key, (str, int, np.integer))
                or str(int(key)) != str(key) or int(key) < 0):
            raise ValueError("MC importance scenario index must be a non-negative integer")
        name = str(key)
        if name in normalized:
            raise ValueError("MC importance handoff has duplicate scenario indices")
        normalized[name] = np.asarray(value, dtype=float).tolist()
    payload = {"seed": int(seed), "centres": normalized, "controls": stage_controls()}
    return {**payload, "identity": checkpoint_identity((input_identity, json.dumps(payload, sort_keys=True, allow_nan=False)))}


def validate_state(state, input_identity, scenario_count, target_mass=None, *, target_distribution=None):
    if not isinstance(state, dict) or state.get("controls") != stage_controls():
        raise ValueError("MC importance handoff controls or version changed")
    normalized = make_state(state.get("seed"), state.get("centres"), input_identity)
    if state.get("identity") != normalized["identity"]:
        raise ValueError("MC importance handoff inputs, centres or seed changed")
    for key, value in normalized["centres"].items():
        try:
            index = int(key)
            points = np.asarray(value, dtype=float)
        except (ValueError, TypeError) as exc:
            raise ValueError("MC importance centres are malformed") from exc
        if (str(index) != key or not 0 <= index < scenario_count or points.ndim != 2
                or points.shape[0] != controls._IMPORTANCE_CENTRES or not 4 <= points.shape[1] <= 10
                or not np.isfinite(points).all() or np.any(points < 0) or np.any(points > 1)):
            raise ValueError("MC importance centres are outside the scenario unit cube")
        if target_mass is not None and index < escalation.N_TARGET_SCENARIOS:
            plan = escalation._target_plan_entry(
                index, **({"target_distribution": target_distribution} if target_distribution is not None else {}))
            population = plan["hosted"] or plan["population"]
            distribution = plan.get("host_distribution")
            expected = (4 + (3 if population == "bound" else 2 if population else 0)
                        + (HostMeasure(distribution, None).n_dimensions if distribution is not None else 0))
            if points.shape[1] != expected:
                raise ValueError(f"MC importance scenario {index} requires {expected} unit dimensions, got {points.shape[1]}")
    return normalized


@escalation._bounded_escalation
def run_mc_importance(*, lnZ, ess, state, n_draws, input_identity, n_jobs=None,
                      checkpoint_directory=None, wall_time_seconds=escalation._DEFAULT_ESCALATION_WALL_SECONDS,
                      deadline_monotonic=None, **inputs):
    """Refine every finite sub-floor MC scenario; failures retain their MC entry.

    The estimator is the same on both hosts: an admitted accelerator evaluates
    the scenario's JAX unit-cube callback, and a CPU host runs that same
    callback as a batched float64 JAX kernel, or the declared float64 scalar
    integrand where no native callback exists. Only likelihood execution
    changes; proposal draws, densities, RNG, weights and reductions are shared.
    """
    outcome = {"lnZ": np.array(lnZ, dtype=float), "ess": dict(ess), "records": {}, "attempts": {}}
    failures = escalation._failing_indices(lnZ, ess)
    if not failures or n_draws < controls._IMPORTANCE_DRAWS:
        return outcome
    if state is None:
        outcome["attempts"] = {escalation._scenario_name(i): {"status": "unavailable", "reason": "no MC pilot in handoff"} for i in failures}
        return outcome
    state = validate_state(state, input_identity, len(lnZ), inputs["M_s_Msun"],
                           target_distribution=inputs.get("target_distribution"))
    try:
        blocks = escalation._population_blocks(
            M_s_Msun=inputs["M_s_Msun"], R_s_Rsun=inputs["R_s_Rsun"], plx=inputs["plx"],
            contrast_separations=inputs["contrast_separations"], contrast_values=inputs["contrast_values"],
            resolution_limit_arcsec=inputs["resolution_limit_arcsec"], background_population=inputs["background_population"],
            background_area_sq_deg=inputs["background_area_sq_deg"], target_tess_mag=inputs["target_tess_mag"],
            target_teff_k=inputs.get("target_teff_k"),
            **({"stellar_light": inputs["stellar_light"], "target_feh": inputs["target_feh"]} if inputs.get("stellar_light") is not None else {}),
            **({"joint_observations": inputs["joint_observations"]} if inputs.get("joint_observations") is not None else {}),
        )
    except ValueError as exc:
        # An invalid population prior blocks refinement without changing the initial MC evidence.
        outcome["attempts"] = {escalation._scenario_name(i): {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"} for i in failures}
        return outcome
    # Required scenarios first, each group in descending probability: stop once the rest is
    # outside the margin and cannot gate or flip the run.
    period_days = inputs["period_days"]
    weighted = escalation._period_weighted_evidences(lnZ, period_days)
    required = set(escalation.stage_scenarios(lnZ, ess, period_days=period_days))
    ordered = sorted(failures, key=lambda index: (index in required, float(weighted[index])), reverse=True)
    probs, _ = escalation._normalize_probabilities(weighted)

    plans = {}

    def scenario_plan(index):
        if index not in plans:
            if index < escalation.N_TARGET_SCENARIOS:
                distribution = inputs.get("target_distribution")
                plan = escalation._target_plan_entry(
                    index, **({"target_distribution": distribution} if distribution is not None else {}))
            else:
                plan = _neighbor_plan_entry(
                    index, inputs.get("nearby_stars"), inputs["target_feh"],
                    (inputs.get("folded") or {}).get("host_depth_ppm", inputs["depth_ppm"])
                    * escalation.FRACTION_PER_PART_PER_MILLION,
                    inputs.get("stellar_light"),
                    **({"joint_observations": inputs["joint_observations"]} if inputs.get("joint_observations") is not None else {}),
                )
            plans[index] = plan
        return plans[index]

    def refine(index):
        """One scenario's refinement record, sampled a second time when a scenario that matters is refused.

        Where the learned kernels end up is partly chance, and one more minute with a fresh seed
        usually passes where nested sampling needs many. Every estimate stands on its own fresh draws.
        """
        first = sample(index, 1)
        if first["status"] != "unresolved" or first["log_evidence"] is None:
            return first
        values = np.array(lnZ, dtype=float)
        values[index] = first["log_evidence"]
        share = escalation._normalize_probabilities(escalation._period_weighted_evidences(values, period_days))[0][index]
        if share <= escalation.MAXIMUM_UNCONVERGED_SCENARIO_PROBABILITY:
            return first
        second = sample(index, 2)
        # Two refused estimates bound the scenario by the larger one.
        kept, other = ((second, first) if second["status"] == "accepted"
                       or (second.get("log_evidence") or -math.inf) > first["log_evidence"] else (first, second))
        return {**kept, "wall_seconds": first["wall_seconds"] + second["wall_seconds"],
                "other_attempt": {key: other.get(key) for key in (
                    "random_seed", "status", "reason", "log_evidence", "effective_sample_size", "n_likelihood_calls")}}

    def sample(index, attempt):
        """One refinement; it reads only the run's inputs and the seed of its attempt."""
        name = escalation._scenario_name(index)
        points = state["centres"].get(str(index))
        if points is None:
            return {"status": "unavailable", "reason": "no finite MC pilot centres"}
        plan = scenario_plan(index)
        if plan is None:
            return {"status": "unavailable", "reason": "scenario plan unavailable"}
        seed = int(np.random.SeedSequence([state["seed"], index, attempt]).generate_state(1, dtype=np.uint32)[0])
        plan["mc_importance_identity"] = state["identity"]
        plan["mc_importance_controls"] = stage_controls()
        plan["estimator"] = ESTIMATOR
        started = time.monotonic()
        token = native_stage.set((VERSION, state["identity"], stage_controls()))
        try:
            result = escalation._nested_call(
                plan, blocks=blocks, time=inputs["time"], flux=inputs["flux"], sigma=inputs["sigma"],
                period_days=inputs["period_days"], M_s_Msun=inputs["M_s_Msun"], R_s_Rsun=inputs["R_s_Rsun"],
                u1=inputs["u1"], u2=inputs["u2"], exptime_days=inputs["exptime_days"],
                bin_integration_days=inputs["bin_integration_days"],
                target_aperture_flux_fraction=inputs["target_aperture_flux_fraction"],
                target_feh=inputs["target_feh"], target_teff_k=inputs.get("target_teff_k"),
                nsamples=inputs["nsamples"], random_seed=seed, n_jobs=n_jobs,
                importance_posterior=[(np.asarray(points), np.full(len(points), 1.0 / len(points)))],
                **({"baseline": inputs["baseline"]} if inputs.get("baseline") is not None else {}),
                **({"folded": inputs["folded"]} if inputs.get("folded") else {}),
                **({"stellar_light": inputs["stellar_light"]} if inputs.get("stellar_light") is not None else {}),
                **({"joint_observations": inputs["joint_observations"]} if inputs.get("joint_observations") is not None else {}),
            )
        except (NestedCheckpointPaused, CheckpointInputMismatch):
            raise
        except (RuntimeError, MemoryError, ArithmeticError, np.linalg.LinAlgError, TrexEvidenceUnavailableError) as exc:
            # An unavailable proposal or likelihood retains MC; a damaged checkpoint must refuse the run.
            return {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}",
                    "random_seed": seed, "wall_seconds": time.monotonic() - started,
                    **({"unresolved_numerical_failures": exc.count}
                       if isinstance(exc, NumericalLikelihoodError) else {})}
        finally:
            native_stage.reset(token)
        record = {
            "scenario": name, "index": index, "estimator": ESTIMATOR, "random_seed": seed,
            "log_evidence": float(result.log_evidence + plan["log_prior"]) if math.isfinite(result.log_evidence + plan["log_prior"]) else None,
            "log_evidence_error_nats": float(result.log_evidence_error) if math.isfinite(result.log_evidence_error) else None,
            "effective_sample_size": float(result.effective_sample_size) if math.isfinite(result.effective_sample_size) else None,
            "n_draws": int(result.n_draws),
            "n_likelihood_calls": int(result.n_likelihood_calls), "n_centres": int(result.n_centres),
            "defensive_fraction": float(result.defensive_fraction), "maximum_weight_share": float(result.maximum_weight_share),
            "execution_provenance": result.execution_provenance, "wall_seconds": time.monotonic() - started,
            "execution_backend": (result.execution_provenance or {}).get("backend"),
        }
        if record["log_evidence"] is None or result.n_draws != controls._IMPORTANCE_DRAWS:
            reason = "MC-pilot importance did not return finite evidence at the registered budget"
        else:
            reason = escalation._mc_importance_refusal(result, record["log_evidence"], float(lnZ[index]), ess[index])
        record.update(status="accepted" if reason is None else "unresolved", reason=reason)
        return record

    # A scenario with a continuous host distribution compiles a much larger
    # kernel; running it beside another refinement shares one device and slows both.
    def continuous_host(index):
        if state["centres"].get(str(index)) is None:
            return False
        plan = scenario_plan(index)
        distribution = None if plan is None else plan.get("host_distribution")
        return distribution is not None and HostMeasure(distribution, None).marginals is not None

    workers = concurrent_scenarios()
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    futures = {}
    try:
        for position, index in enumerate(ordered):
            # A refused scenario is left to nested sampling; it must not send the hopeless ones after it through here.
            waiting = {key: outcome["ess"][key] for key in ordered[position:]}
            if (index not in required
                    and sum(float(probs[key]) for key in waiting) <= escalation.MAXIMUM_UNCONVERGED_SCENARIO_PROBABILITY
                    and not escalation.residual_could_flip_decision(outcome["lnZ"], waiting, period_days=period_days)):
                break
            isolated = pool is not None and continuous_host(index)
            if pool is None or isolated:
                if isolated and futures:
                    wait(tuple(futures.values()))
                record = refine(index)
            else:
                for ahead in ordered[position:position + workers]:
                    if (ahead == index or ahead in required) and not continuous_host(ahead) and ahead not in futures:
                        futures[ahead] = pool.submit(contextvars.copy_context().run, refine, ahead)
                record = futures.pop(index).result() if index in futures else refine(index)
            name = escalation._scenario_name(index)
            outcome["attempts"][name] = record
            if record["status"] == "accepted":
                outcome["lnZ"][index] = record["log_evidence"]
                outcome["ess"][index] = record["effective_sample_size"]
                outcome["records"][name] = record
                probs, _ = escalation._normalize_probabilities(
                    escalation._period_weighted_evidences(outcome["lnZ"], period_days)
                )
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    return outcome
