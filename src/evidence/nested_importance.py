"""Defensive importance refinement for nested evidence."""

from __future__ import annotations

from contextlib import nullcontext
import math
from time import monotonic as _monotonic
from time import perf_counter as _perf_counter
from typing import Optional

import numpy as np
from trex.evidence import nested_controls as controls
from trex.foundation.errors import NumericalLikelihoodError


from trex.runtime.hardware import resolve_n_jobs
from trex.runtime.logging import collect_worker_warnings, start_worker_warning_spool, worker_warning_report
from trex.evidence._importance_checkpoint import ImportanceCheckpoint
from trex.evidence._importance_native import native_importance_evaluator, native_importance_session
from trex.evidence.nested_checkpoint import checkpoint_context as _checkpoint_context
from trex.evidence.nested_checkpoint import checkpoint_identity as _checkpoint_identity
from trex.evidence.nested_controls import (
    ImportanceEvidenceResult,
    _IMPORTANCE_CENTRES,
    _IMPORTANCE_DEFENSIVE_FRACTION,
    _IMPORTANCE_ADAPTATION_DRAWS,
    _IMPORTANCE_DRAWS,
    _IMPORTANCE_EVALUATION_CHUNK,
    _NATIVE_UNIT_LIKELIHOOD_VERSION,
)
from trex.evidence.nested_sampling import _cached_importance_block, _worker_pool
from trex.evidence.transit_shape import TransitShape
from trex.evidence.importance_proposal import (
    _PROPOSAL_KERNEL_MIXTURE,
    _PROPOSAL_PROBIT_GAUSSIAN,
    _ProposalDensity,
    _draw_proposal,
    _validate_proposal,
)


# Fill the capacity-adaptive block pipeline inside each leased estimation call.
_ESTIMATION_BLOCKS_PER_DEVICE = 128


class _LogLikelihoodBlock:
    """``lnL(prior_transform(u))`` for a block of unit-cube points.

    The integrand dynesty integrates, as a picklable callable for a spawn pool.
    """

    def __init__(self, prior_transform, log_likelihood):
        self.prior_transform = prior_transform
        self.log_likelihood = log_likelihood

    def __call__(self, points: np.ndarray) -> np.ndarray:
        values = np.array(
            [self.log_likelihood(self.prior_transform(np.array(point, dtype=float))) for point in points],
            dtype=float,
        )
        invalid = np.isnan(values) | np.isposinf(values)
        if np.any(invalid):
            raise NumericalLikelihoodError("scalar importance likelihood returned NaN or +inf", int(invalid.sum()))
        return values


# EXECUTION_POLICY: heaviest draws evaluated twice, and how often their values may still change.
_CONFIRMED_DRAWS = 4096
_CONFIRMATION_PASSES = 10
def _confirm_heaviest(log_l, log_q, evaluate, tolerance):
    """Evaluate the draws that carry the estimate a second time; ``(log_l, corrected values)``.

    A few accelerator evaluations in hundreds return values their inputs do not reproduce. One value that
    is too high carries the whole estimate, so the heaviest draws are repeated until none of them changes.
    A value that is too low loses one draw in a million and needs no search. A draw that changed is
    evaluated again on the next pass even when its new value removes it from the heaviest ones.
    """
    corrected = []
    for _ in range(_CONFIRMATION_PASSES):
        index = np.argsort(log_l - log_q, kind="stable")[-_CONFIRMED_DRAWS:]
        index = np.union1d(index[np.isfinite(log_l[index])], [i for i, _, _ in corrected]).astype(int)
        again = np.asarray(evaluate(index), dtype=float)
        invalid = np.isnan(again) | np.isposinf(again)
        if again.shape != index.shape or invalid.any():
            raise NumericalLikelihoodError("a repeated likelihood returned NaN or +inf", int(invalid.sum()) or 1)
        with np.errstate(invalid="ignore"):
            wrong = ~((again == log_l[index]) | (np.abs(again - log_l[index]) <= tolerance))
        if not wrong.any():
            return log_l, corrected
        corrected += [[int(i), float(log_l[i]), float(value)] for i, value in zip(index[wrong], again[wrong])]
        log_l = log_l.copy()
        log_l[index[wrong]] = again[wrong]
    raise NumericalLikelihoodError("the likelihood of the same draws keeps changing", int(wrong.sum()))


def _host_devices():
    """Host devices of a processor run: a call of one block would leave all but one of them idle."""
    from trex.runtime._jax_runtime import jax

    return max(1, jax.local_device_count())


def _block_pipeline_metrics(execution):
    """Observed in-flight depth, live capacity and utilization per native wave.

    The native evaluator records one row per observed pipeline depth with its
    ``wave_count`` and the capacity probed before that wave.  A host-only run
    has no pipeline and reports missing rather than zero, which would read as
    "one block scheduled".  Utilization separates an idle scheduler (depth far
    below capacity) from a host-side proposal or likelihood cost that keeps the
    admitted blocks busy.
    """
    pipelines = list(execution.get("adaptive_pipeline") or ())
    for record in execution.get("recovery_waves") or ():
        pipelines.extend(record.get("adaptive_pipeline") or ())
    widths, capacities = [], []
    for pipeline in pipelines:
        for wave in pipeline.get("waves") or ():
            repeats = int(wave.get("wave_count", 1))
            width = int(wave["in_flight_blocks"])
            capacity = max(int(wave.get("capacity_blocks", width)), width)
            widths.extend([width] * repeats)
            capacities.extend([capacity] * repeats)
    if not widths:
        return {
            "blocks_in_flight_max": None,
            "blocks_in_flight_mean": None,
            "blocks_capacity_max": None,
            "blocks_capacity_mean": None,
            "blocks_in_flight_utilization_mean": None,
            "blocks_in_flight_utilization_max": None,
            "block_pipeline_waves": 0,
        }
    utilization = [width / capacity for width, capacity in zip(widths, capacities)]
    return {
        "blocks_in_flight_max": max(widths),
        "blocks_in_flight_mean": float(sum(widths)) / len(widths),
        "blocks_capacity_max": max(capacities),
        "blocks_capacity_mean": float(sum(capacities)) / len(capacities),
        "blocks_in_flight_utilization_mean": float(sum(utilization)) / len(utilization),
        "blocks_in_flight_utilization_max": max(utilization),
        "block_pipeline_waves": len(widths),
    }


def _adapt_proposal(samples, weights, evaluate, rng, *, timings, checkpoint=None, evaluation_chunk=None,
                    proposal="kernel-mixture", prior_coordinates=(), shape=None):
    """Move the proposal onto the integrand in small tempered passes.

    Population Monte Carlo (Cappe et al. 2004, JCGS 13, 907) with adaptive tempering: each pass
    keeps the importance weights raised to the largest power that still leaves the target ESS,
    so a pilot far from the mass widens instead of collapsing. These draws only shape the final
    proposal; the estimate uses fresh draws, so adaptation cannot bias it.
    An optional input-bound checkpoint retains complete passes and the ordered
    likelihood prefix of the current pass. Its RNG state precedes that pass's
    proposal draws, so resume reconstructs them without repeating evaluations.
    Every evaluated pass contributes to cost, even if it finds no finite weight.
    ``proposal`` selects the family each pass refits; the default kernel
    mixture keeps its original calls and RNG order. Adaptation only shapes the
    proposal: the estimate uses fresh draws.
    ``timings`` accumulates wall seconds spent in likelihood evaluation and in
    ``_proposal_log_density``; it is a read-only observation of the same calls
    and never enters a draw, weight or evidence reduction.
    """
    _validate_proposal(proposal)
    from trex.evidence.importance_pilot import tempering_exponent

    if controls._IMPORTANCE_ADAPTATION_ROUNDS == 0:
        return samples, weights, []
    ndim = samples.shape[1]
    passes = []
    values = np.empty(0, dtype=float)
    if checkpoint is not None:
        restored = checkpoint.load_adaptation(
            ndim, controls._IMPORTANCE_ADAPTATION_ROUNDS, controls._IMPORTANCE_ADAPTATION_DRAWS)
        if restored is not None:
            samples, weights, passes, state, values, finished = restored
            rng.bit_generator.state = state
            if finished:
                return samples, weights, passes
        checkpoint.start_phase()
    if evaluation_chunk is None:
        evaluation_chunk = _IMPORTANCE_EVALUATION_CHUNK

    for round_index in range(len(passes), controls._IMPORTANCE_ADAPTATION_ROUNDS):
        state = rng.bit_generator.state
        if checkpoint is not None:
            checkpoint.retain_adaptation(samples, weights, passes, state, values)
        mixture, draws, inside = _draw_proposal(
            proposal, samples, weights, rng, controls._IMPORTANCE_ADAPTATION_DRAWS, ndim, prior_coordinates,
            shape)
        if values.size > inside.size:
            raise ValueError("importance adaptation checkpoint has too many evaluated likelihoods")
        log_l = np.empty(inside.size, dtype=float)
        log_l[:values.size] = values
        points = draws[inside]
        density = _ProposalDensity(proposal, mixture, points).start()
        for start in range(values.size, inside.size, evaluation_chunk):
            end = min(start + evaluation_chunk, inside.size)
            started = _perf_counter()
            part = np.asarray(evaluate(points[start:end]), dtype=float)
            timings["likelihood_seconds"] += _perf_counter() - started
            if part.shape != (end - start,):
                raise ValueError("adaptive importance likelihood must return one value per point")
            invalid = np.isnan(part) | np.isposinf(part)
            if np.any(invalid):
                raise NumericalLikelihoodError("an adaptive importance pass returned NaN or +inf", int(invalid.sum()))
            log_l[start:end] = part
            if checkpoint is not None:
                checkpoint.retain_adaptation(samples, weights, passes, state, log_l[:end])
        log_density = density.result()
        timings["proposal_density_seconds"] += density.compute_seconds
        log_w = log_l - log_density
        finite = np.flatnonzero(np.isfinite(log_w))
        exponent, ess = None, 0.0
        if finite.size:
            # A device kernel's last bits differ between CPU and GPU by <=2e-10
            # nats per draw. Tempering amplifies that difference into a
            # different centre resample and kernel covariance, i.e. a different
            # Monte Carlo realization whose spread is the reported evidence
            # error. Rounding at 1e-7 nats, three orders above that device
            # difference and far below the weight spread the adaptation acts
            # on, makes the same scenario construct the same proposal on both
            # hosts except at a rounding boundary. The unbiased estimate below
            # uses the unrounded likelihood at fresh draws.
            proposal_log_w = np.round(log_w[finite], decimals=7)
            exponent = tempering_exponent(proposal_log_w, controls._IMPORTANCE_ADAPTATION_ESS)
            tempered = np.exp(exponent * (proposal_log_w - np.max(proposal_log_w)))
            samples, weights = points[finite], tempered / tempered.sum()
            ess = float(1.0 / np.sum(weights ** 2))
        passes.append({
            "exponent": exponent,
            "effective_sample_size": ess,
            "likelihood_calls": int(inside.size),
            "proposal_centre_terms": int(inside.size) * (
                mixture["centre_terms"].size if proposal == _PROPOSAL_KERNEL_MIXTURE else 1
            ),
        })
        finished = finite.size == 0 or exponent == 1.0 or round_index + 1 == controls._IMPORTANCE_ADAPTATION_ROUNDS
        values = np.empty(0, dtype=float)
        if checkpoint is not None:
            checkpoint.retain_adaptation(
                samples, weights, passes, rng.bit_generator.state, values, finished=finished, force=True,
            )
        if finished:
            break
    return samples, weights, passes


def _pool_evaluator(block, pool, chunk):
    """Evaluate unit-cube draws through the existing spawn-pool block mapping."""
    def evaluate(points):
        if not len(points):
            return np.empty(0, dtype=float)
        if pool is None:
            return np.asarray(block(points), dtype=float)
        blocks = [points[lo:lo + chunk] for lo in range(0, len(points), chunk)]
        return np.concatenate([
            np.asarray(part, dtype=float)
            for part in pool.map(_cached_importance_block, blocks, chunksize=1)
        ])
    return evaluate


def _run_importance_sampler(
    prior_transform,
    log_likelihood,
    posteriors,
    *,
    n_dimensions: int,
    random_seed: int,
    n_jobs: Optional[int],
    n_draws: int = _IMPORTANCE_DRAWS,
    native_integrand=None,
    cpu_native_integrand=None,
    proposal: str = "kernel-mixture",
) -> ImportanceEvidenceResult:
    """Defensive importance sampling of the unit-cube integral over a pooled nested posterior.

    ``posteriors`` is a sequence of ``(unit_samples, normalized_weights)``, one
    per independent nested run, pooled with equal run weight. The proposal is
    fixed before any draw: ``_IMPORTANCE_CENTRES`` equal-weight centres
    systematically resampled from the pool, Gaussian kernels with Scott's
    bandwidth on the pooled weighted covariance, mixed with the uniform prior
    at ``_IMPORTANCE_DEFENSIVE_FRACTION``. Draws outside the cube carry zero
    weight and count in the mean. A likelihood exception propagates: a failed
    evaluation is never read as zero support. ``native_integrand`` replaces
    only the ordered likelihood execution with the real scenario's JAX
    callback on an admitted accelerator. Without one, ``cpu_native_integrand``
    runs the same callback as a batched float64 JAX kernel on the CPU device;
    when the scenario has no native callback, the declared float64 scalar
    integrand is evaluated instead. Proposal draws, densities, RNG and all
    float64 NumPy reductions stay on the host. ``n_likelihood_calls`` includes both
    adaptation and fresh estimation points inside the cube; ``n_draws`` is
    only the final estimator budget. Device pilots/padding/retries are separate
    execution overhead and do not enter either estimator. The execution
    provenance also times likelihood evaluation and ``_proposal_log_density``
    separately (``likelihood_seconds``, ``proposal_density_seconds``) and
    reports the observed native pipeline depth and live capacity
    (``blocks_in_flight_max``, ``blocks_in_flight_mean``,
    ``blocks_capacity_max``, ``blocks_capacity_mean``,
    ``blocks_in_flight_utilization_mean``) plus exact host proposal-density
    work (``proposal_density_points``, ``proposal_density_centre_terms``); the
    counters are read-only, cover work done by
    this call, and never enter a draw or reduction.

    ``proposal="probit-gaussian"`` is opt-in and replaces the kernel component
    with one Gaussian fit in probit coordinates ``z = Phi^{-1}(u)``, keeping the
    same uniform prior component. Its density divides by the exact probit
    Jacobian ``prod_i phi(z_i)``. Draws use the unmodified normal CDF; a draw
    that ``ndtr`` rounds onto the cube boundary is neither clipped nor
    redrawn: like a kernel draw outside the cube it is a zero contribution
    that still counts in ``n_draws`` (see ``_probit_draws``). It reports
    ``n_centres=1`` and the selected family always appears in the execution
    provenance as ``proposal``. The default family above is unchanged; the
    opt-in family has not been shown to be more accurate.
    """
    _validate_proposal(proposal)
    from trex.evidence.importance_pilot import native_stage
    from trex.evidence.importance_pilot import ESTIMATOR

    for value, label, minimum in (
        (n_dimensions, "parameter count", 1), (n_draws, "importance draw count", 2),
        (random_seed, "random seed", 0),
    ):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{label} must be an integer >= {minimum}")
    n_runs = len(posteriors)
    stage_identity = native_stage.get()
    if n_runs == 0:
        raise ValueError("importance refinement needs at least one nested posterior")
    ndim = int(n_dimensions)
    sample_parts, weight_parts = [], []
    for unit_samples, normalized_weights in posteriors:
        unit_samples, normalized_weights = np.asarray(unit_samples), np.asarray(normalized_weights)
        if (unit_samples.dtype.kind not in "iuf" or normalized_weights.dtype.kind not in "iuf"
                or unit_samples.ndim != 2 or unit_samples.shape[1] != ndim
                or normalized_weights.shape != (len(unit_samples),)
                or not np.isfinite(unit_samples).all() or np.any((unit_samples < 0) | (unit_samples > 1))
                or not np.isfinite(normalized_weights).all() or np.any(normalized_weights < 0)
                or not np.isclose(normalized_weights.sum(), 1.0, rtol=1e-12, atol=0.0)):
            raise ValueError("nested posterior requires finite unit-cube samples and normalized non-negative weights")
        sample_parts.append(np.asarray(unit_samples, dtype=float))
        weight_parts.append(np.asarray(normalized_weights, dtype=float) / n_runs)
    samples, weights = np.concatenate(sample_parts), np.concatenate(weight_parts)
    random_seed = int(random_seed)
    rng = np.random.default_rng(random_seed)
    accelerated = native_integrand is not None
    native = native_integrand if accelerated else cpu_native_integrand
    # Every route learns the proposal in the same coordinates; only the likelihood's execution differs.
    integrand = getattr(log_likelihood, "__self__", native)
    prior_coordinates = getattr(integrand, "prior_coordinates", ())
    shape = TransitShape.of(integrand)
    runtime = _checkpoint_context.get()
    completed_values = np.empty(0, dtype=float)
    executions = []
    checkpoint = None
    if runtime is not None:
        prefix, deadline = runtime
        if prefix is None and stage_identity is None:
            raise RuntimeError("resumable escalation requires a candidate-owned checkpoint directory")
        # An ordered likelihood prefix is reusable only if the RNG can recreate
        # the same draws, including NumPy's distribution transforms.
        rng_identity = np.__version__, rng.bit_generator.state
        identity_inputs = (
            "importance", prior_transform, log_likelihood, posteriors, n_dimensions,
            random_seed, rng_identity, int(n_draws), _IMPORTANCE_CENTRES, _IMPORTANCE_DEFENSIVE_FRACTION,
            stage_identity, *(() if shape is None else ("transit-shape-v2",)),
            # An old approximation must not be mixed with new likelihoods on resume.
            *((_NATIVE_UNIT_LIKELIHOOD_VERSION, "jax-native") if native is not None else ("scalar-cpu",)),
        )
        # The probit inverse and CDF boundary treatment determine which draws are evaluated.
        if proposal != _PROPOSAL_KERNEL_MIXTURE:
            identity_inputs += (proposal, "unclipped-ndtr-v1")
        identity = _checkpoint_identity(identity_inputs)
        checkpoint = ImportanceCheckpoint(prefix, deadline, identity, n_draws, clock=_monotonic)
        completed_values, executions = checkpoint.values, checkpoint.executions
    if native is not None:
        evaluate_native_batch, pilots = native_importance_evaluator(accelerated=accelerated)

    adaptation = []
    batch = None
    timings = {"proposal_density_seconds": 0.0, "likelihood_seconds": 0.0}
    if stage_identity is not None:
        if native is not None:
            from trex.accelerators._native_unit_batch import NativeUnitCubeBatch

            def adapt(points):
                nonlocal batch
                if batch is None:
                    batch = NativeUnitCubeBatch(native, points if accelerated else points[:_IMPORTANCE_EVALUATION_CHUNK])
                batch.points = points
                return evaluate_native_batch(batch)
            with native_importance_session(accelerated=accelerated, leased=stage_identity is not None):
                # A whole pass per accelerator call, as the estimation groups its calls: a
                # 1,000-point call is one kernel block, so the device never overlaps two.
                samples, weights, adaptation = _adapt_proposal(
                    samples, weights, adapt, rng, timings=timings, checkpoint=checkpoint,
                    proposal=proposal, evaluation_chunk=(
                        _IMPORTANCE_ADAPTATION_DRAWS if accelerated else _IMPORTANCE_EVALUATION_CHUNK * _host_devices()),
                    prior_coordinates=prior_coordinates, shape=shape,
                )
        else:
            # No native scenario callback: the identical proposal is shaped by
            # the float64 scalar unit-cube integrand the scenario declares.
            # The adaptive passes are the same cost as a quarter of the final
            # draw stage, so they use the existing worker mapping too.
            block = _LogLikelihoodBlock(prior_transform, log_likelihood)
            workers = resolve_n_jobs(n_jobs)
            spool = start_worker_warning_spool() if workers > 1 else None
            try:
                pool = _worker_pool(
                    workers, importance_block=block, warning_report=worker_warning_report(spool))
            except BaseException:
                collect_worker_warnings(spool, 0)
                raise
            successful = False
            try:
                adapt = _pool_evaluator(block, pool, _IMPORTANCE_EVALUATION_CHUNK)
                samples, weights, adaptation = _adapt_proposal(
                    samples, weights, adapt, rng, timings=timings, checkpoint=checkpoint,
                    evaluation_chunk=_IMPORTANCE_EVALUATION_CHUNK * workers,
                    proposal=proposal, prior_coordinates=prior_coordinates, shape=shape,
                )
                successful = True
            finally:
                if pool is not None:
                    try:
                        if successful:
                            pool.close()
                        else:
                            pool.terminate()
                        pool.join()
                    finally:
                        collect_worker_warnings(spool, workers)
    mixture, draws, inside = _draw_proposal(proposal, samples, weights, rng, n_draws, ndim, prior_coordinates, shape)

    if completed_values.size > inside.size:
        raise ValueError("importance checkpoint progress is incomplete or invalid")
    completed = completed_values.size
    log_l_parts = [completed_values] if completed else []
    if checkpoint is not None:
        checkpoint.start_phase()
        checkpoint.retain_estimation(log_l_parts, inside.size)

    points = draws[inside]
    density = _ProposalDensity(proposal, mixture, points).start()

    if native is not None:
        from trex.accelerators._native_unit_batch import NativeUnitCubeBatch

        if checkpoint is None:
            # The adaptation's batch keeps its compiled kernels for the fresh draws.
            evaluate = batch or NativeUnitCubeBatch(native, points)
            evaluate.points = points
            started = _perf_counter()
            log_l = evaluate_native_batch(evaluate, leased=stage_identity is not None)
            timings["likelihood_seconds"] += _perf_counter() - started
            execution = evaluate.provenance()
            if not accelerated:
                execution["backend"] = "jax-native-cpu"
            if stage_identity is not None:
                execution["stage_device_pilots"] = list(pilots.values())
        else:
            # Keep the actual device-admission/pilot/lease scheduler over the
            # recovery waves; never call a bare callback on an unleased device.
            evaluate = batch or NativeUnitCubeBatch(native, points)
            evaluate.points = points
            session = (native_importance_session(accelerated=accelerated, leased=stage_identity is not None)
                       if completed < inside.size else nullcontext(0))
            with session as active_devices:
                # A leased pipeline group spans enough blocks per device for the
                # capacity-adaptive pipeline to overlap launches; checkpoint saves
                # still advance only at completed ordered prefixes.
                group = max(_IMPORTANCE_EVALUATION_CHUNK, evaluate.block)
                if active_devices:
                    group = max(group, evaluate.block * _ESTIMATION_BLOCKS_PER_DEVICE * active_devices)
                elif not accelerated:
                    group *= _host_devices()
                session_index = len(executions)
                for start in range(completed, inside.size, group):
                    end = min(start + group, inside.size)
                    started = _perf_counter()
                    part = evaluate_native_batch(evaluate, slice(start, end), leased=stage_identity is not None)
                    timings["likelihood_seconds"] += _perf_counter() - started
                    log_l_parts.append(part)
                    record = evaluate.provenance()
                    if not accelerated:
                        record["backend"] = "jax-native-cpu"
                    if stage_identity is not None:
                        record["stage_device_pilots"] = list(pilots.values())
                    record["logical_likelihood_calls"] = end - completed
                    if len(executions) == session_index:
                        executions.append(record)
                    else:
                        executions[session_index] = record
                    checkpoint.retain_estimation(log_l_parts, inside.size)
            log_l = np.concatenate(log_l_parts) if log_l_parts else np.empty(0, dtype=float)
            execution = {"backend": "jax-native-cpu" if not accelerated else "jax-native-unit-cube",
                         "logical_likelihood_calls": int(inside.size),
                         "reduction_backend": "numpy-cpu-original-order", "recovery_waves": executions}
    else:
        evaluate = _LogLikelihoodBlock(prior_transform, log_likelihood)
        workers = resolve_n_jobs(n_jobs)
        # Ship the block callable once per worker through the pool initializer;
        # mapping a module-level cached function keeps the integrand out of the
        # per-task pickle.  Blocks, order, chunking and reductions are
        # unchanged, so the executed draws are bitwise the same.
        warning_spool = start_worker_warning_spool() if workers > 1 else None
        try:
            pool = _worker_pool(
                workers, importance_block=evaluate, warning_report=worker_warning_report(warning_spool)
            )
        except BaseException:
            collect_worker_warnings(warning_spool, 0)  # Nothing ran; only remove the spool.
            raise
        successful = False
        try:
            # One block per allocated CPU per wave keeps parallelism and bounds
            # the unchecked interval without changing draws or reduction order.
            group = _IMPORTANCE_EVALUATION_CHUNK * workers
            for start in range(completed, inside.size, group):
                blocks = [points[lo:min(lo + _IMPORTANCE_EVALUATION_CHUNK, inside.size)]
                          for lo in range(start, min(start + group, inside.size), _IMPORTANCE_EVALUATION_CHUNK)]
                if pool is None:
                    started = _perf_counter()
                    parts = list(map(evaluate, blocks))
                    timings["likelihood_seconds"] += _perf_counter() - started
                else:
                    started = _perf_counter()
                    parts = pool.map(_cached_importance_block, blocks, chunksize=1)
                    timings["likelihood_seconds"] += _perf_counter() - started
                log_l_parts.extend(np.asarray(part, dtype=float) for part in parts)
                if checkpoint is not None:
                    checkpoint.retain_estimation(log_l_parts, inside.size)
            successful = True
        finally:
            if pool is not None:
                try:
                    if successful:
                        pool.close()
                    else:
                        pool.terminate()
                    pool.join()
                finally:
                    collect_worker_warnings(warning_spool, workers)
        log_l = np.concatenate(log_l_parts) if log_l_parts else np.empty(0)
        execution = {"backend": "scalar-cpu", "logical_likelihood_calls": int(inside.size),
                     "reduction_backend": "numpy-cpu-original-order"}
    log_q = density.result()
    timings["proposal_density_seconds"] += density.compute_seconds
    if adaptation:
        execution["adaptation"] = adaptation
    adaptive_calls = sum(record["likelihood_calls"] for record in adaptation)
    total_calls = int(inside.size) + adaptive_calls
    execution.update(logical_likelihood_calls=total_calls, estimation_likelihood_calls=int(inside.size),
                     adaptation_likelihood_calls=adaptive_calls)
    execution.update(timings)
    final_centre_terms = int(inside.size) * (
        mixture["centre_terms"].size if proposal == _PROPOSAL_KERNEL_MIXTURE else 1
    )
    execution["proposal_density_points"] = int(inside.size) + adaptive_calls
    execution["proposal_density_centre_terms"] = final_centre_terms + sum(
        int(record.get("proposal_centre_terms", 0)) for record in adaptation
    )
    execution.update(_block_pipeline_metrics(execution))
    execution["proposal"] = proposal
    invalid = np.isnan(log_l) | np.isposinf(log_l)
    if np.any(invalid):
        raise NumericalLikelihoodError("the importance-refinement likelihood returned NaN or +inf", int(invalid.sum()))
    if not np.isfinite(log_q).all():
        raise NumericalLikelihoodError("the proposal density is not finite", int((~np.isfinite(log_q)).sum()))
    if native is not None:
        from trex.accelerators import _jax_devices

        log_l, corrected = _confirm_heaviest(
            log_l, log_q, lambda index: evaluate_native_batch(evaluate, index, leased=stage_identity is not None),
            _jax_devices.DEVICE_PILOT_LNL_TOLERANCE_FLOAT32)
        execution["corrected_draws"] = corrected
    log_w = log_l - log_q
    finite = np.isfinite(log_w)
    if not np.any(finite):
        raise RuntimeError("no importance draw landed on the likelihood support")
    shift = float(np.max(log_w[finite]))
    w = np.zeros(n_draws)
    w[inside[finite]] = np.exp(log_w[finite] - shift)
    mean_w = float(np.mean(w))
    return ImportanceEvidenceResult(
        log_evidence=shift + math.log(mean_w),
        log_evidence_error=float(np.std(w, ddof=1) / math.sqrt(n_draws) / mean_w),
        n_draws=int(n_draws),
        n_likelihood_calls=total_calls,
        effective_sample_size=float(w.sum() ** 2 / np.sum(w ** 2)),
        maximum_weight_share=float(w.max() / w.sum()),
        n_centres=1 if proposal == _PROPOSAL_PROBIT_GAUSSIAN else _IMPORTANCE_CENTRES,
        defensive_fraction=_IMPORTANCE_DEFENSIVE_FRACTION,
        random_seed=random_seed,
        **({"estimator": ESTIMATOR} if stage_identity is not None else {}),
        execution_provenance=execution,
    )
