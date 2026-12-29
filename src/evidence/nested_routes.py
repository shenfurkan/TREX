"""Which sampler integrates one scenario: the native kernel, importance sampling or dynesty."""

from __future__ import annotations

import math as math
import os as os
from time import monotonic as _monotonic

import numpy as np

from trex.foundation.errors import TrexEvidenceUnavailableError
from trex.evidence.nested_checkpoint import (
    NestedCheckpointPaused,
    checkpoint_context as _checkpoint_context,
    checkpoint_identity as _checkpoint_identity,
)
from trex.evidence._blackjax_types import (
    BLACKJAX_CALIBRATED_LIVE_POINTS as _BLACKJAX_CALIBRATED_LIVE_POINTS,
    blackjax_call_ceiling as _blackjax_call_ceiling,
)
from trex.evidence.nested_controls import _DEFAULT_LIVE_POINTS
from trex.evidence.nested_controls import _NATIVE_INNER_STEPS_PER_DIMENSION
from trex.evidence.nested_controls import _native_kernel_policy
from trex.evidence.nested_controls import _selected_importance_proposal
from trex.evidence.nested_controls import _selected_nested_estimator
from trex.evidence.nested_sampling import _run_nested_sampler
from trex.evidence.nested_importance import _run_importance_sampler
from trex.evidence.nested_background_population import _BackgroundStarPopulation
from trex.evidence.nested_population import _BoundCompanionPopulation
from trex.evidence.transiting_planet_integrand import _TransitingPlanetIntegrand


# A private sentinel distinguishes an omitted live count or call ceiling from
# one the caller supplied, so only the default follows the selected estimator.
_UNSET = object()


def _default_nested_controls(n_live_points, max_likelihood_calls, n_dimensions):
    """Resolve omitted controls for the selected estimator; explicit values pass through.

    BlackJAX's only validated configuration is the calibrated 3,200-live
    setting, with its call ceiling derived from this run's live count and
    dimension.  Dynesty keeps its 400-live default and no explicit call cap.
    An explicit live count is a caller-owned budget: it is passed through
    unchanged, so an omitted ceiling keeps its existing refusal.
    """
    if n_live_points is not _UNSET:
        return n_live_points, None if max_likelihood_calls is _UNSET else max_likelihood_calls
    if _selected_nested_estimator() == "blackjax":
        if max_likelihood_calls is _UNSET:
            max_likelihood_calls = _blackjax_call_ceiling(
                _BLACKJAX_CALIBRATED_LIVE_POINTS,
                _BLACKJAX_CALIBRATED_LIVE_POINTS // 2,
                _NATIVE_INNER_STEPS_PER_DIMENSION * int(n_dimensions),
            )
        return _BLACKJAX_CALIBRATED_LIVE_POINTS, max_likelihood_calls
    return _DEFAULT_LIVE_POINTS, None if max_likelihood_calls is _UNSET else max_likelihood_calls


def _integrate(integrand, controls, scenario, n_dimensions, importance_posterior):
    """One nested run, or the importance refinement over ``importance_posterior``.

    Both integrate the identical unit-cube integrand, so a scenario has exactly
    one prior, likelihood and support whichever estimator is asked for.
    """
    estimator = _selected_nested_estimator()
    if importance_posterior is None:
        if estimator == "blackjax":
            if not callable(getattr(integrand, "jax_unit_integrand", None)):
                raise TrexEvidenceUnavailableError("this observation model has no native BlackJAX integrand; use dynesty")
            return _run_native_nested_sampler(integrand, controls, n_dimensions)
        return _run_nested_sampler(
            integrand.prior_transform, integrand.log_likelihood, controls, scenario, n_dimensions
        )
    acceleration = _native_refinement_integrand(integrand)
    return _run_importance_sampler(
        integrand.prior_transform,
        integrand.log_likelihood,
        importance_posterior,
        n_dimensions=n_dimensions,
        random_seed=controls.random_seed,
        n_jobs=controls.n_jobs,
        native_integrand=acceleration,
        cpu_native_integrand=None if acceleration is not None else _cpu_refinement_integrand(integrand),
        proposal=_selected_importance_proposal(),
    )


def _run_native_nested_sampler(integrand, controls, n_dimensions, *, batched=True):
    """One explicitly selected BlackJAX NSS run of the identical integrand.

    Unsupported native contracts raise rather than changing estimator or
    silently selecting CPU execution. Supplied host properties must be
    propagated by scenario callers, not fabricated here. The
    native result is ``evidence_calibrated=False`` until known-Z calibration.
    An active recovery context requires an owned directory and checks its
    deadline before native setup, as the dynesty path does.
    """
    runtime = _checkpoint_context.get()
    prefix, deadline = runtime if runtime is not None else (None, math.inf)
    if runtime is not None:
        if prefix is None:
            raise RuntimeError("resumable escalation requires a candidate-owned checkpoint directory")
        if _monotonic() >= deadline:
            raise NestedCheckpointPaused("nested wall deadline reached before sampling")
    from trex.accelerators import _jax_devices, _jax_models as models

    policy = _native_kernel_policy()
    if not models.HAS_JAX_TREX:
        raise RuntimeError("the BlackJAX nested estimator requires JAX float64 support")
    if controls.max_likelihood_calls is None:
        raise ValueError("the BlackJAX nested estimator requires an explicit likelihood ceiling")
    # Hosted atmospheres and eclipsed secondaries require scene metallicity.
    # PTP/DTP leave the target as host and consume its supplied u1/u2; their
    # companion populations only dilute, so metallicity is not a dependency.
    fixed_host_population_tp = (isinstance(integrand, _TransitingPlanetIntegrand)
                               and isinstance(integrand.population, (_BoundCompanionPopulation, _BackgroundStarPopulation))
                               and not integrand.hosted)
    if (integrand.population is not None and integrand.target_feh is None
            and not fixed_host_population_tp
            and not (integrand.hosted and isinstance(integrand.population, _BackgroundStarPopulation))):
        raise ValueError("the BlackJAX population-host contract requires target_feh")
    configured = models.jax.config.jax_default_device
    if configured is not None:
        device = configured
    else:
        accelerators = tuple(
            candidate for candidate in _jax_devices._usable_jax_devices()
            if candidate.platform not in ("cpu", "interpreter")
        )
        if accelerators:
            device = accelerators[0]
        elif os.environ.get("JAX_PLATFORMS") == "cpu":
            device = models.jax.devices("cpu")[0]
        else:
            raise RuntimeError("BlackJAX has no admitted accelerator; CPU execution requires explicit CPU placement")
    native = integrand.jax_unit_integrand(device=device)
    kernel = native_nested_kernel(
        native, n_dimensions=int(n_dimensions), n_live_points=controls.n_live_points,
        num_delete=controls.n_live_points // 2,
        num_inner_steps=_NATIVE_INNER_STEPS_PER_DIMENSION * int(n_dimensions),
        batched=batched, **policy,
    )
    # Prior positions and the slice key are separate streams of the one run seed.
    positions = np.random.default_rng(controls.random_seed).uniform(size=kernel.shape)
    recovery = ({} if prefix is None else {
        "checkpoint": prefix.with_suffix(".blackjax.npz"),
        "checkpoint_identity": _checkpoint_identity((integrand, controls._replace(n_jobs=1), batched, "blackjax-1.7.1")),
        "deadline": deadline,
    })
    return kernel.integrate(
        positions, models.jax.random.PRNGKey(controls.random_seed),
        evidence_tolerance=controls.evidence_tolerance,
        max_likelihood_calls=int(controls.max_likelihood_calls),
        random_seed=controls.random_seed,
        **recovery,
    )


def _refinement_native_capable(integrand):
    """Whether the scenario declares a float64 JAX unit-cube callback."""
    from trex.accelerators import _jax_models as models
    return models.HAS_JAX_TREX and callable(getattr(integrand, "jax_unit_integrand", None))


def _native_refinement_integrand(integrand):
    """Use native callbacks on admitted accelerators, honoring explicit CPU placement.

    This selects only likelihood execution for the unchanged defensive
    estimator; it does not select BlackJAX evidence or bypass its calibration.
    Missing optional acceleration retains the declared scalar CPU path. A
    selected native callback's numerical/loader failure must propagate.
    """
    from trex.accelerators import _jax_devices, _jax_models as models

    if not _refinement_native_capable(integrand):
        return None
    configured = models.jax.config.jax_default_device
    if configured is not None:
        return integrand if configured.platform not in ("cpu", "interpreter") else None
    return (
        integrand
        if any(device.platform not in ("cpu", "interpreter") for device in _jax_devices._usable_jax_devices())
        else None
    )


def _cpu_refinement_integrand(integrand):
    """The same native callback for batched float64 execution on the CPU device.

    One integrand model then serves an accelerator host and a CPU host, so the
    refinement estimate is comparable across them; scenarios without a native
    callback keep the scalar reference path.
    """
    return integrand if _refinement_native_capable(integrand) else None


def native_nested_kernel(integrand, *, n_dimensions, n_live_points, num_delete, num_inner_steps, batched=False,
                         batched_initialization=False, initialization_block=64,
                         direction_metric="fixed-isotropic", speculative_expansions=0):
    """Build an experimental checked NSS kernel with optional evidence integration.

    Unit positions are dimensionless and log contours are nats. The adapter
    exposes raw dead/live states and optional evidence estimates; calibration and
    RNG ownership remain explicit caller obligations. Default routing stays dynesty.
    Optional execution policies are validated by ``NativeNestedKernel`` and are
    never a calibration claim.
    """
    from trex.evidence._blackjax_kernel import NativeNestedKernel

    return NativeNestedKernel(integrand, n_dimensions=n_dimensions, n_live_points=n_live_points,
                              num_delete=num_delete, num_inner_steps=num_inner_steps, batched=batched,
                              batched_initialization=batched_initialization,
                              initialization_block=initialization_block,
                              direction_metric=direction_metric,
                              speculative_expansions=speculative_expansions)
