"""The Monte Carlo pilot of the defensive importance stage: its seed, centres and tempering."""

from contextvars import ContextVar
import hashlib

import numpy as np

from trex.evidence import nested_controls as controls


ESTIMATOR = "mc-pilot-defensive-importance"
pilot_seed = ContextVar("trex_mc_importance_pilot_seed", default=None)
native_stage = ContextVar("trex_mc_importance_native_stage", default=None)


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
