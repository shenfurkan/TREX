"""Evidence compression, ridge factors and chain factors of the BlackJAX estimator."""

import numpy as np

from trex.accelerators import _jax_models as models


# Algorithmic Monte Carlo budget for conditional compression uncertainty only.
# Fowlie et al. (2021), section 4.2; not a TREX accuracy/coverage calibration.
_COMPRESSION_REPLICATES = 256

# Diagonal ridge for an opt-in direction metric's host Cholesky factor.
_PILOT_RIDGE_SCALE = 1e-10

# Persisted in ``calls`` as physically dispatched initialization lanes that were
# not logically committed (block padding and lanes dropped after an invalid one).
_INITIALIZATION_PADDING = "initialization_padding"


def _compression_log_evidences(key, dead_logl, live_counts, final_logl):
    """Fowlie (2021) section 4.2: joint-order-statistic compression simulations.

    Stream 256 paths without retaining a dead-points x paths working set.
    Same Riemann/equal-live rule as the point estimate; no final live deaths.
    ``-Exp(1)/n`` is ``log(Beta(n,1))`` under the declared IID idealization.
    Likelihood inputs and outputs are RELATIVE to one fixed log-likelihood
    offset. Do not add the offset before estimating dispersion or posterior.
    """
    jax, jnp = models.jax, models.jnp

    def body(carry, event):
        logx, logz = carry
        index, logl, count = event
        event_key = jax.random.fold_in(jax.random.fold_in(key, jnp.uint32(index >> 32)),
                                      jnp.uint32(index & np.iinfo(np.uint32).max))
        change = -jax.random.exponential(event_key,
                                         (_COMPRESSION_REPLICATES,), dtype=jnp.float64) / count
        logmass = logx + jnp.log(-jnp.expm1(change))
        return (logx + change, jnp.logaddexp(logz, logmass + logl)), None

    initial = (jnp.zeros(_COMPRESSION_REPLICATES, dtype=jnp.float64),
               jnp.full(_COMPRESSION_REPLICATES, -jnp.inf, dtype=jnp.float64))
    (logx, logz), _ = jax.lax.scan(body, initial,
        (jnp.arange(dead_logl.size, dtype=jnp.int64), dead_logl, live_counts))
    log_mean_live = jax.scipy.special.logsumexp(final_logl) - jnp.log(final_logl.size)
    return jnp.logaddexp(logz, logx + log_mean_live)


def _relative_log_likelihood(values, offset):
    """Separate a common log scale without changing support or clipping values.

    Reject finite inputs whose subtraction overflows: that is an unresolved
    arithmetic/domain failure, not an observational support zero. Absolute logZ
    fields remain rounded float64 views; relative fields are the precise audit.
    """
    values = np.asarray(values, dtype=np.float64)
    with np.errstate(over="raise", invalid="raise"):
        try:
            relative = values - offset
        except FloatingPointError as exc:
            raise ArithmeticError("native log-likelihood dynamic range exceeds offset arithmetic") from exc
    if np.any(np.isfinite(values) & ~np.isfinite(relative)):
        raise ArithmeticError("native log-likelihood dynamic range exceeds offset arithmetic")
    return relative


def _ridge_cholesky_factor(positions):
    """Host float64 Cholesky factor of the ridge-stabilized live covariance.

    Mirrors the kernel's ``prepare`` centering (displacements about the first
    point, divided by ``n - 1``) so the factor describes the same ensemble. The
    ridge ``1e-10 * max(trace / dimension, 1.0)`` on the diagonal keeps a
    collapsed ensemble factorable, where ``prepare`` deliberately fails instead.
    A covariance needs at least two points; anything else raises through the
    caller's failure history rather than returning an undeclared metric.
    """
    points = np.asarray(positions, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] < 2:
        raise ValueError("a direction metric requires at least two ensemble points")
    displacements = points - points[0]
    centered = displacements - displacements.mean(axis=0)
    covariance = centered.T @ centered / (points.shape[0] - 1)
    dimension = points.shape[1]
    ridge = _PILOT_RIDGE_SCALE * max(float(np.trace(covariance)) / dimension, 1.0)
    factor = np.linalg.cholesky(covariance + ridge * np.eye(dimension))
    if not np.isfinite(factor).all() or not (np.diag(factor) > 0.0).all():
        raise ValueError("invalid numerical direction covariance factor")
    return factor


def _split_ensemble_chain_factors(positions, loglikelihood, threshold, parent_indices):
    """One fixed factor per chain, taken from the opposite strict-survivor half.

    Strict survivors ``loglikelihood > threshold`` in live-state order split into
    a deterministic first half and second half. A chain whose parent lies in the
    first half uses the factor of the second half and vice versa, so no chain's
    metric is built from its own parent's points. A half holding fewer than two
    points cannot form a covariance; then one factor from all survivors serves
    both halves. A single strict survivor has no ensemble spread at all, so that
    batch falls back to the isotropic identity (documented degenerate-ensemble
    fallbacks) instead of failing the last deletion.
    """
    points = np.asarray(positions, dtype=np.float64)
    parents = np.asarray(parent_indices, dtype=np.int64)
    survivors = np.flatnonzero(np.asarray(loglikelihood, dtype=np.float64) > threshold)
    if survivors.size == 0:
        raise ValueError("a direction metric requires a strict survivor")
    if survivors.size == 1:
        # The end-game batches leave one strict survivor, which has no ensemble
        # spread to shape a direction; the isotropic metric keeps the run finite
        # instead of failing the last deletion on a degenerate covariance.
        return np.repeat(np.eye(points.shape[1], dtype=np.float64)[None], parents.size, axis=0)
    first, second = np.split(survivors, [survivors.size // 2])
    if first.size < 2 or second.size < 2:
        shared = _ridge_cholesky_factor(points[survivors])
        return np.repeat(shared[None], parents.size, axis=0)
    from_second = _ridge_cholesky_factor(points[second])
    from_first = _ridge_cholesky_factor(points[first])
    return np.where(np.isin(parents, first)[:, None, None], from_second, from_first)
