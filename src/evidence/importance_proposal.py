"""The defensive importance proposals: their draws and densities."""

from __future__ import annotations

import functools
import itertools
import math
from threading import Thread
from time import perf_counter as _perf_counter
from typing import Optional

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp

from trex.evidence import nested_controls as controls
from trex.evidence.nested_controls import (
    _IMPORTANCE_CENTRES,
    _IMPORTANCE_DEFENSIVE_FRACTION,
    _IMPORTANCE_DENSITY_CHUNK,
)


_PROPOSAL_KERNEL_MIXTURE = "kernel-mixture"
_PROPOSAL_PROBIT_GAUSSIAN = "probit-gaussian"
_PROPOSAL_CHOICES = (_PROPOSAL_KERNEL_MIXTURE, _PROPOSAL_PROBIT_GAUSSIAN)


def _validate_proposal(proposal):
    if proposal not in _PROPOSAL_CHOICES:
        raise ValueError("proposal must be one of {0}".format(", ".join(_PROPOSAL_CHOICES)))
    return proposal


def _quadratic_terms(z, xp=np):
    """``z`` and its pairwise products: a Gaussian log density is linear in them."""
    row, column = np.triu_indices(z.shape[1])
    return xp.concatenate([z, z[:, row] * z[:, column]], axis=1)


def _local_kernel_shapes(whitened, multiplicities):
    """Cholesky factor of each centre's kernel, from the scatter of its nearest centres about it.

    One kernel width for the whole posterior is far wider than a thin curved one, whose global
    covariance measures the curve's extent; a neighbourhood follows the curve (locally adaptive
    importance sampling; Givens & Raftery 1996, JASA 91, 132, DOI 10.1080/01621459.1996.10476670).
    Too few distinct centres to measure a neighbourhood keep the global kernel.
    """
    count, ndim = whitened.shape
    near = controls._IMPORTANCE_KERNEL_NEIGHBOURS
    if count < near:
        return np.broadcast_to(np.eye(ndim), (count, ndim, ndim))
    index = cKDTree(whitened).query(whitened, k=near)[1]
    share = multiplicities[index] / multiplicities[index].sum(axis=1, keepdims=True)
    offsets = whitened[index] - whitened[:, None, :]
    scatter = np.einsum("ck,cki,ckj->cij", share, offsets, offsets)
    # The isotropic part keeps a kernel proper when its neighbours lie on a line or a plane.
    spread = np.trace(scatter, axis1=1, axis2=2)[:, None, None] / ndim * np.eye(ndim)
    ridge = controls._IMPORTANCE_KERNEL_ISOTROPY
    shapes = controls._IMPORTANCE_KERNEL_SCALE * np.linalg.cholesky((1.0 - ridge) * scatter + ridge * spread)
    shapes[::2] *= controls._IMPORTANCE_WIDE_KERNEL_SCALE / controls._IMPORTANCE_KERNEL_SCALE
    return shapes


def _kernel_mixture(samples, weights, rng, *, regularize=False):
    """Equal-weight centres and Gaussian kernels of the defensive proposal.

    ``chol`` is the Scott-bandwidth factor of the global covariance; ``shapes`` holds each
    distinct centre's own factor in the coordinates that ``chol`` whitens.
    """
    count = _IMPORTANCE_CENTRES
    ndim = samples.shape[1]
    positions = (rng.random() + np.arange(count)) / count
    centres = samples[np.minimum(np.searchsorted(np.cumsum(weights), positions), weights.size - 1)]
    # One weighted atom has zero empirical spread; np.cov's unbiased denominator is undefined.
    covariance = (np.zeros((ndim, ndim)) if regularize and np.count_nonzero(weights) == 1
                  else np.atleast_2d(np.cov(samples.T, aweights=weights)))
    bandwidth = count ** (-1.0 / (ndim + 4))
    if regularize:
        # A retained posterior can be nearly rank-deficient (a short or collapsed
        # run, or a coordinate the history never moved); a 1e-10 covariance ridge
        # keeps the kernels proper and is negligible for a well-conditioned one.
        covariance = covariance + 1e-10 * np.eye(ndim)
    chol = np.linalg.cholesky(bandwidth ** 2 * covariance)
    chol_inv = np.linalg.inv(chol)
    # Resampling can select an atom many times. Group only for density so
    # integer picks still address the original centres in their original order.
    unique_centres, kernel_of, multiplicities = np.unique(centres, axis=0, return_inverse=True, return_counts=True)
    # About the mean, so a kernel far narrower than its distance to the cube's corner keeps its digits.
    origin = np.average(unique_centres, axis=0, weights=multiplicities)
    whitened = (unique_centres - origin) @ chol_inv.T
    shapes = _local_kernel_shapes(whitened, multiplicities)
    precision = np.linalg.inv(shapes)
    precision = np.swapaxes(precision, 1, 2) @ precision
    pull = np.einsum("cij,cj->ci", precision, whitened)
    row, column = np.triu_indices(ndim)
    return {"centres": centres, "kernel_of": kernel_of.reshape(-1), "chol": chol, "shapes": shapes,
            "origin": origin, "chol_inv": chol_inv,
            "coefficients": np.hstack([pull, np.where(row == column, -0.5, -1.0) * precision[:, row, column]]),
            "centre_terms": (np.log(multiplicities) - 0.5 * np.einsum("ci,ci->c", pull, whitened)
                             - np.sum(np.log(np.diagonal(shapes, axis1=1, axis2=2)), axis=1)),
            "log_norm": (-0.5 * ndim * math.log(2.0 * math.pi) - float(np.sum(np.log(np.diag(chol))))
                         - math.log(count))}


def _kernel_draws(mixture, rng, count):
    """Draw ``count`` points from the mixture's kernels, in the coordinates it was learned in."""
    picks = rng.integers(_IMPORTANCE_CENTRES, size=count)
    steps = rng.standard_normal((count, mixture["centres"].shape[1]))
    for lo in range(0, count, _IMPORTANCE_DENSITY_CHUNK):
        part = slice(lo, lo + _IMPORTANCE_DENSITY_CHUNK)
        steps[part] = np.einsum("nij,nj->ni", mixture["shapes"][mixture["kernel_of"][picks[part]]], steps[part])
    return mixture["centres"][picks] + steps @ mixture["chol"].T


def _mixture_draws(mixture, rng, n_draws, ndim):
    """Draw from the prior/kernel mixture; points outside the cube stay and count in the mean."""
    kernel = np.flatnonzero(rng.random(n_draws) >= _IMPORTANCE_DEFENSIVE_FRACTION)
    draws = rng.random((n_draws, ndim))
    part = _kernel_draws(mixture, rng, kernel.size)
    draws[kernel] = mixture["shape"].inverse(part, draws[kernel]) if "shape" in mixture else part
    return draws, np.flatnonzero(np.all((draws > 0.0) & (draws < 1.0), axis=1))


_MIXTURE_CENTRE_BLOCK = 256

_DEVICE_DENSITY_CHUNK = 4096
_device_density_turn = itertools.count()


@functools.cache
def _device_log_kernel():
    from trex.accelerators import _jax_models as models

    jax = models.jax

    def kernel(points, origin, chol_inv, coefficients, centre_terms):
        terms = _quadratic_terms((points - origin) @ chol_inv.T, jax.numpy) @ coefficients.T
        return jax.scipy.special.logsumexp(terms + centre_terms, axis=1)
    return jax.jit(kernel)


def _device_mixture_log_sum(mixture, points):
    """Log-sum over the mixture's kernels on an accelerator; None on a CPU-only host.

    The same float64 sums as the CPU blocks in another reduction order: the
    difference is rounding, far below the 1e-7 nats the adaptation rounds to
    and the reported evidence error. It keeps the host cores, which several
    concurrent scenarios share, free for the work only they can do.
    """
    from trex.accelerators import _jax_devices, _jax_models as models

    devices = [device for device in _jax_devices._usable_jax_devices() if getattr(device, "platform", "cpu") != "cpu"]
    if not devices or not models.jax.config.jax_enable_x64:
        return None
    jax = models.jax
    device = devices[next(_device_density_turn) % len(devices)]
    # Padding to the fixed centre count with -inf terms compiles one shape per dimension.
    pad = _IMPORTANCE_CENTRES - mixture["centre_terms"].size
    constants = jax.device_put((mixture["origin"], mixture["chol_inv"],
                                np.pad(mixture["coefficients"], ((0, pad), (0, 0))),
                                np.pad(mixture["centre_terms"], (0, pad), constant_values=-np.inf)), device)
    kernel, parts = _device_log_kernel(), []
    for lo in range(0, len(points), _DEVICE_DENSITY_CHUNK):
        block = points[lo:lo + _DEVICE_DENSITY_CHUNK]
        padded = np.pad(block, ((0, _DEVICE_DENSITY_CHUNK - len(block)), (0, 0)), constant_values=0.5)
        parts.append((kernel(jax.device_put(padded, device), *constants), len(block)))
    return np.concatenate([np.asarray(part)[:size] for part, size in parts]) if parts else np.empty(0)


def _mixture_log_density(mixture, points, log_change=0.0):
    """Log density of the prior/kernel mixture at points inside the unit cube.

    ``log_change`` is the log density of the change to the coordinates the kernels were learned in.

    The centre axis is evaluated in cache-sized blocks whose per-draw log-sums
    are combined online, so the largest temporary is ``draw_chunk x centre_block``.
    """
    log_sum = _device_mixture_log_sum(mixture, points)
    if log_sum is None:
        log_sum = np.full(len(points), -np.inf)
        for lo in range(0, len(points), _IMPORTANCE_DENSITY_CHUNK):
            part = slice(lo, lo + _IMPORTANCE_DENSITY_CHUNK)
            powers = _quadratic_terms((points[part] - mixture["origin"]) @ mixture["chol_inv"].T)
            for first in range(0, mixture["centre_terms"].size, _MIXTURE_CENTRE_BLOCK):
                block = slice(first, first + _MIXTURE_CENTRE_BLOCK)
                terms = powers @ mixture["coefficients"][block].T
                terms += mixture["centre_terms"][block]
                log_sum[part] = np.logaddexp(log_sum[part], logsumexp(terms, axis=1))
    return np.logaddexp(math.log(_IMPORTANCE_DEFENSIVE_FRACTION),
                        math.log1p(-_IMPORTANCE_DEFENSIVE_FRACTION) + mixture["log_norm"] + log_sum + log_change)


class _ProposalDensity:
    """Compute the fixed proposal density while the likelihood stage runs.

    The density depends only on the draws and the mixture, both fixed before a
    likelihood call, so it can run beside the accelerator instead of ahead of
    it. It changes no value: the same float64 array is produced and consumed in
    the same order, only off the critical path. The worker is a daemon so a
    failing likelihood can propagate without waiting for an abandoned scan.
    """

    def __init__(self, proposal, mixture, points):
        self._proposal = proposal
        self._mixture = mixture
        self._points = points
        self.compute_seconds = 0.0
        self._values = None
        self._error: Optional[BaseException] = None
        self._thread = Thread(target=self._run, name="trex-proposal-density", daemon=True)

    def _run(self):
        started = _perf_counter()
        try:
            self._values = _proposal_log_density(self._proposal, self._mixture, self._points)
        except BaseException as exc:  # carried to the calling thread by result()
            self._error = exc
        finally:
            self.compute_seconds = _perf_counter() - started

    def start(self) -> "_ProposalDensity":
        self._thread.start()
        return self

    def result(self) -> np.ndarray:
        self._thread.join()
        if self._error is not None:
            raise self._error
        if self._values is None:
            raise RuntimeError("proposal density thread returned no values")
        return self._values


def _probit_mixture(samples, weights, *, regularize=False):
    """One Gaussian component on the probit scale of the defensive proposal.

    ``z = Phi^{-1}(u)`` maps the open unit cube to R^d, so the weighted
    posterior mean and covariance there describe one Gaussian with complete
    support in the cube. A single weighted atom has no empirical spread --
    np.cov's unbiased denominator is undefined -- so it gets a zero
    covariance. The ``1e-10 * max(trace(C)/d, 1)`` diagonal ridge is negligible
    against the unit probit scale and keeps Cholesky defined for a collapsed
    posterior. ``regularize`` is accepted for call-site parity with
    ``_kernel_mixture``; the single-component fit always applies both
    safeguards.
    """
    from scipy.special import ndtri

    weights = np.asarray(weights, dtype=float)
    active = weights > 0.0
    # Zero-weight boundary samples cannot influence the fit; ndtri of an
    # exactly 0 or 1 weighted sample is infinite and is refused instead.
    z = ndtri(np.asarray(samples, dtype=float)[active])
    if not np.isfinite(z).all():
        raise ValueError("probit proposal needs weighted samples strictly inside (0, 1)")
    mean = np.average(z, axis=0, weights=weights[active])
    ndim = z.shape[1]
    covariance = (np.zeros((ndim, ndim)) if np.count_nonzero(weights) == 1
                  else np.atleast_2d(np.cov(z.T, aweights=weights[active])))
    covariance = covariance + 1e-10 * max(float(np.trace(covariance)) / ndim, 1.0) * np.eye(ndim)
    chol = np.linalg.cholesky(covariance)
    chol_inv = np.linalg.inv(chol)
    return {"mean": mean, "chol": chol, "chol_inv": chol_inv,
            "log_norm": -0.5 * ndim * math.log(2.0 * math.pi) - float(np.sum(np.log(np.diag(chol))))}


def _probit_draws(mixture, rng, n_draws, ndim):
    """Draw the probit-Gaussian/prior mixture; returns draws and the evaluated subset.

    Neither Gaussian coordinates nor unit-cube draws are clipped or redrawn:
    moving a draw inward would introduce atoms absent from the continuous
    proposal density used for weighting. ``ndtr`` rounds ``z > ~8.3`` to
    exactly 1.0 (and ``z < ~-38`` to 0.0), i.e. onto the boundary of the
    float64 cube although the exact transform lies inside it. Such a draw is
    handled like a kernel-mixture draw outside the cube: it stays in
    ``n_draws`` and counts as a zero contribution, but is not evaluated. The
    only mass this omits is the integrand over that unrepresentable sliver,
    whose prior volume is at most ``ndim * 2**-53`` and which the cube
    integrand cannot evaluate either. A nonfinite Gaussian coordinate still
    raises: it means a broken fit, not boundary rounding.
    """
    from scipy.special import ndtr

    fraction = _IMPORTANCE_DEFENSIVE_FRACTION
    uniform = rng.random(n_draws) < fraction
    draws = rng.random((n_draws, ndim))
    gaussian = ~uniform
    z = mixture["mean"] + rng.standard_normal((int(gaussian.sum()), ndim)) @ mixture["chol"].T
    if not np.isfinite(z).all():
        raise ArithmeticError("probit proposal produced a nonfinite Gaussian coordinate")
    draws[gaussian] = ndtr(z)
    return draws, np.flatnonzero(np.all((draws > 0.0) & (draws < 1.0), axis=1))


def _probit_log_density(mixture, points):
    """Log density of the probit-Gaussian/prior mixture at points inside the cube.

    Changing to ``z = Phi^{-1}(x)`` turns the Gaussian component into
    ``N(z; mean, C) dz`` with ``dz = dx / prod_i phi(z_i)``, so the exact
    Jacobian is ``-sum_i log phi(z_i)``; the uniform component has density 1
    inside the cube. Chunking bounds memory only.
    """
    from scipy.special import ndtri

    fraction = _IMPORTANCE_DEFENSIVE_FRACTION
    log_q = np.empty(len(points))
    chunk = _IMPORTANCE_DENSITY_CHUNK
    for lo in range(0, len(points), chunk):
        z = ndtri(points[lo:lo + chunk])
        whitened = (z - mixture["mean"]) @ mixture["chol_inv"].T
        log_gauss = mixture["log_norm"] - 0.5 * np.sum(whitened ** 2, axis=1)
        log_jacobian = -np.sum(-0.5 * z ** 2 - 0.5 * math.log(2.0 * math.pi), axis=1)
        log_q[lo:lo + chunk] = np.logaddexp(
            math.log(fraction), math.log1p(-fraction) + log_gauss + log_jacobian,
        )
    return log_q


def _draw_proposal(proposal, samples, weights, rng, n_draws, ndim, prior_coordinates=(), shape=None):
    """Fit the selected defensive family and draw it; the default calls are unchanged.

    ``prior_coordinates`` are drawn from the prior, where their density is one. The kernels learn only
    the others: a coordinate the light curve hardly feels narrows by chance and hides part of the solution.
    With a ``shape`` the kernels learn the transit's own coordinates (see ``transit_shape``).
    """
    if shape is not None and proposal == _PROPOSAL_KERNEL_MIXTURE:
        mixture = {**_kernel_mixture(shape.forward(samples)[0], weights, rng, regularize=True), "shape": shape}
        return mixture, *_mixture_draws(mixture, rng, n_draws, ndim)
    if prior_coordinates:
        learned = [i for i in range(ndim) if i not in prior_coordinates]
        mixture, part, inside = _draw_proposal(proposal, samples[:, learned], weights, rng, n_draws, len(learned))
        draws = rng.random((n_draws, ndim))
        draws[:, learned] = part
        return {**mixture, "learned": learned}, draws, inside
    if proposal == _PROPOSAL_PROBIT_GAUSSIAN:
        mixture = _probit_mixture(samples, weights, regularize=True)
        return mixture, *_probit_draws(mixture, rng, n_draws, ndim)
    mixture = _kernel_mixture(samples, weights, rng, regularize=True)
    return mixture, *_mixture_draws(mixture, rng, n_draws, ndim)


def _proposal_log_density(proposal, mixture, points):
    """Log density of the selected defensive family at points inside the cube."""
    if "shape" in mixture:
        return _mixture_log_density(mixture, *mixture["shape"].forward(points))
    if "learned" in mixture:
        points = points[:, mixture["learned"]]
    if proposal == _PROPOSAL_PROBIT_GAUSSIAN:
        return _probit_log_density(mixture, points)
    return _mixture_log_density(mixture, points)
