"""Quadratic limb-darkened occultation flux with dtype-aware model components.

The Agol et al. (2020) polynomial solution-vector forms are written as the
small differences from the unobscured vector, so normalized-flux cancellation
is not carried in the reduced-precision model. The private float32 paths keep
geometry in float64 where a small overlap difference would otherwise lose its
leading digits, and keep the angular quadrature in the model dtype.
"""

from __future__ import annotations

from functools import partial

import numpy as np
from scipy.special import binom, roots_legendre

from trex.accelerators._jax_runtime import jnp


def _limb_dark_greens_basis(u, dtype):
    u = jnp.concatenate((-jnp.ones(1, dtype=dtype), jnp.asarray(u, dtype=dtype)))
    size = u.shape[0]
    index = np.arange(size)
    matrix = jnp.asarray(binom(index[None, :], index[:, None]), dtype=dtype)
    coefficients = matrix @ u
    p = jnp.asarray((-1) ** (index + 1), dtype=dtype) * coefficients
    g = [jnp.zeros((), dtype=dtype) for _ in range(size + 2)]
    for n in range(size - 1, 1, -1):
        g[n] = p[n] / (n + 2) + g[n + 2]
    g[1] = p[1] + 3 * g[3]
    g[0] = p[0] + 2 * g[2]
    return jnp.stack(g[:-2])


def _limb_dark_p_integral(order, b, r, b2, r2, kappa0, dtype):
    epsilon = 10 * jnp.finfo(dtype).eps
    roots, weights = roots_legendre(order)
    roots = jnp.asarray(roots, dtype=dtype)
    weights = jnp.asarray(weights, dtype=dtype)
    rng = 0.5 * kappa0
    phi = rng * roots
    t = phi + 0.5 * kappa0
    sin_half = jnp.sin(0.5 * t)
    sin_half_sq = jnp.square(sin_half)
    omz2 = jnp.maximum(0.0, jnp.square(b - r) + 4.0 * b * r * sin_half_sq)
    z2 = jnp.maximum(0.0, 1.0 - omz2)
    z3 = z2 * jnp.sqrt(z2)
    cond = jnp.less(omz2, epsilon)
    omz2 = jnp.where(cond, jnp.ones_like(z2), omz2)
    radius_offset = (r - b) + 2.0 * b * sin_half_sq
    result = 2 * r * radius_offset * (1 - z3) / (3 * omz2)
    arg = jnp.where(cond, jnp.zeros_like(result), result)
    return rng * jnp.sum(arg * weights, axis=-1)


def _limb_dark_p_integral_array(order, b, r, kappa0, dtype):
    epsilon = 10 * jnp.finfo(dtype).eps
    roots, weights = roots_legendre(order)
    roots = jnp.asarray(roots, dtype=dtype)
    weights = jnp.asarray(weights, dtype=dtype)
    rng = 0.5 * kappa0[..., None]
    phi = rng * roots
    t = phi + 0.5 * kappa0[..., None]
    sin_half_sq = jnp.square(jnp.sin(0.5 * t))
    delta = b[..., None] - r[..., None]
    omz2 = jnp.maximum(
        0.0,
        jnp.square(delta) + 4.0 * b[..., None] * r[..., None] * sin_half_sq,
    )
    z2 = jnp.maximum(0.0, 1.0 - omz2)
    z3 = z2 * jnp.sqrt(z2)
    cond = jnp.less(omz2, epsilon)
    omz2 = jnp.where(cond, jnp.ones_like(z2), omz2)
    radius_offset = (r[..., None] - b[..., None]) + 2.0 * b[..., None] * sin_half_sq
    result = 2 * r[..., None] * radius_offset * (1 - z3) / (3 * omz2)
    arg = jnp.where(cond, jnp.zeros_like(result), result)
    return rng[..., 0] * jnp.sum(arg * weights, axis=-1)


def _quadratic_deficit_components(dtype, order=10):
    @partial(jnp.vectorize, signature="(),()->(3)")
    def impl(b, r):
        b = jnp.abs(b)
        r = jnp.abs(r)
        no_occ = jnp.greater_equal(b, 1 + r)
        full_occ = jnp.less_equal(1 + b, r)
        masked = jnp.logical_or(no_occ, full_occ)
        b_work = jnp.where(masked, jnp.ones_like(b), b)
        b2 = jnp.square(b_work)
        r2 = jnp.square(r)
        partial = (
            (~masked) & jnp.greater(b_work, jnp.abs(1 - r))
            & jnp.less(b_work, 1 + r)
        )
        inside_small = (~masked) & (~partial)
        safe_b = jnp.where(partial, b_work, jnp.ones_like(b_work))
        product = jnp.maximum(
            0.0,
            (r + 1 - b_work) * (b_work + r - 1)
            * (b_work + 1 - r) * (b_work + r + 1),
        )
        sin_k1 = jnp.where(partial, jnp.sqrt(product) / (2.0 * safe_b), 0.0)
        cos_k1 = jnp.where(
            partial,
            ((safe_b - r) * (safe_b + r) + 1.0) / (2.0 * safe_b),
            1.0,
        )
        kappa0 = jnp.where(
            partial, jnp.arctan2(sin_k1, b_work - cos_k1),
            jnp.where(inside_small, jnp.pi, 0.0),
        )
        kappa1 = jnp.where(partial, jnp.arctan2(sin_k1, cos_k1), 0.0)
        area = 2.0 * safe_b * sin_k1
        large = jnp.greater(
            (1.0 + b_work + r) * (1.0 - b_work - r), 0.0)
        lens = kappa1 + r2 * kappa0 - 0.5 * area
        ds0 = jnp.where(large, -jnp.pi * r2, -lens)
        s2 = jnp.where(
            large,
            2.0 * jnp.pi * r2 * (r2 + 2.0 * b2 - 1.0),
            -2.0 * lens + 2.0 * kappa1
            + 2.0 * r2 * (r2 + 2.0 * b2) * kappa0
            - 0.5 * area * (1.0 + 5.0 * r2 + b2),
        )
        P = _limb_dark_p_integral(order, b_work, r, b2, r2, kappa0, dtype)
        P = jnp.where(masked, jnp.zeros_like(P), P)
        ds1 = -P - (2.0 / 3.0) * kappa1
        return jnp.stack((ds0, ds1, s2))

    return impl


def quadratic_limb_dark_coefficients(u):
    """Greens-basis coefficients of a quadratic limb-darkening law in float64."""
    g = _limb_dark_greens_basis(jnp.asarray(u, dtype=jnp.float64), jnp.float64)
    return g / (jnp.pi * (g[0] + g[1] / 1.5))


def quadratic_limb_dark_deficit_from_coefficients(
        g, b, r, *, dtype=jnp.float32, order=10):
    """Flux deficit from precomputed per-draw limb-darkening coefficients."""
    b_model = jnp.asarray(b, dtype=dtype)
    r_model = jnp.asarray(r, dtype=dtype)
    differences = _quadratic_deficit_components(dtype, order)(b_model, r_model)
    delta = jnp.sum(
        differences.astype(jnp.float64) * jnp.asarray(g, dtype=jnp.float64), axis=-1)
    no_occ = jnp.abs(b_model) >= 1.0 + r_model
    full_occ = 1.0 + jnp.abs(b_model) <= r_model
    return jnp.where(no_occ, 0.0, jnp.where(full_occ, -1.0, delta))


def quadratic_limb_dark_curve(u, b, r, *, dtype=None, order=10):
    """Quadratic limb-darkened flux deficit ``F - 1`` at the requested dtype."""
    if dtype is None:
        dtype = jnp.result_type(jnp.asarray(u), jnp.asarray(b), jnp.asarray(r))
    if not jnp.issubdtype(dtype, jnp.floating):
        dtype = jnp.float64
    return quadratic_limb_dark_deficit_from_coefficients(
        quadratic_limb_dark_coefficients(u), b, r, dtype=dtype, order=order)


def quadratic_limb_dark_deficit_precise_from_coefficients(
        g, b, r, *, dtype=jnp.float32, order=20):
    """Flux deficit with float64 geometry and reduced-precision quadrature."""
    b = jnp.asarray(b, dtype=jnp.float64)
    r = jnp.asarray(r, dtype=jnp.float64)
    g = jnp.asarray(g, dtype=jnp.float64)
    if g.ndim == 1:
        g = jnp.broadcast_to(g, b.shape + (3,))
    g0, g1, g2 = g[..., 0], g[..., 1], g[..., 2]
    b_abs = jnp.abs(b)
    r_abs = jnp.abs(r)
    no_occ = jnp.greater_equal(b_abs, 1 + r_abs)
    full_occ = jnp.less_equal(1 + b_abs, r_abs)
    masked = jnp.logical_or(no_occ, full_occ)
    b_work = jnp.where(masked, jnp.ones_like(b_abs), b_abs)
    b2 = jnp.square(b_work)
    r2 = jnp.square(r_abs)
    partial = (
        (~masked) & jnp.greater(b_work, jnp.abs(1 - r_abs))
        & jnp.less(b_work, 1 + r_abs)
    )
    inside_small = (~masked) & (~partial)
    safe_b = jnp.where(partial, b_work, jnp.ones_like(b_work))
    product = jnp.maximum(
        0.0,
        (r_abs + 1 - b_work) * (b_work + r_abs - 1)
        * (b_work + 1 - r_abs) * (b_work + r_abs + 1),
    )
    sin_k1 = jnp.where(partial, jnp.sqrt(product) / (2.0 * safe_b), 0.0)
    cos_k1 = jnp.where(
        partial,
        ((safe_b - r_abs) * (safe_b + r_abs) + 1.0) / (2.0 * safe_b),
        1.0,
    )
    kappa0 = jnp.where(
        partial, jnp.arctan2(sin_k1, b_work - cos_k1),
        jnp.where(inside_small, jnp.pi, 0.0),
    )
    kappa1 = jnp.where(partial, jnp.arctan2(sin_k1, cos_k1), 0.0)
    area = 2.0 * safe_b * sin_k1
    large = jnp.greater(
        (1.0 + b_work + r_abs) * (1.0 - b_work - r_abs), 0.0)
    lens = kappa1 + r2 * kappa0 - 0.5 * area
    ds0 = jnp.where(large, -jnp.pi * r2, -lens)
    s2 = jnp.where(
        large,
        2.0 * jnp.pi * r2 * (r2 + 2.0 * b2 - 1.0),
        -2.0 * lens + 2.0 * kappa1
        + 2.0 * r2 * (r2 + 2.0 * b2) * kappa0
        - 0.5 * area * (1.0 + 5.0 * r2 + b2),
    )
    P = _limb_dark_p_integral_array(
        order, jnp.asarray(b_work, dtype=dtype),
        jnp.asarray(r_abs, dtype=dtype),
        jnp.asarray(kappa0, dtype=dtype), dtype)
    P = jnp.where(masked, jnp.zeros_like(P), jnp.asarray(P, dtype=jnp.float64))
    ds1 = -P - (2.0 / 3.0) * kappa1
    delta = ds0 * g0 + ds1 * g1 + s2 * g2
    return jnp.where(no_occ, 0.0, jnp.where(full_occ, -1.0, delta))


__all__ = [
    "quadratic_limb_dark_coefficients",
    "quadratic_limb_dark_curve",
    "quadratic_limb_dark_deficit_from_coefficients",
    "quadratic_limb_dark_deficit_precise_from_coefficients",
]
