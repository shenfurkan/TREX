"""Interpolation cells of the atmosphere grid."""

from itertools import product

import numpy as np


def _affine_step(axis):
    """Step of a uniformly spaced static axis, or None.

    A direct bracket is only exact when every knot shares one step up to
    floating rounding; nonuniform and traced axes keep ``searchsorted``. The
    caller corrects the affine index against the real knots, so rounding at a
    knot cannot select a wrong cell.
    """
    try:
        values = np.asarray(axis, dtype=float)
    except (TypeError, ValueError):  # traced axis under jit: use the search bracket
        return None
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
        return None
    differences = np.diff(values)
    if not differences[0] > 0 or not np.allclose(differences, differences[0], rtol=1e-12, atol=0):
        return None
    return float(differences[0])


def _interpolation_cell(axes, coordinates, *, xp=np):
    """Shared corners in (Teff, logg, M/H, A_V) order; native axes are prevalidated."""
    if len(axes) != 4 or len(coordinates) != 4:
        raise ValueError("atmosphere interpolation requires four axes and coordinates")
    axes = tuple(xp.asarray(a) for a in axes)
    if xp is np and any(a.dtype.kind not in "iuf" or a.ndim != 1 or not a.size
                        or not np.isfinite(a).all() or np.any(a[1:] <= a[:-1]) for a in axes):
        raise ValueError("atmosphere interpolation axes must be finite and strictly increasing")
    arrays = [xp.asarray(c) for c in coordinates]
    if any(c.dtype.kind not in "iuf" for c in arrays):
        raise ValueError("atmosphere coordinates must be real numeric values, not booleans")
    point = xp.stack(xp.broadcast_arrays(*[c.astype(float) for c in arrays]), axis=-1)
    valid = xp.all(xp.isfinite(point), axis=-1)
    indices, fractions = [], []
    for dim, axis in enumerate(axes):
        value = point[..., dim]
        valid = valid & (value >= axis[0]) & (value <= axis[-1])
        if len(axis) == 1:
            indices.append(xp.zeros_like(value, dtype=int))
            fractions.append(xp.zeros_like(value))
        else:
            step = _affine_step(axis)
            if step is None:
                index = xp.clip(xp.searchsorted(axis, value, side="right")-1, 0, len(axis)-2)
            else:
                quotient = (value-axis[0])/step
                index = xp.floor(xp.where(xp.isfinite(quotient), quotient, 0.)).astype(int)
                index = xp.clip(index, 0, len(axis)-2)
                # Quotient rounding can land one cell off exactly at a knot.
                index = xp.where((index < len(axis)-2) & (axis[index+1] <= value), index+1, index)
                index = xp.where((index > 0) & (axis[index] > value), index-1, index)
            indices.append(index)
            fractions.append((value-axis[index])/(axis[index+1]-axis[index]))
    corners = []
    for corner in product((0, 1), repeat=4):
        weight = xp.ones(point.shape[:-1])
        address = []
        for dim, high in enumerate(corner):
            weight = weight*(fractions[dim] if high else 1-fractions[dim])
            address.append(indices[dim]+(high if len(axes[dim]) > 1 else 0))
        corners.append((tuple(address), weight))
    return valid, corners
