"""Admission of a flux series and its uncertainties."""

import math

import numpy as np
from numpy.typing import ArrayLike


def validate_flux_uncertainty(sigma: ArrayLike, flux: ArrayLike) -> float | np.ndarray:
    """Return a validated scalar or per-point flux uncertainty.

    A scalar applies to every point, as in the TRICERATOPS reference
    implementation.  An array must match ``flux`` and carries each observed
    point's own propagated uncertainty; with equal values it reproduces the
    scalar likelihood exactly. Every uncertainty must be real, finite and
    positive. Flux must be a non-empty finite real vector; booleans and strings
    are not photometry or uncertainties. Invalid inputs raise ``ValueError``.
    """
    values = np.asarray(sigma)
    flux_values = np.asarray(flux)
    if (flux_values.dtype.kind not in "iuf" or flux_values.ndim != 1
            or not flux_values.size or not np.all(np.isfinite(flux_values))):
        raise ValueError("flux must be a non-empty finite real one-dimensional array")
    if values.dtype.kind not in "iuf":
        raise ValueError("flux uncertainty must be real, not boolean or text")
    values = values.astype(float, copy=False)
    if values.ndim == 0:
        scalar = float(values)
        if not math.isfinite(scalar) or scalar <= 0.0:
            raise ValueError("flux uncertainty must be finite and positive")
        return scalar
    if values.shape != flux_values.shape:
        raise ValueError("per-point flux uncertainty must match the flux array shape")
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("flux uncertainty must be finite and positive")
    return values
