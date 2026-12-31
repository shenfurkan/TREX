"""Measured contrast curves: parsing, validation and the TESS-equivalent bound."""

from __future__ import annotations

import math
import os
import re
from pathlib import Path

import numpy as np



MEASURED_CONTRAST_CURVE_KIND = "measured-contrast-curve"


def _require_tess_band(band):
    if band.strip().lower() != "tess":
        raise ValueError(
            "a stored scene contrast curve must be in the TESS band; a "
            "native-band curve is converted once at acquisition "
            "(with_measured_contrast_curve), which keeps the measured curve "
            "under contrast_provenance.native_curve"
        )


def _contrast_band_record(band):
    """Normalize a curve's declared band; TESS passes, a retained native band is kept.

    A band without its own retained photon response is refused rather than
    converted with a neighbouring filter: a bare filter name is not a response.
    """
    if not isinstance(band, str) or not band.strip():
        raise ValueError(
            "contrast_band is required with contrast_curve and must name the band "
            "the curve was measured in"
        )
    key = band.strip()
    if key.lower() == "tess":
        return "TESS"
    from trex.stellar_light.contrast_bands import canonical_contrast_band_id

    return canonical_contrast_band_id(key)


def _tess_equivalent_curve(scene, band, separations, magnitudes, source):
    """Map one retained native-band curve to a conservative TESS-band curve.

    The companion family is the retained stellar-relations branch over its whole
    mass domain, the same branch the unresolved bound-companion prior draws from.
    The transform keeps a companion the native curve would have retained rather
    than rejecting one it would not: a TESS limit derived here can be weaker than
    the native non-detection, never stronger. Host temperature and radius [K,
    Rsun] must be measured; a scene without them cannot place the pair ratio and
    is refused instead of substituting a solar host.
    """
    from trex.populations.companion_imaging import ContrastCurve, tess_effective_contrast_curve
    from trex.stellar.stellar_relations import (
        STELLAR_RELATIONS_MASS_MAX_SOLAR,
        STELLAR_RELATIONS_HOST_MASS_MIN_SOLAR,
        stellar_relations,
    )
    from trex.stellar_light.contrast_bands import retained_contrast_passband

    host_teff = scene.Teff_K
    host_radius = scene.R_s_Rsun
    if (host_teff is None or host_radius is None) and scene.target_distribution is not None:
        from trex.evidence.host_measure import HostMeasure

        measure = HostMeasure(scene.target_distribution, scene.feh_dex)
        if measure.marginals is None:
            host_teff = measure.marginal_median("teff_k")
            host_radius = measure.marginal_median("radius_solar")
    if host_teff is None or host_radius is None:
        raise ValueError(
            "a {0}-band contrast curve needs the measured host effective temperature "
            "and radius for its TESS-band pair ratio; this scene has none".format(band)
        )
    masses = np.geomspace(STELLAR_RELATIONS_HOST_MASS_MIN_SOLAR, STELLAR_RELATIONS_MASS_MAX_SOLAR, 48)
    radii, teffs = stellar_relations(masses)
    return tess_effective_contrast_curve(
        ContrastCurve(
            separations,
            magnitudes,
            band_id=band,
            detection_model="step limit",
            source=source,
        ),
        retained_contrast_passband(band),
        host_teff_k=float(host_teff),
        host_radius_solar=float(host_radius),
        companion_teff_k=teffs,
        companion_radius_solar=radii,
    )


def validated_contrast_curve(separations, values):
    """Return a contrast curve as float arrays: separation [arcsec], limiting delta-mag [mag].

    The curve is read in its measured direction (``companion_imaging``), so it
    needs at least two finite points at strictly increasing positive separation.
    """
    from trex.populations.companion_imaging import ContrastCurve

    curve = ContrastCurve(separations, values)
    return curve.separations, curve.contrasts


_CONTRAST_TOKEN_SPLIT = re.compile(r"[,\t;]+|\s+")


def _parse_contrast_curve_text(text):
    """Parse a two-column separation [arcsec], delta-magnitude [mag] table.

    Named headers and comment lines are skipped. Numeric rows require exactly
    two finite columns; prose containing numbers is never converted into data.
    The Gemini speckle tables on ExoFOP, whose header names an annulus range and
    centre before the limit, give the centre and the limit. Their second block is
    a curve fitted to those limits, reaching inside the innermost one; it is not read.
    File order is retained so the scene can refuse an unsorted curve.
    """
    separations, magnitudes = [], []
    annuli = "annulus range&center vs. measured relative mag. limit" in text
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if annuli and stripped.startswith("# fit of angular separation"):
            break
        if not stripped or stripped.startswith(("#", "//")):
            continue
        stripped = stripped.split("#", 1)[0].split("//", 1)[0].strip()
        tokens = [token for token in _CONTRAST_TOKEN_SPLIT.split(stripped) if token]
        try:
            float(tokens[0])
        except (ValueError, IndexError):
            continue
        if len(tokens) != (4 if annuli else 2):
            raise ValueError(f"contrast curve row is misaligned: {stripped!r}")
        if annuli:
            tokens = tokens[2:]
        try:
            numbers = [float(token) for token in tokens]
        except ValueError as exc:
            raise ValueError("contrast curve rows must contain two finite numbers") from exc
        if not all(math.isfinite(value) for value in numbers):
            raise ValueError("contrast curve rows must contain two finite numbers")
        separations.append(numbers[0])
        magnitudes.append(numbers[1])
    if not separations:
        raise ValueError("contrast curve contains no aligned two-column rows")
    return np.asarray(separations, dtype=float), np.asarray(magnitudes, dtype=float)


def _contrast_curve_arrays(contrast_curve):
    """Return (separations [arcsec], delta magnitudes [mag], source) for a curve."""
    if isinstance(contrast_curve, (str, os.PathLike)):
        path = Path(contrast_curve)
        if path.is_symlink() or not path.is_file():
            raise ValueError("contrast_curve must be an existing regular file")
        return (*_parse_contrast_curve_text(path.read_text(encoding="utf-8")), str(path))
    if isinstance(contrast_curve, np.ndarray):
        if contrast_curve.ndim != 2 or contrast_curve.shape[0] != 2:
            raise ValueError("contrast_curve array must have shape (2, N)")
        separations, magnitudes = contrast_curve
    elif isinstance(contrast_curve, (tuple, list)) and len(contrast_curve) == 2:
        separations, magnitudes = contrast_curve
    else:
        raise ValueError(
            "contrast_curve must be a two-column file or a (separations, delta_magnitudes) pair"
        )
    return (np.asarray(separations, dtype=float), np.asarray(magnitudes, dtype=float),
            "caller-supplied arrays")


def measured_contrast_curve(contrast_curve, contrast_band, *, source=None):
    """Parse and validate a measured curve; return its JSON record (arcsec, delta-mag, band, source).

    ``source`` overrides the recorded origin (a retained request names the file
    it was read from).  The band must be stated and is kept in the filter it was
    measured in; only TESS and a band with its own retained photon response are
    admitted, and the TESS-equivalent scene curve is derived later by
    :func:`with_measured_contrast_curve`.
    """
    if not isinstance(contrast_band, str) or not contrast_band.strip():
        raise ValueError(
            "contrast_band is required with contrast_curve and must name the band "
            "the curve was measured in"
        )
    band = _contrast_band_record(contrast_band)
    separations, magnitudes, origin = _contrast_curve_arrays(contrast_curve)
    separations, magnitudes = validated_contrast_curve(separations, magnitudes)
    return {"separations_arcsec": separations.tolist(), "delta_magnitudes": magnitudes.tolist(),
            "band": band, "source": origin if source is None else str(source)}
