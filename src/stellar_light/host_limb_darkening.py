"""Portable host-specific TESS limb darkening from published reference tables.

TREX retains its distinct aperture and population model, but host-specific
limb-darkening selection follows the packaged grid and nearest-node procedure
of ``triceratops==1.0.20`` inside that package's lookup bounds.  The versioned
reference grid is vendored as TREX package data with its MIT license notice, so
native TREX execution does not depend on a separately installed optional engine.

The grid columns are ``logg``, ``Teff``, ``Z``, ``xi``, ``aLSM``, and ``bLSM``.
``aLSM`` and ``bLSM`` are passed to the quadratic transit law as dimensionless
``u1`` and ``u2``. The adapter selects the nearest metallicity plane, then follows TRICERATOPS'
published-code discrete TESS lookup convention: 250-K and 0.5-dex grid nodes
within the package's 3500--10000 K and 3.5--5.0 dex lookup bounds. Its 49 absent
metal-poor nodes have a separate MPS-ATLAS quadratic supplement, never a
metallicity-plane substitution or an alteration of existing nodes.

That packaged cut is a subset of Claret (2017, A&A 600, A30) ATLAS table 25,
which the paper's Table 1 describes as 3500--50000 K, ``0.0 <= log g <= 5.0``
dex, ``-5.0 <= [M/H] <= +1.0``, and microturbulence 0--8 km/s. Outside the
packaged bounds an evolved host now takes bilinearly interpolated ``aLSM``/
``bLSM`` from the same published table instead of the nearest main-sequence-like
node. Bilinear interpolation in (Teff [K], log10 g) needs a complete published
four-node cell at the nearest metallicity plane; a hole, a domain edge, or a
missing plane keeps the reference nearest-node rule and its warning. No value is
extrapolated and metallicity is never interpolated.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import replace
from functools import lru_cache
from importlib import resources
from numbers import Integral
from typing import Dict, List, Tuple

import numpy as np
from trex.stellar_light.passband import quadratic_nonnegative
from trex.stellar_light.limb_darkening_grid import (
    CANONICAL_TESS_BAND_ID,
    CLARET_LOGG_MAX_DEX,
    CLARET_LOGG_MIN_DEX,
    CLARET_SOURCE_CATALOGUE,
    CLARET_SOURCE_ID,
    CLARET_SOURCE_INTERPOLATION,
    CLARET_SOURCE_METHOD,
    CLARET_SOURCE_REFERENCE,
    CLARET_SOURCE_RETRIEVED_UTC,
    CLARET_SOURCE_URL,
    CLARET_TEFF_MAX_K,
    CLARET_TEFF_MIN_K,
    CLARET_TESS_GRID_RESOURCE,
    GRID_COLUMNS,
    LDC_GRID_CLAMP_CONTRACT,
    LimbDarkeningNode,
    LimbDarkeningUnavailableError,
    MC_LDC_ROLE,
    PHOENIX_SOURCE_ID,
    PHOENIX_SOURCE_RETRIEVED_UTC,
    PHOENIX_SOURCE_URL,
    PHOENIX_TESS_GRID_RESOURCE,
    PLATO_LDC_REFERENCE,
    ROMAN_NIR_LDC_REFERENCE,
    TESS_GRID_RESOURCE,
    TESS_LOGG_GRID_MAX_DEX,
    TESS_LOGG_GRID_MIN_DEX,
    TESS_SUPPLEMENT_COLUMNS,
    TESS_SUPPLEMENT_RESOURCE,
    TESS_TEFF_GRID_MAX_K,
    TESS_TEFF_GRID_MIN_K,
    TRICERATOPS_SOURCE_VERSION,
    TriceratopsTessLimbDarkeningGrid,
    _finite,
    TESS_TEFF_GRID_STEP_K as TESS_TEFF_GRID_STEP_K,
    TESS_LOGG_GRID_STEP_DEX as TESS_LOGG_GRID_STEP_DEX,
    LimbDarkeningPopulation as LimbDarkeningPopulation,
)


@lru_cache(maxsize=1)
def load_triceratops_tess_grid() -> TriceratopsTessLimbDarkeningGrid:
    """Load and validate the vendored version-pinned reference TESS grid.

    The grid is packaged data whose bytes are hash-recorded on the returned
    object, so it is immutable and safe to share; the result is cached per
    process because the per-likelihood host-atmosphere lookups of the nested
    evidence estimator would otherwise re-parse the CSV on every call. The
    published Claret (2017) ATLAS extension is loaded and cross-checked against
    every packaged row in the same call, so a mismatched pair is refused rather
    than silently mixing two tables.

    Raises:
        RuntimeError: A vendored grid resource is unavailable.
        ValueError: A vendored grid is malformed, has non-finite rows, or the
            extension disagrees with a packaged reference node.
    """
    try:
        resource = resources.files("trex").joinpath(TESS_GRID_RESOURCE)
        raw = resource.read_bytes()
    except (ModuleNotFoundError, FileNotFoundError, OSError) as exc:
        raise RuntimeError("vendored TRICERATOPS TESS limb-darkening grid is unavailable") from exc
    try:
        text = raw.decode("utf-8")
        reader = csv.DictReader(text.splitlines())
        if reader.fieldnames != list(GRID_COLUMNS):
            raise ValueError("vendored TRICERATOPS TESS grid has unexpected columns")
        rows: List[Dict[str, float]] = []
        for raw_row in reader:
            if raw_row is None:
                raise ValueError("vendored TRICERATOPS TESS grid has an invalid row")
            row = {name: _finite(raw_row.get(name), "grid {0}".format(name)) for name in GRID_COLUMNS}
            rows.append(row)
    except (UnicodeError, csv.Error) as exc:
        raise ValueError("vendored TRICERATOPS TESS grid is unreadable") from exc
    if not rows:
        raise ValueError("vendored TRICERATOPS TESS grid has no coefficient rows")
    # Kostogryz et al. 2022 (A&A 666, A60, DOI 10.1051/0004-6361/202243722,
    # CDS tablee3) TESS centre-to-limb variations,
    # absolute I(mu) linear in Teff at fixed M/H and logg, held flat from mu=0.01 to 0, then
    # passband.quadratic_reduction (dimensionless u). Flux-conserving quadratics, NOT Claret LSM coefficients.
    try:
        supplement_raw = resources.files("trex").joinpath(TESS_SUPPLEMENT_RESOURCE).read_bytes()
    except (ModuleNotFoundError, OSError) as exc:
        raise RuntimeError("TESS limb-darkening supplement is unavailable") from exc
    try:
        supplement = csv.DictReader(supplement_raw.decode("utf-8").splitlines())
        if supplement.fieldnames != list(TESS_SUPPLEMENT_COLUMNS):
            raise ValueError("TESS limb-darkening supplement has unexpected columns")
        supplementary_rows = tuple({name: _finite(row.get(name), "supplement " + name)
                                   for name in TESS_SUPPLEMENT_COLUMNS} for row in supplement)
    except (UnicodeError, csv.Error) as exc:
        raise ValueError("TESS limb-darkening supplement is unreadable") from exc
    keys = {(row["Z"], row["Teff"], row["logg"]) for row in supplementary_rows}
    if not supplementary_rows or len(keys) != len(supplementary_rows):
        raise ValueError("TESS limb-darkening supplement has no nodes or repeats a node")
    extension_raw, extension_rows = _load_claret_extension()
    phoenix_raw, phoenix_rows = _load_claret_extension(PHOENIX_TESS_GRID_RESOURCE)
    if any(row["Z"] != 0.0 or not 2300.0 <= row["Teff"] <= 12000.0
           or not 2.5 <= row["logg"] <= 6.0 for row in phoenix_rows):
        raise ValueError("packaged PHOENIX-COND table has invalid source coordinates")
    _require_reference_parity(rows, extension_rows)

    # Claret 2017 Eq. 2: normalized polynomial (unused flux, I(1), -u1, -u2), dimensionless.
    polynomial = np.array([[1., 1., -row["u1"], -row["u2"]] for row in supplementary_rows])
    if not quadratic_nonnegative(polynomial).all():
        raise ValueError("TESS limb-darkening supplement has negative quadratic intensity")
    return TriceratopsTessLimbDarkeningGrid(
        package_version=TRICERATOPS_SOURCE_VERSION,
        sha256=hashlib.sha256(raw).hexdigest(),
        rows=tuple(rows),
        supplementary_rows=supplementary_rows,
        supplement_sha256=hashlib.sha256(supplement_raw).hexdigest(),
        extension_rows=extension_rows,
        extension_sha256=hashlib.sha256(extension_raw).hexdigest(),
        phoenix_rows=phoenix_rows,
        phoenix_sha256=hashlib.sha256(phoenix_raw).hexdigest(),
    )


def _load_claret_extension(resource=CLARET_TESS_GRID_RESOURCE) -> Tuple[bytes, Tuple[Dict[str, float], ...]]:
    """Read and validate a packaged Claret (2017) atmosphere table."""
    try:
        raw = resources.files("trex").joinpath(resource).read_bytes()
    except (ModuleNotFoundError, FileNotFoundError, OSError) as exc:
        raise RuntimeError("packaged Claret (2017) TESS limb-darkening table is unavailable") from exc
    try:
        reader = csv.DictReader(raw.decode("utf-8").splitlines())
        phoenix = resource == PHOENIX_TESS_GRID_RESOURCE
        columns = ("logg", "Teff", "Z", "L/HP", "aLSM", "bLSM") if phoenix else GRID_COLUMNS
        if reader.fieldnames != list(columns):
            raise ValueError("packaged Claret (2017) grid has unexpected columns")
        rows = tuple(
            {name: _finite(raw_row.get(name), "claret {0}".format(name)) for name in columns}
            for raw_row in reader
        )
    except (UnicodeError, csv.Error) as exc:
        raise ValueError("packaged Claret (2017) grid is unreadable") from exc
    if not rows:
        raise ValueError("packaged Claret (2017) grid has no coefficient rows")
    coordinate = "L/HP" if phoenix else "xi"
    if any(row[coordinate] != 2.0 for row in rows):
        raise ValueError("packaged Claret (2017) grid has an unexpected model parameter")
    keys = {(row["Z"], row["Teff"], row["logg"]) for row in rows}
    if len(keys) != len(rows):
        raise ValueError("packaged Claret (2017) grid repeats an atmosphere node")
    return raw, rows


def _require_reference_parity(
    rows: List[Dict[str, float]], extension_rows: Tuple[Dict[str, float], ...]
) -> None:
    """Refuse an extension that disagrees with any packaged reference node.

    The packaged TRICERATOPS cut is a strict subset of the published table, so
    the two files must agree node for node inside that cut. A swapped or
    truncated extension would otherwise silently change host coefficients.
    """
    extension = {(row["Z"], row["Teff"], row["logg"]): row for row in extension_rows}
    packaged = {(row["Z"], row["Teff"], row["logg"]): row for row in rows}
    for key, reference in packaged.items():
        published = extension.get(key)
        if published is None or (published["aLSM"], published["bLSM"]) != (
            reference["aLSM"], reference["bLSM"]
        ):
            raise ValueError("Claret (2017) extension disagrees with a packaged reference node")
    in_cut = {key for key in extension if
              TESS_TEFF_GRID_MIN_K <= key[1] <= TESS_TEFF_GRID_MAX_K
              and TESS_LOGG_GRID_MIN_DEX <= key[2] <= TESS_LOGG_GRID_MAX_DEX}
    if in_cut != set(packaged):
        raise ValueError("Claret (2017) extension does not match the packaged reference coverage")


# Discriminates the one record describing the *target* star's own
# atmosphere from the per-host clamp events, so the report can disclose
# which node the target-hosted scenarios actually used without that
# disclosure being read as a boundary clamp.
TARGET_HOST_LDC_ROLE: str = "target-host-atmosphere"


def summarize_ldc_grid_provenance(events: List[Dict[str, object]]) -> Dict[str, object]:
    """Aggregate host limb-darkening provenance for the TREX report.

    ``events`` is the list accumulated by the evidence calculation: one entry per
    modeled host whose draws fell outside the packaged reference bounds, plus at
    most one ``TARGET_HOST_LDC_ROLE`` record naming the coefficients the target
    star's own scenarios used. Each outside-bounds entry separates draws that
    took interpolated Claret (2017) coefficients from draws that still
    needed the reference nearest-node clamp, and the block below names the
    extension source, URL, retrieval date and interpolation rule. Returning the
    grid bounds and the exact nodes used makes both the clamp and the target
    selection auditable instead of silent. Unavailable MC state leaves
    unknown flags as ``None``; a known clamped *target* still sets the flag.
    """
    marker, target_host = None, None
    mc_events, clamp_events, interpolation_events = [], [], []
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("limb-darkening provenance entries must be mappings")
        role = event.get("role")
        if role == MC_LDC_ROLE and marker is None:
            marker = event
        if event.get("stage") == "monte-carlo":
            mc_events.append(event)
        if role == TARGET_HOST_LDC_ROLE:
            if target_host is None:
                target_host = event
        else:
            if event.get("clamped_draws", 0) or event.get("used_nodes"):
                clamp_events.append(event)
            if event.get("interpolated_draws", 0):
                interpolation_events.append(event)
    mc_status = None if marker is None else marker.get("status")
    source_fields = ("reference_draws", "atlas_draws", "phoenix_draws", "clamped_draws", "total_draws")
    complete = bool(marker and marker.get("status") == "available" and marker.get("source_counts_complete"))
    complete = complete and all(
        all(isinstance(event.get(name), Integral) and not isinstance(event[name], (bool, np.bool_))
            and event[name] >= 0 for name in source_fields)
        and sum(event[name] for name in source_fields[:-1]) == event["total_draws"] for event in mc_events)
    source_counts = {name: sum(event[name] for event in mc_events) if complete else None for name in source_fields}
    source_counts["status"] = ("available" if complete else
                               "unknown (legacy source counts incomplete)" if mc_status == "available" else
                               "unavailable")
    summary = {
        "contract": LDC_GRID_CLAMP_CONTRACT,
        "package_version": TRICERATOPS_SOURCE_VERSION,
        "coefficient_supplement": {
            "resource": TESS_SUPPLEMENT_RESOURCE,
            "source": "Kostogryz et al. 2022, A&A 666, A60, CDS J/A+A/666/A60/tablee3",
            "method": "MPS-ATLAS TESS CLV; flux-conserving quadratic; missing nodes only",
            "reference": "flux-conserving quadratic fit, not Claret LSM coefficients",
        },
        "coefficient_extension": {
            "resource": CLARET_TESS_GRID_RESOURCE,
            "source": CLARET_SOURCE_ID,
            "citation": CLARET_SOURCE_REFERENCE,
            "catalogue": CLARET_SOURCE_CATALOGUE,
            "url": CLARET_SOURCE_URL,
            "retrieved_utc": CLARET_SOURCE_RETRIEVED_UTC,
            "method": CLARET_SOURCE_METHOD,
            "interpolation": CLARET_SOURCE_INTERPOLATION,
            "teff_k_domain": [CLARET_TEFF_MIN_K, CLARET_TEFF_MAX_K],
            "logg_cgs_domain": [CLARET_LOGG_MIN_DEX, CLARET_LOGG_MAX_DEX],
            "decision": "interpolated only outside the packaged bounds, never extrapolated",
        },
        "cool_coefficient_extension": {
            "resource": PHOENIX_TESS_GRID_RESOURCE,
            "source": PHOENIX_SOURCE_ID,
            "citation": CLARET_SOURCE_REFERENCE,
            "url": PHOENIX_SOURCE_URL,
            "retrieved_utc": PHOENIX_SOURCE_RETRIEVED_UTC,
            "method": "PHOENIX-COND quasi-spherical TESS quadratic LSM, solar metallicity only",
            "selection": "below 3500 K, only if nearest reference metallicity is solar and all weighted nodes exist",
        },
        "teff_k_lookup_bounds": [TESS_TEFF_GRID_MIN_K, TESS_TEFF_GRID_MAX_K],
        "logg_cgs_lookup_bounds": [TESS_LOGG_GRID_MIN_DEX, TESS_LOGG_GRID_MAX_DEX],
        "clamped": bool(clamp_events)
        or bool(target_host and target_host.get("boundary_clamped")),
        "events": clamp_events,
        "interpolated": bool(interpolation_events)
        or bool(target_host and target_host.get("interpolated")),
        "interpolation_events": interpolation_events,
        "target_host": target_host,
        "monte_carlo_source_counts": source_counts,
    }
    summary["monte_carlo_provenance_status"] = mc_status if mc_status is not None else "unavailable"
    if not complete:
        for flag in ("clamped", "interpolated"):
            if not summary[flag]:
                summary[flag] = None
        for field in ("events", "interpolation_events"):
            if not summary[field]:
                summary[field] = None
    return summary


def resolve_host_ldc(
    band_id: str, teff_k: float, logg_cgs: float, metallicity_dex: float, *,
    sing_jwst_sensitivity: bool = False,
) -> LimbDarkeningNode:
    """Route one host's own atmosphere to the published coefficient table for a band.

    Only the canonical TESS response has a packaged coefficient table in this
    release; the exact historical selection is reused unchanged. A different
    band raises ``LimbDarkeningUnavailableError`` instead of substituting TESS
    coefficients: the prepared PHOENIX angular profile is the supported route
    for other bands, and it keeps each star's own composition and extinction.

    ``sing_jwst_sensitivity`` applies the mean dimensionless quadratic shifts
    from Sing et al. (2026), DOI 10.3847/1538-3881/aea21e, Table
    ``tab:offset_models`` (MPS1, mu_min=0.2), to the selected TESS coefficients.
    This is a sensitivity test over the observed 4200–6800 K FGK range. The
    JWST 0.85–2.75 micrometre white-light range and atmosphere models differ
    from the TESS grid; the shifted pair is neither a TESS calibration nor
    a marginalization over the paper's star-to-star scatter.
    """
    if not isinstance(band_id, str) or not band_id.strip():
        raise ValueError("a limb-darkening band must be a canonical response id")
    if not isinstance(sing_jwst_sensitivity, (bool, np.bool_)):
        raise ValueError("sing_jwst_sensitivity must be boolean")
    if band_id != CANONICAL_TESS_BAND_ID:
        if band_id.startswith("PLATO/"):
            raise LimbDarkeningUnavailableError(
                "the official PLATO limb-darkening table is not installed ({0}); "
                "load it only inside its inspected domain, and do not describe the "
                "MPS-ATLAS supplement as an official flight calibration; use the "
                "prepared PHOENIX angular profile meanwhile".format(PLATO_LDC_REFERENCE)
            )
        if band_id.startswith("Roman/"):
            raise LimbDarkeningUnavailableError(
                "no Roman wide-band limb-darkening table is installed ({0}); use the "
                "prepared PHOENIX angular profile for this response".format(
                    ROMAN_NIR_LDC_REFERENCE)
            )
        raise LimbDarkeningUnavailableError(
            "no published limb-darkening coefficient table for band {0!r}; use the "
            "prepared PHOENIX angular profile for that response".format(band_id)
        )
    node = load_triceratops_tess_grid().select(teff_k, logg_cgs, metallicity_dex)
    if not sing_jwst_sensitivity:
        return node
    if not 4200.0 <= _finite(teff_k, "teff_k") <= 6800.0 or node.boundary_clamped:
        raise LimbDarkeningUnavailableError("Sing JWST sensitivity requires a supported 4200–6800 K grid host")


    # Convert the table's rounded ell and delta means with the paper's LD transformation.
    delta_ell, delta_curve = 0.034, -0.007
    u1, u2 = node.u1 - delta_ell - 4 * delta_curve, node.u2 + 4 * delta_curve
    if not quadratic_nonnegative(np.array([1.0, 1.0, -u1, -u2])):
        raise LimbDarkeningUnavailableError("Sing JWST sensitivity would give negative limb intensity")
    return replace(node, u1=u1, u2=u2, sensitivity_model="sing-2026-jwst-mps1-mu02-mean")


def magnetic_ld_activity_domain(spectral_type: str, metallicity_dex: float) -> str:
    """Qualitative TESS magnetic LD sensitivity at the simulated dwarf types.

    Kostogryz et al. (2026), DOI 10.1051/0004-6361/202660518, Tables
    ``tab:setup`` and ``tab:teff_simulations`` and Fig. ``fig:h1h2_missions``
    compared field-free and magnetized simulations (imposed vertical fields
    100–300 G). The spectral type must include luminosity class V; metallicity
    is the model's [M/H] in dex. No interpolation to unmodeled classes or
    compositions, magnetic-field estimate, or coefficient correction is made.
    """
    if not isinstance(spectral_type, str) or not spectral_type.strip():
        raise ValueError("spectral_type must be a nonempty string")
    spectral_type = spectral_type.strip().upper()
    metallicity = _finite(metallicity_dex, "metallicity_dex")
    if spectral_type == "G2V" and metallicity in (-1.0, 0.0, 0.5):
        return "magnetically-sensitive"
    if metallicity == 0.0:
        if spectral_type in ("F3V", "K0V", "K4V"):
            return "magnetically-sensitive"
        if spectral_type in ("M0V", "M2V", "M4V"):
            return "small-in-simulations"
    return "outside-simulated-domain"


__all__ = [
    "CANONICAL_TESS_BAND_ID",
    "LDC_GRID_CLAMP_CONTRACT",
    "LimbDarkeningUnavailableError",
    "PLATO_LDC_REFERENCE",
    "ROMAN_NIR_LDC_REFERENCE",
    "TARGET_HOST_LDC_ROLE",
    "LimbDarkeningNode",
    "LimbDarkeningPopulation",
    "TESS_LOGG_GRID_MAX_DEX",
    "TESS_LOGG_GRID_MIN_DEX",
    "TESS_TEFF_GRID_MAX_K",
    "TESS_TEFF_GRID_MIN_K",
    "TriceratopsTessLimbDarkeningGrid",
    "load_triceratops_tess_grid",
    "magnetic_ld_activity_domain",
    "resolve_host_ldc",
    "summarize_ldc_grid_provenance",
]
