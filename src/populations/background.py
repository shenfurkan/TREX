"""Retained TRILEGAL background-star population for the TREX D*/B* scenarios.

The unresolved background-star scenarios of Giacalone et al. (2021), AJ 161, 24,
DOI ``10.3847/1538-3881/abc6af``, are evaluated
against a simulated stellar population for the candidate's own field, generated
with TRILEGAL (Girardi et al. 2005, A&A 436, 895, DOI
``10.1051/0004-6361:20042352``).

Units and fail-closed contract
------------------------------
``tess_mag`` is TESS-band apparent magnitude, ``mass_solar`` is ``M_sun``,
``logg_cgs`` is ``log10(cm/s^2)``, ``teff_k`` is K, and ``radius_solar`` is
``R_sun`` derived from the simulated mass and surface gravity rather than from a
main-sequence mass-radius relation, so an evolved simulated star stays evolved.
Only stars at least as faint as the target are retained: a brighter unresolved
star would dominate the aperture and is not the modelled configuration.  A cache
without the required TRILEGAL columns, or with no star fainter than the target,
raises rather than yielding an empty or substituted population.

Requested extra bands (``extra_bands``) are retained with their native TRILEGAL
column names and magnitude unit on exactly the same rows as the TESS selection.
H and Ks stay distinct arrays: no band is dropped, substituted by another band,
or repaired from a colour because the cache lacks it.  An absent requested
column is reported in ``missing_bands``; a present column with an unusable cell
keeps the row, stores NaN for that band and records the row in ``band_valid``.
The retained population therefore states *which* per-band information exists,
which is what a multi-band scene needs; it never fills a missing band with the
TESS magnitude or a solar estimate.  ``target_tess_mag=None`` retains every
valid simulated row so a non-TESS consumer can apply its own declaring band's
faint limit instead of inheriting a TESS cut.  The legacy retention rule
(``TESS >= target Tmag``) is TESS-specific: it selects stars that are not
brighter than the target in TESS, and does not by itself establish a
completeness limit in J/H/Ks.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple, Optional

import numpy as np

from trex.foundation._validation import real_scalar
from trex.populations.trilegal_table import (
    background_band_magnitudes,
    background_dataset_magnitudes,
    TRILEGAL_TESS_COLUMN as TRILEGAL_TESS_COLUMN,
    TRILEGAL_MASS_COLUMN as TRILEGAL_MASS_COLUMN,
    TRILEGAL_LOGG_COLUMN as TRILEGAL_LOGG_COLUMN,
    TRILEGAL_LOGTE_COLUMN as TRILEGAL_LOGTE_COLUMN,
    trilegal_host_measure as trilegal_host_measure,
    load_trilegal_population as load_trilegal_population,
    background_metallicity_dex as background_metallicity_dex,
)


class BackgroundSelection(NamedTuple):
    """One declared background faint limit shared by every observation dataset.

    ``band`` is the exact observing band id (``"TESS"`` for the legacy path);
    ``depth_mag`` is the target's magnitude in that band. ``magnitudes`` are
    the population's own native values, NaN where the cache left a cell
    unusable; ``valid`` marks usable cells; ``selected`` is the faint-limit
    mask after excluding the producer's resolved duplicates. ``source`` records
    whether the legacy loader cut or a native-band limit produced the pool.
    ``completeness`` is the caller's statement about the retained population,
    stored verbatim: no completeness correction is invented, and ``None``
    means "not stated", never a completeness of one. ``overlap`` states whether
    an exact mask excluded rows the resolved hosts already represent, and, when
    the population has no per-star positions, the expected number of unresolved
    draws that could otherwise coincide with one resolved host.
    """

    band: str
    depth_mag: float
    magnitudes: np.ndarray
    valid: np.ndarray
    selected: np.ndarray
    source: str
    completeness: Optional[str] = None
    resolved_excluded: int = 0
    overlap: Optional[dict] = None

    @property
    def selected_indices(self) -> np.ndarray:
        return np.flatnonzero(self.selected)

    @property
    def n_selected(self) -> int:
        return int(np.count_nonzero(self.selected))

    @property
    def n_invalid(self) -> int:
        return int(np.count_nonzero(~self.valid))


# The loader's retention cut is TESS-specific; the canonical instrument-qualified
# id must take that same path instead of looking for a native column named
# "TESS/TESS.T" that a TRILEGAL cache never has.
LEGACY_TESS_BAND_IDS = frozenset({"tess", "tess/tess.t"})


def is_legacy_tess_band(band) -> bool:
    """Whether ``band`` names the legacy TESS column/cut, including the canonical id."""
    return isinstance(band, str) and band.strip().lower() in LEGACY_TESS_BAND_IDS


def _selection_value(dataset, name):
    if hasattr(dataset, name):
        return getattr(dataset, name)
    return dataset.get(name)


def _unresolved_mask(population, shape, exclusion_mask=None):
    """Producer duplicate flag and an optional caller-supplied exact mask.

    ``exclusion_mask`` is a boolean array aligned with the selected band,
    computed from exact positions by a caller that holds them (a resolved host
    within the unresolved-scene boundary accounts for that simulated row).
    Excluded rows stay in the returned arrays; only the unresolved support
    changes, so every resolved host and the per-star density normalization are
    kept. Returns ``(unresolved, excluded_count, mask_source)``.
    """
    if exclusion_mask is not None:
        exclusion = np.asarray(exclusion_mask)
        if exclusion.dtype.kind != "b" or exclusion.shape != shape:
            raise ValueError("background exclusion_mask must be a boolean array aligned with the selected band")
    else:
        exclusion = None
    if "unresolved_mask" in population:
        mask = np.asarray(population["unresolved_mask"], dtype=bool)
        if mask.shape != shape:
            raise ValueError("background unresolved_mask must align with the selected band")
        unresolved, source = mask, "producer-unresolved-mask"
    elif "resolved_match" in population:
        resolved = np.asarray(population["resolved_match"], dtype=bool)
        if resolved.shape != shape:
            raise ValueError("background resolved_match must align with the selected band")
        unresolved, source = ~resolved, "producer-resolved-match"
    else:
        # Without per-star positions every simulated star is a possible unresolved
        # host: the draw places it inside the unresolved-scene boundary and weights
        # it by surface density, as in Giacalone et al. (2021, AJ 161, 24, Sect. 2,
        # "Parameter Prior Distributions" and the w(n) step of "Marginal
        # Likelihoods"). Gaia-resolved stars lie outside that
        # boundary, so only a real neighbour inside it could be counted twice.
        unresolved, source = np.ones(shape, dtype=bool), "position-free"
    excluded = int(np.count_nonzero(~unresolved))
    if exclusion is not None:
        excluded += int(np.count_nonzero(unresolved & exclusion))
        unresolved = unresolved & ~exclusion
        source = "exact-exclusion-mask"
    return unresolved, excluded, source


def _near_boundary_overlap(*, mask_source, unresolved_count, resolved_excluded, resolved_host_count,
                           boundary_radius_arcsec, simulated_area_sq_deg):
    """State the resolved/unresolved boundary overlap this selection can see.

    An exact mask or producer flag settles the question for the rows it names.
    The position-free route cannot: it reports how many unresolved draws one
    resolved host inside the boundary is expected to absorb, using the same
    surface density as the evidence prior. That is a diagnostic, not an
    exclusion; the caller decides whether it justifies a position-bearing
    producer or a resolution model.
    """
    record = {"mask": mask_source, "resolved_excluded": int(resolved_excluded),
              "resolved_host_count": resolved_host_count,
              "boundary_radius_arcsec": boundary_radius_arcsec}
    if mask_source != "position-free":
        record.update(status="exact", reason=None, expected_unresolved_per_host=0.0,
                      expected_unresolved_total=0.0)
        return record
    record.update(
        status="unavailable",
        reason=("the position-free population has no per-star positions, so an unresolved draw inside the "
                "unresolved-scene boundary may coincide with a resolved host"),
        expected_unresolved_per_host=None, expected_unresolved_total=None)
    if boundary_radius_arcsec is None or simulated_area_sq_deg is None:
        return record
    from trex.populations.priors import background_population_expectation

    per_host = background_population_expectation(
        star_count=unresolved_count, simulated_area_sq_deg=simulated_area_sq_deg,
        field_radius_arcsec=boundary_radius_arcsec)
    record["expected_unresolved_per_host"] = float(per_host)
    record["expected_unresolved_total"] = (
        None if resolved_host_count is None else float(per_host * resolved_host_count))
    return record


class BackgroundSelectionParameters(NamedTuple):
    """One declared selection, resolved before any star is drawn.

    ``depth_mag`` is None when no constant in any band was declared; a gate can
    then leave the scenario unavailable instead of drawing from a guessed cut.
    ``legacy_tess`` marks the loader-applied TESS path.
    """

    band: Optional[str]
    depth_mag: Optional[float]
    completeness: Optional[str]
    legacy_tess: bool


def _declared_metadata(population, key):
    value = population.get(key) if isinstance(population, Mapping) else None
    if value is None:
        return None
    if key == "selection_depth_mag":
        return real_scalar(value, "declared background selection depth")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"background population {key} must be nonempty text or None")
    return value


def _resolve_background_selection(
    population,
    *,
    datasets=(),
    band: Optional[str] = None,
    depth_mag=None,
    target_tess_mag=None,
    completeness: Optional[str] = None,
) -> BackgroundSelectionParameters:
    """Resolve the population's declared band/depth/completeness, order-independently.

    A scene attaches ``selection_band``/``selection_depth_mag``/
    ``selection_completeness`` to the population it loaded. That declaration
    wins over any dataset ordering; without one, only a single distinct dataset
    band is unambiguous. Several undeclared bands refuse rather than silently
    following the first dataset. Every non-None depth statement must agree.
    """
    if not isinstance(population, Mapping):
        raise ValueError("background population must be a mapping")
    dataset_list = tuple(datasets or ())
    dataset_bands = [_selection_value(dataset, "band") for dataset in dataset_list]
    if any(not isinstance(value, str) or not value.strip() for value in dataset_bands):
        raise ValueError("background selection datasets require their native band ids")
    declared_band = _declared_metadata(population, "selection_band")
    declared_depth = _declared_metadata(population, "selection_depth_mag")
    declared_completeness = _declared_metadata(population, "selection_completeness")
    if band is not None:
        if not isinstance(band, str) or not band.strip():
            raise ValueError("background selection band must be nonempty text")
        if declared_band is not None and band != declared_band:
            raise ValueError(
                "background selection band {0!r} differs from the population's declared {1!r}".format(
                    band, declared_band)
            )
    band = band if band is not None else declared_band
    if band is None and dataset_bands:
        unique = list(dict.fromkeys(dataset_bands))
        if len(unique) != 1:
            raise ValueError(
                "background selection band is ambiguous across observation datasets ({0}); "
                "declare the scene's background selection band".format(
                    ", ".join(repr(value) for value in unique))
            )
        band = unique[0]
    if band is not None and dataset_bands and band not in dataset_bands:
        raise ValueError(
            f"background selection band {band!r} is not declared by any observation dataset"
        )
    legacy = band is None or is_legacy_tess_band(band)
    targets = [
        _selection_value(dataset, "target_magnitude")
        for dataset, dataset_band in zip(dataset_list, dataset_bands, strict=True)
        if dataset_band == band
    ]
    if any(target is None for target in targets):
        raise ValueError(f"background selection band {band!r} requires the dataset target magnitude")
    dataset_depth = None if not targets else float(targets[0])
    if any(float(target) != dataset_depth for target in targets[1:]):
        raise ValueError("datasets sharing a background selection band must agree on its target magnitude")
    candidates = [value for value in (
        dataset_depth, declared_depth,
        depth_mag, target_tess_mag if legacy else None,
    ) if value is not None]
    if not candidates:
        return BackgroundSelectionParameters(band, None, None, legacy)
    depth = real_scalar(candidates[0], "background selection depth")
    if any(float(value) != depth for value in candidates[1:]):
        raise ValueError("background selection depth declarations disagree")
    if completeness is not None and (not isinstance(completeness, str) or not completeness.strip()):
        raise ValueError("background completeness statement must be nonempty text or None")
    if (completeness is not None and declared_completeness is not None
            and completeness != declared_completeness):
        raise ValueError("background completeness declarations disagree")
    return BackgroundSelectionParameters(
        band, depth, completeness if completeness is not None else declared_completeness, legacy)


def declared_background_selection(
    population,
    *,
    datasets=(),
    target_tess_mag=None,
) -> BackgroundSelectionParameters:
    """Gate-level view of the same declaration used by the draw.

    Called by production scenario builders before any RNG work, so a native
    scene states its band/depth instead of inheriting the first dataset's band
    or a finite TESS magnitude.
    """
    return _resolve_background_selection(
        population, datasets=datasets, target_tess_mag=target_tess_mag)


def select_background_population(
    population,
    *,
    datasets=(),
    band: Optional[str] = None,
    depth_mag=None,
    target_tess_mag=None,
    completeness: Optional[str] = None,
    exclusion_mask=None,
    resolved_host_count=None,
    boundary_radius_arcsec=None,
    simulated_area_sq_deg=None,
) -> BackgroundSelection:
    """Select unresolved stars at one observing dataset's band and depth.

    ``band`` is the exact instrument-qualified observing band id (for example
    ``Roman/WFI07.F146``), never a TESS magnitude standing in for it. Its
    magnitudes come from the population's own native ``band_magnitudes``;
    an absent band raises instead of falling back to TESS. The population's
    scene-attached ``selection_band`` is the explicit declaration; without
    one, a single distinct dataset band is used, and several undeclared bands
    refuse as ambiguous. With no datasets the legacy TESS path uses
    ``tess_mag``/``target_tess_mag``. The canonical ``TESS/TESS.T`` id takes
    that same legacy path.

    ``depth_mag`` is the target magnitude in the selection band. It must agree
    with the matching dataset's target magnitude and the population's declared
    depth when more than one is stated. The native path keeps only
    ``magnitude >= depth_mag``; the legacy TESS path re-applies its own
    loader cut, which is a no-op for a population the loader already trimmed
    and makes an untrimmed cache still select at the declared depth.
    ``resolved_match``/``unresolved_mask`` from the producer is honoured
    without deleting rows. A selection that retains no star raises.

    ``exclusion_mask`` is an exact boolean mask over the population rows,
    computed by a caller that holds per-star positions: a row inside the
    unresolved-scene boundary of a resolved host is that host's, not a second
    unresolved draw. It is combined with any producer flag and never removes a
    row from the retained arrays or the density normalization.
    ``resolved_host_count``/``boundary_radius_arcsec``/``simulated_area_sq_deg``
    (deg^2) let the returned ``overlap`` record quantify what the position-free
    route cannot exclude: the expected unresolved draws one resolved host
    inside the boundary absorbs at the selected surface density. They never
    change the selection.
    """
    parameters = _resolve_background_selection(
        population, datasets=datasets, band=band, depth_mag=depth_mag,
        target_tess_mag=target_tess_mag, completeness=completeness)
    depth = parameters.depth_mag
    if depth is None:
        raise ValueError(
            "background selection requires the target magnitude in its observing band"
        )
    if parameters.legacy_tess:
        values = np.asarray(population.get("tess_mag"), dtype=float)
        if values.ndim != 1 or not values.size or not np.isfinite(values).all():
            raise ValueError("legacy TESS selection requires finite retained tess_mag")
        magnitudes, valid = values, np.ones(values.shape, dtype=bool)
        band_name, source = "TESS", "legacy-tess"
    else:
        magnitudes, valid = background_band_magnitudes(population, parameters.band)
        band_name, source = parameters.band, "native-band"
    if resolved_host_count is not None:
        if (isinstance(resolved_host_count, (bool, np.bool_)) or not isinstance(resolved_host_count, (int, np.integer))
                or resolved_host_count < 0):
            raise ValueError("background resolved host count must be a non-negative integer or None")
        resolved_host_count = int(resolved_host_count)
    if boundary_radius_arcsec is not None:
        boundary_radius_arcsec = real_scalar(boundary_radius_arcsec, "background boundary radius", positive=True)
    if simulated_area_sq_deg is not None:
        simulated_area_sq_deg = real_scalar(
            simulated_area_sq_deg, "background simulated area", positive=True)
    unresolved, resolved_excluded, mask_source = _unresolved_mask(
        population, magnitudes.shape, exclusion_mask)
    undecided = int(np.count_nonzero(~valid & unresolved))
    if undecided:
        # Leaving them out would call them brighter than the target and lower the star count.
        raise ValueError(f"{undecided} simulated background stars have no magnitude in band {band_name!r}, so "
                         "TREX cannot tell whether they are faint enough to be hidden; supply that band's magnitudes")
    selected = valid & unresolved & (magnitudes >= depth)
    if not np.any(selected):
        raise ValueError(
            "background selection in band {0!r} retains no unresolved star at depth {1:g} mag "
            "({2} usable, {3} unknown, {4} resolved duplicate)".format(
                band_name, depth, int(np.count_nonzero(valid)),
                int(np.count_nonzero(~valid)), resolved_excluded,
            )
        )
    for other in dict.fromkeys(_selection_value(dataset, "band") for dataset in tuple(datasets or ())):
        try:
            _, known = background_dataset_magnitudes(population, other)
        except ValueError:
            continue  # An absent band has its own refusal where the dilution is needed.
        missing = int(np.count_nonzero(selected & ~np.asarray(known, dtype=bool)))
        if missing:
            raise ValueError(f"{missing} selected background stars have no magnitude in band {other!r}, "
                             "so their light in that dataset is unknown, not zero")
    overlap = _near_boundary_overlap(
        mask_source=mask_source, unresolved_count=int(np.count_nonzero(selected)),
        resolved_excluded=resolved_excluded, resolved_host_count=resolved_host_count,
        boundary_radius_arcsec=boundary_radius_arcsec,
        simulated_area_sq_deg=simulated_area_sq_deg)
    return BackgroundSelection(
        band=band_name, depth_mag=depth, magnitudes=magnitudes, valid=valid,
        selected=selected, source=source, completeness=parameters.completeness,
        resolved_excluded=resolved_excluded, overlap=overlap,
    )


__all__ = [
    "BackgroundSelection",
    "BackgroundSelectionParameters",
    "background_band_magnitudes",
    "background_dataset_magnitudes",
    "background_metallicity_dex",
    "declared_background_selection",
    "is_legacy_tess_band",
    "load_trilegal_population",
    "select_background_population",
]
