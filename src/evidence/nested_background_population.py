"""The unresolved background-star population of the nested evidence."""

from __future__ import annotations

import math
from typing import Mapping, NamedTuple, Optional, Union

import numpy as np

from trex.foundation.physical_constants import POGSON_FLUX_EXPONENT
from trex.populations.companion_imaging import ContrastCurve, ImagingConstraint
from trex.populations.priors import background_population_expectation
from trex.evidence.nested_controls import _POPULATION_N_DIMENSIONS, _validate_scalar
from trex.evidence.nested_population import (
    UnresolvedPopulationDraw,
    _BoundCompanionPopulation,
    _angular_constraint,
    _population_datasets,
)


class _BackgroundStarPopulation(NamedTuple):
    """The unresolved background-star population as a prior block.

    Plain data for the same pickling reason as
    :class:`_BoundCompanionPopulation`. The physical/metallicity column arrays
    are the retained rows selected in the declared observing band, ordered by
    that band's magnitude. ``tess_mag`` remains the legacy column only for a
    TESS selection; a native-band block withholds it (NaN) so a TESS-only
    consumer refuses instead of silently selecting on TESS. ``selection_mag``
    and ``selection_depth_mag`` carry the one shared faint-limit prior.
    ``completeness`` is the caller's statement verbatim, never a correction.
    """

    tess_mag: np.ndarray
    mass_solar: np.ndarray
    radius_solar: np.ndarray
    teff_k: np.ndarray
    target_tess_mag: Optional[float]
    measured_curve: bool
    contrast_separations: Optional[np.ndarray]
    contrast_values: Optional[np.ndarray]
    field_radius_arcsec: float
    log_occurrence_weight: float
    mh_dex: np.ndarray
    n_dimensions: int = _POPULATION_N_DIMENSIONS
    av_mag: Optional[np.ndarray] = None
    contrast_curve: Optional[ContrastCurve] = None
    datasets: tuple = ()
    band_magnitudes: Optional[Mapping[str, np.ndarray]] = None
    band_valid: Optional[Mapping[str, np.ndarray]] = None
    selection_mag: Optional[np.ndarray] = None
    selection_band: str = "TESS"
    selection_depth_mag: Optional[float] = None
    completeness: Optional[str] = None
    resolved_excluded: int = 0

    def resolve(self, unit_point: np.ndarray, *, defer_imaging=False) -> "UnresolvedPopulationDraw":
        """One background draw, as ``_draw_background_star`` resolves it."""
        point = np.asarray(unit_point, dtype=float)
        if point.shape != (_POPULATION_N_DIMENSIONS,) or self.n_dimensions != _POPULATION_N_DIMENSIONS:
            raise ValueError(f"background population requires {_POPULATION_N_DIMENSIONS} unit dimensions")
        if not np.isfinite(point).all() or np.any(point < 0.0) or np.any(point > 1.0):
            raise ValueError("background population variates must be finite and in [0, 1]")
        magnitudes = self.tess_mag if self.selection_mag is None else self.selection_mag
        depth = self.target_tess_mag if self.selection_depth_mag is None else self.selection_depth_mag
        star_count = int(magnitudes.size)
        index = min(star_count - 1, max(0, int(point[0] * star_count)))
        delta_mag = float(magnitudes[index]) - float(depth)
        with np.errstate(over="ignore"):
            flux_ratio = float(np.power(10.0, POGSON_FLUX_EXPONENT * delta_mag))
        separation_arcsec = self.field_radius_arcsec * math.sqrt(
            max(float(point[1]), 0.0)
        )
        curve = self.contrast_curve
        if self.measured_curve and curve is None:
            curve = ContrastCurve(self.contrast_separations, self.contrast_values)
        limit = curve.at(np.array([separation_arcsec])) if curve is not None else None
        imaging = ImagingConstraint(np.array([flux_ratio]), limit, require_fainter=False)
        supported = defer_imaging or bool(np.isfinite(imaging.apply(0.0)[0]))
        dataset_dilutions = []
        if self.datasets:
            # The same selected star and the same areal position feed every
            # dataset. Its magnitude in another native band changes the
            # dilution; an unknown cell makes the draw unsupported rather than
            # reusing the TESS magnitude.
            for dataset in self.datasets:
                values = None if self.band_magnitudes is None else self.band_magnitudes.get(dataset.band)
                valid = None if self.band_valid is None else self.band_valid.get(dataset.band)
                if (values is None or valid is None or dataset.target_magnitude is None
                        or not bool(valid[index]) or not math.isfinite(float(values[index]))):
                    supported = False
                    dataset_dilutions.append((dataset.dataset_id, None))
                    continue
                band_delta = float(values[index]) - float(dataset.target_magnitude)
                with np.errstate(over="ignore"):
                    band_ratio = float(np.power(10.0, POGSON_FLUX_EXPONENT * band_delta))
                dataset_dilutions.append(
                    (dataset.dataset_id,
                     1.0 if math.isinf(band_ratio) and band_ratio > 0.0
                     else band_ratio / (1.0 + band_ratio))
                )
        return UnresolvedPopulationDraw(
            flux_fraction=1.0 if math.isinf(flux_ratio) and flux_ratio > 0.0 else flux_ratio / (1.0 + flux_ratio),
            mass_solar=float(self.mass_solar[index]),
            radius_solar=float(self.radius_solar[index]),
            teff_k=float(self.teff_k[index]),
            supported=supported,
            imaging=imaging,
            mh_dex=float(self.mh_dex[index]),
            av_mag=None if self.av_mag is None else float(self.av_mag[index]),
            dataset_dilutions=tuple(dataset_dilutions),
        )


# An unresolved diluting population, in either of its two retained forms.
#
# ``resolve`` maps the block's own unit-cube variates to one draw the way the
# production ``_draw_bound_companion`` and ``_draw_background_star`` map their
# uniform variates: the same inverse CDFs, the same retention mask, the same
# occurrence rate.  ``supported`` is that retention mask -- a draw the imaging
# would have detected, one wide enough to be a resolved catalog neighbour
# instead, or (on the Moe branch) one whose period leaves the measured
# mass-ratio domain -- which the production path carries as a ``-inf`` prior
# weight and the nested likelihood carries as zero support.  Hierarchical
# stability is applied by the nested integrands once the inner binary's total
# mass exists, exactly as the production estimator applies it.
#
# ``log_occurrence_weight`` is the population's occurrence rate, a constant on
# the retained set.  The production estimator keeps it inside the expectation
# (``ln mean_i exp(lnL_i + lnprior_i)``); since it is constant there and
# ``-inf`` off the retained set, adding it to the converged ``lnZ`` is the
# identical quantity.
UnresolvedPopulation = Union[_BoundCompanionPopulation, _BackgroundStarPopulation]


def background_star_population(
    population: Mapping[str, np.ndarray],
    simulated_area_sq_deg: float,
    target_tess_mag=None,
    *,
    contrast_separations: Optional[np.ndarray] = None,
    contrast_values: Optional[np.ndarray] = None,
    resolution_limit_arcsec: Optional[float] = None,
    datasets=(),
    selection_band: Optional[str] = None,
    selection_magnitude=None,
    completeness: Optional[str] = None,
) -> _BackgroundStarPopulation:
    """The unresolved background-star population of the ``D*``/``B*`` slots.

    Mirrors ``_draw_background_star``: a star taken from the candidate's own
    retained population, placed at a separation drawn uniformly in area out to
    the field edge, and retained unless the imaging would have detected it.
    The production draw is ``rng.integers(0, N)`` -- a uniform choice over the
    selected table -- whose exact inverse CDF on the unit interval is
    ``floor(u * N)``; the table is ordered by the selection band's magnitude so
    this coordinate's step function varies monotonically in the dilution it
    controls rather than in catalog order. Reordering permutes a uniform
    measure, so the integral is unchanged, and the slice sampler gets a
    coordinate whose likelihood level sets are intervals it can bracket.

    ``selection_band`` is the one exact instrument-qualified faint-limit band
    shared by every dataset (for example ``Roman/WFI07.F146``); when omitted,
    the first declared dataset's band is used. Its native magnitudes and the
    target's magnitude from that dataset set the pool; an absent band refuses
    rather than reusing TESS. With no datasets and no band, the legacy TESS
    path keeps the loader's already-applied cut, so existing TESS evidence is
    unchanged. Dataset entries only change the per-aperture dilution share.
    ``completeness`` is stored verbatim and never turned into a factor; no
    completeness model is assumed.
    """
    area = _validate_scalar(simulated_area_sq_deg, "simulated_area_sq_deg", positive=True)
    measured, separations, values, field_radius_arcsec = _angular_constraint(
        contrast_separations, contrast_values, resolution_limit_arcsec, "background-star"
    )
    background_datasets = _population_datasets(datasets)
    from trex.populations.background import select_background_population

    selection = select_background_population(
        population,
        datasets=background_datasets,
        band=selection_band,
        depth_mag=selection_magnitude,
        target_tess_mag=target_tess_mag,
        completeness=completeness,
    )
    indices = selection.selected_indices
    selection_mag = np.asarray(selection.magnitudes, dtype=float)[indices]
    order = np.argsort(selection_mag, kind="stable")
    indices = indices[order]
    selection_mag = selection_mag[order]
    mass_solar = np.asarray(population["mass_solar"], dtype=float)[indices]
    radius_solar = np.asarray(population["radius_solar"], dtype=float)[indices]
    teff_k = np.asarray(population["teff_k"], dtype=float)[indices]
    if selection_mag.size == 0 or any(
        values.shape != selection_mag.shape for values in (mass_solar, radius_solar, teff_k)
    ):
        raise ValueError(
            "background population columns must be non-empty and of equal length"
        )
    if not all(np.isfinite(values).all() for values in (mass_solar, radius_solar, teff_k)):
        raise ValueError("background population columns must be finite")
    if any(np.any(values <= 0.0) for values in (mass_solar, radius_solar, teff_k)):
        raise ValueError("background population masses, radii and temperatures must be positive")
    from trex.populations.background import background_metallicity_dex

    mh_dex = background_metallicity_dex(population)[indices]
    from trex.stellar_light.inputs import background_extinction

    av_mag = background_extinction(population)[indices] if "av_mag" in population else None
    expectation = _validate_scalar(
        background_population_expectation(
            star_count=int(indices.size), simulated_area_sq_deg=area,
            field_radius_arcsec=field_radius_arcsec,
        ),
        "background population expectation", positive=True,
    )
    band_magnitudes = None
    band_valid = None
    if background_datasets:
        from trex.populations.background import background_dataset_magnitudes

        validated_datasets = []
        band_magnitudes, band_valid = {}, {}
        for dataset in background_datasets:
            if dataset.target_magnitude is None:
                raise ValueError(
                    "background dataset {0!r} requires the target magnitude in band {1!r}".format(
                        dataset.dataset_id, dataset.band
                    )
                )
            validated_datasets.append(dataset._replace(
                target_magnitude=_validate_scalar(
                    dataset.target_magnitude, "background target magnitude", positive=False
                )
            ))
            magnitudes, valid = background_dataset_magnitudes(population, dataset.band)
            if magnitudes.shape != np.asarray(selection.magnitudes).shape:
                raise ValueError("background band magnitudes must align with the retained stars")
            band_magnitudes[dataset.band] = magnitudes[indices]
            band_valid[dataset.band] = valid[indices]
        background_datasets = tuple(validated_datasets)
    legacy = selection.source == "legacy-tess"
    return _BackgroundStarPopulation(
        tess_mag=(selection_mag.copy() if legacy
                  else np.full(selection_mag.shape, np.nan, dtype=float)),
        mass_solar=mass_solar,
        radius_solar=radius_solar,
        teff_k=teff_k,
        target_tess_mag=(float(selection.depth_mag) if legacy else math.nan),
        measured_curve=measured,
        contrast_separations=separations,
        contrast_values=values,
        field_radius_arcsec=field_radius_arcsec,
        # Giacalone et al. (2021) Sect. 2.4.3 limits an unresolved star's weight to one.
        log_occurrence_weight=math.log(min(expectation, 1.0)),
        mh_dex=mh_dex,
        av_mag=None if av_mag is None else av_mag,
        contrast_curve=ContrastCurve(separations, values) if measured else None,
        datasets=background_datasets,
        band_magnitudes=band_magnitudes,
        band_valid=band_valid,
        selection_mag=selection_mag,
        selection_band=selection.band,
        selection_depth_mag=float(selection.depth_mag),
        completeness=selection.completeness,
        resolved_excluded=selection.resolved_excluded,
    )
