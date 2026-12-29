"""Population priors for nested evidence."""

from __future__ import annotations

import math
from typing import Mapping, NamedTuple, Optional, Tuple

import numpy as np

from trex.foundation.constants import GAIA_DR2_CLOSE_PAIR_RESOLUTION_ARCSEC
from trex.foundation.physical_constants import MILLIARCSECONDS_PER_ARCSECOND
from trex.populations._parameters import (
    MOE2017_LOGPERIOD_DOMAIN_MIN_DAYS,
    MOE2017_LOGPERIOD_MAX_DAYS,
)
from trex.populations.companion_imaging import ContrastCurve, ImagingConstraint
from trex.populations.companion_priors import (
    companion_log_separation_au,
    companion_law_quantile,
    companion_population_frequency,
    sample_companion_log_period,
    sample_q_companion,
)
from trex.populations.companion_orbits import (
    _companion_log_period_from_log_separation,
    sample_companion_log_semimajor_axis,
)
from trex.stellar.stellar_relations import (
    STELLAR_RELATIONS_MASS_MAX_SOLAR,
    STELLAR_RELATIONS_MASS_MIN_SOLAR,
    stellar_relations,
)
from trex.stellar_light.passband import tess_surface_brightness_ratio

from trex.evidence.nested_controls import (
    _BOUND_POPULATION_N_DIMENSIONS,
    _validate_scalar,
)


class UnresolvedPopulationDraw(NamedTuple):
    """One unresolved diluting source, as the production draw resolves it.

    ``dataset_dilutions`` carries this same physical draw's dilution in every
    bound observation dataset, as ``(dataset_id, flux_fraction)`` pairs. The
    legacy ``flux_fraction`` remains the TESS/first-band value for existing
    single-dataset consumers. An empty tuple means the caller declared no
    dataset bands.
    """

    flux_fraction: float
    mass_solar: float
    radius_solar: float
    teff_k: float
    supported: bool
    imaging: Optional[ImagingConstraint] = None
    mh_dex: Optional[float] = None
    av_mag: Optional[float] = None
    log_period_days: Optional[float] = None
    dataset_dilutions: tuple = ()


class PopulationDataset(NamedTuple):
    """One observation dataset bound to the same physical population draw.

    ``dataset_id`` is the observation identity (not a band alias), ``band`` is
    the native band whose light/magnitude decides the dilution, and
    ``target_magnitude`` is the target's magnitude in that band (required for a
    background star, ignored for a bound companion whose light comes from the
    atmosphere). Declaring a dataset does not add a second population or
    solid-angle prior: it selects a different aperture/band response for the
    one draw.
    """

    dataset_id: str
    band: str
    target_magnitude: Optional[float] = None


def _population_datasets(datasets) -> tuple:
    """Validate a dataset-binding tuple without inventing a band or a target."""
    if datasets is None:
        return ()
    normalized = []
    seen = set()
    for entry in datasets:
        if isinstance(entry, PopulationDataset):
            dataset = entry
        elif isinstance(entry, Mapping):
            unknown = set(entry) - {"dataset_id", "band", "target_magnitude"}
            if unknown:
                raise ValueError("population dataset has unknown fields")
            dataset = PopulationDataset(
                dataset_id=entry.get("dataset_id"),
                band=entry.get("band"),
                target_magnitude=entry.get("target_magnitude"),
            )
        else:
            raise ValueError("population datasets must be PopulationDataset records or mappings")
        if not isinstance(dataset.dataset_id, str) or not dataset.dataset_id.strip():
            raise ValueError("population dataset requires a nonempty dataset_id")
        if not isinstance(dataset.band, str) or not dataset.band.strip():
            raise ValueError("population dataset requires a native band id")
        if dataset.dataset_id in seen:
            raise ValueError("population dataset ids must be unique")
        seen.add(dataset.dataset_id)
        normalized.append(dataset)
    return tuple(normalized)


class _BoundCompanionPopulation(NamedTuple):
    """The unresolved bound-companion population as a prior block.

    Holds only plain data so the block survives pickling into a worker
    process: dynesty evolves points through ``pool.map``, which pickles the
    callable and its arguments, and a closure would not travel.

    ``flux_fraction`` is the outer source's share F_comp/(F_comp+F_target)
    only. The eclipsing-pair integrands add the secondary's own light to the
    same image (Giacalone et al. 2021, Sect. 2.4.3), and the single-band and
    joint JAX bound integrands apply the identical ``log(1+r)`` contrast
    correction to this draw; no path may reuse the outer share as the pair's
    combined light.
    """

    host_mass: float
    host_radius: float
    host_teff: float
    parallax_mas: float
    measured_curve: bool
    contrast_separations: Optional[np.ndarray]
    contrast_values: Optional[np.ndarray]
    outer_arcsec: float
    log_occurrence_weight: float
    n_dimensions: int = _BOUND_POPULATION_N_DIMENSIONS
    stellar_light: object = None
    target_feh: Optional[float] = None
    contrast_curve: Optional[ContrastCurve] = None
    datasets: tuple = ()
    band_light: Optional[Mapping[str, object]] = None

    def _band_pair_ratio(self, band, companion_mass, companion_radius, companion_teff):
        """F/(F_host) in one native band from Agent 1's per-band light.

        The TESS entry may fall back to the legacy single-band ``stellar_light``;
        any other band requires its own atmosphere grid. A missing band is not
        approximated from TESS, because that would fabricate the colour.
        """
        light = None if self.band_light is None else self.band_light.get(band)
        if light is None and band.strip().lower() == "tess":
            light = self.stellar_light
        if light is None:
            return None
        ratio, _, _ = light.pair(
            (self.host_teff, self.host_mass, self.host_radius),
            (companion_teff, companion_mass, companion_radius),
            self.target_feh, self.stellar_light.target_av_mag if self.stellar_light is not None
            else getattr(light, "target_av_mag", None),
        )
        return float(ratio)

    def resolve(self, unit_point: np.ndarray, *, defer_imaging=False) -> "UnresolvedPopulationDraw":
        """One companion draw, as ``_draw_bound_companion`` resolves it."""
        point = np.asarray(unit_point, dtype=float)
        unsupported = UnresolvedPopulationDraw(
            0.0, self.host_mass, self.host_radius, self.host_teff, False
        )
        expected = _BOUND_POPULATION_N_DIMENSIONS
        if point.shape != (expected,) or self.n_dimensions != expected:
            raise ValueError(f"bound population requires {expected} unit dimensions; old-dimensional checkpoint cannot be resumed")
        if not np.isfinite(point).all() or np.any(point < 0) or np.any(point > 1):
            raise ValueError("bound population variates must be finite and in [0, 1]")
        solar_type, quantile = companion_law_quantile(point[0], self.host_mass)
        if not solar_type:
            if quantile == 0 or quantile == 1:
                return unsupported
            log_axis = float(
                sample_companion_log_semimajor_axis(
                    np.array([quantile]), self.host_mass
                )[0]
            )
            if not math.isfinite(log_axis):
                return unsupported
            mass_ratio = float(
                sample_q_companion(
                    np.array([point[1]]), self.host_mass, None
                )[0]
            )
            companion_mass = mass_ratio * self.host_mass
            log_period = float(
                _companion_log_period_from_log_separation(
                    self.host_mass + companion_mass, np.array([log_axis])
                )[0]
            )
            if not math.isfinite(log_period):
                # A unit-cube edge maps to an infinite separation; it has zero measure
                # and no support, as on the MC and JAX paths.
                return unsupported
        else:
            log_period = float(
                sample_companion_log_period(np.array([quantile]), self.host_mass)[0]
            )
            if not (
                MOE2017_LOGPERIOD_DOMAIN_MIN_DAYS <= log_period <= MOE2017_LOGPERIOD_MAX_DAYS
            ):
                return unsupported
            mass_ratio = float(
                sample_q_companion(
                    np.array([point[1]]), self.host_mass, np.array([log_period])
                )[0]
            )
            companion_mass = mass_ratio * self.host_mass
            # Kepler's law uses the total pair mass; the resulting axis is in AU.
            log_axis = float(
                companion_log_separation_au(
                    self.host_mass + companion_mass, np.array([log_period])
                )[0]
            )
        separation_arcsec = (
            float(np.power(10.0, log_axis)) * math.sqrt((1.0 - point[2]) * (1.0 + point[2]))
            * self.parallax_mas / MILLIARCSECONDS_PER_ARCSECOND
        )
        if separation_arcsec > self.outer_arcsec:
            return unsupported
        if not (
            STELLAR_RELATIONS_MASS_MIN_SOLAR
            <= companion_mass
            <= STELLAR_RELATIONS_MASS_MAX_SOLAR
        ):
            return unsupported
        radius_array, teff_array = stellar_relations(np.array([companion_mass]))
        companion_radius = float(radius_array[0])
        companion_teff = float(teff_array[0])
        if self.stellar_light is None:
            flux_ratio = (companion_radius / self.host_radius) ** 2 * float(
                tess_surface_brightness_ratio(
                    np.array([companion_teff]), np.array([self.host_teff])
                )[0]
            )
        else:
            ratio, _, _ = self.stellar_light.pair(
                (self.host_teff, self.host_mass, self.host_radius),
                (companion_teff, companion_mass, companion_radius),
                self.target_feh, self.stellar_light.target_av_mag,
            )
            flux_ratio = float(ratio)
        curve = self.contrast_curve
        if self.measured_curve and curve is None:
            curve = ContrastCurve(self.contrast_separations, self.contrast_values)
        limit = curve.at(np.array([separation_arcsec])) if curve is not None else None
        imaging = ImagingConstraint(np.array([flux_ratio]), limit, require_fainter=True)
        supported = defer_imaging or bool(np.isfinite(imaging.apply(0.0)[0]))
        dataset_dilutions = []
        if self.datasets:
            # One position, one companion mass and one occurrence prior; only the
            # band response differs. A missing native band light leaves the draw
            # unsupported instead of reusing the TESS ratio.
            for dataset in self.datasets:
                band_ratio = self._band_pair_ratio(
                    dataset.band, companion_mass, companion_radius, companion_teff
                )
                if band_ratio is None or not math.isfinite(band_ratio):
                    supported = False
                    dataset_dilutions.append((dataset.dataset_id, None))
                    continue
                dataset_dilutions.append(
                    (dataset.dataset_id,
                     1.0 if math.isinf(band_ratio) and band_ratio > 0.0
                     else band_ratio / (1.0 + band_ratio))
                )
        return UnresolvedPopulationDraw(
            flux_fraction=1.0 if math.isinf(flux_ratio) and flux_ratio > 0.0 else flux_ratio / (1.0 + flux_ratio),
            mass_solar=companion_mass,
            radius_solar=companion_radius,
            teff_k=companion_teff,
            supported=supported,
            imaging=imaging,
            av_mag=None if self.stellar_light is None else self.stellar_light.target_av_mag,
            log_period_days=log_period,
            dataset_dilutions=tuple(dataset_dilutions),
        )


def _angular_constraint(
    contrast_separations: Optional[np.ndarray],
    contrast_values: Optional[np.ndarray],
    resolution_limit_arcsec: Optional[float],
    label: str,
) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray], float]:
    """Resolve imaging detectability and the unresolved-scene outer bound.

    A measured contrast curve is a detection constraint, not a population
    boundary. The unresolved population extends to the catalog resolution
    bound; if callers supply a measured curve without the bound, use the
    published Gaia close-pair resolution used by the production scene builder.
    """
    measured = contrast_separations is not None and contrast_values is not None
    if (contrast_separations is None) != (contrast_values is None):
        raise ValueError("contrast separations and values must be supplied together")
    if measured and resolution_limit_arcsec is None:
        resolution_limit_arcsec = GAIA_DR2_CLOSE_PAIR_RESOLUTION_ARCSEC
    if resolution_limit_arcsec is None:
        raise ValueError(
            "{0} scenarios require a measured contrast curve or catalog resolution bound".format(label)
        )
    limit = _validate_scalar(
        resolution_limit_arcsec, "resolution_limit_arcsec", positive=True
    )
    if not measured:
        return False, None, None, limit
    curve = ContrastCurve(contrast_separations, contrast_values)
    return True, curve.separations, curve.contrasts, limit


def bound_companion_population(
    M_s_Msun: float,
    R_s_Rsun: float,
    plx_mas: float,
    *,
    contrast_separations: Optional[np.ndarray] = None,
    contrast_values: Optional[np.ndarray] = None,
    resolution_limit_arcsec: Optional[float] = None,
    host_teff_k: Optional[float] = None,
    stellar_light=None,
    target_feh=None,
    datasets=(),
    band_light: Optional[Mapping[str, object]] = None,
) -> _BoundCompanionPopulation:
    """The unresolved bound-companion population of the ``P*``/``S*`` slots.

    Mirrors ``_draw_bound_companion`` variate for variate: for M dwarfs a
    moment-matched log-normal axis, mass ratio and independent circular-orbit
    projection (period derived afterwards with both masses); for higher masses a period from the Moe & Di Stefano (2017)
    Eq. 23 distribution, the mass ratio belonging to *that* period and the same independent sky projection; then
    the companion's TESS-band flux from the same radius-and-surface-brightness
    construction, and the resulting contrast decides retention.  On the Moe
    branch a period outside the measured domain, a companion mass outside the
    retained mass-radius domain, a draw the imaging would have detected, one
    wide enough to be a resolved catalog neighbour, or one brighter than the
    primary all carry no support rather than an extrapolated value; the
    nested integrands add the shared hierarchical-stability mask.
    """
    host_mass = _validate_scalar(M_s_Msun, "M_s_Msun", positive=True)
    host_radius = _validate_scalar(R_s_Rsun, "R_s_Rsun", positive=True)
    parallax = _validate_scalar(plx_mas, "plx_mas", positive=True)
    measured, separations, values, outer_arcsec = _angular_constraint(
        contrast_separations, contrast_values, resolution_limit_arcsec, "bound-companion"
    )
    if host_teff_k is None:
        if stellar_light is not None:
            raise ValueError("physical bound light requires the actual target temperature")
        _, host_teff_array = stellar_relations(np.array([host_mass]))
        host_teff_k = float(host_teff_array[0])
    else:
        host_teff_k = _validate_scalar(host_teff_k, "host_teff_k", positive=True)
    frequency = _validate_scalar(
        companion_population_frequency(host_mass), "companion population frequency", positive=True
    )
    bound_datasets = _population_datasets(datasets)
    if bound_datasets:
        if not band_light:
            raise ValueError("no native-band light for dataset-bound bound companions")
        missing = [
            dataset.band for dataset in bound_datasets
            if dataset.band not in band_light
            and not (dataset.band.strip().lower() == "tess" and stellar_light is not None)
        ]
        if missing:
            raise ValueError(
                "no native-band light for population dataset band(s): " + ", ".join(sorted(set(missing)))
            )
    return _BoundCompanionPopulation(
        host_mass=host_mass,
        host_radius=host_radius,
        host_teff=host_teff_k,
        parallax_mas=parallax,
        measured_curve=measured,
        contrast_separations=separations,
        contrast_values=values,
        outer_arcsec=outer_arcsec,
        log_occurrence_weight=math.log(frequency),
        n_dimensions=_BOUND_POPULATION_N_DIMENSIONS,
        stellar_light=stellar_light,
        target_feh=target_feh,
        contrast_curve=ContrastCurve(separations, values) if measured else None,
        datasets=bound_datasets,
        band_light=dict(band_light) if band_light else None,
    )


