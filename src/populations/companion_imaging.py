"""Unresolved-source contrast weights after the eclipsing pair is drawn.

Giacalone et al. (2021), AJ 161, 24, DOI
10.3847/1538-3881/abc6af, Section 2.4.3, specifies imaging
weights. The SEB/BEB reference sums component/target fluxes before taking
contrast. Image separations are arcsec, contrast is mag, flux
ratios are dimensionless and log occurrence weights are natural logarithms.
The sampled-separation support rule remains TREX's, not official equivalence.

A measured curve bounds only its own filter. Independent nondetections in the
same filter are combined as separate constraints; curves in different filters
are never merged into one envelope, because a non-detection in one band says
nothing about the contrast in another.
"""

from dataclasses import dataclass, field

import numpy as np

from trex.foundation.physical_constants import POGSON_FLUX_EXPONENT
from trex.photometry.photometric_relations import flux_ratio_to_delta_mag
from trex.foundation.errors import NumericalLikelihoodError
from trex.populations._validation import boolean, real_array
from trex.stellar_light.contrast_bands import canonical_contrast_band_id
from trex.stellar_light.passband import band_surface_brightness_ratio, tess_surface_brightness_ratio


def image_source_flux_ratio(companion_flux_ratio, secondary_flux_ratio, companion_is_host, *, array_module=np):
    """G21 §2.4.3 image-source contrast ratio, with broadcast dimensionless fluxes.

    Companion flux is positive; secondary flux is nonnegative, both F/F_target.
    Hosted EB light is added to the companion; otherwise it brightens the target
    denominator. NumPy validates concrete inputs and boolean host choice; traced
    JAX callers pass array_module=jnp and own their support/numerical-failure mask.
    """
    companion_is_host = boolean(companion_is_host, "companion_is_host")
    if array_module is np:
        companion_flux_ratio = real_array(companion_flux_ratio, "companion flux ratios")
        secondary_flux_ratio = real_array(secondary_flux_ratio, "secondary flux ratios")
        if np.any(companion_flux_ratio <= 0) or np.any(secondary_flux_ratio < 0):
            raise ValueError("imaging requires positive companion and nonnegative secondary flux")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        result = (companion_flux_ratio + secondary_flux_ratio if companion_is_host
                  else companion_flux_ratio / (1.0 + secondary_flux_ratio))
    if array_module is np and (not np.isfinite(result).all() or np.any(result <= 0)):
        raise NumericalLikelihoodError("image-source flux ratio is unrepresentable")
    return result


@dataclass(frozen=True)
class ContrastCurve:
    """Immutable measured curve: increasing positive separations [arcsec], contrasts [mag].

    ``band_id`` is the native filter the curve was measured in, ``detection_model``
    the declared non-detection rule and ``source`` the retained origin of the
    numbers. They are keyword-only and default to ``""`` = not declared, so a
    legacy two-argument curve still constructs; the empty value never stands for
    a guessed filter or model, and :class:`MeasuredContrastSet` refuses it.

    No sorting, extrapolation or artificial contrast monotonicity is imposed.
    Finite real 1-D matching vectors with >=2 points are required.
    """

    separations: np.ndarray
    contrasts: np.ndarray
    band_id: str = field(default="", kw_only=True)
    detection_model: str = field(default="", kw_only=True)
    source: str = field(default="", kw_only=True)

    def __post_init__(self):
        s = real_array(self.separations, "contrast separations").copy()
        c = real_array(self.contrasts, "contrast values").copy()
        if s.ndim != 1 or c.ndim != 1 or s.shape != c.shape or s.size < 2:
            raise ValueError("contrast curve requires matching separation and contrast arrays")
        if np.any(s <= 0) or np.any(s[1:] <= s[:-1]):
            raise ValueError("contrast curve separations must be positive and strictly increasing")
        for name in ("band_id", "detection_model", "source"):
            value = getattr(self, name)
            if not isinstance(value, str) or (value and not value.strip()):
                raise ValueError(f"contrast curve {name} must be a nonempty string when declared")
        s.flags.writeable = c.flags.writeable = False
        object.__setattr__(self, "separations", s)
        object.__setattr__(self, "contrasts", c)

    def at(self, separation_arcsec):
        """Finite nonnegative query [arcsec] -> limit [mag], NaN off-curve."""
        query = real_array(separation_arcsec, "projected separations")
        if np.any(query < 0):
            raise ValueError("projected separations must be nonnegative")
        return np.interp(query, self.separations, self.contrasts, left=np.nan, right=np.nan)


# Brandeker & Cataldi (2019), A&A 621, A86, DOI 10.1051/0004-6361/201834321,
# Table 1 (``\label{t:cs}``): the separation at which 99 per cent of nearby
# sources of a given Gaia G contrast are detected. The table was derived from
# Gaia DR2 background-source counts around targets with G = 6-12; it is a
# resolved-source completeness curve, not an astrometric-companion limit.
GAIA_RESOLVED_SOURCE_DELTA_G = np.asarray(
    [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0,
     6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0]
)
GAIA_RESOLVED_SOURCE_SEPARATION_99_ARCSEC = np.asarray(
    [0.66, 0.78, 0.96, 1.1, 1.2, 1.2, 1.3, 1.3, 1.4, 1.5,
     2.3, 3.0, 3.6, 4.8, 6.1, 7.8, 9.6, 11.0, 12.0]
)
GAIA_RESOLVED_SOURCE_BAND = "GAIA/GAIA3.G"
GAIA_RESOLVED_SOURCE_SOURCE = (
    "Brandeker & Cataldi (2019), A&A 621, A86, "
    "DOI 10.1051/0004-6361/201834321, Table 1 (99 per cent detection column) "
    "and Sect. 2.1; Gaia DR2, target G = 6-12, separations 0.4-18 arcsec"
)
GAIA_RESOLVED_SOURCE_RANGE_ARCSEC = (0.66, 12.0)


def gaia_resolved_source_contrast_curve() -> ContrastCurve:
    """The 99 per cent Gaia DR2 resolved-source contour in Gaia G [mag].

    The table gives separation at fixed contrast; this inverts it to the
    faintest contrast that is resolved at 99 per cent at each separation. The
    inversion is limited to the tabulated 99 per cent support: below 0.66
    arcsec and beyond 12 arcsec the curve places no bound, rather than
    extrapolating a contour the source does not report. The curve is a
    resolved-source census completeness, not a bound-companion detection
    probability; its use as a prior bound is recorded by the scene consumer.
    """
    separations = np.geomspace(
        GAIA_RESOLVED_SOURCE_RANGE_ARCSEC[0],
        GAIA_RESOLVED_SOURCE_RANGE_ARCSEC[1],
        240,
    )
    contrasts = np.interp(
        np.log(separations),
        np.log(GAIA_RESOLVED_SOURCE_SEPARATION_99_ARCSEC),
        GAIA_RESOLVED_SOURCE_DELTA_G,
    )
    return ContrastCurve(
        separations,
        contrasts,
        band_id=GAIA_RESOLVED_SOURCE_BAND,
        detection_model="resolved-source 99 per cent completeness contour",
        source=GAIA_RESOLVED_SOURCE_SOURCE,
    )


def tess_effective_contrast_curve(
    curve: ContrastCurve,
    passband,
    *,
    host_teff_k,
    host_radius_solar,
    companion_teff_k,
    companion_radius_solar,
) -> ContrastCurve:
    """Map one native-band contrast curve to a conservative TESS-band curve.

    The scene's unmatched companion population is compared with the curve in
    the TESS band, but the curve was measured in its own filter. For a family
    of possible companions (Teff [K], radius [Rsun]) this function computes
    each member's native and TESS delta-magnitude and returns, at every
    separation, the TESS threshold above which a draw is guaranteed to be
    native-brighter than the native limit. That is a conservative transform:
    it can retain a companion the native curve might have excluded, but it
    never rejects one the native curve would have retained. It is exact for the
    companion family supplied: every member the native curve retains is retained
    in TESS. A source outside that family is bounded by the transformed curve
    without a per-object native measurement, which is the transform's declared
    approximation; a caller that passes the estimator's full field population
    makes the envelope conservative for it too.

    The host is fixed by the scene. The passband must be the curve's declared
    native band and carry its own response/extinction table; a colour model is
    a blackbody reference, as in the existing TESS default. Returns a TESS-band
    curve with the same separations; a separation where the native curve bounds
    none of the modelled family keeps a zero TESS limit, which is no bound.
    """
    if not isinstance(curve, ContrastCurve):
        raise ValueError("effective contrast conversion requires a ContrastCurve")
    if curve.band_id and canonical_contrast_band_id(curve.band_id) != passband.response_id:
        raise ValueError("contrast curve band does not match the supplied passband")
    host_t = real_array(np.asarray(host_teff_k), "host Teff")
    host_r = real_array(np.asarray(host_radius_solar), "host radius")
    comp_t = real_array(np.asarray(companion_teff_k), "companion Teff")
    comp_r = real_array(np.asarray(companion_radius_solar), "companion radius")
    if host_t.ndim or host_r.ndim or not (host_t.size == host_r.size == 1):
        raise ValueError("contrast conversion requires one scalar host temperature and radius")
    if comp_t.ndim != 1 or comp_r.shape != comp_t.shape or comp_t.size < 2:
        raise ValueError("contrast conversion requires aligned companion temperature/radius arrays")
    if np.any(host_t <= 0) or np.any(host_r <= 0) or np.any(comp_t <= 0) or np.any(comp_r <= 0):
        raise ValueError("contrast conversion requires positive temperatures and radii")
    native_ratio = (comp_r / float(host_r)) ** 2 * band_surface_brightness_ratio(
        comp_t, float(host_t), passband
    )
    tess_ratio = (comp_r / float(host_r)) ** 2 * tess_surface_brightness_ratio(
        comp_t, float(host_t)
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        native_dm = -np.log10(native_ratio) / (-POGSON_FLUX_EXPONENT)
        tess_dm = -np.log10(tess_ratio) / (-POGSON_FLUX_EXPONENT)
    keep = np.isfinite(native_dm) & np.isfinite(tess_dm)
    native_dm, tess_dm = native_dm[keep], tess_dm[keep]
    if native_dm.size < 2:
        raise NumericalLikelihoodError("contrast conversion family has no finite member")
    order = np.argsort(tess_dm, kind="stable")
    tess_sorted = tess_dm[order]
    native_running_max = np.maximum.accumulate(native_dm[order])
    effective = np.empty(curve.contrasts.shape, dtype=float)
    for index, limit in enumerate(curve.contrasts):
        # A member is native-brighter than the limit when its native delta-mag
        # is smaller. The first TESS-faintest member at which the running
        # maximum reaches the limit is the last TESS contrast that is still
        # guaranteed to be native-brighter for every included member.
        crossing = int(np.searchsorted(native_running_max, limit, side="left"))
        if crossing == 0:
            effective[index] = 0.0
        elif crossing == native_running_max.size:
            # Every family member is native-brighter than the limit: exclude
            # the whole modelled family in TESS as the native curve does. A
            # hair past the faintest member suffices; a full magnitude would
            # extend the bound to bluer objects the native curve retained.
            effective[index] = float(tess_sorted[-1]) + 1e-6
        else:
            effective[index] = float(tess_sorted[crossing])
    return ContrastCurve(
        curve.separations,
        effective,
        band_id="TESS",
        detection_model=(
            "conservative TESS-equivalent of the native "
            + curve.detection_model
        ),
        source=(
            curve.source
            + "; TESS-equivalent transform through the retained "
            + str(getattr(passband, "response_id", "native passband"))
            + " response and a blackbody pair ratio"
        ),
    )


@dataclass(frozen=True)
class ContrastCompleteness:
    """Imaging non-detection from a raw contrast curve and measured throughput.

    Follette (2023), arXiv:2308.01354, §7.1: divide the raw flux threshold
    by recovered/injected flux. Throughput is dimensionless in [0, 1], one
    row per uniform position-angle sector from 0° to 360° and one column per
    raw curve separation [arcsec]. The calibration must match the curve's
    filter and reduction. Position angles are degrees east of north, periodic;
    with no angle supplied, the fraction of detected sectors assumes isotropy.
    Each sector uses a step at its throughput-corrected delta-mag threshold.
    No radial extrapolation or extra recovery-efficiency curve is assumed.
    """

    raw_curve: ContrastCurve
    throughput: np.ndarray
    calibration_source: str

    def __post_init__(self):
        if not isinstance(self.raw_curve, ContrastCurve) or not self.raw_curve.band_id:
            raise ValueError("contrast completeness requires a raw curve with a declared native band")
        if not isinstance(self.calibration_source, str) or not self.calibration_source.strip():
            raise ValueError("contrast completeness requires the matching calibration source")
        throughput = real_array(self.throughput, "imaging throughput").copy()
        if (throughput.ndim != 2 or throughput.shape[0] == 0
                or throughput.shape[1] != self.raw_curve.separations.size
                or np.any((throughput < 0.0) | (throughput > 1.0))):
            raise ValueError("throughput must be [azimuth sector, separation], with entries in [0, 1]")
        throughput.flags.writeable = False
        object.__setattr__(self, "throughput", throughput)

    def detection_probability(self, separation_arcsec, delta_mag, *, position_angle_deg=None):
        """Detection probability for broadcast finite draws; off-curve and zero throughput give 0."""
        query = real_array(separation_arcsec, "projected separations")
        contrast = real_array(delta_mag, "companion contrasts")
        angles = [] if position_angle_deg is None else [real_array(position_angle_deg, "position angles")]
        query, contrast, *angles = np.broadcast_arrays(query, contrast, *angles)
        limit = self.raw_curve.at(query)
        count = len(self.throughput)
        if angles:
            sector_edges = np.linspace(0.0, 360.0, count + 1)[1:-1]
            sectors = np.searchsorted(sector_edges, np.mod(angles[0], 360.0), side="right")
        else:
            sectors = None
        detected = np.zeros(query.shape, dtype=int)
        for index, row in enumerate(self.throughput):
            # A direction with no recovered flux cannot exclude any companion.
            fraction = np.interp(query, self.raw_curve.separations, row, left=0.0, right=0.0)
            with np.errstate(divide="ignore"):
                corrected_limit = limit - np.log10(fraction) / POGSON_FLUX_EXPONENT
            detected += (contrast < corrected_limit) & (True if sectors is None else sectors == index)
        return detected / (count if sectors is None else 1)


@dataclass
class ImagingConstraint:
    """A sampled source and its measured contrast limit, without an EB mask yet."""

    flux_ratio: np.ndarray
    limit_mag: np.ndarray | None
    require_fainter: bool
    completeness: ContrastCompleteness | None = field(default=None, kw_only=True)
    separation_arcsec: np.ndarray | None = field(default=None, kw_only=True)
    position_angle_deg: np.ndarray | None = field(default=None, kw_only=True)

    def apply(self, lnprior, secondary_flux_ratio=0.0, companion_is_host=False, *, secondary_to_host=False):
        """Apply only to finite-prior draws; existing -inf draws remain rejected.

        None limits (or NaN off-curve entries) mean no measured constraint.
        require_fainter keeps delta_mag>=0: an equal-brightness twin is supported.
        Inputs broadcast to a common shape; NaN/+inf priors are errors, not cuts.
        """
        require_fainter = boolean(self.require_fainter, "require_fainter")
        companion_is_host = boolean(companion_is_host, "companion_is_host")
        secondary_to_host = boolean(secondary_to_host, "secondary_to_host")
        if self.completeness is not None and (self.limit_mag is None or self.separation_arcsec is None):
            raise ValueError("contrast completeness requires a measured limit and projected separation")
        raw = [np.asarray(value) for value in (lnprior, self.flux_ratio, secondary_flux_ratio)]
        if any(value.dtype.kind not in "iuf" for value in raw):
            raise ValueError("imaging priors and fluxes must be real, not boolean or text")
        if self.limit_mag is not None:
            limit = np.asarray(self.limit_mag)
            if limit.dtype.kind not in "iuf" or np.isinf(limit).any():
                raise ValueError("imaging limits must be real finite values or NaN off-curve")
            prior, companion, secondary, limit = np.broadcast_arrays(*raw, limit)
        else:
            prior, companion, secondary = np.broadcast_arrays(*raw)
            limit = None
        prior = np.array(prior, dtype=float, copy=True)
        if np.any(np.isnan(prior) | np.isposinf(prior)):
            raise ValueError("imaging log priors must be finite or negative infinity")
        active = np.isfinite(prior)
        if limit is not None:
            active &= np.isfinite(limit) | require_fainter
        elif not require_fainter:
            return prior
        if not np.any(active):
            return prior
        if secondary_to_host:
            c = real_array(companion[active], "companion flux ratios")
            r = real_array(secondary[active], "secondary-to-host flux ratios")
            if np.any(c <= 0) or np.any(r < 0):
                raise ValueError("imaging requires positive companion and nonnegative secondary flux")
            # Log light sums retain a finite contrast without constructing c*r or c*(1+r).
            log_ratio = np.log(c) + (np.log1p(r) if companion_is_host else -np.log1p(r))
            delta_mag = log_ratio / (np.log(10.0) * POGSON_FLUX_EXPONENT)
        else:
            ratio = image_source_flux_ratio(companion[active], secondary[active], companion_is_host)
            delta_mag = flux_ratio_to_delta_mag(ratio)
        if self.completeness is not None:
            separation = np.broadcast_to(self.separation_arcsec, prior.shape)[active]
            angle = (None if self.position_angle_deg is None
                     else np.broadcast_to(self.position_angle_deg, prior.shape)[active])
            probability = self.completeness.detection_probability(separation, delta_mag, position_angle_deg=angle)
            with np.errstate(divide="ignore"):
                prior[active] += np.log1p(-probability)
            retained = np.ones(delta_mag.shape, dtype=bool)
        else:
            retained = np.ones(delta_mag.shape, dtype=bool) if limit is None else ~(delta_mag < limit[active])
        if require_fainter:
            retained &= delta_mag >= 0.0
        prior[active] = np.where(retained, prior[active], -np.inf)
        return prior


@dataclass(frozen=True)
class MeasuredContrastSet:
    """Independent measured non-detection curves, grouped by exact native band.

    Each curve is one observation's limiting contrast [delta-mag] against
    separation [arcsec].  Two curves in the same filter constrain the same
    companion independently: every curve whose measured support covers the
    separation excludes companions brighter than its own limit, so the
    surviving limit is the maximum (tightest) of those limits.  Curves in
    different filters are never merged into one envelope, because a
    non-detection in one band does not bound the contrast in another.
    ``band_id`` matching is exact; nothing is normalised or aliased.

    Outside a curve's measured support its limit is ``NaN`` and places no
    bound; that gap is not a detection and is never treated as one.  The
    imaging weight itself follows Giacalone et al. (2021), AJ 161, 24, DOI
    10.3847/1538-3881/abc6af, Section 2.4.3; the per-band grouping and
    support rule remain TREX's, not official equivalence.

    ``detection_model`` records the declared rule of each curve.  Only a
    step limit is implemented: a companion at least as faint as the limit
    survives, a brighter one is rejected.  A probabilistic detection model
    is not implemented and must not be inferred from this class or from the
    metadata it carries.
    """

    curves: tuple

    def __post_init__(self):
        curves = tuple(self.curves)
        if not curves:
            raise ValueError("measured contrast set requires at least one curve")
        for curve in curves:
            if not isinstance(curve, ContrastCurve):
                raise ValueError("measured contrast set entries must be ContrastCurve instances")
            for name in ("band_id", "detection_model", "source"):
                if not getattr(curve, name):
                    raise ValueError(
                        f"measured contrast curve must declare {name}; it cannot be inferred"
                    )
        object.__setattr__(self, "curves", curves)

    @property
    def band_ids(self) -> tuple:
        """Declared band ids in first-declaration order."""
        return tuple(dict.fromkeys(curve.band_id for curve in self.curves))

    def _band(self, band_id):
        if not isinstance(band_id, str) or not band_id.strip():
            raise ValueError("band id must be a nonempty string")
        selected = tuple(curve for curve in self.curves if curve.band_id == band_id)
        if not selected:
            raise ValueError(f"no measured contrast curve declares band {band_id!r}")
        return selected

    @staticmethod
    def _tightest(band, query):
        """Maximum limit [mag] over the band's curves covering each query [arcsec]."""
        limit = np.full(query.shape, np.nan)
        for curve in band:
            limit = np.fmax(limit, curve.at(query))
        return limit

    def at(self, band_id, separation_arcsec):
        """Tightest surviving limit [mag] in one band, NaN off every curve's support.

        Raises ValueError for an unknown band instead of borrowing another
        band's limit.
        """
        band = self._band(band_id)
        query = real_array(separation_arcsec, "projected separations")
        if np.any(query < 0):
            raise ValueError("projected separations must be nonnegative")
        return self._tightest(band, query)

    def apply(
        self,
        band_id,
        lnprior,
        flux_ratio,
        separation_arcsec,
        *,
        require_fainter=False,
        secondary_flux_ratio=0.0,
        companion_is_host=False,
    ):
        """Apply only the selected band's limits to a companion log prior.

        ``flux_ratio`` is the companion/host flux ratio, ``separation_arcsec``
        the projected separation [arcsec] and the limit is delta-mag.  A NaN
        limit (outside every curve's support in that band) means that band
        places no constraint, exactly as the legacy single-curve path; a
        detected companion is rejected with ``-inf``.  With
        ``require_fainter`` an equal-brightness twin is still allowed where
        no limit covers the separation, while a companion brighter than the
        host is not.
        """
        band = self._band(band_id)
        require_fainter = boolean(require_fainter, "require_fainter")
        companion_is_host = boolean(companion_is_host, "companion_is_host")
        prior = np.asarray(lnprior)
        query = np.asarray(separation_arcsec)
        flux = np.asarray(flux_ratio)
        if prior.dtype.kind not in "iuf" or query.dtype.kind not in "iuf":
            raise ValueError("imaging priors and separations must be real, not boolean or text")
        if flux.dtype.kind not in "iuf":
            raise ValueError("imaging priors and fluxes must be real, not boolean or text")
        if np.any(np.isnan(prior) | np.isposinf(prior)):
            raise ValueError("imaging log priors must be finite or negative infinity")
        if np.any(query < 0):
            raise ValueError("projected separations must be nonnegative")
        prior, query, flux = np.broadcast_arrays(prior, query, flux)
        limit = np.full(prior.shape, np.nan)
        active = np.isfinite(prior)
        limit[active] = self._tightest(band, query[active])
        constraint = ImagingConstraint(flux, limit, require_fainter)
        return constraint.apply(
            prior, secondary_flux_ratio=secondary_flux_ratio, companion_is_host=companion_is_host
        )


def imaging_log_prior(
    flux_ratio, separation_arcsec, contrast_separations, contrast_values, lnprior,
    *, require_fainter=False, deferred=None, completeness=None, position_angle_deg=None,
):
    """Apply imaging now, or append a constraint IN PLACE to deferred for the EB.

    Both curve arrays are required together. Alternatively, supply a
    ``ContrastCompleteness`` with its own raw curve and optional position angles
    [deg]. No curve and no fainter-source rule is a true no-op; it need not
    convert unused fluxes to magnitudes.
    """
    require_fainter = boolean(require_fainter, "require_fainter")
    if (contrast_separations is None) != (contrast_values is None):
        raise ValueError("contrast separations and values must be supplied together")
    if completeness is not None and (
        not isinstance(completeness, ContrastCompleteness) or contrast_separations is not None
    ):
        raise ValueError("use one ContrastCompleteness or the legacy curve arrays")
    if completeness is None and position_angle_deg is not None:
        raise ValueError("position angles require calibrated contrast completeness")
    prior = np.asarray(lnprior)
    if prior.dtype.kind not in "iuf":
        raise ValueError("imaging priors and separations must be real, not boolean or text")
    if np.any(np.isnan(prior) | np.isposinf(prior)):
        raise ValueError("imaging log priors must be finite or negative infinity")
    query = None
    if contrast_separations is None and completeness is None:
        limit = None
    else:
        curve = (completeness.raw_curve if completeness is not None
                 else ContrastCurve(contrast_separations, contrast_values))
        query = np.asarray(separation_arcsec)
        if query.dtype.kind not in "iuf":
            raise ValueError("imaging priors and separations must be real, not boolean or text")
        angles = [] if position_angle_deg is None else [np.asarray(position_angle_deg)]
        prior, query, flux_ratio, *angles = np.broadcast_arrays(prior, query, np.asarray(flux_ratio), *angles)
        position_angle_deg = angles[0] if angles else None
        limit = np.full(prior.shape, np.nan)
        active = np.isfinite(prior)
        limit[active] = curve.at(query[active])
    constraint = ImagingConstraint(
        flux_ratio, limit, require_fainter,
        completeness=completeness, separation_arcsec=query, position_angle_deg=position_angle_deg,
    )
    if deferred is not None:
        if not isinstance(deferred, list):
            raise ValueError("deferred imaging constraints must be a list")
        if limit is not None or require_fainter:
            deferred.append(constraint)
        return lnprior
    return constraint.apply(lnprior)


def binary_imaging_log_prior(lnprior, constraints, secondary_flux_ratio, companion_is_host, *, secondary_to_host=False):
    """Use the actual drawn secondary; never resample or change its prior/proposal."""
    companion_is_host = boolean(companion_is_host, "companion_is_host")
    for constraint in constraints:
        lnprior = constraint.apply(lnprior, secondary_flux_ratio=secondary_flux_ratio,
                                   companion_is_host=companion_is_host, secondary_to_host=secondary_to_host)
    return lnprior


def contrast_limit_at_separation(
    separation_arcsec: np.ndarray,
    separations: np.ndarray,
    contrasts: np.ndarray,
) -> np.ndarray:
    """Return the faintest detectable delta-mag at each projected separation.

    This reads the contrast curve in its measured direction -- separation in,
    limiting contrast out -- so no draw has to be extrapolated past the
    tabulated contrast range.  Separations outside the curve's own coverage
    return ``nan``: inside its inner working angle and outside its outer edge
    the imaging places no constraint, which the caller must handle explicitly
    rather than treating as a detection.

    Args:
        separation_arcsec: Finite nonnegative projected separations [arcsec], scalar or array.
        separations: Contrast-curve separations [arcsec], shape (M,).
        contrasts: Contrast-curve limiting contrasts [delta_mag], shape (M,).

    Returns:
        Limiting delta-mag at each separation, shape (N,), ``nan`` off-curve.
    """
    return ContrastCurve(separations, contrasts).at(separation_arcsec)
