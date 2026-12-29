"""Shared fail-closed scene field and Gaia FLAME applicability rules."""

import math

from .photometry import (
    GAIA_ONBOARD_DETECTION_FAINT_G_MAG,
    GAIA_RP_TESS_OFFSET_95_PERCENT,
    GAIA_RP_TESS_RELATION,
    STASSUN_2019_EQ1_DOMAIN_MAX_G_MINUS_T,
    STASSUN_2019_EQ1_DOMAIN_MIN_G_MINUS_T,
    STASSUN_2019_RELATION_ACCURACY_MAG,
    gaia_tess_conditioning,
)
from .mist import mist_g_distribution, mist_g_observables, read_mist_grid
from trex.populations.background import trilegal_host_measure
from trex.acquisition.catalog_host_values import (
    select_neighbor_properties,
    unavailable_neighbor_properties,
    GAIA_DR3_FLAME_METHOD as GAIA_DR3_FLAME_METHOD,
    STARHORSE_EDR3_METHOD as STARHORSE_EDR3_METHOD,
    GAIA_DR3_GSPPHOT_MAIN_SEQUENCE_METHOD as GAIA_DR3_GSPPHOT_MAIN_SEQUENCE_METHOD,
    FLAME_RECOMMENDED_FLAG_SECOND_CHARACTER as FLAME_RECOMMENDED_FLAG_SECOND_CHARACTER,
    FLAME_GIANT_FLAG_FIRST_CHARACTER as FLAME_GIANT_FLAG_FIRST_CHARACTER,
    FLAME_MODEL_MASS_SOLAR_MIN as FLAME_MODEL_MASS_SOLAR_MIN,
    FLAME_MODEL_MASS_SOLAR_MAX as FLAME_MODEL_MASS_SOLAR_MAX,
    FLAME_GIANT_MASS_SOLAR_MIN as FLAME_GIANT_MASS_SOLAR_MIN,
    FLAME_GIANT_MASS_SOLAR_MAX as FLAME_GIANT_MASS_SOLAR_MAX,
    FLAME_GIANT_AGE_GYR_MIN as FLAME_GIANT_AGE_GYR_MIN,
    SceneBuildError as SceneBuildError,
    finite_number as finite_number,
    tic_neighbor_values as tic_neighbor_values,
)

RESIDUAL_TESS_MAG_BRIGHT_KEY = "residual_tess_mag_bright_95"


def _residual_detection_host_measure(neighbor, population_loader, minimum_effective_rows, magnitude_limit=None):
    """TRILEGAL host measure [mass, radius, Teff] for a Gaia source with neither G nor G_RP and no TIC row.

    ``residual_tess_mag_bright_95`` [mag] is the target TESS magnitude minus
    2.5 log10 of the TPF residual fit's marginal 95% upper total flux relative
    to the target: the brightest T the pixels allow. The faint end is Gaia's
    on-board detection limit G ~ 21 mapped to the faintest T of Stassun et al.
    (2019) Eq. (1) over TICv8's colour domain. Every TRILEGAL row inside the
    interval is admitted, smoothed by the relation's 0.1 mag accuracy; no
    colour or spectral type is preferred.
    """
    bright = float(neighbor[RESIDUAL_TESS_MAG_BRIGHT_KEY])
    faint = GAIA_ONBOARD_DETECTION_FAINT_G_MAG - STASSUN_2019_EQ1_DOMAIN_MIN_G_MINUS_T
    if not math.isfinite(bright) or bright >= faint:
        raise ValueError(
            "residual-fit bright TESS bound {0!r} leaves no interval below the Gaia detection "
            "limit T = {1:.3f}".format(bright, faint))
    distribution = trilegal_host_measure(
        population_loader(), 0.5 * (bright + faint), STASSUN_2019_RELATION_ACCURACY_MAG,
        tess_mag_interval=(bright, faint), minimum_effective_rows=minimum_effective_rows,
        magnitude_limit=magnitude_limit)
    distribution["method"] += (
        " inside the interval from the TPF residual fit's marginal 95% upper TESS flux to Gaia's"
        " on-board detection limit (Riello et al. 2021, Sect. 'Sources with poor SSCs')")
    distribution["limitations"] += (
        " The Gaia row has neither G nor G_RP nor TIC photometry, so no colour is known and the interval"
        " admits dwarfs and giants alike. The faint end assumes the source is a real star seen by"
        " Gaia at about its TESS-epoch brightness; a spurious Gaia source or one that varied"
        " strongly between the Gaia and TESS epochs is not modelled.")
    return distribution


def gaia_trilegal_host_measure(neighbor, population_loader, *, minimum_effective_rows=0.0, tic_entry=None,
                               magnitude_limit=None):
    """Reconstruct a resolved host measure from its retained photometry and field.

    ``minimum_effective_rows`` is passed to :func:`trilegal_host_measure`; the
    default keeps the historical behaviour for callers without a realization
    policy. ``tic_entry`` supplies the TIC v8 photometry when the archival Gaia
    row has no measured G, so a host the reduced archival backend left G-less
    can still be conditioned. A G-less host with measured G_RP is conditioned
    over the measured G_RP offset interval; a direct TIC v8 TESS magnitude
    still takes precedence. A host with none of these photometries is
    conditioned on its TPF residual-fit interval when the caller supplies
    ``residual_tess_mag_bright_95``; otherwise the refusal propagates.
    """
    try:
        tmag, error, inputs = gaia_tess_conditioning(neighbor, tic_entry)
    except ValueError:
        if neighbor.get(RESIDUAL_TESS_MAG_BRIGHT_KEY) is None:
            raise
        return _residual_detection_host_measure(
            neighbor, population_loader, minimum_effective_rows, magnitude_limit=magnitude_limit)
    if inputs["relation"] == "stassun2019-eq2-no-valid-color":
        # Eq. (2)'s 0.6 mag centre-and-width prefers a solar colour and suppresses red rows; Stassun
        # Sect. 2.3.1 excludes the reddest M dwarfs from it. Admit every T that Eq. (1) gives over
        # TICv8's colour domain instead, smoothed by the measured G error. The 0.6 mag
        # stays in the conditioning record as a scenario width; it is not a Gaussian or a prior
        # width here, and the interval is a relation-domain bound rather than a confidence interval.
        g = inputs["g_mag"]
        interval = (g - STASSUN_2019_EQ1_DOMAIN_MAX_G_MINUS_T, g - STASSUN_2019_EQ1_DOMAIN_MIN_G_MINUS_T)
        distribution = trilegal_host_measure(
            population_loader(), tmag, inputs["g_error"], tess_mag_interval=interval,
            minimum_effective_rows=minimum_effective_rows, magnitude_limit=magnitude_limit)
    elif inputs["relation"] == GAIA_RP_TESS_RELATION:
        # Measured T - G_RP 95% coverage interval, smoothed by the unclipped G_RP measurement error.
        rp = inputs["rp_mag"]
        interval = (rp + GAIA_RP_TESS_OFFSET_95_PERCENT[0], rp + GAIA_RP_TESS_OFFSET_95_PERCENT[1])
        distribution = trilegal_host_measure(
            population_loader(), tmag, inputs["rp_error"], tess_mag_interval=interval,
            minimum_effective_rows=minimum_effective_rows, magnitude_limit=magnitude_limit)
    else:
        distribution = trilegal_host_measure(
            population_loader(), tmag, error, minimum_effective_rows=minimum_effective_rows,
            magnitude_limit=magnitude_limit)
    photometry_source = inputs.pop("photometry_source", "gaia-dr3")
    if inputs.get("relation") in (
        "stassun2019-eq1", "stassun2019-eq1-tic-extrapolated", "stassun2019-eq2-no-valid-color"
    ) and "g_mag" in inputs:
        # The manifest schema admits only the Stassun relation inputs here; a
        # TIC TESS magnitude with no G is named in the method text instead.
        distribution["conditioning"]["gaia_photometry"] = inputs
    if photometry_source == "tic-v8-gaia-dr2-g":
        distribution["method"] += (
            " inferred from the TIC v8 Gaia DR2 G (Stassun et al. 2019, Sect. 2.3.1)")
        distribution["limitations"] += (
            " The archival Gaia row has no measured G, so TIC v8's DR2 G is used; the DR2-to-DR3 "
            "passband change is assumed negligible at the relation's ~0.1 mag systematic level.")
    elif photometry_source == "tic-v8-tess-magnitude":
        distribution["method"] += (
            " inferred from the TIC v8 TESS magnitude (Stassun et al. 2019, Sect. 2.3.1)")
        distribution["limitations"] += (
            " The archival Gaia row has no measured G, so the catalog TESS magnitude and its error "
            "are used; no colour is available and the dwarf/giant degeneracy stays broad.")
    elif inputs.get("relation") == GAIA_RP_TESS_RELATION:
        distribution["method"] += (
            " inferred from Gaia DR3 G_RP through the empirical TESS-minus-G_RP offset"
            " calibrated against Stassun et al. (2019) Eq. (1)")
        distribution["limitations"] += (
            " The archival Gaia row has no measured G, so G_RP is used with T - G_RP = 0.069 mag;"
            " 95% of 40,000 random Gaia DR3 stars with G_RP < 17.5 lie in 0.042-0.171 mag"
            " (ESA Gaia archive, 2026-12-21). The host TESS magnitude is conditioned over that"
            " measured interval smoothed by the measured G_RP uncertainty; the interval is not a"
            " Gaussian sigma and fainter G_RP values extrapolate the calibration.")
    else:
        distribution["method"] += " inferred from Gaia photometry (Stassun et al. 2019, §2.3.1)"
        distribution["limitations"] += (
            " Uses observed DR3 colors without dereddening, assumes independent band errors, "
            "and the formal relation scatter does not cover all passband or reddening systematics."
        )
    return distribution


def resolve_neighbor_properties(neighbor, source_id, tic_record=None, gaia_record=None,
                                minimum_capable_fraction=None, *, missing_tic_guidance="no current TIC neighbour record",
                                mist_loader=None, population_loader=None, minimum_photometric_rows=0.0,
                                feh_prior=None, trilegal_magnitude_limit=None):
    """Use catalog physics, then MIST or a Gaia-photometry-conditioned field.

    A well-measured parallax (the MIST route's own domain) goes before SHBoost,
    whose independent mass and log g errors admit stars the parallax excludes;
    SHBoost is used when that route refuses. ``feh_prior`` is the MIST route's
    Gaussian [Fe/H] prior ``(mean, sigma)`` [dex].

    Plain inputs only: ``mist_loader`` is a zero-argument callable returning
    ``(archive, receipt, extinction_max)`` or ``(archive, receipt,
    extinction_max, quality_extra)`` for a retained official MIST release,
    where ``receipt`` carries ``url``/``retrieved_utc`` and ``quality_extra``
    carries caller artifact bindings (e.g. a workspace grid/extinction
    artifact record). The caller owns artifact currency; a loader or MIST
    refusal becomes a recorded evaluation, never a silent default.
    """
    from .host_distributions import distribution_values

    selected, unresolved_reason, evaluations = select_neighbor_properties(
        neighbor, source_id, tic_record, gaia_record, minimum_capable_fraction,
        missing_tic_guidance=missing_tic_guidance)
    resolved = selected is not None and selected["stellar_parameter_source"] != "unavailable"
    if resolved and selected["stellar_parameter_source"] != "shboost-xp-marginals":
        if evaluations:
            selected["stellar_parameter_evaluations"] = evaluations
        return selected
    mist_refusal = None
    if mist_loader is not None:
        try:
            g, gerr, parallax, perr, _ = mist_g_observables(neighbor)
            loaded = mist_loader()
            archive, receipt, extinction = loaded[:3]
            quality_extra = loaded[3] if len(loaded) > 3 else {}
            distribution = mist_g_distribution(neighbor, read_mist_grid(archive), extinction,
                                               **({"feh_prior": feh_prior} if feh_prior is not None else {}))
        except (ValueError, KeyError) as exc:
            mist_refusal = str(exc)
            evaluations.append({"source": "mist-g-parallax", "status": "refused", "reason": mist_refusal})
        else:
            provenance = {
                "source": "mist-g-parallax", "table": archive.name,
                "method": distribution["method"], "retrieval_url": receipt["url"],
                "retrieved_utc": receipt["retrieved_utc"],
                "backend": "official-MIST-release",
                "quality": {"parallax_snr": parallax / perr, "g_mag": g, "g_error": gerr,
                            "parallax_mas": neighbor["parallax_mas"], "parallax_error_mas": perr,
                            "field_av_infinity_mag": extinction,
                             **dict(quality_extra)},
                "domain_checks": ["parallax S/N >= 20; low-extinction field; finite released grid"],
                "limitations": distribution["limitations"],
            }
            properties = distribution_values(distribution, provenance)
            properties["stellar_parameter_evaluations"] = [
                *evaluations, {"source": "mist-g-parallax", "status": "accepted",
                               "reason": "retained G/parallax inputs and released grid passed domain checks"}]
            return properties
    if resolved:
        if evaluations:
            selected["stellar_parameter_evaluations"] = evaluations
        return selected
    properties = selected if selected is not None else unavailable_neighbor_properties(unresolved_reason)
    if mist_refusal is not None:
        properties["stellar_parameter_unavailable_reason"] += f"; MIST: {mist_refusal}"
    if population_loader is not None:
        tic_entry = None
        if isinstance(tic_record, dict):
            candidate_entry = (tic_record.get("neighbors") or {}).get(source_id)
            if isinstance(candidate_entry, dict):
                tic_entry = candidate_entry
        try:
            properties["stellar_parameter_distribution"] = gaia_trilegal_host_measure(
                neighbor, population_loader, minimum_effective_rows=minimum_photometric_rows,
                tic_entry=tic_entry, magnitude_limit=trilegal_magnitude_limit)
        except ValueError as exc:
            properties["stellar_parameter_unavailable_reason"] += f"; TRILEGAL: {exc}"
            evaluations.append({"source": "trilegal-gaia-photometry", "status": "refused", "reason": str(exc)})
        else:
            evaluations.append({"source": "trilegal-gaia-photometry", "status": "accepted",
                                "reason": "retained Gaia photometry and uncut TRILEGAL field support the host measure"})
    if evaluations:
        properties["stellar_parameter_evaluations"] = evaluations
    return properties
