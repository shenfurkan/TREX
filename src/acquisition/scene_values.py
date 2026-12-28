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

GAIA_DR3_FLAME_METHOD = "gaia-dr3-flame"
STARHORSE_EDR3_METHOD = "starhorse-edr3"
GAIA_DR3_GSPPHOT_MAIN_SEQUENCE_METHOD = "gaia-dr3-gspphot-teff-main-sequence-relation"
FLAME_RECOMMENDED_FLAG_SECOND_CHARACTER = "0"
FLAME_GIANT_FLAG_FIRST_CHARACTER = "1"
FLAME_MODEL_MASS_SOLAR_MIN = 0.5
FLAME_MODEL_MASS_SOLAR_MAX = 10.0
FLAME_GIANT_MASS_SOLAR_MIN = 1.0
FLAME_GIANT_MASS_SOLAR_MAX = 2.0
FLAME_GIANT_AGE_GYR_MIN = 1.0
# Below this GSP-Phot log g [cgs] a star is evolved and the main-sequence
# mass-Teff relation does not apply.
MAIN_SEQUENCE_MIN_LOGG_CGS = 3.5
GSPPHOT_MAIN_SEQUENCE_LIMITATION = (
    "Assumes a main-sequence star; GSP-Phot temperatures carry the systematics documented by Andrae et al. (2023).")
FLAME_GIANT_DWARF_REFUSAL = (
    "FLAME flags classify this source as a giant; a temperature-only dwarf replacement is not supported")
GSPPHOT_MISSING_LOGG_AFTER_FLAME_REFUSAL = (
    "rejected FLAME values leave the evolutionary state unresolved and the retained GSP-Phot log g is "
    "missing, so a temperature-only dwarf replacement is not supported")


class SceneBuildError(RuntimeError):
    """Retained evidence cannot produce a scientifically supported scene."""


def finite_number(value, name, *, positive=False):
    """``value`` as a finite (optionally positive) float; ``SceneBuildError`` naming ``name`` otherwise."""
    if isinstance(value, bool):
        raise SceneBuildError("{0} must be a finite number".format(name))
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise SceneBuildError("{0} must be a finite number".format(name)) from exc
    if not math.isfinite(number) or (positive and number <= 0.0):
        qualifier = "positive finite" if positive else "finite"
        raise SceneBuildError("{0} must be a {1} number".format(name, qualifier))
    return number


def _real(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value))


def uncertainty_envelope(mass_solar, radius_solar, mass_lower, mass_upper, radius_lower, radius_upper):
    """Retain asymmetric 16-84 distances, not a marginalized error bar.

    A quantity gets ``*_err_lower``/``*_err_upper`` only when its value and both
    bounds are finite numbers with 0 < lower <= value <= upper.
    """
    fields = {}
    for name, value, lower, upper in (("mass_solar", mass_solar, mass_lower, mass_upper),
                                      ("radius_solar", radius_solar, radius_lower, radius_upper)):
        if all(_real(item) for item in (value, lower, upper)) and 0.0 < lower <= value <= upper:
            fields[f"{name}_err_lower"] = value - lower
            fields[f"{name}_err_upper"] = upper - value
    return fields


def _gspphot_main_sequence(teff_k, logg_cgs):
    """GSP-Phot Teff on the main-sequence relation: ``(properties, None)`` or ``(None, reason)``.

    Shared by the archival and supplemental stages so both refuse an evolved
    log g the same way.
    """
    import numpy as np
    from trex.stellar.stellar_relations import (
        main_sequence_mass_from_teff, stellar_radii_in_domain, STELLAR_RELATIONS_CALIBRATION_STATUS,
    )

    if _real(logg_cgs) and logg_cgs < MAIN_SEQUENCE_MIN_LOGG_CGS:
        return None, "GSP-Phot log g {0:.2f} is evolved; the main-sequence relation does not apply".format(logg_cgs)
    try:
        teff_k = finite_number(teff_k, "neighbor teff_gspphot_k", positive=True)
        mass_solar = main_sequence_mass_from_teff(teff_k)
        radius_solar = float(stellar_radii_in_domain(np.array([mass_solar]))[0])
    except (SceneBuildError, ValueError) as exc:
        return None, "temperature cannot be placed on the main-sequence relation: {0}".format(exc)
    return {"mass_solar": mass_solar, "radius_solar": radius_solar,
            "stellar_parameter_source": GAIA_DR3_GSPPHOT_MAIN_SEQUENCE_METHOD, "teff_gspphot_k": teff_k,
            "stellar_parameter_limitations": GSPPHOT_MAIN_SEQUENCE_LIMITATION,
            "stellar_relations_calibration_status": STELLAR_RELATIONS_CALIBRATION_STATUS}, None


def _flame_classified_giant(flags_flame):
    """Whether FLAME's first flag character marks a giant.

    Gaia DR3 documentation release 1.3, Sec. 20.2.1, ``flags_flame``:
    A=1 marks a giant; A=2 means unavailable mass/age.
    A giant classification is evolutionary evidence that a temperature-only
    main-sequence substitution would contradict, whether or not a usable FLAME
    mass and radius were retained.
    """
    return isinstance(flags_flame, str) and flags_flame[:1] == FLAME_GIANT_FLAG_FIRST_CHARACTER


def flame_record_values(ap_record):
    """Project a retained Gaia AP entry to the FLAME applicability inputs."""
    return {"mass_flame": ap_record.get("mass_flame_solar"),
             "radius_flame": ap_record.get("radius_flame_solar"),
             **{key: ap_record.get(key) for key in ("mass_flame_lower_solar", "mass_flame_upper_solar",
                                                  "radius_flame_lower_solar", "radius_flame_upper_solar")},
            "flags_flame": ap_record.get("flags_flame"),
            "evolstage_flame": ap_record.get("evolstage_flame"),
            "age_flame_gyr": ap_record.get("age_flame_gyr")}


def starhorse_neighbor_values(starhorse, gaia_record, source_id):
    """Retain StarHorse medians, asymmetric envelope and source-specific limitations."""
    mass = float(starhorse["mass_solar"])
    radius = float(starhorse["radius_solar"])
    query = gaia_record["queries"]["starhorse"]
    provenance = {
        "source": STARHORSE_EDR3_METHOD, "table": query.get("table"),
        "method": (
            "StarHorse EDR3 Bayesian isochrone fit to Gaia EDR3 astrometry and photometry; "
            "radius from R/Rsun = sqrt((M/Msun) * g_sun / 10**logg), a unit conversion of the "
            "posterior medians, not a second stellar model"
        ),
        "retrieval_url": query.get("uri"), "retrieved_utc": gaia_record.get("retrieved_utc"),
        "backend": query.get("backend"),
        "quality": {"astrometric_fidelity": starhorse.get("astrometric_fidelity"),
                    "sh_outflag": starhorse.get("sh_outflag"), "sh_photoflag": starhorse.get("sh_photoflag"),
                    "logg_cgs": starhorse.get("logg_cgs"), "distance_kpc": starhorse.get("distance_kpc"),
                    "av_mag": starhorse.get("av_mag")},
        "domain_checks": [
            "astrometric fidelity > 0.5 (Rybizki et al. 2022; Anders et al. 2022, Sec. 3.2)",
            "sh_outflag digits 1, 2 and 4 are 0; a set third digit was checked against the paper's mass and log g half-range thresholds",
            "finite mass, log g and photometric-input flags",
        ],
        "limitations": (
            "StarHorse posterior medians; the 16-84 envelope is retained but the evidence "
            "calculation keeps host mass and radius fixed. Photometric inputs: {0}."
        ).format(starhorse.get("sh_photoflag")),
    }
    if str(starhorse.get("sh_photoflag")) == "G":
        provenance["limitations"] += " Only Gaia G contributed, so the mass is prior-informed rather than colour-constrained."
    logg = starhorse.get("logg_cgs")
    if logg is not None and logg < 3.5:
        provenance["limitations"] += (
            " The retained host atmosphere/LDC path uses the main-sequence mass-Teff relation; "
            "log g {0:.2f} is evolved, so that relation is outside its intended domain and the "
            "host scenarios carry this stated model limitation.".format(logg)
        )
    return {
        "mass_solar": mass, "radius_solar": radius, "stellar_parameter_source": STARHORSE_EDR3_METHOD,
        "stellar_parameter_provenance": provenance, "stellar_parameter_limitations": provenance["limitations"],
        **uncertainty_envelope(mass, radius, starhorse.get("mass_lower_solar"), starhorse.get("mass_upper_solar"),
                               starhorse.get("radius_lower_solar"), starhorse.get("radius_upper_solar")),
    }


def supplemental_neighbor_properties(gaia_record, source_id, *, neighbor_flags_flame=None, flame_refused=False):
    """Evaluate supplemental FLAME, StarHorse and GSP-Phot in that order.

    ``gaia_record`` is the retained host-table record (``neighbors`` entries with
    Gaia DR3 AP, StarHorse and SHBoost values). Returns ``(properties, evaluations)``
    with ``properties`` None when every source is unavailable or refused;
    each evaluation records a source's status and reason. ``neighbor_flags_flame``
    and ``flame_refused`` carry the archival stage's FLAME context so both stages
    apply the same rule: a FLAME-classified giant, or a refused FLAME value
    without a retained GSP-Phot log g, blocks the temperature-only main-sequence
    substitution; otherwise GSP-Phot is evaluated on its own domain checks.
    """
    from .host_distributions import starhorse_domain_refusal

    evaluations = []
    entry = gaia_record["neighbors"].get(source_id) if isinstance(gaia_record, dict) else None
    if not isinstance(entry, dict):
        return None, [{"source": "gaia-neighbor-parameters", "status": "unavailable",
                       "reason": "no retained Gaia/StarHorse entry for this neighbour"}]
    ap_record = entry.get("gaia_dr3_astrophysical_parameters")
    if isinstance(ap_record, dict) and (
        ap_record.get("mass_flame_solar") is not None or ap_record.get("radius_flame_solar") is not None
    ):
        try:
            properties = flame_neighbor_properties(flame_record_values(ap_record), source_id)
        except SceneBuildError as exc:
            evaluations.append({"source": GAIA_DR3_FLAME_METHOD, "status": "refused", "reason": str(exc)})
        else:
            query = gaia_record["queries"]["astrophysical_parameters"]
            provenance = {
                "source": GAIA_DR3_FLAME_METHOD, "table": query.get("table"),
                "method": "FLAME mass and radius from GSP-Phot temperature and luminosity with the Gaia DR3 stellar models",
                "retrieval_url": query.get("uri"), "retrieved_utc": gaia_record.get("retrieved_utc"),
                "backend": query.get("backend"),
                "quality": {"flags_flame": properties.get("flame_flags"),
                            "evolstage_flame": properties.get("flame_evolutionary_stage")},
                "domain_checks": ["flags_flame second character '0' (recommended quality subset)",
                                  "mass within the documented 0.5-10 Msun FLAME model domain",
                                  "giant branch satisfies its 1-2 Msun and age > 1 Gyr constraint"],
                "limitations": "Gaia DR3 FLAME model values; host mass and radius stay fixed scenario inputs.",
            }
            properties.update({"stellar_parameter_provenance": provenance,
                               "stellar_parameter_limitations": provenance["limitations"],
                               **uncertainty_envelope(
                                   properties["mass_solar"], properties["radius_solar"],
                                   ap_record.get("mass_flame_lower_solar"), ap_record.get("mass_flame_upper_solar"),
                                   ap_record.get("radius_flame_lower_solar"), ap_record.get("radius_flame_upper_solar"))})
            evaluations.append({"source": GAIA_DR3_FLAME_METHOD, "status": "accepted", "reason": "inside its documented domain"})
            return properties, evaluations
    else:
        evaluations.append({"source": GAIA_DR3_FLAME_METHOD, "status": "unavailable",
                            "reason": "no FLAME mass or radius in the retained Gaia DR3 table"})
    starhorse = entry.get("starhorse_edr3")
    if isinstance(starhorse, dict):
        refusal = starhorse_domain_refusal(starhorse)
        if refusal is not None:
            evaluations.append({"source": "starhorse-edr3", "status": "refused", "reason": refusal})
        else:
            evaluations.append({"source": "starhorse-edr3", "status": "accepted",
                                "reason": "fidelity and output-flag domain checks passed"})
            return starhorse_neighbor_values(starhorse, gaia_record, source_id), evaluations
    else:
        evaluations.append({"source": "starhorse-edr3", "status": "unavailable",
                             "reason": "no StarHorse EDR3 row for this Gaia source"})
    flame_refused = flame_refused or any(
        item["source"] == GAIA_DR3_FLAME_METHOD and item["status"] == "refused" for item in evaluations)
    giant = (_flame_classified_giant(neighbor_flags_flame)
             or _flame_classified_giant(ap_record.get("flags_flame") if isinstance(ap_record, dict) else None))
    if giant:
        evaluations.append({"source": GAIA_DR3_GSPPHOT_MAIN_SEQUENCE_METHOD, "status": "refused",
                            "reason": FLAME_GIANT_DWARF_REFUSAL})
        return None, evaluations
    teff_k = ap_record.get("teff_gspphot_k") if isinstance(ap_record, dict) else None
    logg = ap_record.get("logg_gspphot_cgs") if isinstance(ap_record, dict) else None
    if teff_k is None:
        evaluations.append({"source": GAIA_DR3_GSPPHOT_MAIN_SEQUENCE_METHOD, "status": "unavailable",
                            "reason": "no GSP-Phot temperature in the retained Gaia DR3 table"})
        return None, evaluations
    if flame_refused and not _real(logg):
        evaluations.append({"source": GAIA_DR3_GSPPHOT_MAIN_SEQUENCE_METHOD, "status": "refused",
                            "reason": GSPPHOT_MISSING_LOGG_AFTER_FLAME_REFUSAL})
        return None, evaluations
    properties, refusal = _gspphot_main_sequence(teff_k, logg)
    if properties is None:
        evaluations.append({"source": GAIA_DR3_GSPPHOT_MAIN_SEQUENCE_METHOD, "status": "refused", "reason": refusal})
        return None, evaluations
    evaluations.append({"source": GAIA_DR3_GSPPHOT_MAIN_SEQUENCE_METHOD, "status": "accepted",
                        "reason": "GSP-Phot temperature inside the retained relation domain"})
    return properties, evaluations


def flame_neighbor_properties(neighbor, source_id):
    """Admit Gaia DR3 FLAME mass/radius only within the documented model domain.

    Mass and radius are solar units; giant ages are Gyr. Gaia DR3 FLAME quality
    and applicability follow Creevey et al. (2023), A&A 674 A26.
    """
    mass_solar = finite_number(neighbor.get("mass_flame"), "neighbor mass_flame", positive=True)
    radius_solar = finite_number(neighbor.get("radius_flame"), "neighbor radius_flame", positive=True)
    flags = neighbor.get("flags_flame")
    if not isinstance(flags, str) or len(flags) < 2:
        raise SceneBuildError("neighbor {0} lacks Gaia DR3 FLAME quality flags".format(source_id))
    if flags[1] != FLAME_RECOMMENDED_FLAG_SECOND_CHARACTER:
        raise SceneBuildError("neighbor {0} Gaia DR3 FLAME flag {1!r} is outside the recommended quality subset".format(source_id, flags))
    if not FLAME_MODEL_MASS_SOLAR_MIN <= mass_solar <= FLAME_MODEL_MASS_SOLAR_MAX:
        raise SceneBuildError("neighbor {0} Gaia DR3 FLAME mass is outside its documented model domain".format(source_id))
    age_gyr = None
    if flags[0] == FLAME_GIANT_FLAG_FIRST_CHARACTER:
        age_gyr = finite_number(neighbor.get("age_flame_gyr"), "neighbor age_flame_gyr", positive=True)
        if not (FLAME_GIANT_MASS_SOLAR_MIN <= mass_solar <= FLAME_GIANT_MASS_SOLAR_MAX and age_gyr > FLAME_GIANT_AGE_GYR_MIN):
            raise SceneBuildError("neighbor {0} Gaia DR3 FLAME giant does not meet its documented mass and age applicability constraint".format(source_id))
    # Gaia DR3 flags_flame first digit marks giants (1) and missing mass/age (2); the
    # documentation gives no null condition for evolstage_flame, so it is recorded, not required.
    evolutionary_stage = neighbor.get("evolstage_flame")
    if isinstance(evolutionary_stage, bool) or not isinstance(evolutionary_stage, int):
        evolutionary_stage = None
    return {"mass_solar": mass_solar, "radius_solar": radius_solar,
             "stellar_parameter_source": GAIA_DR3_FLAME_METHOD, "flame_flags": flags,
             "flame_evolutionary_stage": evolutionary_stage, "flame_age_gyr": age_gyr,
             **uncertainty_envelope(
                 mass_solar, radius_solar, neighbor.get("mass_flame_lower_solar"),
                 neighbor.get("mass_flame_upper_solar"), neighbor.get("radius_flame_lower_solar"),
                 neighbor.get("radius_flame_upper_solar"))}


def tic_neighbor_values(tic_record, source_id):
    """Admit retained TIC v8 mass/radius only within the stellar-relation domain."""
    import numpy as np
    from trex.stellar.stellar_relations import validate_stellar_masses
    from .tic import TIC_NEIGHBOR_METHOD

    if tic_record is None:
        return None
    entry = tic_record["neighbors"].get(source_id)
    if not isinstance(entry, dict) or entry.get("status") != "available":
        return None
    try:
        mass_solar = finite_number(entry.get("mass_solar"), "neighbor TIC mass", positive=True)
        radius_solar = finite_number(entry.get("radius_solar"), "neighbor TIC radius", positive=True)
        validate_stellar_masses(np.array([mass_solar]))
    except (SceneBuildError, ValueError):
        return None
    return {
        "mass_solar": mass_solar, "radius_solar": radius_solar,
        "stellar_parameter_source": TIC_NEIGHBOR_METHOD, "tic_id": str(entry.get("tic_id")),
        "stellar_parameter_limitations": (
            "TIC v8 catalog mass and radius as used by the reference TRICERATOPS "
            "for nearby stars; {0}".format(tic_record.get("cross_identification_limitation", ""))
        ),
    }


def unavailable_neighbor_properties(reason):
    """Preserve a resolved source whose stellar parameters remain unavailable."""
    return {"mass_solar": None, "radius_solar": None, "stellar_parameter_source": "unavailable",
            "stellar_parameter_unavailable_reason": reason}


def tic_neighbor_refusal(tic_record, source_id, gaia_reason, *, missing_tic_guidance="no current TIC neighbour record"):
    """Retain why no TIC v8 mass/radius applies to a resolved source."""
    if tic_record is None:
        return unavailable_neighbor_properties("{0}; {1}".format(gaia_reason, missing_tic_guidance))
    entry = tic_record["neighbors"].get(source_id)
    if not isinstance(entry, dict):
        return unavailable_neighbor_properties("{0}; the TIC neighbour record does not cover this source".format(gaia_reason))
    if entry.get("status") != "available":
        return unavailable_neighbor_properties("{0}; TIC: {1}".format(gaia_reason, entry.get("reason", "unavailable")))
    return unavailable_neighbor_properties("{0}; TIC mass/radius cannot be used".format(gaia_reason))


def _initial_neighbor_selection(neighbor, source_id, tic_record, *, missing_tic_guidance):
    """FLAME -> TIC -> GSP-Phot with each refusal retained as an evaluation.

    A refused FLAME value does not reject an independently applicable TIC v8
    mass/radius or a GSP-Phot temperature that carries finite main-sequence
    log-g evidence. FLAME's first flag character still marks a giant, and a
    refused FLAME solution without a retained GSP-Phot log g leaves the
    evolutionary state unresolved; neither is replaced by a temperature-only
    dwarf relation.
    """
    evaluations = []
    flame_reason = None
    if neighbor.get("mass_flame") is not None or neighbor.get("radius_flame") is not None:
        try:
            return flame_neighbor_properties(neighbor, source_id), None, evaluations
        except SceneBuildError as exc:
            flame_reason = "Gaia DR3 FLAME values are outside their documented applicability: {0}".format(exc)
            evaluations.append({"source": GAIA_DR3_FLAME_METHOD,
                                "status": "refused", "reason": flame_reason})
    tic_values = tic_neighbor_values(tic_record, source_id)
    if tic_values is not None:
        return tic_values, None, evaluations
    if _flame_classified_giant(neighbor.get("flags_flame")):
        reason = FLAME_GIANT_DWARF_REFUSAL
        if flame_reason is not None:
            reason = "{0}; {1}".format(flame_reason, reason)
        return None, reason, evaluations
    teff_k = neighbor.get("teff_gspphot_k")
    if teff_k is None:
        gaia_reason = flame_reason or "neighbor has neither Gaia DR3 FLAME values nor a GSP-Phot temperature"
        reason = tic_neighbor_refusal(tic_record, source_id, gaia_reason,
                                      missing_tic_guidance=missing_tic_guidance)
        return None, reason["stellar_parameter_unavailable_reason"], evaluations
    if flame_reason is not None and not _real(neighbor.get("logg_gspphot_cgs")):
        gaia_reason = "{0}; {1}".format(flame_reason, GSPPHOT_MISSING_LOGG_AFTER_FLAME_REFUSAL)
        reason = tic_neighbor_refusal(tic_record, source_id, gaia_reason,
                                      missing_tic_guidance=missing_tic_guidance)
        return None, reason["stellar_parameter_unavailable_reason"], evaluations
    properties, refusal = _gspphot_main_sequence(teff_k, neighbor.get("logg_gspphot_cgs"))
    if properties is None:
        gaia_reason = "{0}; {1}".format(flame_reason, refusal) if flame_reason is not None else refusal
        reason = tic_neighbor_refusal(tic_record, source_id, gaia_reason,
                                      missing_tic_guidance=missing_tic_guidance)
        return None, reason["stellar_parameter_unavailable_reason"], evaluations
    return properties, None, evaluations


def initial_neighbor_properties(neighbor, source_id, tic_record, *, missing_tic_guidance="no current TIC neighbour record"):
    """Try archival FLAME, TIC and archival GSP-Phot without stellar defaults.

    Returns (properties, unresolved_reason). A refused FLAME value still allows
    an independently applicable TIC v8 mass/radius, or a GSP-Phot temperature
    with finite main-sequence log-g evidence. A FLAME-classified giant, or a
    refused FLAME value without a retained GSP-Phot log g, keeps the
    temperature-only dwarf relation unavailable. GSP-Phot log g below
    ``MAIN_SEQUENCE_MIN_LOGG_CGS`` is refused here as in the supplemental
    stage, so an evolved star continues to StarHorse/SHBoost/MIST instead.
    """
    properties, reason, _evaluations = _initial_neighbor_selection(
        neighbor, source_id, tic_record, missing_tic_guidance=missing_tic_guidance)
    return properties, reason


def select_neighbor_properties(neighbor, source_id, tic_record=None, gaia_record=None,
                               minimum_capable_fraction=None, *, missing_tic_guidance="no current TIC neighbour record"):
    """Apply retained host hierarchy through SHBoost; return unresolved MIST inputs separately."""
    from .host_distributions import distribution_values

    initial, unresolved_reason, evaluations = _initial_neighbor_selection(
        neighbor, source_id, tic_record, missing_tic_guidance=missing_tic_guidance)
    if initial is not None:
        return initial, None, evaluations
    sectors = neighbor.get("aperture_flux_fractions_by_sector")
    largest_fraction = max(sectors) if isinstance(sectors, list) and sectors else 0.0
    if gaia_record is None or minimum_capable_fraction is None or largest_fraction < minimum_capable_fraction:
        return unavailable_neighbor_properties(unresolved_reason), None, evaluations
    flame_refused = any(item["source"] == GAIA_DR3_FLAME_METHOD and item["status"] == "refused"
                        for item in evaluations)
    supplemental, supplemental_evaluations = supplemental_neighbor_properties(
        gaia_record, source_id, neighbor_flags_flame=neighbor.get("flags_flame"),
        flame_refused=flame_refused)
    evaluations.extend(supplemental_evaluations)
    if supplemental is not None:
        return supplemental, None, evaluations
    if not isinstance(gaia_record, dict) or not isinstance(gaia_record.get("neighbors", {}), dict):
        raise ValueError("retained Gaia neighbour record is malformed")
    entry = gaia_record.get("neighbors", {}).get(source_id, {})
    shboost = entry.get("shboost")
    if shboost is not None:
        distribution = shboost.get("distribution")
        if not isinstance(distribution, dict) or not all(key in distribution for key in ("method", "limitations")):
            evaluations.append({"source": "shboost-xp-marginals", "status": "refused",
                                "reason": "retained SHBoost marginal distribution is missing or malformed"})
            return None, unresolved_reason, evaluations
        query = shboost.get("query") or {}
        table_query = gaia_record.get("queries", {}).get("shboost") or {}
        if not query.get("uri"):
            query = table_query
        provenance = {"source": "shboost-xp-marginals", "table": table_query.get("table"),
                      "method": distribution["method"], "retrieval_url": query.get("uri"),
                      "retrieved_utc": gaia_record.get("retrieved_utc"), "backend": query.get("backend"),
                       "quality": shboost.get("values"),
                      "domain_checks": ["XP spectrum and positive finite marginal uncertainties"],
                      "limitations": distribution["limitations"]}
        return distribution_values(distribution, provenance), None, evaluations
    return None, unresolved_reason, evaluations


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
