"""Native column names for same-release CDS VizieR ASU routes."""

import math
from urllib.parse import quote, urlencode, urlsplit

from astropy.coordinates import SkyCoord

from .votable import parse_votable_bytes

CDS_HOST = "vizier.cds.unistra.fr"
VIZIER_MIRRORS = (
    ("vizier-cfa", "https://vizier.cfa.harvard.edu/viz-bin/votable"),
    ("vizier-idia", "https://vizier.idia.ac.za/viz-bin/votable"),
)
VIZIER_MAX_ROWS = 10000
GAIA_COORDINATE_ROUNDING_ARCSEC = 3600 * 10**-11
STARHORSE_COORDINATE_ROUNDING_ARCSEC = 3600 * 10**-10

GAIA_SOURCE = "I/355/gaiadr3"
GAIA_AP = "I/355/paramp"
STARHORSE = "I/354/starhorse2021"
SHBOOST = "V/160/shboost"
APOGEE = "III/286/catalog"
GALAH = "J/MNRAS/506/150/stars"

GAIA_SOURCE_FIELDS = {
    "source_id": "Source", "ra": "RA_ICRS", "dec": "DE_ICRS",
    "phot_g_mean_mag": "Gmag", "phot_bp_mean_mag": "BPmag", "phot_rp_mean_mag": "RPmag",
    "ruwe": "RUWE", "non_single_star": "NSS", "pmra": "pmRA", "pmdec": "pmDE",
    "phot_g_mean_flux": "FG", "phot_g_mean_flux_error": "e_FG",
    "phot_bp_mean_flux": "FBP", "phot_bp_mean_flux_error": "e_FBP",
    "phot_rp_mean_flux": "FRP", "phot_rp_mean_flux_error": "e_FRP",
    "parallax": "Plx", "parallax_error": "e_Plx", "nu_eff_used_in_astrometry": "nueff",
    "pseudocolour": "pscol", "ecl_lat": "ELAT", "astrometric_params_solved": "Solved",
    "ra_error": "e_RA_ICRS", "dec_error": "e_DE_ICRS", "pmra_error": "e_pmRA",
    "pmdec_error": "e_pmDE", "parallax_over_error": "RPlx",
    "phot_g_mean_flux_over_error": "RFG", "phot_bp_mean_flux_over_error": "RFBP",
    "phot_rp_mean_flux_over_error": "RFRP",
    "rv_nb_transits": "o_RV", "radial_velocity_error": "e_RV", "rv_renormalised_gof": "RVgof",
    "rv_template_teff": "RVtempTeff", "grvs_mag": "GRVSmag",
}
GAIA_AP_FIELDS = {
    "source_id": "Source",
    "teff_gspphot": "Teff", "teff_gspphot_lower": "b_Teff", "teff_gspphot_upper": "B_Teff",
    "logg_gspphot": "logg", "logg_gspphot_lower": "b_logg", "logg_gspphot_upper": "B_logg",
    "radius_gspphot": "Rad", "radius_gspphot_lower": "b_Rad", "radius_gspphot_upper": "B_Rad",
    "distance_gspphot": "Dist",
    "mass_flame": "Mass-Flame", "mass_flame_lower": "b_Mass-Flame", "mass_flame_upper": "B_Mass-Flame",
    "radius_flame": "Rad-Flame", "radius_flame_lower": "b_Rad-Flame", "radius_flame_upper": "B_Rad-Flame",
    "flags_flame": "Flags-Flame", "evolstage_flame": "Evol", "age_flame": "Age-Flame",
    "teff_gspspec": "Teff-S", "teff_gspspec_lower": "b_Teff-S", "teff_gspspec_upper": "B_Teff-S",
    "logg_gspspec": "logg-S", "logg_gspspec_lower": "b_logg-S", "logg_gspspec_upper": "B_logg-S",
    "mh_gspspec": "[M/H]-S", "mh_gspspec_lower": "b_[M/H]-S", "mh_gspspec_upper": "B_[M/H]-S",
    "flags_gspspec": "Flags",
}
STARHORSE_FIELDS = {
    "source_id": "Source",
    "mass16": "mass16", "mass50": "mass50", "mass84": "mass84", "teff50": "teff50",
    "logg16": "logg16", "logg50": "logg50", "logg84": "logg84",
    "dist16": "dist16", "dist50": "dist50", "dist84": "dist84", "av50": "AV50",
    "fidelity": "fidelity", "sh_photoflag": "FlagPhoto", "sh_outflag": "FlagOut",
}
SHBOOST_FIELDS = {
    "source_id": "GaiaDR3", "xgbdist_mass_mean": "Massmean", "xgbdist_mass_std": "s_Massmean",
    "xgbdist_logg_mean": "loggmean", "xgbdist_logg_std": "s_loggmean",
    "xgbdist_logteff_mean": "logTeffmean", "xgbdist_logteff_std": "s_logTeffmean",
    "xgbdist_met_mean": "Metmean", "xgbdist_met_std": "s_Metmean", "xgbdist_av_mean": "AVmean",
    "xgb_inputflag": "InputFlag", "xgb_mass_outputflag": "q_Mass", "xgb_logg_outputflag": "q_logg",
    "xgb_logteff_outputflag": "q_logTeff", "xgb_met_outputflag": "q_Met",
    "bprp0": "(BP-RP)0", "mg0": "GMAG0",
}
APOGEE_FIELDS = {
    "gaiaedr3_source_id": "GaiaEDR3", "apogee_id": "APOGEE", "starflag": "SFlag",
    "fe_h": "[Fe/H]", "fe_h_err": "e_[Fe/H]", "fe_h_flag": "f_[Fe/H]", "aspcapflag": "AFlag",
}
GALAH_FIELDS = {
    "sobject_id": "GALAH", "source_id": "GaiaDR2", "flag_sp": "Flagsp", "flag_fe_h": "q_[Fe/H]",
    "fe_h": "[Fe/H]", "e_fe_h": "e_[Fe/H]", "snr_c3_iraf": "snrc3iraf",
}

# The published logarithmic columns are already in log space.
_UNITS = {
    "deg": {"deg"}, "mas": {"mas"}, "mas/yr": {"mas/yr", "mas.yr-1", "mas.yr**-1"},
    "e-/s": {"e-/s", "electron/s", "e-.s-1", "e-.s**-1"},
    "um-1": {"1/um", "um-1", "um**-1"}, "mag": {"mag"},
    "K": {"K"}, "pc": {"pc"}, "kpc": {"kpc"}, "Gyr": {"Gyr"},
    "Msun": {"Msun", "solMass"}, "Rsun": {"Rsun", "solRad"},
    "logg": {"[cm/s2]", "log(cm/s2)", "log(cm.s-2)", "log(cm.s**-2)", "dex(cm/s2)"},
    "logK": {"[K]", "log(K)", "dex(K)"},
    "dex": {"", "[-]", "dex", "log(-)", "log()", "---", "-"},
    "dimensionless": {"", "1", "---", "-"},
}
_TABLE_UNITS = {
    GAIA_SOURCE: {
        **dict.fromkeys(("RA_ICRS", "DE_ICRS", "ELAT"), "deg"),
        **dict.fromkeys(("e_RA_ICRS", "e_DE_ICRS", "Plx", "e_Plx"), "mas"),
        **dict.fromkeys(("pmRA", "pmDE", "e_pmRA", "e_pmDE"), "mas/yr"),
        **dict.fromkeys(("FG", "FBP", "FRP", "e_FG", "e_FBP", "e_FRP"), "e-/s"),
        **dict.fromkeys(("Gmag", "BPmag", "RPmag"), "mag"),
        **dict.fromkeys(("nueff", "pscol"), "um-1"),
    },
    GAIA_AP: {
        **{prefix + name: unit for name, unit in (
            ("Teff", "K"), ("Teff-S", "K"), ("logg", "logg"), ("logg-S", "logg"), ("Rad", "Rsun"),
            ("Mass-Flame", "Msun"), ("Rad-Flame", "Rsun"), ("[M/H]-S", "dex"),
        ) for prefix in ("", "b_", "B_")},
        "Age-Flame": "Gyr", "Dist": "pc",
    },
    STARHORSE: {
        **dict.fromkeys(("mass16", "mass50", "mass84"), "Msun"),
        **dict.fromkeys(("logg16", "logg50", "logg84"), "logg"),
        **dict.fromkeys(("dist16", "dist50", "dist84"), "kpc"),
        "teff50": "K", "AV50": "mag", "fidelity": "dimensionless",
    },
    SHBOOST: {
        **dict.fromkeys(("Massmean", "s_Massmean"), "Msun"),
        **dict.fromkeys(("loggmean", "s_loggmean"), "logg"),
        **dict.fromkeys(("logTeffmean", "s_logTeffmean"), "logK"),
        **dict.fromkeys(("Metmean", "s_Metmean"), "dex"),
        **dict.fromkeys(("AVmean", "(BP-RP)0", "GMAG0"), "mag"),
    },
    APOGEE: dict.fromkeys(("[Fe/H]", "e_[Fe/H]"), "dex"),
    GALAH: dict.fromkeys(("[Fe/H]", "e_[Fe/H]"), "dex"),
}


def is_asu(uri):
    """Select the ASU parser only for an identified VizieR response route."""
    parts = urlsplit(uri)
    return parts.path == "/viz-bin/votable" and parts.hostname in {
        CDS_HOST, *(urlsplit(endpoint).hostname for _, endpoint in VIZIER_MIRRORS),
    }


def gaia_field_cone(target, neighbors):
    """Cover Gaia J2016.0 positions, or return None when scope cannot be established."""
    coordinates = [(row.get("ra_deg"), row.get("dec_deg")) for row in (target, *neighbors)]
    if any(not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value)
           for coordinate in coordinates for value in coordinate):
        # Exact-ID queries can still run when a legacy report cannot bound a cone.
        return None
    (ra, dec), *positions = coordinates
    if any(not 0 <= x < 360 or not -90 <= y <= 90 for x, y in coordinates):
        return None
    center = SkyCoord(ra, dec, unit="deg")
    neighbors_icrs = SkyCoord([x for x, _ in positions], [y for _, y in positions], unit="deg")
    # VizieR publishes Gaia coordinates to 11 decimal places; cover rounding
    # of both the cone centre and the outermost source.
    radius = max(center.separation(neighbors_icrs).arcsec, default=0.0) + 2 * GAIA_COORDINATE_ROUNDING_ARCSEC
    return float(ra), float(dec), float(radius)


def asu_url(endpoint, table, fields, *, cone=None, constraints=None):
    parameters = {"-source": table, "-out": ",".join(fields), "-out.max": VIZIER_MAX_ROWS}
    if cone is not None:
        ra, dec, radius = cone
        # ASU uses the declination sign to delimit decimal coordinates and a
        # numeric epoch separate from the equinox (J2016 is not an ASU epoch).
        parameters.update({"-c": f"{ra:.12f}{dec:+.12f}", "-c.rs": f"{radius:.12f}",
                           "-c.eq": "J2000", "-c.ep": "2016.0"})
    parameters.update(constraints or {})
    return endpoint + "?" + urlencode(parameters, quote_via=quote)


def exact_id_url(endpoint, table, fields, identity, source_ids, *, cone=None):
    """Use ASU's numeric list constraint, keeping each ID as a decimal string."""
    if table == STARHORSE and cone is not None:
        # CDS reports coarser Gaia positions for I/354; cover both axes' rounding at the cone edge.
        ra, dec, radius = cone
        cone = ra, dec, radius + STARHORSE_COORDINATE_ROUNDING_ARCSEC
    return asu_url(endpoint, table, fields.values(), cone=cone, constraints={fields[identity]: ",".join(source_ids)})


def mapped_votable(body, table, fields, *, identity="source_id"):
    """Accept only the requested ASU table and columns, with a lossless ID field."""
    parsed = parse_votable_bytes(body, require_query_status=False, empty_table_name=table)
    if parsed["table"] is None:
        return []
    result = parsed["table"]
    if parsed["table_name"] != table or set(result.colnames) != set(fields.values()):
        raise ValueError(f"VizieR response has unexpected table or columns for {table}")
    for name in (fields[identity], *(("GALAH",) if table == GALAH else ())):
        dtype = result[name].dtype
        if dtype.kind != "i" or dtype.itemsize != 8:
            raise ValueError(f"VizieR {table} {name} must be a signed 64-bit integer")
    for name in result.colnames:
        expected = _TABLE_UNITS[table].get(name)
        unit = str(result[name].unit or "").replace(" ", "")
        if expected is not None and unit not in _UNITS[expected]:
            raise ValueError(f"VizieR {table} {name} has unexpected unit {unit!r} ({expected} required)")
    if len(result) >= VIZIER_MAX_ROWS:
        raise ValueError(f"VizieR {table} reached the response limit")
    names = {name: canonical for canonical, name in fields.items()}
    columns = [names[name] for name in result.colnames]
    return [dict(zip(columns, row, strict=True)) for row in parsed["data"]]
