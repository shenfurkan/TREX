"""Diagnostic-only cone reads; raw field coverage does not admit stellar priors."""

from collections import Counter
import csv
from io import StringIO
import json
import math
from urllib.parse import quote, urlencode

from . import vizier
from .apogee_dr17 import (
    APOGEE_DR17_COLUMNS, APOGEE_DR17_URI, APOGEE_IDS_PER_QUERY, apogee_dr17_urls,
    parse_apogee_count, parse_apogee_dr17,
)
from .galah_dr3 import GALAH_DR3_TAP_TABLE, GALAH_DR3_TAP_URL
from .gspspec import GSP_SPEC_COLUMNS
from .identity import gaia_identifier
from .neighbor_tables import (GAIA_AP_COLUMNS, SHBOOST_TABLE, SHBOOST_TARGET_COLUMNS, STARHORSE_COLUMNS,
                              STARHORSE_EDR3_TABLE, neighbor_rows)
from .tic import MAST_INVOKE_URI, _rows_or_error, tic_cone_request
from trex.runtime.transport import AcquisitionTransport
from .votable import parse_votable_bytes

_ASTROMETRY = {"parallax_mas": "parallax", "parallax_error_mas": "parallax_error", "ruwe": "ruwe"}
_DR3_PHOT = {"teff_k": "teff_gspphot", "logg_cgs": "logg_gspphot", "mh_dex": "mh_gspphot"}
_DR3_SPEC = {"teff_k": "teff_gspspec", "logg_cgs": "logg_gspspec", "mh_dex": "mh_gspspec",
             "mh_lower_dex": "mh_gspspec_lower", "mh_upper_dex": "mh_gspspec_upper"}
_FLAME = {"mass_solar": "mass_flame", "radius_solar": "radius_flame", "age_gyr": "age_flame"}
_DR4_SPEC = {"teff_k": "teff_gspspec_calib", "logg_cgs": "logg_gspspec_calib",
             "mh_dex": "mh_gspspec_calib", "feh_dex": "feh_gspspec",
              "mass_solar": "mass_flame_spec", "radius_solar": "radius_flame_spec", "age_gyr": "age_flame_spec"}
_STARHORSE = {"teff_k": "teff50", "logg_cgs": "logg50", "mh_dex": "met50", "mass_solar": "mass50"}
_TIC = {"parallax_mas": "plx", "teff_k": "Teff", "logg_cgs": "logg", "mh_dex": "MH",
        "mass_solar": "mass", "radius_solar": "rad"}
_GALAH = {"teff_k": "teff", "logg_cgs": "logg", "feh_dex": "fe_h", "mass_solar": "mass", "age_gyr": "age"}
_GALAH_DR3 = {"feh_dex": "fe_h", "feh_error_dex": "e_fe_h", "snr_ccd3": "snr_c3_iraf"}
_SHBOOST = {"logteff": "xgbdist_logteff_mean", "logg_cgs": "xgbdist_logg_mean",
            "mh_dex": "xgbdist_met_mean", "mh_error_dex": "xgbdist_met_std"}
_APOGEE_DR17 = {"feh_dex": "fe_h", "feh_error_dex": "fe_h_err"}
_SDSS = {"teff_k": "teff", "logg_cgs": "logg", "mh_dex": "m_h_atm", "feh_dex": "fe_h"}
_VIZIER_HOSTS = ("vizier.cds.unistra.fr", "vizier.cfa.harvard.edu", "vizier.idia.ac.za",
                  "vizier.nao.ac.jp", "vizier.iucaa.in")
_HATS_S3 = "s3://stpubdata/gaia/gaia_dr3/public/hats"
_SDSS_URL = "https://skyserver.sdss.org/dr19/SkyServerWS/SearchTools/SqlSearch"
_MAX_ROWS = 10000


class CatalogProbeError(ValueError):
    """A provider did not return a complete diagnostic table."""


def probe_requests(ra, dec, radius_arcsec):
    """Return deterministic field queries for ICRS degrees and radius in arcsec.

    Separate products avoid turning a slow atmospheric-parameter join into an
    astrometric outage. The SDSS probe takes the independently obtained DR3 IDs.
    """
    tic = tic_cone_request(ra, dec, radius_arcsec)
    if radius_arcsec > 300:
        raise ValueError("catalog probe radius must be at most 300 arcsec")
    requests = {}

    def tap(name, endpoint, source, quantities, flags, *, join=None, id_column="source_id"):
        if join is None:
            identity = id_column if id_column == "source_id" else f"{id_column} AS source_id"
            columns = ", ".join((identity, *quantities.values(), *flags))
            table, position = source, "ra,dec"
        else:
            columns = ", ".join(("g.source_id", *(f"a.{column}" for column in (*quantities.values(), *flags))))
            table = f"{source} AS g LEFT OUTER JOIN {join} AS a ON g.source_id=a.source_id"
            position = "g.ra,g.dec"
        cone = f"1=CONTAINS(POINT('ICRS',{position}), CIRCLE('ICRS',{ra},{dec},{radius_arcsec / 3600}))"
        requests[name] = ("tap", endpoint, f"SELECT {columns} FROM {table} WHERE {cone}", quantities, flags)

    for host, endpoint in (("esa", AcquisitionTransport.ESA_GAIA_TAP_URL),
                           ("aip", AcquisitionTransport.AIP_GAIA_TAP_URL),
                           ("ari", AcquisitionTransport.ARI_GAIA_TAP_URL)):
        dr3, dr4 = "gaiadr3.gaia_source", "gaiadr4.gaia_source"
        tap(f"{host}-gaia-dr3", endpoint, dr3, _ASTROMETRY, ("astrometric_params_solved", "non_single_star"))
        tap(f"{host}-gaia-dr3-ap", endpoint, dr3, {**_DR3_PHOT, **_FLAME},
            ("flags_flame", "flags_gspspec"), join="gaiadr3.astrophysical_parameters")
        tap(f"{host}-gaia-dr3-gspspec", endpoint, dr3, _DR3_SPEC, ("flags_gspspec",),
            join="gaiadr3.astrophysical_parameters")
        if host == "ari":
            continue
        tap(f"{host}-gaia-dr4", endpoint, dr4,
            {**_ASTROMETRY, "parallax_bias_mas": "tentative_parallax_bias", "gof_al": "astrometric_gof_al"},
            ("astrometry_origin", "astrometric_params", "unreliable_astrometry", "blended", "duplicated_source"))
        tap(f"{host}-gaia-dr4-xp", endpoint, dr4, {**_DR3_PHOT, **_FLAME},
            ("libname_gspphot", "flags_flame"), join="gaiadr4.ap_xp")
        tap(f"{host}-gaia-dr4-rvs", endpoint, dr4, _DR4_SPEC,
            ("flags_gspspec", "flags_flame_spec"), join="gaiadr4.ap_rvs")
    tap("aip-starhorse-edr3", AcquisitionTransport.AIP_GAIA_TAP_URL, STARHORSE_EDR3_TABLE, _STARHORSE,
         ("sh_outflag", "sh_photoflag", "fidelity"))
    tap("aip-shboost-xp", AcquisitionTransport.AIP_GAIA_TAP_URL, SHBOOST_TABLE, _SHBOOST,
        ("xgb_inputflag", "xgb_met_outputflag"))
    tap("galah-dr3", GALAH_DR3_TAP_URL, GALAH_DR3_TAP_TABLE, _GALAH_DR3,
        ("sobject_id", "flag_sp", "flag_fe_h"))
    tap("galah-dr4", GALAH_DR3_TAP_URL, "galah_dr4.mainstartable", {**_GALAH, "snr_ccd3": "snr_px_ccd3"},
        ("flag_sp", "flag_sp_fit", "flag_red"), id_column="gaiadr3_source_id")
    for host in _VIZIER_HOSTS:
        endpoint = f"https://{host}/viz-bin/votable"
        field = {"-c": f"{ra:.12f} {dec:+.12f}", "-c.rs": radius_arcsec, "-out.max": _MAX_ROWS}
        for table, identity, quantities, flags in (
            (vizier.GAIA_SOURCE, "Source", {"parallax_mas": "Plx", "parallax_error_mas": "e_Plx", "ruwe": "RUWE"},
             ("Solved", "NSS")),
            # CDS displays mh_gspphot as [Fe/H]; retain the Gaia quantity name in the report.
            (vizier.GAIA_AP, "Source", {"teff_k": "Teff", "logg_cgs": "logg", "mh_dex": "[Fe/H]",
                                      "mass_solar": "Mass-Flame", "radius_solar": "Rad-Flame", "age_gyr": "Age-Flame",
                                      **{f"spec_{key}": vizier.GAIA_AP_FIELDS[name] for key, name in _DR3_SPEC.items()}},
             ("Flags-Flame", "Lib", "Flags")),
            (vizier.STARHORSE, "Source", {**_STARHORSE, "astrometric_fidelity": "fidelity"}, ("FlagOut", "FlagPhoto")),
            (vizier.SHBOOST, "GaiaDR3", {key: vizier.SHBOOST_FIELDS[name] for key, name in _SHBOOST.items()},
             ("InputFlag", "q_Met")),
            (vizier.GALAH, "GaiaDR2", {key: vizier.GALAH_FIELDS[name] for key, name in _GALAH_DR3.items()},
             ("GALAH", "Flagsp", "q_[Fe/H]")),
            (vizier.APOGEE, "GaiaEDR3", {key: vizier.APOGEE_FIELDS[name] for key, name in _APOGEE_DR17.items()},
             ("APOGEE", "SFlag", "f_[Fe/H]", "AFlag")),
        ):
            request = {**field, "-source": table, "-out": ",".join((identity, *quantities.values(), *flags))}
            requests[f"{host}:{table}"] = ("vizier", endpoint, request, quantities, flags)
    requests["mast-tic"] = ("tic", MAST_INVOKE_URI, tic, _TIC, ("disposition", "SPFlag"))
    requests["aws-gaia-dr3-hats"] = ("hats", _HATS_S3, (ra, dec, radius_arcsec), {**_ASTROMETRY, **_DR3_PHOT},
                                    ("astrometric_params_solved", "non_single_star"))
    # The HATS TAP front end is independently useful if the optional S3 client is absent.
    tap("lincc-gaia-dr3-hats-tap", "https://tap.data.lsdb.io/sync", "gaia_dr3.gaia",
        {**_ASTROMETRY, **_DR3_PHOT}, ("astrometric_params_solved", "non_single_star"))
    requests["sdss-dr19-aspcap"] = ("sdss", _SDSS_URL, None, _SDSS, ("result_flags", "fe_h_flags"))
    requests["sdss-dr17-apogee"] = ("apogee-dr17", APOGEE_DR17_URI, None, _APOGEE_DR17,
                                    ("starflag", "fe_h_flag", "aspcapflag"))
    for host, endpoint in vizier.VIZIER_MIRRORS:
        for label, table, native, aliases, columns, quantities, flags in (
            ("gaia-ap", "gaiadr3.astrophysical_parameters", vizier.GAIA_AP, vizier.GAIA_AP_FIELDS,
             GAIA_AP_COLUMNS, _FLAME, ("flags_flame",)),
            ("gspspec", "gaiadr3.astrophysical_parameters", vizier.GAIA_AP, vizier.GAIA_AP_FIELDS,
             GSP_SPEC_COLUMNS, _DR3_SPEC, ("flags_gspspec",)),
            ("shboost-target", SHBOOST_TABLE, vizier.SHBOOST, vizier.SHBOOST_FIELDS,
             SHBOOST_TARGET_COLUMNS, _SHBOOST, ("xgb_inputflag", "xgb_met_outputflag")),
            # Production requests the whole StarHorse alias map and GALAH without a cone.
            ("starhorse", STARHORSE_EDR3_TABLE, vizier.STARHORSE, vizier.STARHORSE_FIELDS,
             tuple(vizier.STARHORSE_FIELDS),
             {key: name for key, name in _STARHORSE.items() if name in vizier.STARHORSE_FIELDS},
             ("sh_outflag", "sh_photoflag")),
            ("galah", None, vizier.GALAH, vizier.GALAH_FIELDS, tuple(vizier.GALAH_FIELDS), {}, ()),
        ):
            cone = None if native == vizier.GALAH else (ra, dec, radius_arcsec)
            query = (table, native, {column: aliases[column] for column in columns}, cone)
            requests[f"{host}-exact-{label}"] = ("vizier-exact", endpoint, query, quantities, flags)
    return requests


def _reply(transport, url, accept, *, mast=None):
    before = len(transport.transport_failures)
    if mast is not None:
        body = transport.post_mast(url, urlencode({"request": json.dumps(mast)}).encode("ascii"))
    else:
        body = transport._http_get_bytes(url, accept)
    if body is None:
        failure = transport.transport_failures[-1] if len(transport.transport_failures) > before else None
        raise CatalogProbeError(f"{failure.category}: {failure.to_manifest()['message']}" if failure else "no response")
    return body


def _sdss_rows(transport, endpoint, dr3_ids, quantities, flags):
    if not dr3_ids:
        raise CatalogProbeError("no Gaia DR3 cone identities available to query SDSS")
    fields = ["source_id", *quantities.values(), *flags]
    rows = []

    def read(query):
        url = endpoint + "?" + urlencode({"cmd": query, "format": "csv", "limit": 0})
        return _reply(transport, url, "text/csv")

    for start in range(0, len(dr3_ids), APOGEE_IDS_PER_QUERY):
        batch = {gaia_identifier(value) for value in dr3_ids[start:start + APOGEE_IDS_PER_QUERY]}
        scope = f" FROM aspcap_apogee_star WHERE gaia_dr3_source_id IN ({','.join(sorted(batch))})"
        count = parse_apogee_count(read("SELECT COUNT(*) AS row_count" + scope))
        if len(rows) + count > _MAX_ROWS:
            raise CatalogProbeError("SDSS row count exceeds the diagnostic limit; use a smaller cone")
        query = "SELECT gaia_dr3_source_id AS source_id," + ",".join(fields[1:]) + scope
        csv_body = read(query).decode("utf-8-sig")
        lines = [line for line in csv.reader(StringIO(csv_body, newline=""), strict=True) if line]
        if lines[:2] != [["#Table1"], fields] or len(lines) - 2 != count:
            raise CatalogProbeError("SDSS result schema or row count differs from the requested complete table")
        for row in lines[2:]:
            entry = dict(zip(fields, row, strict=True))
            if gaia_identifier(entry["source_id"]) not in batch:
                raise CatalogProbeError("SDSS returned a source outside the requested DR3 identifiers")
            rows.append(entry)
    return fields, rows


def read_probe_rows(transport, request, dr3_ids):
    """Read one provider answer, preserving missing columns and native flag values."""
    protocol, endpoint, query, quantities, flags = request
    if protocol == "tic":
        rows = _rows_or_error(_reply(transport, endpoint, "application/json", mast=query), single=False)
        if rows and any("ID" not in row for row in rows):
            raise CatalogProbeError("MAST TIC response is missing a TIC identifier")
        return set().union(*(row.keys() for row in rows)) if rows else {*quantities.values(), *flags}, rows
    if protocol == "sdss":
        return _sdss_rows(transport, endpoint, dr3_ids, quantities, flags)
    if protocol == "apogee-dr17":
        if not dr3_ids:
            raise CatalogProbeError("no Gaia DR3 cone identities available to query APOGEE DR17")
        rows = []
        for start in range(0, len(dr3_ids), APOGEE_IDS_PER_QUERY):
            ids = dr3_ids[start:start + APOGEE_IDS_PER_QUERY]
            urls = apogee_dr17_urls(ids)
            count = parse_apogee_count(_reply(transport, urls["count"], "text/csv"))
            if len(rows) + count > _MAX_ROWS:
                raise CatalogProbeError("APOGEE row count exceeds the diagnostic limit; use a smaller cone")
            rows.extend(parse_apogee_dr17(_reply(transport, urls["rows"], "text/csv"), ids, count))
        return APOGEE_DR17_COLUMNS, rows
    if protocol == "vizier-exact":
        table, native, fields, cone = query
        if not dr3_ids:
            raise CatalogProbeError("no Gaia DR3 cone identities available for an exact-ID probe")
        ids = dr3_ids[:8]
        uri = vizier.exact_id_url(endpoint, native, fields, "source_id", ids, cone=cone)
        body = _reply(transport, uri, "application/xml")
        try:
            if native == vizier.GALAH:
                # The probe has DR3 IDs, not GALAH's DR2 keys: zero matches are expected
                # and still prove the production URL is accepted; an error disproves it.
                return fields.values(), vizier.mapped_votable(body, native, fields)
            columns = STARHORSE_COLUMNS if table == STARHORSE_EDR3_TABLE else tuple(fields)
            return fields.keys(), neighbor_rows(body, table, columns, ids, uri=uri)
        except ValueError as exc:
            raise CatalogProbeError(f"{exc} [request {uri}]") from exc
    if protocol == "hats":
        try:
            import lsdb
            from upath import UPath
        except ModuleNotFoundError as exc:
            raise CatalogProbeError(f"AWS HATS needs the optional lsdb/S3 client: {exc}") from exc
        ra, dec, radius = query
        catalog = lsdb.open_catalog(UPath(endpoint, anon=True),
                                    columns=["source_id", "ra", "dec", *quantities.values(), *flags],
                                    search_filter=lsdb.ConeSearch(ra=ra, dec=dec, radius_arcsec=radius))
        frame = catalog.compute(scheduler="synchronous")
        if len(frame) >= _MAX_ROWS:
            raise CatalogProbeError("catalogue answer reached the diagnostic limit; use a smaller cone")
        return frame.columns, frame.to_dict(orient="records")
    args = ({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "MAXREC": _MAX_ROWS, "QUERY": query}
            if protocol == "tap" else query)
    uri = endpoint + "?" + urlencode(args, quote_via=quote)
    response = _reply(transport, uri, "application/xml")
    table_name = args.get("-source") if protocol == "vizier" else None
    try:
        parsed = parse_votable_bytes(response, require_query_status=protocol == "tap", empty_table_name=table_name)
    except ValueError as exc:
        raise CatalogProbeError(f"{exc} [request {uri}]") from exc
    if table_name is not None and parsed["table_name"] != table_name:
        raise CatalogProbeError("VizieR returned an unexpected table")
    if parsed["table"] is None:
        return args["-out"].split(","), []
    columns = parsed["table"].colnames
    if len(parsed["data"]) >= _MAX_ROWS:
        raise CatalogProbeError("catalogue answer reached the diagnostic limit; use a smaller cone")
    required_id = "source_id" if protocol == "tap" else args["-out"].split(",")[0]
    if required_id not in columns:
        raise CatalogProbeError(f"result has no expected {required_id} identifier column")
    return columns, [dict(zip(columns, values)) for values in parsed["data"]]


def _finite(value):
    try:
        return not isinstance(value, bool) and math.isfinite(float(value))
    except (ValueError, TypeError, OverflowError):
        return False


def summarize_probe(columns, rows, quantities, flags):
    """Count finite published values and native flags; this is not a quality selection."""
    return {
        "rows": len(rows),
        "coverage": {quantity: {"column": column, "finite": sum(_finite(row.get(column)) for row in rows)
                                if column in columns else None}
                     for quantity, column in quantities.items()},
        "flags": {flag: dict(Counter(str(row.get(flag)) for row in rows)) if flag in columns else None
                  for flag in flags},
    }
