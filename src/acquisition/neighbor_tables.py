"""Retained, exact-source Gaia and SHBoost table acquisition."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urlencode
from uuid import uuid4

from .gaia_release import gaia_table
from .host_distributions import gaia_ap_entry, shboost_entry, starhorse_entry
from .identity import gaia_identifier, identity_status
from trex.runtime.storage import write_bytes, write_json
from trex.runtime.transport import AcquisitionError, AcquisitionTransport, catalog_attempt, request_user_agent
from . import vizier
from .votable import parse_votable_bytes

SHBOOST_TABLE = gaia_table("shboost")
GAIA_DR3_AP_TABLE = gaia_table("astrophysical_parameters")
GAIA_DR3_SOURCE_TABLE = gaia_table("source")
STARHORSE_EDR3_TABLE = gaia_table("starhorse")
# The Lindegren et al. (2021) zero point needs the astrometric-solution type and
# colour proxy beside G and the parallax. A CDS VizieR cone (the archival
# fallback when Gaia TAP is unavailable) publishes G, parallax and the fluxes
# but not these, and a resolved neighbour then cannot take the G/parallax route
# and is measured from a random TRILEGAL realization instead.
GAIA_ASTROMETRY_COLUMNS = (
    "source_id", "phot_g_mean_mag", "phot_g_mean_mag_error",
    "phot_bp_mean_mag", "phot_bp_mean_mag_error", "phot_rp_mean_mag", "phot_rp_mean_mag_error",
    "parallax", "parallax_error", "nu_eff_used_in_astrometry", "pseudocolour",
    "ecl_lat", "astrometric_params_solved",
)
SHBOOST_COLUMNS = (
    "source_id", "xgbdist_mass_mean", "xgbdist_mass_std", "xgbdist_logg_mean",
    "xgbdist_logg_std", "xgbdist_logteff_mean", "xgbdist_logteff_std",
    "xgbdist_met_mean", "xgbdist_met_std", "xgbdist_av_mean", "xgb_inputflag",
    "xgb_mass_outputflag", "xgb_logg_outputflag", "xgb_logteff_outputflag", "xgb_met_outputflag",
)
SHBOOST_TARGET_COLUMNS = (
    "source_id", "xgbdist_met_mean", "xgbdist_met_std", "xgb_inputflag",
    "xgb_met_outputflag", "xgbdist_logteff_mean", "xgbdist_logg_mean", "bprp0", "mg0",
)
GAIA_AP_COLUMNS = (
    "source_id", "teff_gspphot", "teff_gspphot_lower", "teff_gspphot_upper",
    "logg_gspphot", "logg_gspphot_lower", "logg_gspphot_upper",
    "radius_gspphot", "radius_gspphot_lower", "radius_gspphot_upper",
    "distance_gspphot", "mass_flame", "mass_flame_lower", "mass_flame_upper",
    "radius_flame", "radius_flame_lower", "radius_flame_upper",
    "flags_flame", "evolstage_flame", "age_flame",
)
STARHORSE_COLUMNS = (
    "source_id", "mass16", "mass50", "mass84", "teff16", "teff50", "teff84",
    "logg16", "logg50", "logg84", "dist16", "dist50", "dist84", "av50",
    "fidelity", "sh_photoflag", "sh_outflag", "bprp0", "mg0",
)
# Gaia IDs per TAP GET query: bounds the URL length (about 20 characters per ID).
# SHBoost is queried one source at a time: the AIP service rejects its IN-list
# queries with HTTP 400 (then the UWS asynchronous endpoint is tried).
NEIGHBOR_QUERY_CHUNK_SIZE = 40

# CDS/VizieR V/160/shboost is the same SHBoost 2024 release as the AIP table
# (Khalatyan et al. 2024, A&A 691, A98, Table A.1, doi:10.1051/0004-6361/202451427;
# CDS V/160 tableset). Its s_* columns are the same xgboost-distribution standard
# deviations as the AIP *_std fields, and q_* the same [0/1] output flags
# (0 = within the paper's threshold) as xgb_*_outputflag; mass is in Msun,
# logTeff in log10 K, logg in log10 cgs and AV/bprp0/mg0 in mag. Aliasing restores
# the canonical names so the one validator and retention format own both providers.
VIZIER_SHBOOST_TAP_URL = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync"
VIZIER_SHBOOST_COLUMNS = {
    key: value if key != "bprp0" else f'"{value}"' for key, value in vizier.SHBOOST_FIELDS.items()
}
_VIZIER_TABLES = {
    GAIA_DR3_AP_TABLE: (vizier.GAIA_AP, vizier.GAIA_AP_FIELDS),
    SHBOOST_TABLE: (vizier.SHBOOST, vizier.SHBOOST_FIELDS),
    STARHORSE_EDR3_TABLE: (vizier.STARHORSE, vizier.STARHORSE_FIELDS),
}


def _vizier_neighbor_fields(table, columns):
    mirror, aliases = _VIZIER_TABLES[table]
    if table == STARHORSE_EDR3_TABLE and tuple(columns) == STARHORSE_COLUMNS:
        # Keep the retained AIP projection; the I/354 ReadMe and AIP v1.2
        # changelog support the consumed fields without the revised colours.
        return mirror, aliases
    missing = [name for name in columns if name not in aliases]
    if missing:
        raise ValueError(f"{mirror} has no admitted equivalent for columns: {', '.join(missing)}")
    return mirror, {name: aliases[name] for name in columns}


def _vizier_shboost_url(columns, source_ids, endpoint=VIZIER_SHBOOST_TAP_URL):
    """ADQL sync URL aliasing the CDS V/160 columns to the canonical names."""
    fields = []
    for name in columns:
        try:
            source = VIZIER_SHBOOST_COLUMNS[name]
        except KeyError as exc:
            raise ValueError(f"no CDS V/160 column for requested SHBoost field {name!r}") from exc
        fields.append(f"{source} AS {name}")
    query = ('SELECT {0} FROM "V/160/shboost" WHERE GaiaDR3 IN ({1})'
             .format(", ".join(fields), ", ".join(source_ids)))
    return endpoint + "?" + urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "QUERY": query},
        quote_via=quote,
    )


def neighbor_rows(body, table, columns, source_ids=None, *, uri=""):
    """Rows of one complete VOTable for ``table``.

    A malformed body is an incomplete retrieval, different columns are a wrong
    release or schema, and duplicate/unrequested identities are mismatched IDs;
    each raises a distinct ``ValueError`` for the caller's record.
    """
    try:
        if vizier.is_asu(uri):
            mirror_table, fields = _vizier_neighbor_fields(table, columns)
            rows = vizier.mapped_votable(body, mirror_table, fields)
        else:
            parsed = parse_votable_bytes(body)
            if list(parsed["table"].colnames) != list(columns):
                raise ValueError(f"unexpected columns for the requested release: {parsed['table'].colnames}")
            rows = [dict(zip(columns, row, strict=True)) for row in parsed["data"]]
    except Exception as exc:
        raise ValueError(f"{table} response failed complete-VOTable validation: {exc}") from exc
    # Integer fields omit leading zeros in these digit-wise quality codes: CDS
    # always serves them as integers, and a TAP host may too (the StarHorse
    # ReadMe declares sh_outflag I4), so any integer is zero-padded.
    if table in (GAIA_DR3_AP_TABLE, STARHORSE_EDR3_TABLE):
        flag, width, maximum = ("flags_flame", 2, 22) if table == GAIA_DR3_AP_TABLE else ("sh_outflag", 4, 9999)
        for row in rows:
            value = row.get(flag)
            if value is None or (type(value) is str and not vizier.is_asu(uri)):
                continue
            if type(value) is not int or not 0 <= value <= maximum:
                raise ValueError(f"{table} response has an invalid {flag} encoding")
            row[flag] = f"{value:0{width}d}"
    if "missing" in [identity_status(row["source_id"]) for row in rows]:
        raise ValueError(f"{table} response contains an incomplete row with no source identity")
    try:
        returned_ids = [gaia_identifier(row["source_id"]) for row in rows]
    except ValueError as exc:
        raise ValueError(f"{table} response contains a malformed source identity: {exc}") from exc
    if (len(set(returned_ids)) != len(returned_ids)
            or (source_ids is not None and not set(returned_ids).issubset(source_ids))):
        raise ValueError(f"{table} response returned duplicate or unrequested source identities")
    return rows


def _retained_neighbor_responses(output, query, table, columns, source_ids):
    """Validate a retained query's complete responses and reparse their bytes.

    Only responses bound to a requested source are returned; a response whose
    source is not requested stays untouched in the old record. Every bound
    response is still checked, so damaged retained evidence is refused rather
    than silently replaced. A source with a valid response but no row is
    covered: absence from the table is evidence, not missing work.
    """
    if query is None:
        return [], [], {}, None
    if not isinstance(query, dict):
        raise ValueError("retained neighbour table record is malformed")
    if query.get("table") != table:
        raise ValueError("retained neighbour table release differs from the request")
    if query.get("columns") != list(columns):
        raise ValueError("retained neighbour table columns differ from the request")
    responses = query.get("responses")
    source_queries = query.get("source_queries")
    if not isinstance(responses, list) or not isinstance(source_queries, dict):
        raise ValueError("retained neighbour table has no per-source response record")
    if not responses:
        if source_queries:
            raise ValueError("retained neighbour table has source queries without responses")
        return [], [], {}, None
    requested = set(source_ids)
    by_name = {}
    for response in responses:
        if (not isinstance(response, dict) or not isinstance(response.get("path"), str)
                or not isinstance(response.get("sha256"), str)):
            raise ValueError("retained neighbour response binding is malformed")
        name = response["path"]
        if Path(name).name != name:
            raise ValueError("retained neighbour responses must be plain filenames inside the output directory")
        path = output / name
        if path.is_symlink() or not path.resolve().is_relative_to(output.resolve()) or not path.is_file():
            raise ValueError("retained neighbour responses must be regular files inside the output directory")
        if name in by_name:
            raise ValueError("retained neighbour response is duplicated")
        body = path.read_bytes()
        if hashlib.sha256(body).hexdigest() != response["sha256"]:
            raise ValueError(f"retained neighbour response changed: {name}")
        by_name[name] = (response, body)
    chunks, bound = {}, {}
    for source_id, binding in source_queries.items():
        if not isinstance(binding, dict) or binding.get("response") not in by_name:
            raise ValueError("retained neighbour source query does not bind a retained response")
        # A response is validated against every source it was requested for,
        # then only the currently requested sources' rows are reused.
        bound.setdefault(binding["response"], []).append(source_id)
        if source_id in requested:
            chunks.setdefault(binding["response"], []).append(source_id)
    retained_responses, retained_source_queries, rows = [], {}, []
    for name, (response, body) in by_name.items():
        chunk = chunks.get(name)
        if not chunk:
            continue
        original_ids = response.get("source_ids", bound[name])
        if (not isinstance(original_ids, list) or any(gaia_identifier(sid) != sid for sid in original_ids)
                or len(original_ids) != len(set(original_ids)) or not set(bound[name]).issubset(original_ids)):
            raise ValueError("retained neighbour response has inconsistent requested source identities")
        # A retry can narrow the scene without narrowing the raw response's
        # request. Keep that original scope so the next retry can reparse it.
        retained_responses.append(
            {**response, "source_ids": original_ids} if set(chunk) != set(original_ids) else response)
        retained_source_queries.update({source_id: source_queries[source_id] for source_id in chunk})
        try:
            parsed_rows = neighbor_rows(body, table, columns, original_ids, uri=response.get("uri", ""))
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            raise ValueError(f"retained neighbour response {name} is not reusable: {exc}") from exc
        wanted = set(chunk)
        rows.extend(row for row in parsed_rows if gaia_identifier(row["source_id"]) in wanted)
    if not retained_responses:
        return [], [], {}, None
    previous = {
        "status": query.get("status"),
        "reason": query.get("reason"),
        "query": query.get("query"),
        "uri": query.get("uri"),
        "backend": query.get("backend"),
        "backends": list(query.get("backends") or []),
        "failed_backends": list(query.get("failed_backends") or []),
        "responses": len(responses),
        "source_queries": len(source_queries),
        "reused_responses": len(retained_responses),
        "reused_sources": len(retained_source_queries),
    }
    return rows, retained_responses, retained_source_queries, previous


def fetch_neighbor_table(output_dir, service, *, table, columns, source_ids, response_name, backends,
                         async_fetch=None, retained_query=None, cone=None):
    """Retain complete source-associated table responses or explicitly defer.

    ``retained_query`` is a previous record for this exact table and column
    list, with response paths relative to ``output_dir``. Its complete
    responses are reparsed from their original VOTable bytes and reused, so a
    retry requests only the source chunks those responses do not cover. The
    new record keeps the retained bindings and their provenance beside a
    ``retained_from`` block describing the previous attempt.

    Every received body is written to ``output_dir``; only a body that
    validates is bound in ``responses``/``source_queries`` (a malformed one is
    listed in ``rejected_responses``), so a later retry can reuse the record.
    A malformed body, unexpected columns (wrong release or schema) and duplicate
    or unrequested identities are rejected before backend selection, so an
    equivalent later backend is still tried and produces distinct recorded reasons.
    ``backends`` is a non-empty sequence of ``(name, TAP sync URL)``.
    """
    output_dir = Path(output_dir)
    if async_fetch is None:
        async_fetch = fetch_shboost_async
    if Path(response_name).name != response_name or not response_name.endswith(".xml"):
        raise ValueError("response name must be a plain .xml filename")
    if not backends:
        raise ValueError("neighbour table acquisition needs at least one backend")
    record = {"table": table, "query": None, "columns": list(columns), "uri": backends[0][1],
              "status": "not-needed" if not source_ids else "available", "backend": None, "backends": [],
              "failed_backends": [], "response": None, "responses": [], "chunk_size": NEIGHBOR_QUERY_CHUNK_SIZE,
              "source_queries": {}}
    if not source_ids:
        return record, [], None
    source_ids = [gaia_identifier(value) for value in source_ids]
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("neighbour table source identities must be unique")
    rows = []
    retained_rows, retained_responses, retained_source_queries, previous = _retained_neighbor_responses(
        output_dir, retained_query, table, columns, source_ids)
    if previous is not None:
        record.update(query=previous["query"], uri=previous["uri"] or record["uri"],
                      backend=previous["backend"], retained_from=previous)
    record["responses"] = retained_responses
    record["response"] = retained_responses[0] if retained_responses else None
    record["source_queries"] = retained_source_queries
    rows.extend(retained_rows)
    missing = [source_id for source_id in source_ids if source_id not in retained_source_queries]
    # A retry must not overwrite a retained response, so its chunk index
    # continues after the highest retained one.
    chunk_offset = max(
        (binding.get("chunk") for binding in retained_source_queries.values()
         if isinstance(binding.get("chunk"), int) and not isinstance(binding.get("chunk"), bool)),
        default=-1,
    ) + 1
    used_names = {response["path"] for response in retained_responses}
    # Large AIP SHBoost IN lists timed out. Keep the batching bounded and
    # retain the known exact-ID fallback for a service that rejects a group.
    chunk_size = 8 if table == SHBOOST_TABLE else NEIGHBOR_QUERY_CHUNK_SIZE
    record["chunk_size"] = chunk_size
    chunks = [missing[start:start + chunk_size] for start in range(0, len(missing), chunk_size)]
    for position, chunk in enumerate(chunks):
        chunk_index = chunk_offset + position
        if table == SHBOOST_TABLE and len(chunk) == 1:
            query = f"SELECT {','.join(columns)} FROM {table} WHERE source_id={chunk[0]}"
        else:
            query = f"SELECT {', '.join(columns)} FROM {table} WHERE source_id IN ({', '.join(chunk)})"
        arguments = urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "QUERY": query})
        record["query"] = query
        body = body_rows = None
        last_failure = None
        split_attempt = None
        for backend_name, base_url in backends:
            # The two ASU mirrors use the same published aliases; TAP uses ADQL.
            if vizier.is_asu(base_url):
                try:
                    mirror_table, fields = _vizier_neighbor_fields(table, columns)
                except ValueError as exc:
                    record["backends"].append({"backend": backend_name, "chunk": chunk_index, "uri": base_url,
                                               "status": "unavailable", "reason": str(exc)})
                    continue
                url = vizier.exact_id_url(base_url, mirror_table, fields, "source_id", chunk, cone=cone)
            elif backend_name == "vizier-shboost":
                url = _vizier_shboost_url(columns, chunk, base_url)
            else:
                url = base_url + "?" + arguments
            accepted_backend = backend_name
            body, backend, attempt_failure = catalog_attempt(service, backend_name, url)
            record["uri"] = url
            backend["chunk"] = chunk_index
            # Decisions below use this attempt's failure only, never one left by an earlier chunk.
            if attempt_failure is not None:
                last_failure = attempt_failure
            record["backends"].append(backend)
            if (body is None and table == SHBOOST_TABLE and backend_name == "gaia-aip"
                    and len(chunk) > 1 and attempt_failure is not None
                    and (attempt_failure.category == "read_timeout"
                         or (attempt_failure.category == "http_status" and attempt_failure.http_status == 400))):
                # Try CDS for the whole batch before retrying one source at a time.
                split_attempt = backend
                continue
            # A read timeout and an HTTP 400 refusal both fail the sync connection, not the query.
            if (body is None and table == SHBOOST_TABLE and backend_name == "gaia-aip"
                    and attempt_failure is not None
                    and (attempt_failure.category == "read_timeout"
                         or (attempt_failure.category == "http_status" and attempt_failure.http_status == 400))
                    and async_fetch):
                async_record = {"backend": "gaia-aip-async", "chunk": chunk_index, "uri": base_url}
                try:
                    body, async_url = async_fetch(service, query)
                except (RuntimeError, ValueError, TimeoutError) as exc:
                    async_record.update(status="unavailable", reason=f"{type(exc).__name__}: {exc}")
                else:
                    record["uri"] = async_url
                    accepted_backend = "gaia-aip-async"
                    async_record.update(status="available", uri=async_url)
                record["backends"].append(async_record)
                backend = async_record
            if body is not None:
                # An HTTP-success body is only this backend's candidate answer;
                # a maintenance page or another release must not end the search
                # before an equivalent backend is asked.
                try:
                    body_rows = neighbor_rows(body, table, columns, chunk, uri=record["uri"])
                except (ValueError, KeyError, TypeError, RuntimeError) as exc:
                    reason = f"{type(exc).__name__}: {exc}"
                    backend.update(status="unavailable", reason=reason)
                    rejected_name = "{0}_rejected_chunk{1:02d}_{2}.xml".format(
                        response_name.removesuffix(".xml"), chunk_index, uuid4().hex[:8])
                    write_bytes(output_dir / rejected_name, body)
                    record.setdefault("rejected_responses", []).append({
                        "path": rejected_name, "sha256": hashlib.sha256(body).hexdigest(),
                        "source_ids": chunk, "backend": accepted_backend, "uri": record["uri"],
                    })
                    body = body_rows = None
                else:
                    record["backend"] = accepted_backend
                    break
        if body is None:
            if split_attempt is not None:
                split_attempt["recovery"] = "retry-exact-source"
                chunks.extend([source_id] for source_id in chunk)
                continue
            record.update(status="unavailable", reason=f"no backend returned a usable response for chunk {chunk_index}")
            break
        source_query = {"uri": record["uri"], "backend": record["backend"], "chunk": chunk_index,
                        "retrieved_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")}
        name = (response_name if len(chunks) == 1 and not retained_responses
                else response_name.replace(".xml", "_part{0:02d}.xml".format(chunk_index)))
        if name in used_names:
            raise ValueError("neighbour response name collides with a retained response")
        used_names.add(name)
        write_bytes(output_dir / name, body)
        response = {"path": name, "sha256": hashlib.sha256(body).hexdigest(), "uri": record["uri"]}
        for source_id in chunk:
            record["source_queries"][source_id] = {**source_query, "response": name}
        record["responses"].append(response)
        if len(record["responses"]) == 1:
            record["response"] = record["responses"][0]
        rows.extend(body_rows)
    failures = [attempt for attempt in record["backends"] if attempt["status"] == "unavailable"]
    record["failed_backends"] = list(dict.fromkeys(attempt["backend"] for attempt in failures))
    if record["status"] == "unavailable":
        record["reason"] += "; " + "; ".join(
            f"{attempt['backend']} (chunk {attempt['chunk']}): {attempt['reason']}" for attempt in failures
        )
        return record, None, last_failure
    record["status"] = "available"
    record["row_count"] = len(rows)
    return record, rows, None


def _retained_host_record(output, source_ids):
    """Resume only the newest record for this exact request, including old failed attempts.

    An unreadable or malformed record cannot be resumed and is skipped (left
    in place); a symlinked record is refused.
    """
    for path in sorted(output.glob("host_tables_*.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True):
        if path.is_symlink():
            raise ValueError("retained host table records may not be symlinks")
        try:
            record = json.loads(path.read_text())
        except (OSError, UnicodeError, ValueError):
            continue
        if isinstance(record, dict) and record.get("source_ids") == source_ids:
            record["record_path"] = path.name
            return record
    return None


def _retained_host_rows(output, query, table, columns, source_ids):
    """Reparse the original responses; never trust cached normalized stellar values."""
    if query["table"] != table:
        raise ValueError("retained host table release differs from the request")
    if query["columns"] != list(columns):
        raise ValueError("retained host table columns differ from the request")
    if set(query["source_queries"]) != set(source_ids):
        raise ValueError("retained host table does not cover the requested source identities")
    rows, seen = [], set()
    for response in query["responses"]:
        name = response["path"]
        path = output / name
        if Path(name).name != name or path.is_symlink() or not path.resolve().is_relative_to(output.resolve()):
            raise ValueError("retained host responses must be regular files inside the output directory")
        if name in seen:
            raise ValueError("retained host response is duplicated")
        seen.add(name)
        chunk = [sid for sid in source_ids if query["source_queries"][sid]["response"] == name]
        if not chunk:
            raise ValueError("retained host response has no associated source query")
        body = path.read_bytes()
        if hashlib.sha256(body).hexdigest() != response["sha256"]:
            raise ValueError(f"retained host response changed: {name}")
        rows.extend(neighbor_rows(body, table, columns, chunk, uri=response.get("uri", "")))
    if seen != {q["response"] for q in query["source_queries"].values()}:
        raise ValueError("retained host table is missing a response")
    return rows


def neighbor_backends(service, table, *, cone=None):
    """Choose same-release hosts; a cone can constrain ASU but is not required for exact IDs."""
    aip = ("gaia-aip", service.AIP_GAIA_TAP_URL)
    mirrors = vizier.VIZIER_MIRRORS
    if table == GAIA_DR3_AP_TABLE:
        return (("esa-tap", service.ESA_GAIA_TAP_URL), *mirrors, aip,
                ("gaia-ari", AcquisitionTransport.ARI_GAIA_TAP_URL))
    if table == SHBOOST_TABLE:
        return (*mirrors, aip, ("vizier-shboost", VIZIER_SHBOOST_TAP_URL))
    if table == STARHORSE_EDR3_TABLE:
        return (aip, *mirrors)
    if table == GAIA_DR3_SOURCE_TABLE:
        # Only the Gaia archive serves the source table; a single catalogue
        # project must not be mixed with a mirror of another projection.
        return (("esa-tap", service.ESA_GAIA_TAP_URL), aip,
                ("gaia-ari", AcquisitionTransport.ARI_GAIA_TAP_URL))
    raise ValueError(f"no neighbour backends for {table}")


def acquire_host_tables(output_dir, service, source_ids, *, cone=None):
    """Fetch complete source-associated Gaia, StarHorse and SHBoost host records.

    Resumes the newest ``host_tables_*.json`` for the same source list: complete
    tables are reparsed from their retained responses, and an incomplete one
    reuses its completed chunks (``retained_query``). Each invocation writes a
    new record linked by ``resumed_from``, so retries never erase an earlier
    failure. The new record is updated after each table, so an interrupted run
    resumes from the last completed table without refetching retained responses.
    """
    output = Path(output_dir)
    ids = [gaia_identifier(value) for value in source_ids]
    if len(ids) != len(set(ids)):
        raise ValueError("host source identities must be unique")
    retained = _retained_host_record(output, ids)
    retrieval_id = uuid4().hex
    record_name = f"host_tables_{retrieval_id}.json"
    result = {"status": "in-progress", "source_ids": ids, "queries": {},
              "sources": {sid: {} for sid in ids}, "record_path": record_name}
    if retained is not None:
        result["resumed_from"] = retained["record_path"]
    tables = (
        ("gaia", GAIA_DR3_AP_TABLE, GAIA_AP_COLUMNS, f"gaia_ap_{retrieval_id}.xml",
         gaia_ap_entry),
        ("starhorse", STARHORSE_EDR3_TABLE, STARHORSE_COLUMNS, f"starhorse_{retrieval_id}.xml",
         starhorse_entry),
        ("shboost", SHBOOST_TABLE, SHBOOST_COLUMNS, f"host_shboost_{retrieval_id}.xml",
         shboost_entry),
    )
    for label, table, columns, name, normalize in tables:
        backends = neighbor_backends(service, table, cone=cone)
        query = (retained.get("queries") or {}).get(label) if retained is not None else None
        if isinstance(query, dict) and query.get("status") in {"available", "not-needed"}:
            rows = _retained_host_rows(output, query, table, columns, ids)
            failure = None
        else:
            query, rows, failure = fetch_neighbor_table(output, service, table=table, columns=columns,
                                                       source_ids=ids, response_name=name, backends=backends,
                                                        retained_query=query if isinstance(query, dict) else None,
                                                        cone=cone)
        result["queries"][label] = query
        if rows is None:
            endpoints = ", ".join(url for _, url in backends)
            detail = query.get("reason") or (failure.reason if failure is not None else "no complete response")
            result.update(status="unavailable", reason=f"{label} host table unavailable at {endpoints}: {detail}")
            if failure is not None:
                result["network_failure"] = failure.to_manifest()
            write_json(output / record_name, result)
            error = AcquisitionError(result["reason"], retryable=bool(failure and failure.retryable))
            error.network_failure = failure
            raise error
        by_id = {gaia_identifier(row["source_id"]): row for row in rows}
        for sid in ids:
            row = by_id.get(sid)
            try:
                result["sources"][sid][label] = normalize(row)
            except (ValueError, TypeError, KeyError) as exc:
                result["sources"][sid][label] = None
                result["sources"][sid][label + "_refusal"] = f"{type(exc).__name__}: {exc}"
        write_json(output / record_name, result)
    result["status"] = "available"
    write_json(output / record_name, result)
    return result


def fetch_shboost_async(service, query):
    """Run a bounded read-only TAP UWS query and retain its result bytes.

    Used when the AIP sync endpoint refuses a SHBoost query with HTTP 400 or its
    read times out. The job runs at most 90 s; requests carry the service policy's User-Agent and
    timeout. ``_update`` is pyvo's polling call (its public ``wait`` differs
    across supported pyvo versions). The result is fetched
    through ``service`` so its download bounds apply.
    """
    import time
    from functools import partial
    import requests
    import pyvo

    policy = getattr(service, "policy", None)
    if policy is not None and not policy.allow_network:
        raise AcquisitionError("network access is disabled by policy")
    timeout = 30.0 if policy is None else min(30.0, float(policy.timeout_seconds))
    try:
        with requests.Session() as session:
            session.request = partial(session.request, timeout=timeout)
            if policy is not None:
                session.headers["User-Agent"] = request_user_agent(policy)
            if not service.AIP_GAIA_TAP_URL.endswith("/sync"):
                raise RuntimeError("AIP TAP URL is not a /sync endpoint; its UWS base is unknown")
            tap = pyvo.dal.TAPService(service.AIP_GAIA_TAP_URL.removesuffix("/sync"), session=session)
            with tap.submit_job(query) as job:
                job.run()
                deadline = time.monotonic() + 90
                while job.phase not in {"COMPLETED", "ERROR", "ABORTED"}:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("SHBoost asynchronous query exceeded 90 seconds")
                    job._update(wait_for_statechange=True, timeout=min(timeout, remaining))
                job.raise_if_error()
                url = job.result_uri
                body = service._http_get_bytes(url, "application/xml")
                if body is None:
                    raise RuntimeError("SHBoost asynchronous result download failed")
                return body, url
    except (requests.RequestException, pyvo.dal.DALAccessError) as exc:
        raise RuntimeError(f"SHBoost async archive query failed: {type(exc).__name__}: {exc}") from exc
