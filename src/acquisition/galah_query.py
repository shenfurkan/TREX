"""The GALAH DR3 services: targeted queries, retained answers and the shared release."""

import json
import math
import os
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from uuid import uuid4

from trex.runtime import transport
from trex.acquisition import vizier
from trex.acquisition.identity import gaia_identifier as _gaia_identifier
from trex.runtime.storage import write_bytes, write_json
from trex.runtime.transport import AcquisitionError, AcquisitionFailure
from trex.acquisition.votable import parse_votable_bytes


# Canonical retained-row fields, shared by FITS and targeted-service rows.
GALAH_DR3_FIELDS = (
    "sobject_id", "dr2_source_id", "dr3_source_id", "flag_sp", "flag_fe_h",
    "fe_h", "e_fe_h", "snr_c3_iraf",
)
# Data Central's live main-star table columns; its source_id is Gaia DR2.
GALAH_DR3_TARGETED_FIELDS = (
    "sobject_id", "source_id", "flag_sp", "flag_fe_h", "fe_h", "e_fe_h", "snr_c3_iraf",
)
GALAH_DR3_URL = (
    "https://cloud.datacentral.org.au/teamdata/GALAH/public/GALAH_DR3/"
    "GALAH_DR3_main_allstar_v2.fits"
)
GALAH_DR3_TAP_URL = "https://datacentral.org.au/vo/tap/sync"
GALAH_DR3_TAP_TABLE = "galah_dr3.main_star"
GALAH_DR3_SERVICE_RELEASE = "GALAH DR3 (Data Central TAP main_star)"
# 80 full-width IDs keep the sync request below the 2 KiB POST switch.
GALAH_DR3_TAP_BATCH_SIZE = 80
GALAH_DR3_TAP_BUDGET_SECONDS = 300.0
GALAH_DR3_TAP_ATTEMPTS = 3
GALAH_DR3_TAP_BACKOFF_SECONDS = 2.0
GALAH_DR3_TAP_BACKOFF_MAX_SECONDS = 64.0
GALAH_DR3_TAP_MAXREC = 10000
GALAH_DR3_UWS_SECONDS = 90.0


def _failure_detail(failure):
    """One-line diagnostic for either repository's transport-failure object."""
    if failure is None:
        return "no transport diagnostic"
    reason = getattr(failure, "reason", None)
    if not isinstance(reason, str) or not reason:
        message = getattr(failure, "message", None)
        if callable(message):
            try:
                produced = message()
            except (TypeError, ValueError, KeyError, AttributeError):
                # An embedding failure object's diagnostic method is external;
                # its malformed output falls back to the manifest, while an
                # unexpected defect stays visible.
                produced = None
            if isinstance(produced, str) and produced:
                reason = produced
    if not isinstance(reason, str) or not reason:
        manifest = getattr(failure, "to_manifest", None)
        if callable(manifest):
            try:
                produced = manifest().get("message")
            except (TypeError, ValueError, KeyError, AttributeError):
                # The external failure object's manifest is diagnostic only;
                # a malformed one falls back to the failure type, while an
                # unexpected defect stays visible.
                produced = None
            if isinstance(produced, str) and produced:
                reason = produced
    category = getattr(failure, "category", None)
    if isinstance(reason, str) and reason:
        return f"{category}: {reason}" if category else reason
    return type(failure).__name__


# Retryable provider/transport categories, which the classifier treats as an outage.
_GALAH_DR3_OUTAGE_CATEGORIES = frozenset({
    "connect_timeout", "read_timeout", "incomplete_transfer", "dns",
    "tls_transport", "rate_limit", "service_error", "provider", "provider_error",
})


def _galah_dr3_classification(failure):
    """Return the classification of one failed GALAH TAP request.

    ``outage`` is a retryable transport, provider or 5xx failure.
    ``malformed-request`` is a 4xx rejection: the archive refused this ADQL or
    this caller, so the same request cannot succeed unchanged (401/403 are
    refusals, not weather). ``tls_verification`` keeps its separate
    non-retryable class because a trust failure is never fixed by waiting.
    Anything else stays ``unclassified``; an operational defect is not
    relabelled as an outage.
    """
    category = getattr(failure, "category", None)
    if category in _GALAH_DR3_OUTAGE_CATEGORIES:
        return "outage"
    if category == "http_status":
        status = getattr(failure, "http_status", None)
        if isinstance(status, int) and 400 <= status < 500:
            return "malformed-request"
        if getattr(failure, "retryable", False):
            return "outage"
        return "unclassified"
    if category == "tls_verification":
        return "tls_verification"
    return "unclassified"


def _galah_dr3_tap_response(release, url, query, deadline):
    """Fetch one batch under the ladder deadline, preserving the sync failure on UWS recovery.

    Returns ``(body, record, failure)``.  ``record`` states the budget, the
    attempts used, the elapsed monotonic seconds and which bound stopped the
    loop: ``None`` when a body arrived, otherwise ``budget``, ``attempts``,
    ``classification`` or ``async-fallback``. ``classification`` is ``answered`` when a body arrived
    (the caller adds ``empty-answer`` when the parsed table has no rows), else
    the classification of the last failure.  One attempt is one ``_http_get_bytes``
    call, so an embedding service's own per-request retry policy stays inside an
    attempt.
    """
    started = time.monotonic()
    attempts, body, failure, bounded_by = 0, None, None, None
    result_uri, async_error = None, None
    while True:
        if time.monotonic() >= deadline:
            bounded_by = "budget"
            break
        attempts += 1
        before = len(release.service.transport_failures)
        body = release.service._http_get_bytes(url, "application/xml")
        if body is not None:
            break
        failure = (release.service.transport_failures[-1]
                   if len(release.service.transport_failures) > before else None)
        if (_galah_dr3_classification(failure) != "outage"
                or not getattr(failure, "retryable", False)):
            bounded_by = "classification"
            break
        now = time.monotonic()
        if now >= deadline:
            bounded_by = "budget"
            break
        fetch_async = getattr(release.service, "fetch_tap_async", None)
        if getattr(failure, "category", None) == "read_timeout" and fetch_async is not None:
            try:
                body, result_uri = fetch_async(
                    GALAH_DR3_TAP_URL, query, deadline=min(deadline, now + GALAH_DR3_UWS_SECONDS),
                    maxrec=GALAH_DR3_TAP_MAXREC,
                )
            except AcquisitionError as exc:
                bounded_by = "async-fallback"
                async_error = str(exc)
            break
        if attempts >= GALAH_DR3_TAP_ATTEMPTS:
            bounded_by = "attempts"
            break
        delay = min(GALAH_DR3_TAP_BACKOFF_MAX_SECONDS,
                    GALAH_DR3_TAP_BACKOFF_SECONDS * 2 ** (attempts - 1))
        transport.sleep_before_retry(min(delay, deadline - now))
    record: dict[str, Any] = {
        "budget_seconds": GALAH_DR3_TAP_BUDGET_SECONDS,
        "attempts": attempts,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "bounded_by": bounded_by,
        "classification": "answered" if body is not None else _galah_dr3_classification(failure),
    }
    if failure is not None:
        last = {"retryable": bool(getattr(failure, "retryable", False)),
                "reason": _failure_detail(failure)}
        category = getattr(failure, "category", None)
        if category is not None:
            last["category"] = category
        status = getattr(failure, "http_status", None)
        if isinstance(status, int):
            last["http_status"] = status
        record["last_failure"] = last
    if result_uri is not None:
        record["result_uri"] = result_uri
    if async_error is not None:
        record["async_error"] = async_error
    return body, record, failure


@dataclass(frozen=True)
class GalahTargetedRelease:
    """A cold-cache GALAH handle that resolves rows through the documented TAP table."""

    cache_dir: Path
    service: Any
    identity: dict


class _GalahTargetedQueryError(ValueError):
    def __init__(self, message, failure):
        super().__init__(message)
        self.network_failure = failure


def galah_shared_release(cache_dir, service, *, download=False):
    """Return the retained official release or a documented targeted-service handle.

    A retained ``GALAH_DR3_main_allstar_v2.fits`` remains the preferred source:
    its sibling ``.retrieval.json`` records URL, UTC retrieval date and size, and
    a size mismatch (an interrupted download) is refused. With no retained
    release the default returns ``GalahTargetedRelease``: ``galah_dr3_rows`` then
    queries only the requested Gaia DR2 counterparts in
    ``galah_dr3.main_star`` and retains the raw VOTable. No implicit bulk
    download occurs. Explicit ``download=True`` still stages the official FITS
    through ``service.download(url, path)`` for callers that deliberately keep
    that option.

    The targeted identity before its row query names the documented service,
    table and release, with ``bytes=None`` because no response exists yet;
    ``galah_dr3_rows`` fills the response URL, UTC time and byte count in the
    same mapping and binds them in the matched-row artifact.
    """
    root = Path(cache_dir)
    path = root / "GALAH_DR3_main_allstar_v2.fits"
    receipt = path.with_suffix(".retrieval.json")
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("GALAH shared release must be a regular file inside the catalogue cache")
    if not path.exists() and not download:
        identity = {
            "url": GALAH_DR3_TAP_URL,
            "table": GALAH_DR3_TAP_TABLE,
            "release": GALAH_DR3_SERVICE_RELEASE,
            "row_space": "votable_response",
            "retrieved_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "bytes": None,
        }
        return GalahTargetedRelease(root, service, identity), identity
    if not path.exists():
        before = len(service.transport_failures)
        result = service.download(GALAH_DR3_URL, path)
        if result is None or not path.is_file():
            failure = service.transport_failures[-1] if len(service.transport_failures) > before else None
            detail = "" if failure is None else f"; {_failure_detail(failure)}"
            error = AcquisitionError(
                f"GALAH download returned no completed release from {GALAH_DR3_URL} to {path}{detail}",
                retryable=bool(failure and failure.retryable))
            error.network_failure = failure
            raise error
        write_json(receipt, {
            "url": GALAH_DR3_URL, "retrieved_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "bytes": path.stat().st_size,
        })
    if not path.is_file() or receipt.is_symlink() or not receipt.is_file():
        raise ValueError("GALAH release requires its URL/retrieval-date record")
    try:
        metadata = json.loads(receipt.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError("GALAH release URL/retrieval-date record is unreadable") from exc
    if (not isinstance(metadata, dict) or metadata.get("url") != GALAH_DR3_URL
            or not isinstance(metadata.get("retrieved_utc"), str) or not metadata["retrieved_utc"]
            or type(metadata.get("bytes")) is not int
            or metadata.get("bytes") != path.stat().st_size):
        raise ValueError("GALAH release URL/retrieval-date record does not match the retained release")
    try:
        retrieved = datetime.fromisoformat(metadata["retrieved_utc"])
    except ValueError as exc:
        raise ValueError("GALAH release retrieval date must be UTC") from exc
    if retrieved.utcoffset() != timedelta(0):
        raise ValueError("GALAH release retrieval date must be UTC")
    return path, metadata


def _retain_galah_response(output_dir, uri, retrieved_utc, size, response_path):
    source = Path(response_path)
    if source.is_symlink() or not source.is_file() or source.stat().st_size != size:
        raise ValueError("GALAH targeted response is missing or does not match its byte record")
    name = f"galah_service_{uuid4().hex}.xml"
    write_bytes(output_dir / name, source.read_bytes())
    source.unlink(missing_ok=True)
    return {"path": name, "uri": uri, "retrieved_utc": retrieved_utc, "bytes": size}


def retain_galah_rows(output_dir, rows, metadata, associations):
    """Retain matched rows and raw answers; ``rows=None`` retains failed-query evidence only."""
    identity = {key: metadata[key] for key in ("url", "retrieved_utc", "bytes")}
    for key in ("table", "release", "row_space"):
        if key in metadata:
            identity[key] = metadata[key]
    output_dir = Path(output_dir)
    batches = []
    for entry in metadata.get("response_batches", []):
        batch = {key: value for key, value in entry.items() if key not in ("response_path", "rejected_responses")}
        if "response_path" in entry:
            batch["response"] = _retain_galah_response(
                output_dir, entry["uri"], entry["retrieved_utc"], entry["bytes"], entry["response_path"])
        if entry.get("rejected_responses"):
            batch["rejected_responses"] = [
                {**_retain_galah_response(output_dir, item["uri"], item["retrieved_utc"],
                                          item["bytes"], item["response_path"]),
                 "backend": item["backend"], "reason": item["reason"]}
                for item in entry["rejected_responses"]
            ]
        batches.append(batch)
    raw_response = None
    response_path = metadata.get("response_path")
    if response_path is not None:
        raw_response = _retain_galah_response(
            output_dir, identity["url"], identity["retrieved_utc"], identity["bytes"], response_path)
    if rows is None:
        return {"release": identity, "batches": batches,
                **({"response": raw_response} if raw_response is not None else {})}
    payload = {
        "schema_version": 1, "release": identity, "fields": list(GALAH_DR3_FIELDS),
        "rows": rows,
        "associations": {
            source_id: {"status": entry["status"], "row_index_zero_based": entry.get("row", {}).get(
                "row_index_zero_based")} for source_id, entry in associations.items()
        },
    }
    if raw_response is not None:
        payload["response"] = raw_response
    if batches:
        payload["batches"] = batches
    name = f"galah_rows_{uuid4().hex}.json"
    write_json(output_dir / name, payload)
    artifact = {"path": name, "release": identity}
    if raw_response is not None:
        artifact["response"] = raw_response
    if batches:
        artifact["batches"] = batches
    return artifact


def _galah_query(dr2):
    query = (f"SELECT {','.join(GALAH_DR3_TARGETED_FIELDS)} FROM {GALAH_DR3_TAP_TABLE} "
             "WHERE source_id IN (" + ",".join(dr2) + ")")
    url = GALAH_DR3_TAP_URL + "?" + urlencode({
        "REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "MAXREC": str(GALAH_DR3_TAP_MAXREC),
        "QUERY": query,
    })
    return query, url


def _galah_mirror_urls(ids):
    return {backend: vizier.exact_id_url(endpoint, vizier.GALAH, vizier.GALAH_FIELDS, "source_id", ids)
            for backend, endpoint in vizier.VIZIER_MIRRORS}


def _stage_galah_body(body, backend, uri):
    descriptor, name = tempfile.mkstemp(prefix="galah_dr3_tap_", suffix=".xml")
    os.close(descriptor)
    write_bytes(Path(name), body)
    return {"uri": uri, "backend": backend, "bytes": len(body), "response_path": name,
            "retrieved_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")}


def _galah_targeted_rows(release, _dr3_ids, dr2_ids):
    """Query every selected DR2 identifier; an unanswered batch stops the GALAH rung."""
    dr2 = list(dict.fromkeys(_gaia_identifier(value) for value in dr2_ids))
    if not dr2:
        return []
    deadline = time.monotonic() + GALAH_DR3_TAP_BUDGET_SECONDS
    batches = []
    rows = []
    release.identity["response_batches"] = batches
    for offset in range(0, len(dr2), GALAH_DR3_TAP_BATCH_SIZE):
        ids = dr2[offset:offset + GALAH_DR3_TAP_BATCH_SIZE]
        query, url = _galah_query(ids)
        batch = {"query_uri": url, "source_ids": ids, "status": "unavailable"}
        batches.append(batch)
        body, record, failure = _galah_dr3_tap_response(release, url, query, deadline)
        release.identity["transport"] = batch["transport"] = record
        failures = record.setdefault("backend_failures", [])
        routes = {"datacentral": record.get("result_uri", url), **_galah_mirror_urls(ids)}
        for backend, uri in routes.items():
            if backend == "datacentral":
                attempt = {"backend": backend, "uri": uri, "reason": (
                    record.get("async_error") or _failure_detail(failure))}
            else:
                body, attempt, mirror_failure = transport.catalog_attempt(release.service, backend, uri)
                failure = mirror_failure or failure
            if body is None:
                failures.append(attempt)
                continue
            try:
                answered = parse_galah_response(body, uri=uri)
                _bind_galah_batch_rows(answered, ids, len(rows))
            except (ValueError, TypeError, KeyError) as exc:
                failures.append({"backend": backend, "uri": uri, "reason": str(exc)})
                batch.setdefault("rejected_responses", []).append({
                    **_stage_galah_body(body, backend, uri), "reason": str(exc),
                })
                failure = AcquisitionFailure(backend, "provider", True, 1, str(exc), None, type(exc).__name__)
            else:
                break
        else:
            detail = "; ".join(f"{item['backend']}: {item['reason']}" for item in failures)
            raise _GalahTargetedQueryError(
                f"GALAH targeted query did not complete: {record['classification']} after "
                f"{record['attempts']} attempt(s) in {record['elapsed_seconds']} s "
                f"(bounded by {record['bounded_by']}; {detail})",
                failure,
            )
        batch.update(_stage_galah_body(body, backend, uri))
        rows.extend(answered)
        batch["status"] = "available"
        record["answering_backend"] = backend
        record["answer_classification"] = "answered" if answered else "empty-answer"
        if backend == "datacentral":
            record["classification"] = record["answer_classification"]
    if (len(batches) == 1 and batches[0]["uri"] == batches[0]["query_uri"]
            and not batches[0].get("rejected_responses")):
        # Preserve the original single-response contract and old retained receipts.
        only = batches[0]
        release.identity.update(url=only["query_uri"], **{
            key: only[key] for key in ("bytes", "retrieved_utc", "response_path")})
        del release.identity["response_batches"]
    else:
        release.identity.update(bytes=sum(entry["bytes"] for entry in batches), row_space="votable_batches")
    return rows


def _bind_galah_batch_rows(rows, ids, offset):
    if any(row["dr2_source_id"] not in ids for row in rows):
        raise ValueError("GALAH targeted response contains an unrequested Gaia source")
    pairs = [(row["dr2_source_id"], row["sobject_id"]) for row in rows]
    if len(pairs) != len(set(pairs)):
        raise ValueError("GALAH targeted response contains a duplicate Gaia/GALAH identity pair")
    for row in rows:
        row["row_index_zero_based"] += offset


def replay_galah_batches(batches, read_body):
    """Rebuild global row indices from complete exact-ID response batches in acquisition order."""
    if not isinstance(batches, list) or not batches:
        raise ValueError("GALAH response batches are missing")
    seen = set()
    rows = []
    total_bytes = 0
    for batch in batches:
        if not isinstance(batch, dict) or not isinstance(batch.get("source_ids"), list):
            raise ValueError("GALAH response has no exact source identifier list")
        ids = [_gaia_identifier(value) for value in batch["source_ids"]]
        _, query_uri = _galah_query(ids)
        if (not ids or len(set(ids)) != len(ids) or seen.intersection(ids) or len(ids) > GALAH_DR3_TAP_BATCH_SIZE
                or batch["status"] != "available" or batch["query_uri"] != query_uri):
            raise ValueError("GALAH response does not bind a complete exact-ID batch")
        seen.update(ids)
        response = batch["response"]
        details = batch["transport"]
        if not isinstance(response, dict) or not isinstance(details, dict):
            raise ValueError("GALAH response has no complete transport binding")
        name = response["path"]
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".xml"):
            raise ValueError("GALAH raw batch path must be a filename beside the row artifact")
        body = read_body(name)
        backend = batch.get("backend", "datacentral")
        expected_uri = (details.get("result_uri", query_uri) if backend == "datacentral"
                        else _galah_mirror_urls(ids).get(backend))
        if (body is None or not len(body) == batch["bytes"] == response["bytes"]
                or expected_uri is None or response["uri"] != expected_uri
                or response["retrieved_utc"] != batch["retrieved_utc"]):
            raise ValueError("GALAH raw batch answer does not match its retained binding")
        total_bytes += len(body)
        answered = parse_galah_response(body, uri=expected_uri)
        _bind_galah_batch_rows(answered, ids, len(rows))
        rows.extend(answered)
    return rows, seen, total_bytes


def parse_galah_response(body, *, uri=""):
    """Validate Data Central's native TAP columns and DR2 identities.

    Returns rows in response order with zero-based response indices. The
    service's ``source_id`` is Gaia DR2; ``dr2_source_id`` carries it and
    ``dr3_source_id`` stays None until the caller's bidirectional neighbourhood
    check resolves the DR3 identity. Missing abundances remain None; malformed
    columns and incomplete TAP responses raise ValueError. No network or cache
    is used during retained replay.
    """
    if vizier.is_asu(uri):
        rows = vizier.mapped_votable(body, vizier.GALAH, vizier.GALAH_FIELDS)
    else:
        parsed = parse_votable_bytes(body)
        table = parsed["table"]
        if set(table.colnames) != set(GALAH_DR3_TARGETED_FIELDS):
            raise ValueError("GALAH targeted response does not contain exactly the required columns")
        for key in ("sobject_id", "source_id"):
            dtype = table[key].dtype
            if dtype.kind != "i" or dtype.itemsize != 8:
                raise ValueError("GALAH targeted identity columns must be signed 64-bit integers")
        for key in ("flag_sp", "flag_fe_h"):
            if table[key].dtype.kind not in "iu":
                raise ValueError("GALAH targeted quality flags must be integers")
        for key in ("fe_h", "e_fe_h", "snr_c3_iraf"):
            if table[key].dtype.kind != "f":
                raise ValueError("GALAH targeted abundance and S/N columns must be floating point")
        rows = [dict(zip(table.colnames, row, strict=True)) for row in parsed["data"]]
    result = []
    for index, item in enumerate(rows):
        if any(item[key] is None or isinstance(item[key], bool) or not isinstance(item[key], int)
               for key in ("sobject_id", "source_id", "flag_sp", "flag_fe_h")):
            raise ValueError("GALAH targeted response has a missing, noninteger identity or quality flag")
        for key in ("sobject_id", "source_id", "flag_sp", "flag_fe_h"):
            item[key] = int(item[key])
        for key in ("fe_h", "e_fe_h", "snr_c3_iraf"):
            value = item[key]
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError("GALAH targeted response has a nonnumeric abundance or S/N")
                value = float(value)
            item[key] = value if value is not None and math.isfinite(value) else None
        item["dr2_source_id"] = _gaia_identifier(item.pop("source_id"))
        item["dr3_source_id"] = None
        item["row_index_zero_based"] = index
        result.append(item)
    return result
