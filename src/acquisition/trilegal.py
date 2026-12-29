"""Acquire and retain a TRILEGAL 1.6 background population."""

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse
from uuid import uuid4

import requests

from trex.runtime.logging import host_logger

from .dust_map import field_extinction_from_map, validate_icrs_field
from trex.runtime.storage import write_bytes
from trex.runtime.transport import AcquisitionFailure
from .trilegal_errors import TrilegalUnavailableError
from .trilegal_forms import submitted_form
from .trilegal_output import trilegal_output_to_csv
from .trilegal_tls import create_aia_completed_session, create_session
from trex.acquisition.trilegal_form import (
    REFERENCE_FIELD_AREA_SQ_DEG,
    _field_area_sq_deg,
    _field_fields,
    form_overrides,
    is_galactic_field_record,
    FIELD_SUBMISSION as FIELD_SUBMISSION,
)
from trex.acquisition.trilegal_reply import (
    FORM_URL,
    STANDALONE_POLL_ATTEMPTS,
    STANDALONE_POLL_DEADLINE_SECONDS,
    STANDALONE_POLL_INTERVAL_SECONDS,
    SUBMISSION_TIMEOUT_SECONDS,
    _certificate_failure,
    _response_text,
    poll_result,
    result_url,
)

# A busy server answers "wait a few minutes and try again".
FORM_RETRY_WAITS_SECONDS = (30.0, 60.0, 120.0, 300.0)
REQUEST_FILE_NAME = "trilegal_request.json"
# A failed attempt is recorded beside, never over, a retained successful query:
# the stage is explicitly unavailable while the last good population keeps its
# own hash-bound record and provenance.
STAGE_RECORD_FILE_NAME = "trilegal_stage.json"


def _utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _write_record(path, writer, payload):
    writer(Path(path), (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))


def _submitted_field_area_sq_deg(submitted, declared):
    """Return the area the submitted form carries, else the request's declared area.

    The form is the provider's own statement of what it simulated, so a record
    names the area actually submitted rather than the reference field. A form
    that carries an unusable area is refused, never replaced by a guess.
    """
    for name, value in submitted:
        if name == "field":
            return _field_area_sq_deg(value)
    return _field_area_sq_deg(declared)


def _submission_record(ra_deg, dec_deg, submitted, output_url, *, status="submitted", field_extinction=None,
                       aia=None, field_area_sq_deg=REFERENCE_FIELD_AREA_SQ_DEG):
    """Describe a submitted job so a rerun can poll it instead of resubmitting."""
    record = {"status": status, "schema_version": 1, "model": "trilegal", "trilegal_version": "1.6",
              "form_url": FORM_URL, "output_url": output_url, "recorded_utc": _utc_now(),
              "ra_deg": ra_deg, "dec_deg": dec_deg,
              "simulated_area_sq_deg": _submitted_field_area_sq_deg(submitted, field_area_sq_deg),
              **_field_fields(ra_deg, dec_deg), "field_extinction": field_extinction,
              "submitted_form": [[name, value] for name, value in submitted]}
    if aia is not None:
        # A resumed poll must keep the trust provenance of the session that
        # actually submitted the job, not depend on the next session's bundle.
        record["tls_trust"] = {"ca_source": "certifi+aia-verified-intermediate", "aia_intermediate": aia}
    return record


def _retained_submission(path, ra_deg, dec_deg):
    """Return a recorded submission for this field, when its result link is still pollable."""
    try:
        record = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("status") != "submitted":
        return None
    if not is_galactic_field_record(record):
        # Submitted before the Galactic-field or field-extinction amendment: the
        # simulated field or its extinction is not this field's.
        return None
    if record.get("ra_deg") != ra_deg or record.get("dec_deg") != dec_deg:
        return None
    url = record.get("output_url")
    if not isinstance(url, str):
        return None
    form = record.get("submitted_form")
    if not isinstance(form, list) or not all(isinstance(item, list) and len(item) == 2 for item in form):
        return None
    url = urljoin(FORM_URL, url)
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.netloc != urlparse(FORM_URL).netloc or "/tmp/" not in parsed.path:
        return None
    return {**record, "output_url": url}


def _diagnostic_chain(exc, limit=8):
    """Return the exact exception chain, outermost first, without interpreting it."""
    chain = []
    for _ in range(limit):
        if exc is None:
            break
        chain.append("{0}: {1}".format(type(exc).__name__, exc))
        exc = exc.__cause__ or exc.__context__
    return chain


def _failure_record(ra_deg, dec_deg, exc, *, stage, submitted=(), output_url=None, candidate_id=None,
                    field_extinction=None, field_area_sq_deg=REFERENCE_FIELD_AREA_SQ_DEG):
    """Describe an unavailable TRILEGAL stage with the exact error that stopped it."""
    try:
        area = _submitted_field_area_sq_deg(submitted, field_area_sq_deg)
    except ValueError:
        # A malformed form must not hide the provider failure this record names.
        area = _field_area_sq_deg(field_area_sq_deg)
    record = {"status": "unavailable", "schema_version": 1, "model": "trilegal", "trilegal_version": "1.6",
              "form_url": FORM_URL, "stage": stage, "recorded_utc": _utc_now(),
              "ra_deg": ra_deg, "dec_deg": dec_deg, "simulated_area_sq_deg": area,
              **_field_fields(ra_deg, dec_deg), "field_extinction": field_extinction,
              "output_url": output_url, "submitted_form": [[name, value] for name, value in submitted],
              "error": {"exception_class": type(exc).__name__, "message": str(exc).strip(),
                        "diagnostic_chain": _diagnostic_chain(exc),
                        "retryable": bool(getattr(exc, "retryable", isinstance(exc, requests.RequestException)))}}
    if isinstance(exc, TrilegalUnavailableError):
        record["error"]["failure"] = exc.to_manifest()
    elif getattr(exc, "failure", None) is not None:
        record["error"]["failure"] = exc.failure.to_manifest()
    if candidate_id is not None:
        record.update(candidate_id=candidate_id, source="candidate-data")
    return record


def _tag_failure(exc, stage, submitted, output_url):
    """Attach the query phase to a failure so the caller's retained record names it."""
    exc.trilegal_stage = stage
    exc.trilegal_submitted = list(submitted)
    exc.trilegal_output_url = output_url


def query_trilegal(session, overrides, *, timeout, poll, post_timeout=SUBMISSION_TIMEOUT_SECONDS,
                   request_path=None, writer=write_bytes, coordinates=None, field_extinction=None,
                   max_response_bytes=100_000_000):
    """Submit the provider's checked form and poll with the same session.

    A submission is recorded with its result URL before polling, so a rerun for
    the same field polls the running job instead of spending a second one.
    """
    ra_deg, dec_deg = coordinates if coordinates is not None else (None, None)
    submitted, output_url, stage = [], None, "form-page"
    try:
        retained = None if request_path is None else _retained_submission(request_path, ra_deg, dec_deg)
        if retained is not None:
            # Name the recorded job before polling: a failure here must keep its
            # exact result URL and form in the stage record and the completed
            # request record, not look like an unidentified query.
            submitted = [tuple(item) for item in retained["submitted_form"]]
            output_url = retained["output_url"]
            stage = "polling"
            text = poll(session, output_url)
            trust = retained.get("tls_trust")
            return submitted, output_url, text, (
                trust.get("aia_intermediate") if isinstance(trust, dict) else
                getattr(session, "exonym_aia_intermediate", None))
        page = session.get(FORM_URL, timeout=timeout, stream=True, allow_redirects=False)
        page_text = _response_text(page, max_response_bytes, "form page")
        stage = "form"
        action, submitted, encoding = submitted_form(page_text, overrides)
        url = urljoin(FORM_URL, action) if action else FORM_URL
        if urlparse(url).scheme != "https" or urlparse(url).netloc != urlparse(FORM_URL).netloc:
            raise TrilegalUnavailableError("TRILEGAL form has an unexpected submission URL")
        kwargs = {"files": [(name, (None, value)) for name, value in submitted]} if encoding == "multipart/form-data" else {"data": submitted}
        for wait_seconds in (*FORM_RETRY_WAITS_SECONDS, None):
            stage = "submission"
            response = session.post(url, timeout=post_timeout, stream=True, allow_redirects=False, **kwargs)
            response_text = _response_text(response, max_response_bytes, "form submission")
            stage = "result-link"
            try:
                output_url = result_url(url, response_text)
                break
            except TrilegalUnavailableError as exc:
                # A page without any link started no simulation, so the form can be sent again.
                if wait_seconds is None or not exc.retryable:
                    raise
                time.sleep(wait_seconds)
        if request_path is not None:
            _write_record(request_path, writer, _submission_record(
                ra_deg, dec_deg, submitted, output_url, field_extinction=field_extinction,
                aia=getattr(session, "exonym_aia_intermediate", None)))
        stage = "polling"
        host_logger(__name__).info("TRILEGAL job submitted; polling its result")
        text = poll(session, output_url)
        return submitted, output_url, text, getattr(session, "exonym_aia_intermediate", None)
    except Exception as exc:
        _tag_failure(exc, stage, submitted, output_url)
        raise
    finally:
        session.close()


def retain_trilegal(output_dir, ra_deg, dec_deg, submitted, output_url, raw, aia, *,
                    field_extinction, resolved_sources=(), candidate_id=None,
                    record_prefix=Path(), writer=write_bytes,
                    field_area_sq_deg=REFERENCE_FIELD_AREA_SQ_DEG):
    """Write validated raw data, population and request record at the caller's boundary.

    ``field_extinction`` is the dust-map record the submitted
    ``extinction_infty`` came from; a population without it is not retainable
    because its field extinction would be unknown. ``resolved_sources`` are
    ``(identity, ra_deg, dec_deg)`` matches the producer can apply to per-star
    positions; the standard web response has none, so its record says the
    resolved-source mask is unavailable and the background draw keeps the
    position-free Giacalone et al. (2021, Sect. 2) treatment.
    """
    if not isinstance(field_extinction, dict) or field_extinction.get("status") != "available":
        raise ValueError("a TRILEGAL population requires its field extinction record")
    csv, count = trilegal_output_to_csv(raw, resolved_sources=resolved_sources)
    output = Path(output_dir)
    query_path = output / "trilegal_query.json"
    # Even two initial publishers must write disjoint data before replacing
    # the query record, the sole publication point.
    suffix = "_" + uuid4().hex
    population_name = f"trilegal_cache{suffix}.csv"
    raw_name = f"trilegal_output{suffix}.dat"
    raw_bytes, csv_bytes = raw.encode("utf-8"), csv.encode("utf-8")
    record = {"status": "available", "schema_version": 1, "model": "trilegal", "trilegal_version": "1.6", "form_url": FORM_URL,
              "output_url": output_url, "retrieved_utc": _utc_now(),
              "ra_deg": ra_deg, "dec_deg": dec_deg,
              "simulated_area_sq_deg": _submitted_field_area_sq_deg(submitted, field_area_sq_deg),
              **_field_fields(ra_deg, dec_deg), "field_extinction": field_extinction,
              "simulated_area_reference": "Giacalone et al. (2021), AJ 161, 24, Sec. 2.3; DOI 10.3847/1538-3881/abc6af",
              "query_parameter_reference": (
                  "TRICERATOPS 1.0.20 funcs.query_TRILEGAL field size, photometric system, magnitude limit and "
                  "binary setting (Giacalone et al. 2021 software); field centre in Galactic degrees as in VESPA "
                  "(Morton et al. 2016) because TRILEGAL reads eq_alpha in hours; extinction_infty from the "
                  "field's SFD98 map value instead of the server default"),
              "submitted_form": [[name, value] for name, value in submitted],
               "population_file": (record_prefix / population_name).as_posix(),
              "population_sha256": hashlib.sha256(csv_bytes).hexdigest(),
               "raw_output_file": (record_prefix / raw_name).as_posix(),
              "raw_output_sha256": hashlib.sha256(raw_bytes).hexdigest(), "star_count": count,
              "resolved_source_mask": "applied" if resolved_sources else "unavailable",
              "resolved_source_mask_reason": None if resolved_sources else (
                  "the standard TRILEGAL web response reports no per-star ICRS "
                  "positions; background hosts are drawn inside the unresolved-scene "
                  "boundary (Giacalone et al. 2021, Sect. 2), so a Gaia neighbour "
                  "inside that boundary may also be counted as a resolved host")}
    if not is_galactic_field_record(record):
        raise ValueError("the submitted form does not carry the retained field extinction")
    if candidate_id is not None:
        record.update(candidate_id=candidate_id, source="candidate-data")
    if aia is not None:
        record["tls_trust"] = {"ca_source": "certifi+aia-verified-intermediate", "aia_intermediate": aia}
    writer(output / raw_name, raw_bytes)
    writer(output / population_name, csv_bytes)
    _write_record(query_path, writer, record)
    return output / population_name, query_path


def acquire_trilegal(ra_deg, dec_deg, output_dir, policy, *, query_runner=None, field_extinction=None,
                     resolved_sources=(), candidate_id=None, record_prefix=Path(), writer=write_bytes):
    """Retain raw output, CSV and request provenance, or raise on incomplete evidence.

    The submitted ``extinction_infty`` comes from the field's dust-map value
    (``trex.acquisition.dust_map``) and the same record is retained with the
    query.  ``field_extinction`` supplies it directly for a caller that already
    holds the record; otherwise a resumable submission's own record is reused,
    and a new field queries the map.  When the map is unavailable the stage
    stays explicitly unavailable: the form is never submitted at the server's
    0.0378 mag default.
    """
    if not policy.allow_network:
        raise TrilegalUnavailableError("network access is disabled by policy")
    validate_icrs_field(ra_deg, dec_deg)
    output = Path(output_dir)
    request_path = output / REQUEST_FILE_NAME
    overrides = None

    def query(session):
        poll_deadline = time.monotonic() + STANDALONE_POLL_DEADLINE_SECONDS
        return query_trilegal(
            session, overrides, timeout=policy.timeout_seconds,
            poll=lambda client, url: poll_result(client, url, timeout=policy.timeout_seconds,
                                                  attempts=STANDALONE_POLL_ATTEMPTS,
                                                  interval=STANDALONE_POLL_INTERVAL_SECONDS,
                                                  sleep=time.sleep, check_shutdown=lambda: None,
                                                  progress_callback=None, deadline=poll_deadline,
                                                  max_response_bytes=policy.max_response_bytes),
            request_path=request_path, writer=writer, coordinates=(ra_deg, dec_deg),
            field_extinction=field_extinction, max_response_bytes=policy.max_response_bytes)

    def retain_failure(exc, stage, submitted, output_url):
        host_logger(__name__).warning("TRILEGAL stage %s failed: %s (retryable=%s)", stage, type(exc).__name__,
                                      bool(getattr(exc, "retryable", False)))
        _write_record(output / STAGE_RECORD_FILE_NAME, writer,
                      _failure_record(ra_deg, dec_deg, exc, stage=stage, submitted=submitted,
                                      output_url=output_url, candidate_id=candidate_id,
                                      field_extinction=field_extinction))

    try:
        if field_extinction is None:
            retained = _retained_submission(request_path, ra_deg, dec_deg)
            field_extinction = (retained["field_extinction"] if retained is not None else
                                field_extinction_from_map(ra_deg, dec_deg, policy, writer=writer,
                                                          output_dir=output_dir, record_prefix=record_prefix))
        overrides = form_overrides(ra_deg, dec_deg, field_extinction["av_infinity_mag"])
        if query_runner is not None:
            submitted, url, raw, aia = query_runner(overrides, field_extinction)
        else:
            try:
                try:
                    submitted, url, raw, aia = query(create_session(policy))
                except (requests.exceptions.SSLError, requests.exceptions.ConnectionError) as exc:
                    # A proxy or adapter may wrap the same certificate failure in
                    # ConnectionError; the certificate marker decides, never the type alone.
                    if not _certificate_failure(exc):
                        raise
                    session = create_aia_completed_session(urlparse(FORM_URL).hostname, policy)
                    try:
                        submitted, url, raw, aia = query(session)
                    finally:
                        os.unlink(session.exonym_ca_bundle_path)
            except requests.RequestException as exc:
                # Standalone callers get a typed, retryable outage rather than a raw transport exception.
                reason = "{0}: {1}".format(type(exc).__name__, exc)
                error = TrilegalUnavailableError("TRILEGAL request failed: " + reason, AcquisitionFailure(
                    urlparse(FORM_URL).hostname, "transport", True, 1, reason, None, type(exc).__name__))
                _tag_failure(error, getattr(exc, "trilegal_stage", "query"),
                             getattr(exc, "trilegal_submitted", ()), getattr(exc, "trilegal_output_url", None))
                raise error from exc
    except Exception as exc:
        retain_failure(exc, getattr(exc, "trilegal_stage", "query"),
                       getattr(exc, "trilegal_submitted", ()), getattr(exc, "trilegal_output_url", None))
        if getattr(exc, "trilegal_job_finished", False) and request_path.is_file():
            # The job is over; a completed request record keeps a rerun from polling it again.
            _write_record(request_path, writer, _submission_record(
                ra_deg, dec_deg, getattr(exc, "trilegal_submitted", ()),
                getattr(exc, "trilegal_output_url", None), status="completed",
                field_extinction=field_extinction))
        raise
    # A finished remote result is not local success: keep the pollable
    # submission until the population has been validated and published, so a
    # crash between polling and publication resumes this same job.
    if not request_path.is_file():
        _write_record(request_path, writer, _submission_record(
            ra_deg, dec_deg, submitted, url, field_extinction=field_extinction, aia=aia))
    try:
        population, query = retain_trilegal(output_dir, ra_deg, dec_deg, submitted, url, raw, aia,
                                            field_extinction=field_extinction,
                                            resolved_sources=resolved_sources,
                                            candidate_id=candidate_id, record_prefix=record_prefix, writer=writer)
    except OSError as exc:
        # The query still names its original generation, and the remote job
        # remains pollable after a local failure.
        retain_failure(exc, "local-commit", submitted, url)
        raise
    except Exception as exc:
        retain_failure(exc, "population", submitted, url)
        # These bytes failed local validation; the provider's job is over, so
        # mark it completed to let the next attempt submit anew instead of
        # polling the same rejected result for ever.
        _write_record(request_path, writer, _submission_record(
            ra_deg, dec_deg, submitted, url, status="completed", field_extinction=field_extinction, aia=aia))
        raise
    _write_record(request_path, writer, _submission_record(
        ra_deg, dec_deg, submitted, url, status="completed", field_extinction=field_extinction, aia=aia))
    stage_path = output / STAGE_RECORD_FILE_NAME
    if stage_path.is_file():
        stage_path.unlink()
    return population, query
