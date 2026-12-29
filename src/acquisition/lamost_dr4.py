"""Acquire and replay the LAMOST DR4 v2 AFGK abundance table (VizieR V/153)."""

import math
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, quote, urlencode, urlsplit
from uuid import uuid4
from xml.etree import ElementTree

from astropy.coordinates import SkyCoord

from .gaia_sources import GAIA_DR3_REFERENCE_EPOCH_JYEAR, gaia_position_at_epoch
from .identity import gaia_identifier
from trex.runtime.storage import write_bytes, write_json
from trex.runtime.transport import AcquisitionError, catalog_attempt
from .vizier import CDS_HOST, VIZIER_MIRRORS
from .votable import parse_votable_bytes

CATALOG = "V/153/stellar4"
_ROUTES = (*VIZIER_MIRRORS, ("vizier-cds", f"https://{CDS_HOST}/viz-bin/votable"))
_FIELDS = ("ObsID", "RA1deg", "DE1deg", "FiberType", "n_offset", "snrg", "snri", "[Fe/H]", "e_[Fe/H]")
# The query must cover the match and ambiguity apertures, including frame and rounding offsets.
_CONE_ARCSEC = 5.0
_MATCH_ARCSEC = 1.0
_AMBIGUITY_ARCSEC = 2.0


def _finite(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _coordinate(ra, dec, frame):
    if not (_finite(ra) and _finite(dec) and 0 <= ra < 360 and -90 <= dec <= 90):
        raise ValueError("invalid right ascension or declination in LAMOST DR4 association")
    return SkyCoord(ra, dec, unit="deg", frame=frame)


def _target_j2000(target):
    gaia_identifier(target.get("source_id"))
    if target.get("reference_epoch_jyear") != GAIA_DR3_REFERENCE_EPOCH_JYEAR:
        raise ValueError("LAMOST DR4 association requires Gaia DR3 J2016.0 astrometry")
    _coordinate(target.get("ra_deg"), target.get("dec_deg"), "icrs")
    position = gaia_position_at_epoch(target, 2000.0)
    if position is None:
        raise ValueError("cannot propagate the Gaia DR3 target to J2000")
    return _coordinate(*position, "icrs").fk5


def read_lamost_dr4(body, target, neighbors, *, response_name):
    """Bind an original response to the exact Gaia DR3 target and Gaia field.

    Gaia inputs use ICRS degrees, mas/yr and Julian-year epochs. LAMOST positions
    are the input-catalog FK5 J2000 degrees; abundances and uncertainties are dex.
    Refuse ambiguous fibres, masked abundances and missing or nonpositive errors.
    A complete query without a matching row is distinct from rejected evidence.
    """
    center = _target_j2000(target)
    source_id = gaia_identifier(target["source_id"])
    try:
        document = ElementTree.fromstring(body)
    except ElementTree.ParseError as exc:
        raise ValueError("LAMOST DR4 response is not a VOTable") from exc
    info = {item.get("name"): item.get("value") for item in document.findall("./{*}INFO")}
    uri = info.get("request") or ""
    endpoint = urlsplit(uri)
    params = parse_qs(endpoint.query)
    if (endpoint.scheme != "https" or endpoint.hostname not in {urlsplit(route).hostname for _, route in _ROUTES}
            or endpoint.path != "/viz-bin/votable" or params.get("-source") != [CATALOG]
            or params.get("-out.max") != ["unlimited"]):
        raise ValueError("LAMOST DR4 response lacks its full VizieR cone retrieval URL")
    try:
        query_center = _coordinate(*map(float, params["-c"][0].split()), "fk5")
        query_radius = float(params["-c.rs"][0])
        retrieved = datetime.fromisoformat(info["request_date"])
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("LAMOST DR4 response lacks its query cone or retrieval date") from exc
    if not math.isfinite(query_radius) or query_radius < center.separation(query_center).arcsec + _MATCH_ARCSEC:
        raise ValueError("LAMOST DR4 response cone does not cover the Gaia DR3 target match aperture")
    # The original VizieR execution date is UTC and is published without an offset.
    retrieved = (retrieved.replace(tzinfo=timezone.utc) if retrieved.tzinfo is None else
                 retrieved.astimezone(timezone.utc)).isoformat().replace("+00:00", "Z")
    result = parse_votable_bytes(body, require_query_status=False, empty_table_name=CATALOG)
    if result["table_name"] != CATALOG:
        raise ValueError(f"expected the original LAMOST DR4 AFGK table {CATALOG}")
    metadata = {"source_id": source_id, "uri": uri, "retrieved_utc": retrieved, "response": response_name}
    if result["table"] is None:
        return {**metadata, "status": "no-association", "reason": "no LAMOST DR4 row within 1 arcsec"}
    columns = result["table"].colnames
    if not set(_FIELDS) <= set(columns):
        raise ValueError("LAMOST DR4 response lacks native identity, quality or [Fe/H] columns")
    matches = []
    for values in result["data"]:
        row = dict(zip(columns, values, strict=True))
        position = _coordinate(row["RA1deg"], row["DE1deg"], "fk5")
        if center.separation(position).arcsec <= _MATCH_ARCSEC:
            matches.append((row, position))
    if not matches:
        return {**metadata, "status": "no-association", "reason": "no LAMOST DR4 row within 1 arcsec"}
    if len(matches) != 1:
        return {**metadata, "status": "rejected", "reason": "multiple LAMOST DR4 observations within 1 arcsec"}
    row, position = matches[0]
    for neighbor in neighbors:
        if gaia_identifier(neighbor.get("source_id")) == source_id:
            raise ValueError("LAMOST DR4 Gaia field repeats the target identity")
        # A close source with unknown proper motion cannot be ruled out by propagation.
        moved = gaia_position_at_epoch(neighbor, 2000.0)
        if moved is None:
            moved = (neighbor.get("ra_deg"), neighbor.get("dec_deg"))
        if position.separation(_coordinate(*moved, "icrs")).arcsec <= _AMBIGUITY_ARCSEC:
            return {**metadata, "status": "rejected", "reason": "LAMOST DR4 fibre is ambiguous with a Gaia neighbour"}
    if row["FiberType"] != "Obj" or row["n_offset"] != 0:
        return {**metadata, "status": "rejected", "reason": "LAMOST DR4 requires a non-offset object fiber"}
    # Low-S/N or unmeasured bands do not establish a reliable abundance measurement.
    if not any(_finite(snr) and snr > 10 for snr in (row["snrg"], row["snri"])):
        return {**metadata, "status": "rejected", "reason": "LAMOST DR4 requires S/N > 10 in g or i"}
    value, error = row["[Fe/H]"], row["e_[Fe/H]"]
    if not (_finite(value) and _finite(error) and error > 0):
        return {**metadata, "status": "rejected",
                "reason": "LAMOST DR4 requires finite [Fe/H] and positive reported uncertainty"}
    if type(row["ObsID"]) is not int or row["ObsID"] <= 0:
        raise ValueError("LAMOST DR4 response has no exact positive observation identifier")
    # Native VizieR float32 introduces rounding noise beyond the published 0.001 dex.
    value = round(value, 3)
    return {**metadata, "status": "measured", "association_arcsec": float(center.separation(position).arcsec),
            "provenance": {
        "source": "lamost-dr4", "quantity": "[Fe/H]", "value_dex": value, "uncertainty_dex": error,
        "source_id": source_id, "retrieved_utc": retrieved, "uri": uri, "obs_id": row["ObsID"],
        "limitation": "Published [Fe/H] used as the legacy atmosphere coordinate; uncertainty is not marginalized",
        "binding": {"response": response_name},
    }}


def acquire_lamost_dr4(output_dir, transport, target, neighbors, *, retained_response=None):
    """Retain the original VizieR bytes and the outcome, including provider failures."""
    center = _target_j2000(target)
    output = Path(output_dir)
    stem = f"lamost_dr4_{uuid4().hex}"
    parameters = {"-source": CATALOG, "-c": f"{center.ra.deg} {center.dec.deg}", "-c.rs": str(_CONE_ARCSEC),
                  "-out.all": "1", "-out.max": "unlimited"}
    record = {"status": "unavailable", "source_id": gaia_identifier(target["source_id"])}
    failure = None
    if retained_response is None:
        failures = record["backend_failures"] = []
        for backend, endpoint in _ROUTES:
            uri = endpoint + "?" + urlencode(parameters, quote_via=quote)
            try:
                body, attempt, route_failure = catalog_attempt(transport, backend, uri, "application/x-votable+xml")
            except AcquisitionError as exc:
                # A local policy refusal applies to the whole acquisition.
                record["reason"] = str(exc)
                break
            if body is not None:
                response = f"{stem}_{backend}.vot"
                write_bytes(output / response, body)
                try:
                    record.update(read_lamost_dr4(body, target, neighbors, response_name=response), backend=backend)
                except ValueError as exc:
                    attempt.update(status="unavailable", reason=str(exc), response=response)
                else:
                    failure = None
                    break
            failure = route_failure or failure
            failures.append(attempt)
        else:
            record["reason"] = "; ".join(f"{item['backend']}: {item['reason']}" for item in failures)
            if failure is not None:
                record["network_failure"] = failure.to_manifest()
    else:
        try:
            body = Path(retained_response).read_bytes()
        except OSError as exc:
            record["reason"] = f"cannot read the retained LAMOST DR4 response: {exc}"
        else:
            response = f"{stem}.vot"
            write_bytes(output / response, body)
            record["response"] = response
            try:
                record.update(read_lamost_dr4(body, target, neighbors, response_name=response))
            except ValueError as exc:
                record["reason"] = str(exc)
    record["record_path"] = f"{stem}.json"
    write_json(output / record["record_path"], record)
    return record, failure
