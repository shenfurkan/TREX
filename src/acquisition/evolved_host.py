"""Acquire the target-only Gaia DR3 GSP-Spec / DR4 FLAME-Spec host rung.

The Gaia DR3 GSP-Spec row must pass the Recio-Blanco et al. (2023) selection;
the Gaia DR4 FLAME-Spec mass and radius, one solution, are admitted only through the unique,
epoch-consistent ``gaiadr4.dr3_neighbourhood`` counterpart and a finite
``logposterior_flame_spec`` above the conservative -10000 cut of Creevey et al.
(2026, arXiv:2612.04802, "Known issues with the results").  Every response is
retained with its query, URL and retrieval date.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from uuid import uuid4

from .gaia_release import gaia_table
from .gspspec import calibrate_gspspec_teff_logg, fetch_gspspec
from .host_physics import _finite_positive, _finite_value
from .identity import gaia_identifier
from trex.runtime.storage import write_bytes, write_json
from trex.runtime.transport import catalog_attempt
from .votable import parse_votable_bytes

DR4_NEIGHBOURHOOD_TABLE = gaia_table("dr3_neighbourhood", release="dr4")
DR4_AP_RVS_TABLE = gaia_table("ap_rvs", release="dr4")
DR4_COLUMNS = (
    "source_id", "dr3_source_id", "angular_distance", "magnitude_difference",
    "proper_motion_propagation", "probable_match", "radius_flame_spec",
    "radius_flame_spec_lower", "radius_flame_spec_upper", "mass_flame_spec",
    "mass_flame_spec_lower", "mass_flame_spec_upper", "flags_flame_spec",
    "logposterior_flame_spec",
)
# Creevey et al. (2026), arXiv:2612.04802, "Known issues with the results":
# filter FLAME results in ap_rvs with the conservative -10000 cut.
DR4_MIN_LOGPOSTERIOR_FLAME_SPEC = -10000.0


def _flag(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and not isinstance(value, bool) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "t", "1", "yes"):
            return True
        if text in ("false", "f", "0", "no"):
            return False
    return None


def _query(source_id: str) -> str:
    return (
        "SELECT n.source_id, n.dr3_source_id, n.angular_distance, n.magnitude_difference, "
        "n.proper_motion_propagation, n.probable_match, a.radius_flame_spec, "
        "a.radius_flame_spec_lower, a.radius_flame_spec_upper, a.mass_flame_spec, "
        "a.mass_flame_spec_lower, a.mass_flame_spec_upper, a.flags_flame_spec, "
        "a.logposterior_flame_spec FROM {0} AS n LEFT OUTER JOIN {1} AS a "
        "ON n.source_id=a.source_id WHERE n.dr3_source_id={2}"
    ).format(DR4_NEIGHBOURHOOD_TABLE, DR4_AP_RVS_TABLE, source_id)


def parse_flame_spec_table(body: bytes, source_id: str) -> list[dict[str, Any]]:
    """Parse one complete Gaia DR4 association/FLAME-Spec response for ``source_id``."""
    try:
        parsed = parse_votable_bytes(body)
    except Exception as exc:
        raise ValueError(f"Gaia DR4 FLAME-Spec response is not a complete VOTable: {type(exc).__name__}: {exc}") from exc
    if list(parsed["table"].colnames) != list(DR4_COLUMNS):
        raise ValueError("Gaia DR4 FLAME-Spec response has unexpected columns for gaiadr4.dr3_neighbourhood + gaiadr4.ap_rvs")
    rows = []
    for values in parsed["data"]:
        row = dict(zip(DR4_COLUMNS, values, strict=True))
        try:
            row["source_id"] = gaia_identifier(row["source_id"])
            row["dr3_source_id"] = gaia_identifier(row["dr3_source_id"])
        except ValueError as exc:
            raise ValueError(f"Gaia DR4 association has a malformed source identity: {exc}") from exc
        if row["dr3_source_id"] != source_id:
            raise ValueError("Gaia DR4 association returned a source outside the requested DR3 identity")
        distance = _finite_value(row.get("angular_distance"))
        if distance is None or distance < 0.0:
            raise ValueError("Gaia DR4 association angular_distance must be finite nonnegative mas")
        magnitude = row.get("magnitude_difference")
        if magnitude is not None and _finite_value(magnitude) is None:
            raise ValueError("Gaia DR4 association magnitude_difference must be finite mag or null")
        row["proper_motion_propagation"] = _flag(row.get("proper_motion_propagation"))
        row["probable_match"] = _flag(row.get("probable_match"))
        rows.append(row)
    pairs = [(row["source_id"], row["dr3_source_id"]) for row in rows]
    if len(pairs) != len(set(pairs)):
        raise ValueError("Gaia DR4 association response repeats a DR4/DR3 pair")
    return rows


def select_flame_spec(rows: list[dict[str, Any]], source_id: str):
    """Return ``(row, reason, fields, association)`` for the unique DR4 counterpart."""
    association = {"dr3_source_id": source_id, "dr4_neighbours": len(rows)}
    eligible = [row for row in rows if row.get("proper_motion_propagation") is True]
    exact = [row for row in eligible if row.get("source_id") == source_id]
    if len(exact) == 1:
        selected, rule = exact[0], "same-source-id"
    elif len(exact) > 1:
        return None, "ambiguous DR3-DR4 association: repeated DR4 source_id", None, association
    else:
        probable = [row for row in eligible if row.get("probable_match") is True]
        if len(probable) == 1:
            selected, rule = probable[0], "unique-probable-match"
        elif len(probable) > 1:
            return None, "ambiguous DR3-DR4 association: multiple probable matches", None, association
        else:
            return None, "no unique epoch-consistent DR3-DR4 association", None, association
    association.update({
        "dr4_source_id": selected["source_id"],
        "match_rule": rule,
        "angular_distance_mas": _finite_value(selected.get("angular_distance")),
        "magnitude_difference_mag": _finite_value(selected.get("magnitude_difference")),
        "probable_match": selected.get("probable_match"),
        "proper_motion_propagation": selected.get("proper_motion_propagation"),
    })
    logposterior = _finite_value(selected.get("logposterior_flame_spec"))
    association["logposterior_flame_spec"] = logposterior
    if logposterior is None or logposterior <= DR4_MIN_LOGPOSTERIOR_FLAME_SPEC:
        reason = "selected DR4 FLAME-Spec solution lacks finite logposterior_flame_spec above {0:g}".format(
            DR4_MIN_LOGPOSTERIOR_FLAME_SPEC)
        return None, reason, None, association
    flags = selected.get("flags_flame_spec")
    flags_text = flags.strip() if isinstance(flags, str) else None
    association["flags_flame_spec"] = flags_text
    # Gaia DR4 documentation 1.0, Sect. 16.3.5.7: flags A-D are advisory, and D
    # values 3-6 mark that the mass or the radius was removed.  Keep the digits
    # that carry both (A 0-3, B 0-1, C 0-3, D 0-2) without rejecting other warnings.
    if (flags_text is None or len(flags_text) != 4 or not flags_text.isascii()
            or not flags_text.isdecimal() or flags_text[0] not in "0123"
            or flags_text[1] not in "01" or flags_text[2] not in "0123"
            or flags_text[3] not in "012"):
        return None, "selected DR4 FLAME-Spec row lacks an admitted flags_flame_spec for a retained mass and radius", None, association
    radius = _finite_positive(selected.get("radius_flame_spec"))
    if radius is None:
        return None, "selected DR4 FLAME-Spec row lacks a finite positive radius_flame_spec", None, association
    mass = _finite_positive(selected.get("mass_flame_spec"))
    if mass is None:
        return None, "selected DR4 FLAME-Spec row lacks a finite positive mass_flame_spec", None, association
    lower = _finite_positive(selected.get("radius_flame_spec_lower"))
    upper = _finite_positive(selected.get("radius_flame_spec_upper"))
    if lower is not None and upper is not None and upper < lower:
        return None, "selected DR4 FLAME-Spec row has an inverted radius interval", None, association
    fields = {
        "radius_solar": radius,
        "radius_lower_solar": lower,
        "radius_upper_solar": upper,
        "mass_solar": mass,
        "mass_lower_solar": _finite_positive(selected.get("mass_flame_spec_lower")),
        "mass_upper_solar": _finite_positive(selected.get("mass_flame_spec_upper")),
        "flags_flame_spec": flags_text,
        "logposterior_flame_spec": logposterior,
    }
    return selected, None, fields, association


def _dr4_backends(service):
    endpoints = (
        ("esa-tap", getattr(service, "ESA_GAIA_TAP_URL", None)),
        ("gaia-aip", getattr(service, "AIP_GAIA_TAP_URL", None)),
    )
    return tuple((name, endpoint) for name, endpoint in endpoints
                 if isinstance(endpoint, str) and endpoint.startswith("https://"))


def acquire_evolved_host_parameters(output_dir, service, source_id, *, cone=None) -> dict[str, Any]:
    """Acquire and retain calibrated GSP-Spec Teff/log g and the FLAME-Spec mass and radius."""
    source_id = gaia_identifier(source_id)
    output = Path(output_dir)
    retrieval_id = uuid4().hex
    record_name = f"evolved_host_{source_id}_{retrieval_id}.json"
    result = {"status": "in-progress", "source_ids": [source_id], "record_path": record_name}
    gspspec_record, rows, _failure = fetch_gspspec(output, service, [source_id], cone=cone)
    result["gspspec"] = gspspec_record
    if rows is None:
        result.update(status="unavailable",
                      reason="Gaia DR3 GSP-Spec query unavailable: " + str(gspspec_record.get("reason")))
        write_json(output / record_name, result)
        return result
    row = next((value for value in rows if value["source_id"] == source_id), None)
    calibrated = None if row is None else calibrate_gspspec_teff_logg(row)
    if calibrated is None:
        reason = ("no Gaia DR3 GSP-Spec row" if row is None
                  else "Gaia DR3 GSP-Spec Teff/log g outside the published Recio-Blanco et al. (2023) selection")
        result.update(status="unavailable", reason=reason)
        write_json(output / record_name, result)
        return result
    teff, teff_err, logg, logg_err = calibrated
    result["gspspec_fields"] = {
        "teff_k": teff, "teff_err_k": teff_err, "logg_cgs": logg, "logg_err_cgs": logg_err,
    }
    query = _query(source_id)
    arguments = urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "QUERY": query})
    flame = {"status": "in-progress", "query": query, "columns": list(DR4_COLUMNS),
             "responses": [], "backend_failures": []}
    result["flame_spec"] = flame
    backends = _dr4_backends(service)
    if not backends:
        flame.update(status="unavailable", reason="no Gaia DR4 TAP endpoint is configured")
        result.update(status="unavailable", reason="Gaia DR4 FLAME-Spec mass and radius unavailable: no Gaia DR4 TAP endpoint is configured")
        write_json(output / record_name, result)
        return result
    failure = None
    for backend, endpoint in backends:
        url = endpoint + "?" + arguments
        body, attempt, attempt_failure = catalog_attempt(service, backend, url)
        if body is None:
            failure = attempt_failure or failure
            flame["backend_failures"].append(attempt)
            continue
        retrieved_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        name = f"flame_spec_{retrieval_id}_{backend.replace('-', '_')}.xml"
        write_bytes(output / name, body)
        response = {"path": name, "uri": url, "backend": backend, "retrieved_utc": retrieved_utc}
        flame["responses"].append(response)
        try:
            dr4_rows = parse_flame_spec_table(body, source_id)
        except ValueError as exc:
            reason = f"{type(exc).__name__}: {exc}"
            response.update(status="unavailable", reason=reason)
            flame["backend_failures"].append({**attempt, "status": "unavailable", "reason": reason})
            continue
        response["status"] = "available"
        selected, reason, fields, association = select_flame_spec(dr4_rows, source_id)
        flame["association"] = association
        flame["backend"] = backend
        flame["source_queries"] = {
            source_id: {"uri": url, "retrieved_utc": retrieved_utc, "backend": backend, "response": name},
        }
        if selected is None:
            flame.update(status="unavailable", reason=reason)
            result.update(status="unavailable", reason="Gaia DR4 FLAME-Spec mass and radius unavailable: " + reason)
            write_json(output / record_name, result)
            return result
        flame.update(status="available", fields=fields)
        result.update(status="available", fields={**result["gspspec_fields"], **fields})
        write_json(output / record_name, result)
        return result
    detail = "; ".join(
        f"{item.get('backend')}: {item.get('reason') or item.get('message') or 'unavailable'}"
        for item in flame["backend_failures"]
    ) or "no backend returned a complete response"
    flame.update(status="unavailable", reason=detail)
    result.update(status="unavailable", reason="Gaia DR4 FLAME-Spec query unavailable: " + detail)
    if failure is not None:
        result["network_failure"] = failure.to_manifest()
    write_json(output / record_name, result)
    return result
