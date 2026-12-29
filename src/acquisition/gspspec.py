"""Calibrated Gaia DR3 GSP-Spec host parameter selection."""

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from uuid import uuid4

from trex.runtime.logging import host_logger

from .gaia_release import gaia_table
from .identity import gaia_identifier
from .neighbor_tables import neighbor_backends
from trex.runtime.storage import write_bytes
from trex.runtime.transport import catalog_attempt
from . import vizier
from .votable import parse_votable_bytes

GSP_SPEC_TABLE = gaia_table("astrophysical_parameters")
GSP_SPEC_COLUMNS = (
    "source_id", "teff_gspspec", "teff_gspspec_lower", "teff_gspspec_upper",
    "logg_gspspec", "logg_gspspec_lower", "logg_gspspec_upper",
    "mh_gspspec", "mh_gspspec_lower", "mh_gspspec_upper", "flags_gspspec",
)
_VIZIER_GSP_SPEC_FIELDS = {name: vizier.GAIA_AP_FIELDS[name] for name in GSP_SPEC_COLUMNS}

# Recio-Blanco et al. (2023), A&A 674, A29, Eq. 9 and Table 3,
# DOI 10.1051/0004-6361/202243750: third-order [M/H] calibration.
GSP_SPEC_MH_COEFFICIENTS = (0.274, -0.1373, -0.0050, 0.0048)
# Recio-Blanco et al. (2023), A&A 674, A29, Eq. 1 and Table 3,
# DOI 10.1051/0004-6361/202243750: second-order log g calibration.
GSP_SPEC_LOGG_COEFFICIENTS = (0.4496, -0.0036, -0.0224)
GSP_SPEC_MIN_TEFF_K = 3500.0
GSP_SPEC_MAX_LOGG = 5.0
GSP_SPEC_MAX_TEFF_WIDTH_K = 750.0
GSP_SPEC_MAX_LOGG_WIDTH = 1.0
GSP_SPEC_MAX_MH_WIDTH_DEX = 0.5
# Gaia source IDs per TAP GET query: bounds the URL length (about 20 characters per ID).
GSP_SPEC_IDS_PER_QUERY = 40
# Zero-based positions in ``flags_gspspec`` (Recio-Blanco et al. 2023, Table 2,
# characters 1-13) and the values the Appendix G selection accepts.
GSP_SPEC_FLAG_LIMITS = (
    (0, "vbroadT", "01"), (1, "vbroadG", "01"), (2, "vbroadM", "01"),
    (3, "vradT", "01"), (4, "vradG", "01"), (5, "vradM", "01"),
    (6, "fluxNoise", "0123"), (7, "extrapol", "012"), (12, "KMgiantPar", "01"),
)


def parse_gspspec_table(body: bytes, *, uri="") -> list[dict[str, Any]]:
    """Read every GSP-Spec row from a complete VOTable."""
    try:
        if vizier.is_asu(uri):
            rows = vizier.mapped_votable(body, vizier.GAIA_AP, _VIZIER_GSP_SPEC_FIELDS)
            for row in rows:
                row["source_id"] = gaia_identifier(row["source_id"])
            return rows
        parsed = parse_votable_bytes(body)
    except Exception as exc:
        host_logger(__name__).warning("GSP-Spec response was not a complete VOTable: %s", exc)
        raise ValueError(f"GSP-Spec response is not a complete VOTable: {type(exc).__name__}: {exc}") from exc
    if list(parsed["table"].colnames) != list(GSP_SPEC_COLUMNS):
        raise ValueError("GSP-Spec response is incomplete or has unexpected columns")
    rows = []
    for row in parsed["data"]:
        entry = dict(zip(GSP_SPEC_COLUMNS, row))
        entry["source_id"] = gaia_identifier(entry["source_id"])
        rows.append(entry)
    return rows


def parse_gspspec(body: bytes, source_ids: list[str], *, uri="") -> list[dict[str, Any]]:
    """Read exact-source GSP-Spec rows; reject unrequested or repeated identities."""
    requested = {gaia_identifier(value) for value in source_ids}
    rows = parse_gspspec_table(body, uri=uri)
    if any(row["source_id"] not in requested for row in rows):
        raise ValueError("GSP-Spec response contains an unrequested Gaia source")
    if len({row["source_id"] for row in rows}) != len(rows):
        raise ValueError("GSP-Spec returned duplicate source identities")
    return rows


def fetch_gspspec(output_dir: Path, service: Any, source_ids: list[str], *, cone=None):
    """Retain every completed exact-source response; failure is never an empty result."""
    output_dir = Path(output_dir)
    ids = [gaia_identifier(value) for value in source_ids]
    if len(ids) != len(set(ids)):
        raise ValueError("GSP-Spec source identities must be unique")
    record = {"table": GSP_SPEC_TABLE, "columns": list(GSP_SPEC_COLUMNS),
              "status": "available" if ids else "not-needed", "responses": [], "source_queries": {}}
    if not ids:
        return record, [], None
    retrieval_id = uuid4().hex
    rows = []
    for index, start in enumerate(range(0, len(ids), GSP_SPEC_IDS_PER_QUERY)):
        chunk = ids[start:start + GSP_SPEC_IDS_PER_QUERY]
        query = "SELECT {0} FROM {1} WHERE source_id IN ({2})".format(
            ", ".join(GSP_SPEC_COLUMNS), GSP_SPEC_TABLE, ", ".join(chunk)
        )
        arguments = urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "QUERY": query})
        chunk_rows, failure = None, None
        for mirror, (backend, endpoint) in enumerate(neighbor_backends(service, GSP_SPEC_TABLE, cone=cone)):
            url = (vizier.exact_id_url(endpoint, vizier.GAIA_AP, _VIZIER_GSP_SPEC_FIELDS, "source_id", chunk, cone=cone)
                   if vizier.is_asu(endpoint) else endpoint + "?" + arguments)
            body, attempt, attempt_failure = catalog_attempt(service, backend, url)
            if body is not None:
                retrieved_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                suffix = "" if mirror == 0 else f"_mirror{mirror}"
                name = f"gspspec_{retrieval_id}_part{index:02d}{suffix}.xml"
                write_bytes(output_dir / name, body)
                artifact = {"path": name, "uri": url, "retrieved_utc": retrieved_utc, "chunk": index,
                            "backend": backend}
                record["responses"].append(artifact)
                try:
                    chunk_rows = parse_gspspec(body, chunk, uri=url)
                except (ValueError, KeyError, TypeError) as exc:
                    record.setdefault("backend_failures", []).append({
                        **artifact, "reason": f"{type(exc).__name__}: {exc}",
                    })
                    continue
                break
            failure = attempt_failure or failure
            record.setdefault("backend_failures", []).append({**attempt, "chunk": index})
        if chunk_rows is None:
            details = "; ".join(f"{item['backend']}: {item['reason']}" for item in record["backend_failures"]
                                if item["chunk"] == index)
            record.update(status="unavailable", reason=f"GSP-Spec query failed for batch {index}: {details}")
            if failure is not None:
                record["network_failure"] = failure.to_manifest()
            return record, None, failure
        rows.extend(chunk_rows)
        for source_id in chunk:
            record["source_queries"][source_id] = {
                "uri": url, "retrieved_utc": retrieved_utc, "chunk": index, "backend": backend,
                "response": artifact["path"],
            }
    record["row_count"] = len(rows)
    return record, rows, None


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _selected_gspspec(row: dict[str, Any]):
    """Return the finite selected GSP-Spec parameters, or None outside the published cuts."""
    values = {name: _number(row.get(name)) for name in (
        "teff_gspspec", "teff_gspspec_lower", "teff_gspspec_upper",
        "logg_gspspec", "logg_gspspec_lower", "logg_gspspec_upper",
        "mh_gspspec", "mh_gspspec_lower", "mh_gspspec_upper",
    )}
    if any(value is None for value in values.values()):
        return None
    flags = row.get("flags_gspspec")
    if not isinstance(flags, str) or len(flags) < 13 or any(char not in "0123456789" for char in flags):
        return None
    teff, teff_lower, teff_upper = (values[f"teff_gspspec{s}"] for s in ("", "_lower", "_upper"))
    logg, logg_lower, logg_upper = (values[f"logg_gspspec{s}"] for s in ("", "_lower", "_upper"))
    mh, mh_lower, mh_upper = (values[f"mh_gspspec{s}"] for s in ("", "_lower", "_upper"))
    # An inverted 16-84 interval has a negative width and would pass the width cuts.
    # Only [M/H] must also bracket its value (the calibrated quantity); the Teff
    # and logg values are not required to lie inside their own intervals.
    if teff_upper < teff_lower or logg_upper < logg_lower or not mh_lower <= mh <= mh_upper:
        return None
    # Recio-Blanco et al. (2023), A&A 674, A29, Appendix G query.
    selected = (
        teff > GSP_SPEC_MIN_TEFF_K and 0.0 < logg < GSP_SPEC_MAX_LOGG
        and teff_upper - teff_lower < GSP_SPEC_MAX_TEFF_WIDTH_K
        and logg_upper - logg_lower < GSP_SPEC_MAX_LOGG_WIDTH
        and mh_upper - mh_lower < GSP_SPEC_MAX_MH_WIDTH_DEX
        and (teff >= 3800.0 or logg <= 3.5)
        and (teff >= 4150.0 or logg <= 2.4 or logg >= 3.6)
        and all(flags[index] in accepted for index, _name, accepted in GSP_SPEC_FLAG_LIMITS)
    )
    if not selected:
        return None
    return teff, teff_lower, teff_upper, logg, logg_lower, logg_upper, mh, mh_lower, mh_upper


def calibrate_gspspec_mh(row: dict[str, Any]) -> tuple[float, float] | None:
    """Return calibrated [M/H] and half the 16-84 width after the published selection."""
    selected = _selected_gspspec(row)
    if selected is None:
        return None
    _, _, _, logg, _, _, mh, mh_lower, mh_upper = selected
    p0, p1, p2, p3 = GSP_SPEC_MH_COEFFICIENTS
    calibrated = mh + p0 + p1 * logg + p2 * logg**2 + p3 * logg**3
    uncertainty = 0.5 * (mh_upper - mh_lower)
    if not math.isfinite(calibrated) or not math.isfinite(uncertainty) or uncertainty <= 0.0:
        return None
    return calibrated, uncertainty


def calibrate_gspspec_teff_logg(row: dict[str, Any]) -> tuple[float, float, float, float] | None:
    """Return raw GSP-Spec Teff and Recio-Blanco calibrated log g with interval half-widths."""
    selected = _selected_gspspec(row)
    if selected is None:
        return None
    teff, teff_lower, teff_upper, logg, logg_lower, logg_upper = selected[:6]
    p0, p1, p2 = GSP_SPEC_LOGG_COEFFICIENTS
    calibrated = logg + p0 + p1 * logg + p2 * logg**2
    teff_uncertainty = 0.5 * (teff_upper - teff_lower)
    logg_uncertainty = 0.5 * (logg_upper - logg_lower)
    if not all(math.isfinite(value) and value > 0.0 for value in (
            calibrated, teff_uncertainty, logg_uncertainty)):
        return None
    return teff, teff_uncertainty, calibrated, logg_uncertainty
