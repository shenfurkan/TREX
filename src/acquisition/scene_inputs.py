"""The retained or downloaded inputs of a target scene: MIST, TRILEGAL and catalogue records."""

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from astropy import units as u
from astropy.coordinates import SkyCoord

from trex.evidence.velocity_scatter import GAIA_VELOCITY_FIELDS
from trex.acquisition.field import FIELD_CONTEXT_FILE, TIC_NEIGHBORS_QUERY_FILE
from trex.acquisition.gaia_sources import GAIA_CONE_QUERY_FILE
from trex.acquisition.tic import TIC_TARGET_QUERY_FILE
from trex.acquisition.host_distributions import neighbor_parameter_entry
from trex.runtime.storage import write_json
from trex.runtime.transport import AcquisitionError
from trex.acquisition.background_population import is_fallback_record, record_simulates_target_field


MIST_URL = "https://waps.cfa.harvard.edu/MIST/data/tarballs_v1.2/MIST_v1.2_vvcrit0.0_UBVRIplus.txz"
# The legacy host redirects to the current release host; ask both so one blocked
# route does not decide the acquisition.
MIST_ALTERNATE_URL = "https://mist.science/data/tarballs_v1.2/MIST_v1.2_vvcrit0.0_UBVRIplus.txz"
# Published digest of this release: bytes that differ are not that release.
MIST_RELEASE_SHA256 = "2d92d2e5a6cafda9cac5235916fa31cd8d39aa515cb3de27187687263f99e380"

# Gaia DR3 astrophysical-parameter entry key -> archival row key used by the
# neighbour and host hierarchies (FLAME, GSP-Phot).
_AP_FIELDS = {
    "mass_flame_solar": "mass_flame", "radius_flame_solar": "radius_flame",
    "mass_flame_lower_solar": "mass_flame_lower_solar", "mass_flame_upper_solar": "mass_flame_upper_solar",
    "radius_flame_lower_solar": "radius_flame_lower_solar", "radius_flame_upper_solar": "radius_flame_upper_solar",
    "flags_flame": "flags_flame", "evolstage_flame": "evolstage_flame", "age_flame_gyr": "age_flame_gyr",
    "teff_gspphot_k": "teff_gspphot_k", "teff_gspphot_lower_k": "teff_gspphot_lower_k",
    "teff_gspphot_upper_k": "teff_gspphot_upper_k", "logg_gspphot_cgs": "logg_gspphot_cgs",
    "logg_gspphot_lower_cgs": "logg_gspphot_lower_cgs", "logg_gspphot_upper_cgs": "logg_gspphot_upper_cgs",
    "radius_gspphot_solar": "radius_gspphot_solar", "radius_gspphot_lower_solar": "radius_gspphot_lower_solar",
    "radius_gspphot_upper_solar": "radius_gspphot_upper_solar", "distance_gspphot_pc": "distance_gspphot_pc",
}


def with_astrophysical_parameters(source, ap_entry):
    """Return the Gaia source with its own DR3 AP values under archival keys (missing stays None).

    The host-physics and neighbour hierarchies read FLAME/GSP-Phot under these
    keys; ``scene_values`` applies its own FLAME domain and evolved-log g rules
    to them in both stages.
    """
    merged = dict(source)
    for key, name in _AP_FIELDS.items():
        merged[name] = None if ap_entry is None else ap_entry.get(key)
    return merged


def _latest_retrieval(queries):
    """Latest UTC retrieval time recorded in the host-table queries, or None."""
    times = [binding.get("retrieved_utc") for query in queries.values() if isinstance(query, dict)
             for binding in (query.get("source_queries") or {}).values() if isinstance(binding, dict)]
    times = [value for value in times if isinstance(value, str) and value]
    return max(times) if times else None


def _gaia_neighbor_record(host, neighbor_ids):
    """Shape the host tables like the Gaia-neighbour record the hierarchy consumes.

    ``retrieved_utc`` is the latest archive retrieval among the host tables'
    responses (a resumed scene keeps its original dates).
    """
    queries = host["queries"]
    entries = {source_id: neighbor_parameter_entry(
        host["sources"][source_id].get("gaia"), host["sources"][source_id].get("starhorse"),
        host["sources"][source_id].get("shboost"), host["sources"][source_id].get("shboost_refusal"),
        queries["shboost"]["source_queries"].get(source_id, {}),
        queries["gaia"], queries["starhorse"]) for source_id in neighbor_ids}
    return {"neighbors": entries,
            "queries": {"astrophysical_parameters": queries["gaia"], "starhorse": queries["starhorse"],
                        "shboost": queries["shboost"]},
            "retrieved_utc": _latest_retrieval(queries)}


def _mist_archive(cache_dir, transport):
    """Return the official MIST v1.2 release, retained once with its URL and retrieval date."""
    path = Path(cache_dir) / "MIST_v1.2_vvcrit0.0_UBVRIplus.txz"
    receipt = path.with_suffix(".retrieval.json")
    if path.is_symlink() or receipt.is_symlink():
        raise AcquisitionError("MIST release and its retrieval record must be regular files")
    if not path.is_file():
        route = None
        failures = []
        for url in (MIST_URL, MIST_ALTERNATE_URL):
            try:
                downloaded = transport.download(url, path)
            except AcquisitionError as exc:
                failures.append(f"{url}: {exc}")
                continue
            if downloaded is None or not path.is_file():
                failures.append(f"{url}: no completed response")
                continue
            with path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            if digest == MIST_RELEASE_SHA256:
                route = url
                break
            # Bytes that differ are not the published release; never keep them.
            path.unlink()
            failures.append(f"{url}: sha256 {digest} is not the published release")
        if route is None:
            raise AcquisitionError("MIST release download failed: " + "; ".join(failures))
        write_json(receipt, {"url": MIST_URL, "retrieved_from": route, "sha256": digest,
                             "retrieved_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")})
    record = _load_record(receipt)
    if record is None or record.get("url") != MIST_URL or not record.get("retrieved_utc"):
        raise AcquisitionError("MIST release lacks its original URL/retrieval-date record")
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != MIST_RELEASE_SHA256 or record.get("sha256") != MIST_RELEASE_SHA256:
        raise AcquisitionError("retained MIST release does not match the published release digest")
    return path, record


def _digest_bound_population(query_path, record):
    """The population CSV beside ``query_path`` if it still has the recorded digest, else None.

    The record's ``population_file`` may carry the writer's record prefix; the
    file itself is always beside its query record, so only its name is used.
    """
    population = query_path.parent / Path(record["population_file"]).name
    if query_path.is_symlink() or population.is_symlink() or not population.is_file():
        return None
    if hashlib.sha256(population.read_bytes()).hexdigest() != record.get("population_sha256"):
        return None
    return population


def _retained_trilegal(query_path, target, max_offset_arcsec):
    """Admit a retained TRILEGAL population only for this field and only with its recorded bytes."""
    record = _load_record(query_path)
    if record is None:
        raise ValueError(f"retained TRILEGAL query record {query_path} is unreadable")
    if not record_simulates_target_field(record):
        raise ValueError(
            "retained TRILEGAL population predates the Galactic field submission: its form sent the "
            "RA in degrees as hours, so it simulates another field; query TRILEGAL anew")
    population = _digest_bound_population(query_path, record)
    if population is None:
        raise ValueError("retained TRILEGAL population must be a regular file beside its query record, "
                         "unchanged since the record was written")
    offset = SkyCoord(record["ra_deg"] * u.deg, record["dec_deg"] * u.deg).separation(
        SkyCoord(target["ra_deg"] * u.deg, target["dec_deg"] * u.deg)).arcsec
    if not offset <= max_offset_arcsec:
        raise ValueError(f"retained TRILEGAL population was simulated {offset:.1f} arcsec from this target")
    return population, query_path


def _load_record(path):
    """Return a JSON object record, or ``None`` when unreadable/not an object."""
    try:
        payload = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _available_record(path):
    """Return the record only when its status is exactly ``"available"``."""
    payload = _load_record(path)
    return payload if payload is not None and payload.get("status") == "available" else None


def _find_available(directory, pattern, source_ids):
    """Return the newest available record of a stage that covers every one of ``source_ids``.

    Symlinked records are ignored; a record that lacks one of them (an
    earlier field, a deeper event) is never reused.
    """
    directory = Path(directory)
    if not directory.is_dir():
        return None
    candidates = [path for path in directory.glob(pattern) if not path.is_symlink() and path.is_file()]
    for path in sorted(candidates, key=lambda item: item.stat().st_mtime_ns, reverse=True):
        payload = _available_record(path)
        if payload is not None and set(source_ids) <= set(payload.get("source_ids") or ()):
            return payload
    return None


def _ladder_answered(record):
    """Whether every rung of the metallicity ladder answered without an outage."""
    queries = record.get("queries") or {}
    return (all((queries.get(rung) or {}).get("status") in {"available", "not-needed"}
                for rung in ("apogee", "galah", "gspspec"))
            and (record.get("lamost") or {}).get("status") in {"no-association", "not-queried"}
            and (record.get("shboost") or {}).get("status") in {"available", "not-needed"}
            and "network_failure" not in record and "lamost_network_failure" not in record)


def _load_field(directory, tic_id):
    """Reconstruct retained field context, or return ``None`` when not available."""
    directory = Path(directory)
    context = _available_record(directory / FIELD_CONTEXT_FILE)
    tic_neighbors = _available_record(directory / TIC_NEIGHBORS_QUERY_FILE)
    if context is None or tic_neighbors is None or str(context.get("tic_id")) != str(tic_id):
        return None
    tic_payload = _load_record(directory / "tic_target.json")
    rows = tic_payload.get("data") if isinstance(tic_payload, dict) else None
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        return None
    if not isinstance(context.get("target"), dict) or not isinstance(context.get("neighbors"), list):
        return None
    # A field kept before Gaia's velocities were read is asked again.
    if not set(GAIA_VELOCITY_FIELDS) <= context["target"].keys():
        return None
    return rows[0], context.get("target"), context.get("neighbors"), {
        "tic": _load_record(directory / TIC_TARGET_QUERY_FILE),
        "gaia": _load_record(directory / GAIA_CONE_QUERY_FILE),
        "tic_neighbors": tic_neighbors,
    }


def _trilegal_magnitude_limit(record):
    """The retained TRILEGAL query's declared faint magnitude limit, when it records one."""
    form = record.get("submitted_form") if isinstance(record, dict) else None
    if not isinstance(form, list):
        return None
    try:
        raw = dict(form).get("mag_lim")
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0.0 else None


def _load_trilegal(directory):
    """Return retained background when its record is available and digest-bound."""
    query_path = Path(directory) / "trilegal_query.json"
    record = _available_record(query_path)
    if record is None:
        return None
    if not record_simulates_target_field(record):
        raise ValueError(
            "the retained TRILEGAL population in {0} predates the Galactic field submission and simulates "
            "another field; acquire this scene in a new output_dir".format(query_path.parent))
    if is_fallback_record(record):
        # A fallback never stands in for TRILEGAL on a rerun: try TRILEGAL again.
        return None
    population = _digest_bound_population(query_path, record)
    return None if population is None else (population, query_path, record)
