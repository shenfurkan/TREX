"""Read GALAH DR3 abundance rows and validate Gaia associations.

Cold acquisition uses Data Central's ADQL main-star table instead of streaming
the 833 MB official allstar FITS.  The live TAP service
(https://datacentral.org.au/vo/tap/sync) exposes ``galah_dr3.main_star``; its
``TAP_SCHEMA.columns`` description names ``source_id`` as the Gaia DR2
source_id, so the targeted query is keyed by the DR2 counterparts already
obtained from ``gaiaedr3.dr2_neighbourhood``.  The GALAH DR3 page
(https://www.galah-survey.org/dr3/the_catalogues/) names Data
Release 3.2 and the ``_v2`` allstar FITS; Data Central's GALAH update page
(https://docs.datacentral.org.au/galah/dr3/updates/) states that DR3.2
did not change the main-star stellar parameters or abundances, only Gaia
identifiers/astrometry and radial velocities.  The TAP table therefore carries
the same [Fe/H] values while its identity join stays DR2; the DR3 identity is
verified against the bidirectional neighbourhood answer before a row is
admitted.  This is a documented service adaptation, not a claim that the TAP
table is the DR3.2 ``_v2`` schema.  Buder et al. (2021), MNRAS 506, 150, "Main
catalogues", retained at
``literature/buder_2021_galah_dr3/arxiv_source/mnras_v3.tex:1008-1029``,
establishes the one-row-per-star allstar semantics and TAP access.
"""

import math
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from astropy.io import fits

from .gaia_crossmatch import DR2_COUNTERPART_RADIUS_MAS, dr2_counterparts, query_gaia_neighborhood
from .identity import gaia_identifier as _gaia_identifier
from trex.acquisition.galah_query import (
    GALAH_DR3_FIELDS,
    GalahTargetedRelease,
    _failure_detail,
    _galah_targeted_rows,
    GALAH_DR3_URL as GALAH_DR3_URL,
    GALAH_DR3_TAP_URL as GALAH_DR3_TAP_URL,
    GALAH_DR3_TAP_TABLE as GALAH_DR3_TAP_TABLE,
    GALAH_DR3_SERVICE_RELEASE as GALAH_DR3_SERVICE_RELEASE,
    galah_shared_release as galah_shared_release,
    retain_galah_rows as retain_galah_rows,
    replay_galah_batches as replay_galah_batches,
    parse_galah_response as parse_galah_response,
)

# At most two mounted releases stay indexed in one process: a cohort reads the
# same release for many fields, while a rewritten or replaced file rebuilds.
_RELEASE_INDEX_LIMIT = 2
_RELEASE_INDEX_CACHE = {}


def _release_index_key(path):
    """Live identity of the release file, so a replacement or rewrite rebuilds."""
    stat = Path(path).stat()
    return (str(Path(path).resolve()), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def _release_row_index(path, table):
    """Sorted DR3/DR2 identity columns and their native row positions.

    One scan per retained release replaces a full-column ``np.isin`` scan for
    every field. Duplicate identities keep every native row; the caller sorts
    the union, so row order is the former scan's.
    """
    key = _release_index_key(path)
    cached = _RELEASE_INDEX_CACHE.get(key)
    if cached is not None:
        _RELEASE_INDEX_CACHE[key] = _RELEASE_INDEX_CACHE.pop(key)  # most-recently used
        return cached
    index = {}
    for name in ("dr3_source_id", "dr2_source_id"):
        identities = np.asarray(table[name])
        order = np.argsort(identities, kind="stable")
        index[name] = (identities[order], order)
    _RELEASE_INDEX_CACHE[key] = index
    while len(_RELEASE_INDEX_CACHE) > _RELEASE_INDEX_LIMIT:
        _RELEASE_INDEX_CACHE.pop(next(iter(_RELEASE_INDEX_CACHE)))
    return index


def _indexed_rows(index, name, wanted):
    """Native rows whose identity is in ``wanted``, without a release-length mask."""
    sorted_ids, order = index[name]
    rows = []
    for value in wanted:
        first = int(np.searchsorted(sorted_ids, value, side="left"))
        last = int(np.searchsorted(sorted_ids, value, side="right"))
        if last > first:
            rows.append(order[first:last])
    return np.concatenate(rows) if rows else np.empty(0, dtype=np.int64)


def galah_dr3_rows(release, dr3_ids: list[str], dr2_ids: list[str]) -> list[dict[str, Any]]:
    """Return rows binding requested DR3 or candidate DR2 identities, retaining ambiguity.

    ``release`` is either a retained official allstar FITS path (read in place)
    or a ``GalahTargetedRelease`` from ``galah_shared_release``. The live TAP
    table is keyed by Gaia DR2 ``source_id``; its rows carry ``dr3_source_id``
    as None and the caller's bidirectional neighbourhood check resolves it.
    Targeted rows carry a zero-based index across the ordered raw VOTable(s);
    ``release.row_space`` distinguishes that from an allstar release index.
    Exact DR3/DR2 identifiers are preserved as decimal
    strings and the selection/quality rules stay in ``galah_dr3_associations``.
    A mounted release is indexed once per process and reused for later fields;
    the index is rebound whenever the file's live identity changes.
    """
    if isinstance(release, GalahTargetedRelease):
        return _galah_targeted_rows(release, dr3_ids, dr2_ids)
    path = Path(release)
    dr3 = np.array([int(_gaia_identifier(value)) for value in dr3_ids], dtype=np.int64)
    dr2 = np.array([int(_gaia_identifier(value)) for value in dr2_ids], dtype=np.int64)
    if path.is_symlink() or not path.is_file():
        raise ValueError("GALAH release is not an available regular file")
    try:
        with fits.open(path, memmap=True) as hdus:
            if len(hdus) < 2 or not isinstance(hdus[1], fits.BinTableHDU):
                raise ValueError("GALAH release has no binary results table")
            hdu = hdus[1]
            info = hdu.fileinfo()
            if info is None or path.stat().st_size < info["datLoc"] + info["datSpan"]:
                raise ValueError("GALAH release results table is truncated")
            columns = hdu.columns
            if any(name not in columns.names for name in GALAH_DR3_FIELDS):
                raise ValueError("GALAH release lacks required identity or abundance columns")
            if any(columns[name].format != "K" or columns[name].bscale not in (None, 1)
                   or columns[name].bzero not in (None, 0) for name in GALAH_DR3_FIELDS[:3]):
                raise ValueError("GALAH release identity columns are not signed 64-bit integers")
            if any(columns[name].format not in ("B", "I", "J", "K") or columns[name].bscale not in (None, 1)
                   or columns[name].bzero not in (None, 0) for name in GALAH_DR3_FIELDS[3:5]):
                raise ValueError("GALAH release quality flags are not scalar integers")
            if any(columns[name].format not in ("E", "D") for name in GALAH_DR3_FIELDS[5:]):
                raise ValueError("GALAH release abundance or S/N columns are not floating point")
            table = hdu.data
            index = _release_row_index(path, table)
            selected = np.unique(np.concatenate([
                _indexed_rows(index, "dr3_source_id", dr3),
                _indexed_rows(index, "dr2_source_id", dr2),
            ]))
            result = []
            for index in selected:
                row = table[index]
                item = {key: int(row[key]) for key in GALAH_DR3_FIELDS[:5]}
                for key in GALAH_DR3_FIELDS[5:]:
                    value = float(row[key])
                    item[key] = value if math.isfinite(value) else None
                item["dr2_source_id"] = str(item["dr2_source_id"])
                item["dr3_source_id"] = str(item["dr3_source_id"])
                item["row_index_zero_based"] = int(index)
                result.append(item)
            return result
    except (OSError, IndexError, KeyError, TypeError, fits.VerifyError) as exc:
        raise ValueError(f"GALAH release could not be read completely: {type(exc).__name__}: {exc}") from exc


def validated_neighbourhood_pair(source_ids, forward, reverse):
    """Check that the forward and reverse Gaia neighbourhood answers agree.

    Every forward DR3->DR2 pair must reappear, identical, in the reverse
    DR2->DR3 answer, which may not name a DR2 source the forward answer did not
    give. Returns ``(forward_map, reverse_rows)``; raises ``ValueError`` when
    an answer is duplicated, incomplete or inconsistent.
    """
    forward_map = dr2_counterparts(forward, source_ids)
    all_forward = [row for entry in forward_map.values() for row in entry["counterparts"]]
    dr2_ids = {row["dr2_source_id"] for row in all_forward}
    reverse_ids = [_gaia_identifier(row["dr3_source_id"]) for row in reverse]
    reverse_map = dr2_counterparts(reverse, list(dict.fromkeys(reverse_ids)))
    all_reverse = [row for entry in reverse_map.values() for row in entry["counterparts"]]
    if any(row["dr2_source_id"] not in dr2_ids for row in all_reverse):
        raise ValueError("Gaia reverse neighbourhood returned an unrequested DR2 source")
    forward_pairs = [(row["dr3_source_id"], row["dr2_source_id"]) for row in all_forward]
    reverse_pairs = [(row["dr3_source_id"], row["dr2_source_id"]) for row in all_reverse]
    if (len(set(forward_pairs)) != len(forward_pairs) or len(set(reverse_pairs)) != len(reverse_pairs)
            or not set(forward_pairs).issubset(reverse_pairs)):
        raise ValueError("Gaia neighbourhood responses are duplicated or incomplete")
    reverse_by_pair = dict(zip(reverse_pairs, all_reverse))
    if any(reverse_by_pair[pair] != row for pair, row in zip(forward_pairs, all_forward)):
        raise ValueError("Gaia forward and reverse neighbourhood responses disagree")
    return forward_map, all_reverse


def galah_dr3_associations(
    source_ids: list[str], rows: list[dict[str, Any]], forward: list[dict[str, Any]], reverse: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Select only a unique, bidirectionally associated, quality-approved GALAH row.

    Both Gaia neighbourhood queries must have completed before this function is
    called; missing reverse links are errors, not evidence that GALAH is empty.
    """
    ids = [_gaia_identifier(value) for value in source_ids]
    if len(ids) != len(set(ids)):
        raise ValueError("Gaia source identities must be unique")
    forward_map, all_reverse = validated_neighbourhood_pair(ids, forward, reverse)
    rows_by_dr3, rows_by_dr2, close_reverse = {}, {}, {}
    for row in rows:
        if row.get("dr3_source_id") is not None:
            rows_by_dr3.setdefault(row["dr3_source_id"], []).append(row)
        rows_by_dr2.setdefault(row["dr2_source_id"], []).append(row)
    for item in all_reverse:
        if item["angular_distance"] < DR2_COUNTERPART_RADIUS_MAS:
            close_reverse.setdefault(item["dr2_source_id"], []).append(item)

    results: dict[str, dict[str, Any]] = {}
    for source_id in ids:
        counterparts = forward_map[source_id]["counterparts"]
        close = [row for row in counterparts if row["angular_distance"] < DR2_COUNTERPART_RADIUS_MAS]
        candidates = {id(row): row for row in rows_by_dr3.get(source_id, [])}
        for dr2_id in {row["dr2_source_id"] for row in close}:
            candidates.update((id(row), row) for row in rows_by_dr2.get(dr2_id, []))
        candidates = list(candidates.values())
        if not candidates:
            results[source_id] = {"status": "unavailable", "reason": "no exact or uniquely close GALAH row"}
            continue
        if len(candidates) != 1 or len(close) != 1:
            results[source_id] = {"status": "unavailable", "reason": "ambiguous GALAH or Gaia DR2 association"}
            continue
        row, dr2_id = candidates[0], close[0]["dr2_source_id"]
        reverse_close = close_reverse.get(dr2_id, [])
        # The live Data Central table carries only the Gaia DR2 source_id; a
        # missing DR3 identity is resolved by the bidirectional neighbourhood
        # check below, not by trusting either side alone.
        # The allstar value may arrive numeric; compare canonical identifiers.
        dr3_value = row.get("dr3_source_id")
        if ((dr3_value is not None and _gaia_identifier(dr3_value) != source_id) or row["dr2_source_id"] != dr2_id
                or len(reverse_close) != 1 or reverse_close[0]["dr3_source_id"] != source_id):
            results[source_id] = {"status": "unavailable", "reason": "ambiguous GALAH DR2-to-DR3 association"}
            continue
        # GALAH DR3 best practices, Buder et al. (2021), DOI 10.1093/mnras/stab1242.
        value, error, snr = (row.get(key) for key in ("fe_h", "e_fe_h", "snr_c3_iraf"))
        if (row.get("flag_sp") != 0 or row.get("flag_fe_h") != 0
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                       for v in (value, error, snr)) or error <= 0 or snr <= 30):
            results[source_id] = {"status": "unavailable", "reason": "GALAH iron quality, uncertainty or S/N cut"}
            continue
        results[source_id] = {"status": "available", "row": row}
    return results


def fetch_galah_gaia_neighborhood(output_dir, service, source_ids):
    """Retain completed forward and reverse Gaia cross-matches for GALAH DR3.

    A direction that does not complete is promoted into the outer record with
    its own name and typed transport/provider cause; the caller must not collapse
    it into a generic "GALAH unavailable".
    """
    output_dir = Path(output_dir)
    ids = [_gaia_identifier(value) for value in source_ids]
    if len(ids) != len(set(ids)):
        raise ValueError("Gaia source identities must be unique")
    retrieval_id = uuid4().hex
    forward_record, forward, failure = query_gaia_neighborhood(output_dir, service, "dr3_source_id", ids, retrieval_id)
    record = {"status": "unavailable", "forward": forward_record}
    if forward is None:
        detail = forward_record.get("reason") or _failure_detail(failure)
        record.update(
            failed_direction="forward",
            reason=f"forward Gaia DR3-to-DR2 neighbourhood unavailable: {detail}",
        )
        if failure is not None:
            record["backend"] = failure.endpoint
        if "network_failure" in forward_record:
            record["network_failure"] = forward_record["network_failure"]
        return record, None, None, failure
    try:
        dr2_ids = list(dict.fromkeys(_gaia_identifier(row["dr2_source_id"]) for row in forward))
    except (ValueError, KeyError, TypeError) as exc:
        record["reason"] = f"{type(exc).__name__}: {exc}"
        return record, None, None, None
    reverse_record, reverse, failure = query_gaia_neighborhood(output_dir, service, "dr2_source_id", dr2_ids, retrieval_id)
    record["reverse"] = reverse_record
    if reverse is None:
        detail = reverse_record.get("reason") or _failure_detail(failure)
        record.update(
            failed_direction="reverse",
            reason=f"reverse Gaia DR2-to-DR3 neighbourhood unavailable: {detail}",
        )
        if failure is not None:
            record["backend"] = failure.endpoint
        if "network_failure" in reverse_record:
            record["network_failure"] = reverse_record["network_failure"]
        return record, None, None, failure
    try:
        validated_neighbourhood_pair(ids, forward, reverse)
    except (ValueError, KeyError, TypeError) as exc:
        record["reason"] = f"bidirectional Gaia neighbourhood association invalid: {type(exc).__name__}: {exc}"
        return record, None, None, None
    record["status"] = "available" if ids else "not-needed"
    return record, forward, reverse, None
