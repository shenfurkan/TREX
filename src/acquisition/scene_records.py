"""Validation of the identity, composition and per-dataset records a scene retains."""

from __future__ import annotations

import copy
import hashlib
import re
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite_number(value: object, name: str, *, positive: bool = False) -> float:
    from trex.foundation._validation import real_scalar

    return real_scalar(value, name, positive=positive)


def _metallicity_record(record: object, value: object, *, source_id: Optional[str] = None) -> Dict[str, Any]:
    """Validate the shared target/neighbour composition contract."""
    if not isinstance(record, Mapping):
        raise ValueError("metallicity_provenance must be a mapping")
    provenance = dict(record)
    if provenance.get("source") == "caller-supplied":
        required = {"source", "quantity", "value_dex", "uncertainty_dex"}
        references = [provenance[key] for key in ("citation", "uri") if key in provenance]
        if (not required <= set(provenance) or set(provenance) - required - {"citation", "uri"}
                or provenance["quantity"] not in ("[Fe/H]", "[M/H]")
                or not references or any(not isinstance(ref, str) or not ref.strip() for ref in references)
                or isinstance(provenance["value_dex"], (bool, np.bool_))
                or not isinstance(provenance["value_dex"], (int, float, np.integer, np.floating))
                or isinstance(provenance["uncertainty_dex"], (bool, np.bool_))
                or not isinstance(provenance["uncertainty_dex"], (int, float, np.integer, np.floating))
                or _finite_number(provenance["value_dex"], "metallicity value") != value):
            raise ValueError("caller metallicity provenance is incomplete or invalid")
        _finite_number(provenance["uncertainty_dex"], "metallicity uncertainty", positive=True)
        return copy.deepcopy(provenance)

    common = {"source", "quantity", "value_dex", "uncertainty_dex", "source_id",
              "retrieved_utc", "uri", "limitation"}
    extras = {
        "apogee-dr17": ({"apogee_id", "starflag", "fe_h_flag", "aspcapflag"}, "[Fe/H]"),
        "galah-dr3": ({"sobject_id", "dr2_source_id", "flag_sp", "flag_fe_h", "snr_c3_iraf"}, "[Fe/H]"),
        "lamost-dr4": ({"obs_id"}, "[Fe/H]"),
        "gaia-gspspec-calibrated": ({"flags_gspspec", "logg_gspspec", "calibration"}, "[M/H]"),
        "shboost-xp": ({"input_flag", "metallicity_output_flag"}, "[M/H]"),
    }
    source = provenance.get("source")
    if source not in extras:
        raise ValueError("metallicity_provenance does not name an admitted catalogue source")
    extra, quantity = extras[source]
    # Every catalogue source carries a raw-row binding; legacy SHBoost records may omit it.
    if (not (common | extra) <= set(provenance) <= (common | extra | {"binding"})
            or provenance.get("quantity") != quantity
            or isinstance(provenance["value_dex"], (bool, np.bool_))
            or not isinstance(provenance["value_dex"], (int, float, np.integer, np.floating))
            or isinstance(provenance["uncertainty_dex"], (bool, np.bool_))
            or not isinstance(provenance["uncertainty_dex"], (int, float, np.integer, np.floating))
            or _finite_number(provenance["value_dex"], "metallicity value") != value
            or (source_id is not None and provenance["source_id"] != source_id)):
        raise ValueError("metallicity_provenance does not match the scene source or metallicity")
    uncertainty = _finite_number(provenance["uncertainty_dex"], "metallicity uncertainty", positive=True)
    patterns = {
        "source_id": r"^[1-9][0-9]{0,18}$",
        "retrieved_utc": (r"^[0-9]{4}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])"
                          r"T([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](\.[0-9]+)?(Z|\+00:00)$"),
        "uri": r"^https://[^/\s]+(/[^\s]*)?$",
        "limitation": r"\S",
    }
    if any(not isinstance(provenance[key], str) or not re.search(pattern, provenance[key])
           for key, pattern in patterns.items()):
        raise ValueError("metallicity provenance is incomplete or invalid")
    binding = provenance.get("binding")
    if binding is None and source != "shboost-xp":
        raise ValueError("metallicity provenance requires its raw-row binding")
    if binding is not None and not isinstance(binding, Mapping):
        raise ValueError("metallicity provenance requires its raw-row binding")
    if source == "galah-dr3":
        if (set(binding) != {"artifact", "row_index_zero_based"}
                or not isinstance(binding["artifact"], str) or not binding["artifact"]
                or isinstance(binding["row_index_zero_based"], bool)
                or not isinstance(binding["row_index_zero_based"], int)
                or binding["row_index_zero_based"] < 0
                or provenance["flag_sp"] != 0 or provenance["flag_fe_h"] != 0
                or not isinstance(provenance["sobject_id"], int)
                or not isinstance(provenance["dr2_source_id"], str)
                or not re.search(patterns["source_id"], provenance["dr2_source_id"])
                or _finite_number(provenance["snr_c3_iraf"], "GALAH S/N") <= 30.0):
            raise ValueError("GALAH metallicity provenance is incomplete or invalid")
    elif source == "lamost-dr4":
        if (set(binding) != {"response"}
                or not isinstance(binding["response"], str) or not binding["response"].strip()
                or type(provenance["obs_id"]) is not int or provenance["obs_id"] <= 0):
            raise ValueError("LAMOST DR4 metallicity provenance is incomplete or invalid")
    elif source == "shboost-xp":
        binding_invalid = binding is not None and (
            set(binding) - {"columns"} != {"response", "values"}
            or not isinstance(binding.get("response"), str) or not binding.get("response")
            or not isinstance(binding.get("values"), Mapping)
        )
        if (binding_invalid or provenance["input_flag"] != "XP5pGBPRPJHKsW1W2W3W4"
                or provenance["metallicity_output_flag"] != "0"
                or uncertainty >= 0.3):
            raise ValueError("SHBoost flag 0 requires metallicity uncertainty below 0.3 dex")
    elif source == "apogee-dr17":
        if (set(binding) != {"response", "row"}
                or not isinstance(binding["response"], str) or not binding["response"]
                or not isinstance(binding["row"], Mapping)
                or not isinstance(provenance["apogee_id"], str) or not provenance["apogee_id"]
                or any(provenance[key] != 0 for key in ("starflag", "fe_h_flag", "aspcapflag"))):
            raise ValueError("APOGEE metallicity provenance is incomplete or invalid")
    else:
        if (set(binding) != {"response", "row"}
                or not isinstance(binding["response"], str) or not binding["response"]
                or not isinstance(binding["row"], Mapping)
                or not isinstance(provenance["flags_gspspec"], str)
                or len(provenance["flags_gspspec"]) < 13
                or "Recio-Blanco" not in str(provenance["calibration"])):
            raise ValueError("GSP-Spec metallicity provenance is incomplete or invalid")
    return copy.deepcopy(provenance)


def _target_identity(record, tic_id) -> Optional[Dict[str, Any]]:
    """Validate an optional exact target identity; never synthesize a TIC id."""
    if record is None:
        return None
    from trex.acquisition.identity import CatalogIdentity

    try:
        identity = CatalogIdentity.from_record(record)
    except ValueError as exc:
        raise ValueError("target_identity is not a valid exact catalog identity") from exc
    if identity.namespace == "tic" and tic_id is not None and identity.native_id != str(int(tic_id)):
        raise ValueError("target identity does not match the scene TIC id")
    return identity.to_record()


def _target_source_id(value, target_identity, resolved_source_ids) -> Optional[str]:
    """Resolve the target's scene source id without inventing a catalogue id.

    With datasets, the target must be named by the same identity text used in
    every observation. An exact target identity can supply it; otherwise the
    caller states it. A value that collides with a resolved neighbour is
    refused because the two sources would become indistinguishable.
    """
    if value is None and target_identity is not None:
        value = target_identity["native_id"]
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("target_source_id must be nonempty text")
    if value in resolved_source_ids:
        raise ValueError("target_source_id collides with a resolved neighbour identity")
    return value


def _dataset_band(value) -> Dict[str, Any]:
    """Validate a dataset's native band declaration.

    ``unit`` is the magnitude unit; no band conversion is performed here, so a
    band id that is not TESS is preserved with its own native system label.
    """
    if isinstance(value, str):
        value = {"id": value}
    if not isinstance(value, Mapping):
        raise ValueError("dataset band must be a mapping or band-id string")
    unknown = set(value) - {"id", "unit", "system", "reference", "population_column"}
    if unknown or not isinstance(value.get("id"), str) or not value["id"].strip():
        raise ValueError("dataset band requires an id and no unknown fields")
    band = {"id": value["id"], "unit": value.get("unit", "mag")}
    if band["unit"] != "mag":
        raise ValueError("dataset band magnitudes must be in magnitudes (unit 'mag')")
    for key in ("system", "reference", "population_column"):
        if value.get(key) is not None:
            if not isinstance(value[key], str) or not value[key].strip():
                raise ValueError("dataset band " + key + " must be nonempty text")
            band[key] = value[key]
    return band


def _dataset_aperture(value) -> Dict[str, Any]:
    """Validate the aperture/frame whose total is the share denominator."""
    if not isinstance(value, Mapping):
        raise ValueError("dataset aperture must be a mapping")
    unknown = set(value) - {"id", "kind", "denominator", "denominator_value", "frame"}
    if unknown:
        raise ValueError("dataset aperture has unknown fields")
    for key in ("id", "kind", "denominator"):
        if not isinstance(value.get(key), str) or not value[key].strip():
            raise ValueError("dataset aperture requires " + key)
    aperture = {key: value[key] for key in ("id", "kind", "denominator")}
    if value.get("denominator_value") is not None:
        aperture["denominator_value"] = _finite_number(
            value["denominator_value"], "dataset aperture denominator", positive=True
        )
    if value.get("frame") is not None:
        if not isinstance(value["frame"], str) or not value["frame"].strip():
            raise ValueError("dataset aperture frame must be nonempty text")
        aperture["frame"] = value["frame"]
    return aperture


def _dataset_fraction(value, label: str):
    """Return a scalar or tuple of per-cadence fractions in [0, 1]."""
    if isinstance(value, (list, tuple, np.ndarray)):
        array = np.asarray(value, dtype=float)
        if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
            raise ValueError(label + " must be a nonempty finite per-cadence sequence")
        if np.any(array < 0.0) or np.any(array > 1.0):
            raise ValueError(label + " is outside [0, 1]")
        return tuple(float(item) for item in array)
    scalar = _finite_number(value, label)
    if scalar < 0.0 or scalar > 1.0:
        raise ValueError(label + " is outside [0, 1]")
    return scalar


def _dataset_shares(value, source_ids, target_source_id, label: str) -> Dict[str, Dict[str, Any]]:
    """Normalize dataset shares onto every scene source.

    Accepts either ``{source_id: fraction}`` (construction) or the serialized
    ``[{"source_id", "fraction", "in_aperture"}]`` form. In the mapping
    shorthand an exact zero is the caller's outside-aperture declaration; the
    serialized form can state an in-aperture zero explicitly. A source declared
    outside the aperture keeps an exact zero share, not deletion. A source
    named neither here nor in ``outside_aperture`` is refused: "not modelled
    in this dataset" cannot be silently read as a zero.
    """
    flags: Dict[str, bool] = {}
    unset = object()
    if isinstance(value, Mapping) and value:
        rows = dict(value)
    elif isinstance(value, (list, tuple)) and value:
        rows = {}
        for row in value:
            if (not isinstance(row, Mapping) or set(row) - {"source_id", "fraction", "in_aperture"}
                    or not isinstance(row.get("source_id"), str)):
                raise ValueError(label + " share row is malformed")
            if row["source_id"] in rows:
                raise ValueError(label + " shares repeat a source")
            rows[row["source_id"]] = row["fraction"]
            flags[row["source_id"]] = row["in_aperture"] if "in_aperture" in row else True
    else:
        raise ValueError(label + " shares must be a non-empty mapping or list")
    unknown = set(rows) - set(source_ids)
    if unknown:
        raise ValueError(label + " shares name sources outside the scene")
    shares = {}
    for source_id, fraction in rows.items():
        normalized = _dataset_fraction(fraction, label + " fraction")
        explicit = flags.get(source_id, unset)
        if explicit is unset:
            # The mapping shorthand cannot state geometry; an exact zero is
            # the caller's outside-aperture declaration. The serialized list
            # form keeps an explicit in-aperture zero distinct.
            in_aperture = (
                any(value != 0.0 for value in normalized)
                if isinstance(normalized, tuple) else normalized != 0.0
            )
        else:
            in_aperture = explicit
        if not isinstance(in_aperture, (bool, np.bool_)):
            raise ValueError(label + " in_aperture must be boolean")
        if not in_aperture:
            if isinstance(normalized, tuple):
                if any(value != 0.0 for value in normalized):
                    raise ValueError(label + " outside-aperture source must have exactly zero share")
            elif normalized != 0.0:
                raise ValueError(label + " outside-aperture source must have exactly zero share")
        shares[source_id] = {"fraction": normalized, "in_aperture": bool(in_aperture)}
    return shares


def _dataset_cadence_ids(value, n_cadences: int) -> Optional[tuple]:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != n_cadences:
        raise ValueError("dataset cadence_ids must match its per-cadence share length")
    normalized = []
    for item in value:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (str, int, np.integer)) or not str(item).strip():
            raise ValueError("dataset cadence ids must be nonempty text or integers")
        normalized.append(item)
    if len(set(normalized)) != len(normalized):
        raise ValueError("dataset cadence ids must be unique")
    return tuple(normalized)


def _validated_dataset(record, source_ids, target_source_id, resolved_source_ids) -> Dict[str, Any]:
    if not isinstance(record, Mapping):
        raise ValueError("dataset must be a mapping")
    unknown = set(record) - {
        "dataset_id", "band", "aperture", "shares", "outside_aperture",
        "magnitudes", "cadence_ids",
    }
    if unknown:
        raise ValueError("dataset has unknown fields: " + ", ".join(sorted(unknown)))
    dataset_id = record.get("dataset_id")
    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ValueError("dataset requires a nonempty dataset_id")
    shares = _dataset_shares(record.get("shares"), source_ids, target_source_id, dataset_id)
    outside = record.get("outside_aperture", ())
    if isinstance(outside, str) or not isinstance(outside, (list, tuple)):
        raise ValueError(dataset_id + " outside_aperture must be a list of source ids")
    for source_id in outside:
        if source_id not in resolved_source_ids:
            raise ValueError(dataset_id + " outside_aperture names a source outside the resolved scene")
        if source_id in shares:
            raise ValueError(dataset_id + " source is both in and outside the aperture")
        shares[source_id] = {"fraction": 0.0, "in_aperture": False}
    missing = set(source_ids) - set(shares)
    if missing:
        raise ValueError(
            dataset_id + " does not state the aperture share of: " + ", ".join(sorted(missing))
        )
    lengths = {len(item["fraction"]) for item in shares.values() if isinstance(item["fraction"], tuple)}
    if len(lengths) > 1:
        raise ValueError(dataset_id + " per-cadence shares have inconsistent lengths")
    n_cadences = lengths.pop() if lengths else 1
    # A source inside the aperture cannot take more than the aperture's total;
    # a sum above one is an inconsistent denominator, not a modelling choice.
    for index in range(n_cadences):
        total = sum(
            item["fraction"][index] if isinstance(item["fraction"], tuple) else item["fraction"]
            for item in shares.values() if item["in_aperture"]
        )
        if total > 1.0 + 1e-9:
            raise ValueError(dataset_id + " aperture shares sum above one; denominator is inconsistent")

    magnitudes = {}
    raw_magnitudes = record.get("magnitudes", {})
    if not isinstance(raw_magnitudes, Mapping):
        raise ValueError(dataset_id + " magnitudes must be a mapping")
    unknown = set(raw_magnitudes) - set(source_ids)
    if unknown:
        raise ValueError(dataset_id + " magnitudes name sources outside the scene")
    for source_id, entry in raw_magnitudes.items():
        if isinstance(entry, Mapping):
            unknown = set(entry) - {"value", "uncertainty", "unavailable_reason"}
            if unknown:
                raise ValueError(dataset_id + " magnitude entry has unknown fields")
            value = entry.get("value")
            uncertainty = entry.get("uncertainty")
            reason = entry.get("unavailable_reason")
        else:
            value, uncertainty, reason = entry, None, None
        if value is None:
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(dataset_id + " unknown magnitude must state why")
            magnitudes[source_id] = {
                "value": None, "uncertainty": None, "unavailable_reason": reason,
            }
            continue
        if reason is not None:
            raise ValueError(dataset_id + " magnitude cannot be both measured and unavailable")
        magnitudes[source_id] = {
            "value": _finite_number(value, dataset_id + " magnitude"),
            "uncertainty": (None if uncertainty is None else _finite_number(
                uncertainty, dataset_id + " magnitude uncertainty")),
            "unavailable_reason": None,
        }
        if magnitudes[source_id]["uncertainty"] is not None and magnitudes[source_id]["uncertainty"] < 0.0:
            raise ValueError(dataset_id + " magnitude uncertainty must be non-negative")
    return {
        "dataset_id": dataset_id,
        "band": _dataset_band(record.get("band")),
        "aperture": _dataset_aperture(record.get("aperture")),
        "shares": shares,
        "magnitudes": magnitudes,
        "cadence_ids": _dataset_cadence_ids(record.get("cadence_ids"), n_cadences),
    }
