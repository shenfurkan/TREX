"""Find a star's public high-resolution contrast tables on ExoFOP.

Only ExoFOP's measured sensitivity tables (not fitted curves and not PDF plots)
whose facility, instrument and filter map to a retained photon response are
used.  The selected table is saved under the run's output directory so a
rerun reuses the same file and the scene request keeps the same identity.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from trex.runtime.transport import DEFAULT_USER_AGENT, sleep_before_retry
from trex.acquisition.contrast_curve import measured_contrast_curve

EXOFOP_TARGET_URL = "https://exofop.ipac.caltech.edu/tess/target.php"
EXOFOP_FILE_URL = "https://exofop.ipac.caltech.edu/tess/get_file.php"
CONTRAST_DIRECTORY = "contrast_curves"
METADATA_FILE = "exofop.json"
REQUEST_ATTEMPTS = 3
REQUEST_TIMEOUT_SECONDS = 30
MAXIMUM_JSON_BYTES = 8_000_000
MAXIMUM_TABLE_BYTES = 1_000_000
# Closest to the TESS passband first: converting a curve to TESS relies on a
# blackbody pair ratio, smallest when the native filter is nearest TESS.
BAND_PREFERENCE = {
    "TESS": 0,
    "Gemini/Alopeke.EO_832": 1,
    "Gemini/Zorro.EO_832": 1,
    "WIYN/NESSI.NB832": 1,
    "Gemini/Alopeke.EO_562": 2,
    "Gemini/Zorro.EO_562": 2,
    "WIYN/NESSI.NB562": 2,
    "Keck/NIRC2.J": 3,
    "Keck/NIRC2.Brgamma": 4,
    "Keck/NIRC2.Kcont": 5,
}


def _read_url(url, *, limit, timeout=REQUEST_TIMEOUT_SECONDS):
    request = urllib.request.Request(url, headers={"User-Agent": DEFAULT_USER_AGENT})
    last_error = None
    for attempt in range(1, REQUEST_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = response.read(limit + 1)
            if len(payload) > limit:
                raise RuntimeError(f"response exceeds {limit} bytes")
            return payload
        except (OSError, RuntimeError) as error:
            last_error = error
            if attempt == REQUEST_ATTEMPTS:
                break
            sleep_before_retry(2.0 ** attempt)
    raise RuntimeError(f"request to {url} failed: {last_error}") from last_error


def _imaging_band(entry):
    label = " ".join(str(entry.get(key, "")) for key in ("itel", "iinst")).lower()
    filter_name = str(entry.get("ifilt", "")).strip()
    if ("alopeke" in label or "zorro" in label) and "gemini" in label:
        match = re.match(r"\s*(\d{3,4})", filter_name)
        if match and match.group(1) in {"562", "832"}:
            instrument = "Alopeke" if "alopeke" in label else "Zorro"
            return f"Gemini/{instrument}.EO_{match.group(1)}"
    if "wiyn" in label and "nessi" in label:
        match = re.search(r"(?<!\d)(562|832)(?!\d)", filter_name)
        if match:
            return f"WIYN/NESSI.NB{match.group(1)}"
    if "keck" in label and "nirc2" in label:
        normalized = filter_name.lower().replace(" ", "").replace("-", "")
        if normalized.startswith("brgamma"):
            return "Keck/NIRC2.Brgamma"
        if normalized in {"j", "jband"}:
            return "Keck/NIRC2.J"
        if normalized.startswith("kcont") or "continuum" in normalized:
            return "Keck/NIRC2.Kcont"
    if "tess" in filter_name.lower():
        return "TESS"
    return None


def _filename_matches_band(filename, band, description=""):
    lower = filename.lower()
    text = f"{filename} {description}".lower()
    if band.startswith("Gemini/"):
        if not lower.endswith("_sensitivity.dat"):
            return False
        wavelength = band.rsplit("EO_", 1)[1]
        return re.search(rf"(?<!\d){re.escape(wavelength)}(?!\d)", lower) is not None
    if band.startswith("WIYN/NESSI."):
        if not lower.endswith(".dat"):
            return False
        wavelength = band[-3:]
        return re.search(rf"(?<!\d){wavelength}(?!\d)", text) is not None
    if band == "Keck/NIRC2.Kcont":
        return lower.endswith(".dat") and "kcont" in re.sub(r"[-_ ]", "", text)
    if band == "Keck/NIRC2.Brgamma":
        return lower.endswith("_sensitivity.dat") and any(
            token in lower for token in ("brgamma", "br-gamma", "br_gamma", "brg"))
    if band == "Keck/NIRC2.J":
        stem = re.sub(r"\.[^.]+$", "", lower)
        return lower.endswith("_sensitivity.dat") and bool(
            re.search(r"(^|[-_])j([-_.]|$)", stem))
    if band == "TESS":
        return lower.endswith("_sensitivity.dat") and "tess" in lower
    return False


def _candidate_tables(imaging, files):
    candidates = {}
    for entry in imaging:
        if not isinstance(entry, dict):
            continue
        band = _imaging_band(entry)
        if band is None:
            continue
        tag = str(entry.get("itag", "")).strip()
        for item in files:
            if not isinstance(item, dict):
                continue
            if tag and str(item.get("ftag", "")).strip() != tag:
                continue
            filename = item.get("fname")
            description = item.get("fdesc")
            if (not isinstance(filename, str) or not filename or Path(filename).name != filename
                    or not filename.lower().endswith(".dat")
                    or not _filename_matches_band(filename, band,
                                                  description if isinstance(description, str) else "")):
                continue
            file_id = str(item.get("fid", "")).strip()
            if not file_id.isdigit():
                continue
            candidates.setdefault(file_id, {
                "file_id": file_id,
                "filename": filename,
                "band": band,
                "instrument": " ".join(str(entry.get(key, "")).strip() for key in ("itel", "iinst")).strip(),
                "filter": str(entry.get("ifilt", "")).strip(),
                "observed_utc": str(entry.get("idate", "")).strip(),
                "download_url": f"{EXOFOP_FILE_URL}?id={file_id}",
            })
    return sorted(candidates.values(), key=lambda table: (
        BAND_PREFERENCE.get(table["band"], 99), -int(table["file_id"])))


def _write_metadata(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _load_cached(directory, record_path, tic_id):
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    if not isinstance(record, dict) or record.get("tic_id") != tic_id:
        return None, None
    table = record.get("table")
    if table is None:
        return None, record
    if not isinstance(table, dict):
        return None, None
    filename, band = table.get("filename"), table.get("band")
    if (not isinstance(filename, str) or Path(filename).name != filename
            or not isinstance(band, str)):
        return None, None
    path = directory / filename
    if path.is_symlink() or not path.is_file():
        return None, None
    try:
        measured_contrast_curve(path, band)
    except ValueError:
        return None, None
    return (path, band, table), record


def public_contrast_curve(tic_id, output_dir):
    """Return ``(path, band, table_record)`` for the best public ExoFOP table, or ``None``.

    The table is saved under ``output_dir/contrast_curves`` with metadata, so a
    rerun uses the same file without querying ExoFOP again.  A supported table
    that ExoFOP lists but that cannot be read raises RuntimeError rather than
    silently preparing the star without it.
    """
    tic_id = int(tic_id)
    directory = Path(output_dir) / CONTRAST_DIRECTORY
    record_path = directory / METADATA_FILE
    if record_path.is_file():
        cached, _record = _load_cached(directory, record_path, tic_id)
        if cached is not None:
            return cached
        if _record is not None and _record.get("table") is None:
            return None
    url = f"{EXOFOP_TARGET_URL}?id={tic_id}&json"
    try:
        payload = json.loads(_read_url(url, limit=MAXIMUM_JSON_BYTES).decode("utf-8"))
    except (OSError, ValueError, RuntimeError) as error:
        raise RuntimeError(f"the ExoFOP target page for TIC {tic_id} could not be read: {error}") from error
    if not isinstance(payload, dict):
        raise RuntimeError(f"the ExoFOP target page for TIC {tic_id} is not a JSON object")
    imaging = payload.get("imaging")
    files = payload.get("files")
    candidates = _candidate_tables(
        imaging if isinstance(imaging, list) else [],
        files if isinstance(files, list) else [],
    )
    record = {
        "tic_id": tic_id,
        "url": url,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "table": None,
        "candidates": [f"{table['band']} {table['filename']}" for table in candidates],
    }
    if not candidates:
        _write_metadata(record_path, record)
        return None
    failures = []
    for table in candidates:
        try:
            text = _read_url(table["download_url"], limit=MAXIMUM_TABLE_BYTES).decode("utf-8")
            directory.mkdir(parents=True, exist_ok=True)
            destination = directory / table["filename"]
            if destination.is_symlink():
                raise RuntimeError("destination is a symbolic link")
            temporary = directory / (table["filename"] + ".partial")
            temporary.write_text(text, encoding="utf-8")
            try:
                measured_contrast_curve(temporary, table["band"])
            except ValueError:
                temporary.unlink(missing_ok=True)
                raise
            os.replace(temporary, destination)
            measured_contrast_curve(destination, table["band"])
        except (OSError, ValueError, RuntimeError) as error:
            failures.append(f"{table['filename']}: {error}")
            continue
        record["table"] = table
        _write_metadata(record_path, record)
        return destination, table["band"], table
    raise RuntimeError(
        "ExoFOP lists public contrast tables for TIC {0} but none could be read: {1}".format(
            tic_id, "; ".join(failures)))
