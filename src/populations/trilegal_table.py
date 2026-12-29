"""The retained TRILEGAL table: its columns, host measures and band magnitudes."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Dict

import numpy as np
from scipy.special import ndtr

from trex.foundation.constants import G, Msun, Rsun
from trex.foundation._validation import real_array, real_scalar


# A legacy 2MASS-only cache cannot supply the required apparent TESS column.
TRILEGAL_TESS_COLUMN = "TESS"
TRILEGAL_MASS_COLUMN = "Mact"
TRILEGAL_LOGG_COLUMN = "logg"
TRILEGAL_LOGTE_COLUMN = "logTe"
TRILEGAL_METALLICITY_COLUMN = "[M/H]"
TRILEGAL_FOOTER_MARKER = "#TRILEGAL"
TRILEGAL_EXTINCTION_COLUMN = "Av"
TRILEGAL_DISTANCE_MODULUS_COLUMN = "m-M0"
TRILEGAL_MAGNITUDE_UNIT = "mag"


def _parse_header(line: str) -> Dict[str, int]:
    """Parse unique names; allow a legacy unnamed leading pandas index only."""
    names = [name.strip() for name in line.split(",")]
    if any(not name for name in names[1:]) or len(set(names)) != len(names):
        raise ValueError("TRILEGAL population cache has empty or duplicate column names")
    return {name: index for index, name in enumerate(names) if name}


def trilegal_host_measure(population, tess_mag, tess_mag_error, *, tess_mag_interval=None,
                          minimum_effective_rows=0.0, magnitude_limit=None):
    """Condition an uncut field on a catalog apparent TESS magnitude and its 1σ error.

    ``tess_mag_interval=(low, high)`` [mag] replaces the Gaussian centre for a source whose
    colour is unknown: every T in the interval is equally admitted, smoothed by the measurement
    error ``tess_mag_error``, so no colour (and no spectral type) is preferred inside it.

    ``minimum_effective_rows`` is a caller-owned policy floor on the Kish effective
    number of conditioning rows. A retained field is one random realization of the
    luminosity function, so a host whose magnitude window selects only a few
    simulated stars gets a measure that changes with the realization rather than
    with the star. The default keeps the kernel's historical behaviour; a caller
    that must not let one realization decide a host passes its floor and receives
    a refusal instead.

    ``magnitude_limit`` is the simulation's declared faint limit in the retained band;
    a random realization's faintest star can lie slightly above it. Conditioning between
    the realized and declared limits stays inside the simulated population, while a
    source beyond the declared limit remains refused as extrapolation.
    """
    tess_mag = real_scalar(tess_mag, "host TESS magnitude")
    uncertainty = real_scalar(tess_mag_error, "host TESS magnitude uncertainty")
    simulated = np.asarray(population["tess_mag"], dtype=np.float64)
    if uncertainty <= 0.0 or not simulated.size or not np.isfinite(simulated).all():
        raise ValueError("host measure requires finite simulated TESS magnitudes and positive catalog uncertainty")
    limit = None if magnitude_limit is None else real_scalar(magnitude_limit, "TRILEGAL magnitude limit")
    if limit is not None and (not math.isfinite(limit) or limit <= 0.0):
        raise ValueError("TRILEGAL magnitude limit must be positive and finite")
    field_max = float(simulated.max()) if limit is None else max(float(simulated.max()), limit)
    field_range = "retained field spans T = {0:.3f}-{1:.3f}".format(simulated.min(), field_max)
    if tess_mag_interval is not None:
        low, high = (real_scalar(value, "host TESS magnitude interval") for value in tess_mag_interval)
        if not low < high or high < simulated.min() or low > field_max:
            raise ValueError("host TESS magnitude interval is empty or outside the retained TRILEGAL field; " + field_range)
    elif not simulated.min() <= tess_mag <= field_max:
        raise ValueError("host TESS magnitude is outside the retained TRILEGAL field; " + field_range)
    # Girardi et al. (2005), A&A 436, 895, §2.3: apparent magnitudes include
    # extinction and distance. Reweight rows in that observed band, not in absolute magnitude.
    with np.errstate(over="ignore", divide="ignore"):
        if tess_mag_interval is None:
            logw = -0.5 * np.square((simulated - tess_mag) / uncertainty)
        else:
            logw = np.log(ndtr((simulated - low) / uncertainty) - ndtr((simulated - high) / uncertainty))
    if not np.isfinite(logw).any():
        raise ValueError("retained TRILEGAL field has no representable host likelihood")
    weights = np.exp(logw - logw.max())
    weights /= weights.sum()
    keep = weights > 0
    effective_rows = float(1.0 / np.sum(weights**2))
    floor = real_scalar(minimum_effective_rows, "minimum effective conditioning rows")
    if floor < 0.0 or not math.isfinite(floor):
        raise ValueError("minimum effective conditioning rows must be finite and non-negative")
    if effective_rows < floor:
        # The refusal names the realized support so a scene records why it did not
        # use a host measure that the next TRILEGAL draw would replace.
        raise ValueError(
            "host TESS magnitude {0:.3f} selects {1:.1f} effective simulated rows "
            "(< {2:g}); a single 0.1 deg^2 realization does not determine this host ({3})".format(
                tess_mag, effective_rows, floor, field_range))
    return {
        **{name: np.asarray(population[name])[keep].tolist() for name in ("mass_solar", "radius_solar", "teff_k")},
        "weights": weights[keep].tolist(),
        "method": "TRILEGAL retained field conditioned on observed TESS magnitude",
        "limitations": "Model-based single-star field conditional, not measured stellar parameters or a calibrated selection correction.",
        "conditioning": {"tess_mag": tess_mag, "tess_mag_error": uncertainty,
                         **({"tess_mag_interval": [low, high]} if tess_mag_interval is not None else {}),
                         **({"magnitude_limit": limit} if limit is not None else {}),
                         "effective_rows": effective_rows},
    }


def load_trilegal_population(
    path: Path,
    target_tess_mag,
    *,
    extra_bands=None,
) -> Dict[str, np.ndarray]:
    """Read a retained TRILEGAL cache into per-star background arrays.

    Args:
        path: Candidate-owned TRILEGAL population CSV.
        target_tess_mag: Target TESS magnitude; brighter simulated stars are
            excluded because they are not unresolved background contaminants.
            ``None`` keeps every valid row for a caller that selects in another
            native band; the TESS magnitude is then a convenience column, not
            the population's selection depth. A native-only cache (for example
            the TRILEGAL ``Roman2024`` system, whose columns are WFI filters
            and no TESS magnitude) is accepted only with ``None`` and returns a
            NaN ``tess_mag`` row axis.
        extra_bands: Optional requested magnitude bands. Either an iterable of
            TRILEGAL column names (the band identity is the column name) or a
            mapping ``{band_id: column_name}`` for a provider whose band label
            differs from the column, e.g. ``{"H": "H", "Ks": "Ks"}``. Requested
            bands are retained on the same rows as ``tess_mag``.

    Returns:
        Dict of equal-length arrays ``tess_mag``, ``mass_solar``, ``logg_cgs``,
        ``teff_k``, ``radius_solar``, ``mh_dex``. The latter is TRILEGAL
        [M/H]=log10(Z/Z_sun), not mass-fraction Z or measured iron abundance.
        Optional ``av_mag`` and ``distance_modulus_mag`` retain Av and m-M0
        in magnitudes when present; absent values are not replaced.
        Optional boolean ``resolved_match`` retains producer-identified Gaia
        matches on the same rows so only anonymous-host selection excludes them.
        With ``extra_bands``, also ``band_magnitudes`` (``{band_id: mag array}``;
        NaN marks a cell the cache left unusable), ``band_valid``
        (``{band_id: bool array}``; False on those cells), ``bands``
        (``{band_id: {"column", "unit", "status"}}``), and ``missing_bands``
        (requested ids with no such column). A band whose column exists for
        only some rows is ``partially-missing``, never silently complete.
        Raw cells and mass/temperature must be valid even for brighter excluded
        stars; derived radii are checked for the retained population.
        Read/schema/physical failures raise ValueError with path/row context.
    """
    target_tess_mag = (
        None if target_tess_mag is None
        else real_scalar(target_tess_mag, "target TESS magnitude")
    )
    requested = _requested_bands(extra_bands)
    path = Path(path)
    required = (
        TRILEGAL_MASS_COLUMN,
        TRILEGAL_LOGG_COLUMN,
        TRILEGAL_LOGTE_COLUMN,
        TRILEGAL_METALLICITY_COLUMN,
    )
    tess, mass, logg, logte, mh, resolved = [], [], [], [], [], []
    band_values = {band: [] for band in requested}
    band_seen = {band: False for band in requested}
    # Apparent TESS already includes distance/extinction (Girardi 2005:441-442).
    # Preserve available physical context, never substitute zero for an absent A_V.
    try:
        with path.open(encoding="utf-8-sig") as stream:
            lines = ((number, line.strip()) for number, line in enumerate(stream, 1) if line.strip())
            _, header = next(lines, (0, ""))
            if not header:
                raise ValueError("TRILEGAL population cache has no simulated stars")
            columns = _parse_header(header)
            missing = [name for name in required if name not in columns]
            if missing:
                raise ValueError(f"TRILEGAL population cache lacks required columns: {', '.join(missing)}")
            # A Roman2024 TRILEGAL cache has no TESS column at all. It is usable
            # only for an explicitly native selection; a TESS cut is refused.
            has_tess = TRILEGAL_TESS_COLUMN in columns
            if not has_tess and target_tess_mag is not None:
                raise ValueError(
                    "TRILEGAL population cache has no TESS column; a TESS retention cut cannot be applied"
                )
            optional = {key: [] for key in (TRILEGAL_EXTINCTION_COLUMN, TRILEGAL_DISTANCE_MODULUS_COLUMN) if key in columns}
            extra_columns = {band: name for band, name in requested.items() if name in columns}
            read_columns = (*required, *optional, *extra_columns.values())
            if has_tess:
                read_columns = (*read_columns, TRILEGAL_TESS_COLUMN)
            has_resolved_match = "resolved_match" in columns
            if has_resolved_match:
                read_columns = (*read_columns, "resolved_match")
            last_column = max(columns[name] for name in read_columns)
            outputs = (*zip(required, (mass, logg, logte, mh)), *optional.items())
            if has_tess:
                outputs = ((TRILEGAL_TESS_COLUMN, tess), *outputs)
            terminated = False
            for row, line in lines:
                fields = line.split(",")
                footer = fields[1:] if header.startswith(",") and fields[0].strip().isdigit() else fields
                tokens = [field.strip() for field in footer]
                # Accept only complete known footer forms, not a marker inside data.
                normal_footer = (line == f"{TRILEGAL_FOOTER_MARKER} normally terminated"
                                 or tokens == [TRILEGAL_FOOTER_MARKER]
                                 or (tokens[:3] == [TRILEGAL_FOOTER_MARKER, "normally", "terminated"]
                                     and all(not token for token in tokens[3:])))
                if terminated:
                    raise ValueError(f"TRILEGAL population cache has data after its footer at {path}:{row}")
                if normal_footer:
                    terminated = True
                    continue
                if len(fields) <= last_column:
                    raise ValueError(f"TRILEGAL population cache has a truncated row at {path}:{row}")
                if has_resolved_match:
                    flag = fields[columns["resolved_match"]].strip().lower()
                    if flag not in ("0", "1", "false", "true"):
                        raise ValueError(f"TRILEGAL population has an invalid resolved_match at {path}:{row}")
                    resolved.append(flag in ("1", "true"))
                if extra_columns:
                    for band, column in extra_columns.items():
                        band_seen[band] = True
                        cell = fields[columns[column]].strip()
                        try:
                            value = float(cell) if cell else math.nan
                        except ValueError as exc:
                            raise ValueError(
                                f"TRILEGAL population has a non-numeric {column} at {path}:{row}"
                            ) from exc
                        band_values[band].append(value if math.isfinite(value) else math.nan)
                for name, output in outputs:
                    try:
                        value = float(fields[columns[name]])
                    except ValueError as exc:
                        raise ValueError(f"TRILEGAL population has a non-numeric {name} at {path}:{row}") from exc
                    if not math.isfinite(value) or (name == TRILEGAL_EXTINCTION_COLUMN and value < 0):
                        raise ValueError(f"TRILEGAL population has invalid {name} at {path}:{row}")
                    output.append(value)
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"TRILEGAL population cache is unreadable: {path}") from exc

    mass_solar = np.asarray(mass, dtype=float)
    # A native-only cache withholds TESS rather than inventing one; TESS-only
    # consumers then refuse the finite-magnitude requirement instead of
    # selecting on a substituted value.
    tess_mag = (np.asarray(tess, dtype=float) if has_tess
                else np.full(mass_solar.shape, np.nan))
    logg_cgs = np.asarray(logg, dtype=float)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        teff_k = np.power(10.0, np.asarray(logte, dtype=float))
    if mass_solar.size == 0:
        raise ValueError("TRILEGAL population cache has no simulated stars")
    if np.any(mass_solar <= 0.0) or np.any(teff_k <= 0.0) or not np.isfinite(teff_k).all():
        raise ValueError("TRILEGAL population cache has a non-physical mass or temperature")

    retained = (
        np.ones(tess_mag.shape, dtype=bool) if target_tess_mag is None
        else tess_mag >= float(target_tess_mag)
    )
    if not np.any(retained):
        raise ValueError(
            "TRILEGAL population has no simulated star fainter than the target"
        )

    mass_solar = mass_solar[retained]
    logg_cgs = logg_cgs[retained]
    # R = sqrt(G M / g): the simulated surface gravity, not a main-sequence
    # relation, sets the radius, so an evolved simulated star keeps its size.
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        radius_solar = np.power(10.0, (
            math.log10(G * Msun) + np.log10(mass_solar) - logg_cgs
        ) / 2.0 - math.log10(Rsun))
    if not np.isfinite(radius_solar).all() or np.any(radius_solar <= 0):
        raise ValueError("TRILEGAL population has an unrepresentable stellar radius")
    result = {
        "tess_mag": tess_mag[retained],
        "mass_solar": mass_solar,
        "logg_cgs": logg_cgs,
        "teff_k": teff_k[retained],
        "radius_solar": radius_solar,
        # Girardi 2005, trilegal.tex:eq_mh: [M/H]=log10(Z/Z_sun) [dex], not Z or measured [Fe/H].
        "mh_dex": np.asarray(mh, dtype=float)[retained],
    }
    for name, key in ((TRILEGAL_EXTINCTION_COLUMN, "av_mag"), (TRILEGAL_DISTANCE_MODULUS_COLUMN, "distance_modulus_mag")):
        if name in optional:
            result[key] = np.asarray(optional[name], dtype=float)[retained]
    if has_resolved_match:
        result["resolved_match"] = np.asarray(resolved, dtype=bool)[retained]
    if requested:
        magnitudes, valid, bands = {}, {}, {}
        missing_bands = []
        for band, column in requested.items():
            if not band_seen[band]:
                missing_bands.append(band)
                bands[band] = {"column": column, "unit": TRILEGAL_MAGNITUDE_UNIT, "status": "missing-column"}
                continue
            values = np.asarray(band_values[band], dtype=float)[retained]
            magnitudes[band] = values
            valid[band] = np.isfinite(values)
            # A column present in the header but unusable on every retained row
            # is still retained as missing magnitudes, never replaced by TESS.
            status = "retained" if bool(valid[band].all()) else "partially-missing"
            bands[band] = {"column": column, "unit": TRILEGAL_MAGNITUDE_UNIT, "status": status}
        result["band_magnitudes"] = magnitudes
        result["band_valid"] = valid
        result["bands"] = bands
        result["missing_bands"] = tuple(missing_bands)
    return result


def _requested_bands(extra_bands) -> Dict[str, str]:
    """Normalize ``extra_bands`` to ``{band_id: TRILEGAL column}`` without guessing aliases."""
    if extra_bands is None:
        return {}
    if isinstance(extra_bands, Mapping):
        requested = {}
        for band, column in extra_bands.items():
            if not isinstance(band, str) or not band.strip() or not isinstance(column, str) or not column.strip():
                raise ValueError("extra band identities and columns must be nonempty text")
            requested[band] = column
        return requested
    if isinstance(extra_bands, (str, bytes)):
        raise ValueError("extra_bands must be an iterable of column names, not one string")
    requested = {}
    for column in extra_bands:
        if not isinstance(column, str) or not column.strip():
            raise ValueError("extra band columns must be nonempty text")
        requested[column] = column
    return requested


def background_metallicity_dex(population) -> np.ndarray:
    """Require finite TRILEGAL [M/H]; never substitute target [Fe/H].

    A legacy population's ``tess_mag`` row axis, when present, must still
    align. A non-TESS population need not carry a TESS magnitude; the caller
    aligns this array to the rows selected in its own native band.
    """
    if not isinstance(population, Mapping) or "mh_dex" not in population:
        raise ValueError("background population requires retained TRILEGAL [M/H] (mh_dex)")
    metallicity = real_array(population["mh_dex"], "background mh_dex")
    if metallicity.ndim != 1 or not metallicity.size:
        raise ValueError("background mh_dex must be a finite nonempty vector")
    axis = population.get("tess_mag")
    if axis is not None:
        axis = np.asarray(axis)
        if axis.dtype.kind not in "iuf" or axis.ndim != 1 or axis.shape != metallicity.shape:
            raise ValueError("background mh_dex must be finite and match the retained stars")
    return metallicity


def background_band_magnitudes(population, band: str):
    """Return ``(magnitudes, valid_mask)`` for one requested native band.

    ``valid_mask`` is False where the retained cache left that star's band cell
    unusable. The caller must keep those rows and treat the band light as
    unknown; this helper never substitutes the TESS magnitude or another band.
    A band that was not requested/retained raises: silently falling back to
    TESS would turn "unknown H light" into a fabricated measurement.
    """
    if not isinstance(population, Mapping) or "band_magnitudes" not in population:
        raise ValueError(
            "background population was loaded without requested band magnitudes; "
            "reload it with extra_bands before using a non-TESS dataset"
        )
    if not isinstance(band, str) or not band.strip():
        raise ValueError("background band identity must be nonempty text")
    magnitudes = population["band_magnitudes"].get(band)
    if magnitudes is None:
        raise ValueError(f"background population does not retain band {band!r}")
    values = np.asarray(magnitudes, dtype=float)
    valid = np.asarray(population["band_valid"][band], dtype=bool)
    if values.ndim != 1 or not values.size or valid.shape != values.shape or not valid.any():
        raise ValueError(f"background band {band!r} has no usable magnitude for the retained stars")
    return values, valid


def background_dataset_magnitudes(population, band: str):
    """Magnitudes of one dataset band, accepting the legacy TESS column.

    A dataset whose band is TESS uses the retained ``tess_mag`` column when the
    population was loaded without explicit extra bands. Every other band must
    be a native retained column; there is no fallback to TESS or another band.
    """
    if isinstance(band, str) and band.strip().lower() == "tess" and "tess_mag" in population:
        values = np.asarray(population["tess_mag"], dtype=float)
        if values.ndim != 1 or not values.size:
            raise ValueError("legacy TESS band requires a nonempty tess_mag vector")
        return values, np.isfinite(values)
    return background_band_magnitudes(population, band)
