"""Real SPOC light curves for the aperture frame, planet radius and sector timing of trex.toi.

Independent anchors:
* NASA/STScI TESS Science Data Products Description Document (EXP-TESS-ARC-ICD-0014,
  Rev. F), Sec. 5.2.1-5.2.2: CROWDSAP is the target flux divided by the total
  aperture flux; PDCSAP_FLUX has the neighbouring light corrected and SAP_FLUX
  does not.  In normalized aperture-frame flux the PDCSAP reversion is
  F_ap = c F_pdc + (1 - c) with c = CROWDSAP, so a transit depth scales by c.
* TOI-1201 b (TIC 29960110): ExoFOP-TESS / NASA Exoplanet Archive PSCompPars and
  Kossakowski et al. (2021), A&A 656, A124, DOI 10.1051/0004-6361/202141587:
  Rp = 2.415 +/- 0.091 R_earth (paper: 2.415 +/- 0.090); TIC v8.2 header star
  radius 0.482388 +/- 0.0146884 R_sun.
* TOI-1645 / TIC 184679932 (ExoFOP disposition EB/FP, retired SB1) and TOI-6974 /
  TIC 348684814 (candidate, contamination ratio 4.97, historical off-target
  source): retained real SPOC sectors only; no FPP is calibrated to these stars.
"""
from __future__ import annotations

import math
from pathlib import Path

import lightkurve
import numpy as np
import pytest

from trex.app import toi
from trex.app import toi_products
from trex.evidence.diagnostics import TrexDiagnostic

# IAU 2015 Resolution B3 nominal constants: equatorial Earth radius 6.3781e6 m
# and solar radius 6.957e8 m, independent of the TREX constants module.
IAU_EARTH_TO_SOLAR_RADIUS_RATIO = 6.3781e6 / 6.957e8

DATA = Path(__file__).with_name("fixtures") / "real"

ROWS = {
    "1201": {
        "toi": "1201.01", "tid": 29960110, "pl_orbper": 2.4919771, "pl_orbpererr1": 7.1e-6,
        "pl_tranmid": 2458411.670877, "pl_tranmiderr1": 0.000733,
        "pl_trandurh": 1.4338141, "pl_trandurherr1": 0.1,
        "pl_trandep": 2093.9594201, "pl_trandeperr1": 134.0,
    },
    "6974": {
        "toi": "6974.01", "tid": 348684814, "pl_orbper": 7.7517707, "pl_orbpererr1": 3.63e-5,
        "pl_tranmid": 2459976.900453, "pl_tranmiderr1": 0.003716,
        "pl_trandurh": 3.975, "pl_trandurherr1": 0.1,
        "pl_trandep": 4381.0, "pl_trandeperr1": 227.1,
    },
    "1645": {
        "toi": "1645.01", "tid": 184679932, "pl_orbper": 2.1721416, "pl_orbpererr1": 1.94e-5,
        "pl_tranmid": 2458791.425546, "pl_tranmiderr1": 0.000115,
        "pl_trandurh": 2.7480823, "pl_trandurherr1": 0.1,
        "pl_trandep": 17864.5520776, "pl_trandeperr1": 76.0,
    },
}

TOI1201_PUBLISHED_RADIUS_REARTH = 2.415
TOI1201_PUBLISHED_RADIUS_ERROR_REARTH = 0.091
TOI1201_TIC_RADIUS_RSUN = 0.482388
TOI1201_TIC_RADIUS_ERROR_RSUN = 0.0146884


def _read(name):
    curve = lightkurve.read(str(DATA / name), flux_column="pdcsap_flux")
    return curve, int(curve.meta["SECTOR"])


def _depth(curves, row):
    period, epoch, duration = toi._runnable_ephemeris(row)[:3]
    time, flux, sigma, *_ = toi._flattened(curves, [row], period, epoch, duration)
    folded = (time - epoch + 0.5 * period) % period - 0.5 * period
    return toi._event_depth_ppm(folded, flux, sigma, period, duration)


def _independent_shift(raw, row):
    """Sector transit-time offset [days] from raw PDCSAP flux, independent of TREX.

    A local quadratic baseline plus a box over one period, scanned over the
    offset from the listed ephemeris.  Uses only the catalogue row and raw
    SPOC columns (no TREX flattening, timing or ephemeris helpers).
    """
    period = row["pl_orbper"]
    epoch = row["pl_tranmid"] - 2457000.0
    duration = row["pl_trandurh"] / 24.0
    time = np.asarray(raw.time.value, dtype=float)
    flux = np.asarray(raw.flux.value, dtype=float)
    err = np.asarray(raw.flux_err.value, dtype=float)
    good = np.isfinite(time) & np.isfinite(flux) & np.isfinite(err) & (err > 0)
    time, flux, err = time[good], flux[good], err[good]
    median = float(np.median(flux))
    normalized, sigma = flux / median - 1.0, err / median

    def score(shift):
        offset = (time - epoch - shift + 0.5 * period) % period - 0.5 * period
        near = np.abs(offset) <= 3.0 * duration
        local, values, errors = offset[near], normalized[near], sigma[near]
        inside = np.abs(local) <= 0.5 * duration
        design = np.column_stack((np.ones(local.size), local, local ** 2, inside.astype(float)))
        weight = 1.0 / errors
        coefficients = np.linalg.lstsq(design * weight[:, None], values * weight, rcond=None)[0]
        residual = (values - design @ coefficients) * weight
        return float(np.sum(residual ** 2))

    coarse = np.linspace(-0.25, 0.25, 201)
    best = coarse[int(np.argmin([score(value) for value in coarse]))]
    fine = np.linspace(best - 0.003, best + 0.003, 61)
    return float(fine[int(np.argmin([score(value) for value in fine]))]), time


def _independent_timing(row):
    """Per-sector event offsets and linear ephemeris from the retained fixtures."""
    period = row["pl_orbper"]
    epoch = row["pl_tranmid"] - 2457000.0
    shifts, orbits = {}, {}
    for sector in (18, 58, 85):
        raw, loaded = _read(f"toi-1645-s{sector}.fits")
        assert loaded == sector
        shifts[sector], time = _independent_shift(raw, row)
        orbits[sector] = float(np.round((np.median(time) - epoch) / period))
    slope, intercept = np.polyfit(
        [orbits[sector] for sector in sorted(shifts)],
        [shifts[sector] for sector in sorted(shifts)], 1)
    return shifts, orbits, period + slope, epoch + intercept


def test_crowded_star_depth_in_engine_curve_matches_sap_flux():
    raw, sector = _read("toi-1201-s109.fits")
    row = ROWS["1201"]
    share = float(raw.meta["CROWDSAP"])
    engine_curve = toi_products._aperture_total(raw.remove_nans().normalize(), sector)
    sap = lightkurve.read(str(DATA / "toi-1201-s109.fits"), flux_column="sap_flux").remove_nans().normalize()
    depth, error = _depth({sector: engine_curve}, row)
    sap_depth, sap_error = _depth({sector: sap}, row)
    tolerance = 2.0 * np.hypot(error, sap_error)
    assert depth == pytest.approx(sap_depth, abs=tolerance), (
        f"aperture-frame depth {depth:.1f} +- {error:.1f} ppm vs SAP {sap_depth:.1f} +- "
        f"{sap_error:.1f} ppm; CROWDSAP={share}; a missing or double dilution is outside 2 sigma")
    # Raw PDCSAP is already crowding-corrected; its normalized depth differs
    # from SAP by ~1/CROWDSAP, so comparing against SAP detects both the missing
    # reversion (depth too deep by 1/share) and a second dilution (too shallow).
    pdc_depth, pdc_error = _depth({sector: raw.remove_nans().normalize()}, row)
    assert abs(pdc_depth - sap_depth) > 2.0 * np.hypot(pdc_error, sap_error), (
        f"PDCSAP depth {pdc_depth:.1f} vs SAP {sap_depth:.1f} ppm are not separated by "
        f"CROWDSAP={share:.3f}; the aperture-frame comparison would not discriminate dilution")


def test_crowded_star_radius_matches_the_published_radius():
    raw, sector = _read("toi-1201-s109.fits")
    row = ROWS["1201"]
    share = float(raw.meta["CROWDSAP"])
    engine_curve = toi_products._aperture_total(raw.remove_nans().normalize(), sector)
    depth_ppm, depth_error_ppm = _depth({sector: engine_curve}, row)
    intrinsic_depth_ppm = depth_ppm / share
    intrinsic_error_ppm = depth_error_ppm / share
    radius_rearth = (TOI1201_TIC_RADIUS_RSUN
                     * np.sqrt(intrinsic_depth_ppm * 1e-6) / IAU_EARTH_TO_SOLAR_RADIUS_RATIO)
    # GUM uncertainty budget: 5.3% from the measured depth error, 3.1% from the
    # TIC radius uncertainty, 3.8% from the published planet-radius uncertainty.
    relative_depth_error = 0.5 * intrinsic_error_ppm / intrinsic_depth_ppm
    sigma_radius = TOI1201_PUBLISHED_RADIUS_REARTH * math.sqrt(
        relative_depth_error ** 2
        + (TOI1201_TIC_RADIUS_ERROR_RSUN / TOI1201_TIC_RADIUS_RSUN) ** 2
        + (TOI1201_PUBLISHED_RADIUS_ERROR_REARTH / TOI1201_PUBLISHED_RADIUS_REARTH) ** 2)
    assert abs(radius_rearth - TOI1201_PUBLISHED_RADIUS_REARTH) <= 2.0 * sigma_radius, (
        f"radius {radius_rearth:.3f} R_earth vs published {TOI1201_PUBLISHED_RADIUS_REARTH:.3f} "
        f"+- {TOI1201_PUBLISHED_RADIUS_ERROR_REARTH:.3f} (2 sigma combined={2 * sigma_radius:.3f})")
    # The published radius must also reject the two natural dilution mistakes:
    # using the un-reverted aperture depth (radius too small by sqrt(CROWDSAP))
    # or dividing by CROWDSAP twice (radius too large by 1/sqrt(CROWDSAP)).
    for mistake, wrong_radius in (
        ("missing CROWDSAP division", radius_rearth * math.sqrt(share)),
        ("double CROWDSAP division", radius_rearth / math.sqrt(share)),
    ):
        assert abs(wrong_radius - TOI1201_PUBLISHED_RADIUS_REARTH) > 2.0 * sigma_radius, (
            f"{mistake} gives {wrong_radius:.3f} R_earth, still within 2 sigma of the "
            f"published radius; the fixture would not discriminate it")


def test_flat_real_light_curve_reports_no_transit(tmp_path):
    raw, sector = _read("toi-6974-s99.fits")
    row = ROWS["6974"]
    share = float(raw.meta["CROWDSAP"])
    engine_curve = toi_products._aperture_total(raw.remove_nans().normalize(), sector)
    measured, error = _depth({sector: engine_curve}, row)
    listed = share * row["pl_trandep"]
    listed_error = share * row["pl_trandeperr1"]
    # ExoFOP TOI depth 4381 +- 227 ppm in the target frame is 1029 +- 53 ppm in
    # the aperture frame; the retained sector shows no such transit.
    difference_sigma = (listed - measured) / np.hypot(error, listed_error)
    assert difference_sigma > 3.0, (
        f"listed aperture depth {listed:.0f} +- {listed_error:.0f} ppm differs from the "
        f"measured {measured:.0f} +- {error:.0f} ppm by only {difference_sigma:.1f} sigma")
    framed = {**row, "pl_trandep": listed, "pl_trandeperr1": listed_error}
    _, _, _, detected = toi._event_depths_ppm(framed, listed, measured, error)
    assert detected is False
    diagnostics = [TrexDiagnostic(name="overall", status="warn", message="overall")]
    diagnostic = toi._add_transit_not_detected_diagnostic(diagnostics, measured, error, listed)
    assert [item.name for item in diagnostics] == ["transit-not-detected", "overall"]
    assert diagnostic.status == "warn"
    assert "no transit at the listed period and epoch" in diagnostic.message
    assert diagnostic.value == pytest.approx(measured)
    assert diagnostic.threshold == pytest.approx(listed)

    # The warning must survive into the user-facing summary result, not only
    # exist in a helper list.  A real TrexResult and target.write_outputs are
    # used; no sampling is run.
    from types import SimpleNamespace

    import pandas as pd

    from trex.app.target import target as trex_target
    from trex.evidence.diagnostics import generate_diagnostics

    lnZ = np.full(15, -100.0)
    lnZ[0] = -1.0
    result = generate_diagnostics(lnZ, effective_sample_sizes=dict.fromkeys(range(15), 5000.0))
    toi._add_transit_not_detected_diagnostic(result.diagnostics, measured, error, listed)
    star = SimpleNamespace(
        failure_record=None, probs=pd.DataFrame({"scenario": [], "probability": []}),
        FPP=result.fpp, NFPP=result.nfpp, trex_result=result,
        calculation_provenance={"limb_darkening": []})
    trex_target.write_outputs(star, tmp_path / "result")
    import json

    summary = json.loads((tmp_path / "result" / "summary.json").read_text(encoding="utf-8"))
    written = next(item for item in summary["diagnostics"] if item["name"] == "transit-not-detected")
    assert written["status"] == "warn"
    assert written["value"] == pytest.approx(measured)
    assert written["threshold"] == pytest.approx(listed)


def test_shifted_sectors_keep_every_sector_and_recover_the_depth():
    row = ROWS["1645"]
    curves = {}
    for sector in (18, 58, 85):
        raw, loaded = _read(f"toi-1645-s{sector}.fits")
        assert loaded == sector
        curves[sector] = toi_products._aperture_total(raw.remove_nans().normalize(), loaded)
    independent_shifts, orbits, independent_period, independent_epoch = _independent_timing(row)
    # Independent offsets grow with orbit number: the catalogue period is long
    # by ~8.4e-5 d, giving a ~1.6 h drift by sector 85 (not random TTVs).
    assert abs(independent_shifts[85] - independent_shifts[18]) > 0.5 / 24.0
    refined, kept, dropped, shifts, alignment = toi._placed_sectors(row, [row], curves)
    assert sorted(kept) == [18, 58, 85] and not dropped, f"kept {sorted(kept)}, dropped {dropped}"
    duration = row["pl_trandurh"] / 24.0
    timing_limit = 0.1 * duration
    listed_epoch = row["pl_tranmid"] - 2457000.0
    refined_epoch = refined["pl_tranmid"] - 2457000.0
    for sector in (18, 58, 85):
        # The measured sector offset must match the independent raw-flux timing
        # to better than the 0.1 T14 ingress-smearing limit.
        assert shifts[sector] == pytest.approx(independent_shifts[sector], abs=timing_limit), (
            f"sector {sector}: production shift {shifts[sector]:.5f} d vs independent "
            f"{independent_shifts[sector]:.5f} d; limit {timing_limit:.5f} d")
        predicted = ((refined_epoch - listed_epoch)
                     + orbits[sector] * (refined["pl_orbper"] - row["pl_orbper"]))
        assert abs(predicted - independent_shifts[sector]) <= timing_limit, (
            f"sector {sector}: refined ephemeris predicts {predicted:.5f} d vs independent "
            f"{independent_shifts[sector]:.5f} d; limit {timing_limit:.5f} d")
    # A single constant-period refined ephemeris places every sector; no
    # per-sector folding alignment is needed for these retained data.
    assert alignment == {}, f"unexpected per-sector fold alignment {alignment}"
    assert abs(refined["pl_orbper"] - row["pl_orbper"]) > 3.0 * row["pl_orbpererr1"], (
        "the fixture's drift must force a period correction larger than the catalogue uncertainty")
    assert abs(refined["pl_orbper"] - independent_period) <= 2.0 * row["pl_orbpererr1"]
    assert abs(refined_epoch - independent_epoch) <= timing_limit
    listed_depth, listed_error = _depth(kept, row)
    refined_depth, _ = _depth(kept, refined)
    assert refined_depth > 1.5 * listed_depth, (
        f"refined fold {refined_depth:.0f} ppm does not recover the smeared listed fold {listed_depth:.0f} ppm")
    # The smeared listed fold must reject the catalogue depth strongly enough
    # that leaving the ephemeris unrefined cannot pass the recovery test.
    assert abs(listed_depth - row["pl_trandep"]) > 3.0 * math.hypot(
        listed_error, row["pl_trandeperr1"])
    # Box-centre depth differs from the catalogue model fit by the limb-darkening
    # and detrending convention (independent simple fold gives 17080 +- 47 ppm,
    # production 16917 ppm); the wrong ephemeris gives 8398 ppm.
    assert refined_depth == pytest.approx(row["pl_trandep"], rel=0.10)
