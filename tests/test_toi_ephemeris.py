"""``trex toi`` looks for the transit where the light curve has it, not where a drifted ephemeris puts it."""
import lightkurve
import numpy as np
import pytest

from trex.app.toi_folding import _event_depth_ppm, _event_depths_ppm, _flattened, _placed_sectors

PERIOD, DURATION, DEPTH = 2.2623535, 2.0 / 24.0, 0.02


def _row(period, period_error=1.2e-4):
    return {"toi": "1.01", "tid": 1, "pl_orbper": period, "pl_orbpererr1": period_error,
            "pl_tranmid": 2459470.4, "pl_tranmiderr1": 6e-4, "pl_trandurh": 24.0 * DURATION,
            "pl_trandurherr1": 0.1, "pl_trandep": 1e6 * DEPTH, "pl_trandeperr1": 100.0}


def _curves(starts, depth=DEPTH):
    """One 25-day, 2-minute light curve per start [BTJD] with box transits of the true period."""
    rng, curves = np.random.default_rng(1), {}
    for sector, start in enumerate(starts, 1):
        time = np.arange(start, start + 25.0, 120.0 / 86400.0)
        phase = (time - 2470.4 + 0.5 * PERIOD) % PERIOD - 0.5 * PERIOD
        flux = 1.0 - depth * (np.abs(phase) <= 0.5 * DURATION) + rng.normal(0.0, 0.004, time.size)
        curves[sector] = lightkurve.LightCurve(time=time, flux=flux, flux_err=np.full(time.size, 0.004),
                                               meta={"TIMEDEL": 120.0 / 86400.0})
    return curves


def _depth(row, curves):
    period, epoch = row["pl_orbper"], row["pl_tranmid"] - 2457000.0
    time, flux, sigma, *_ = _flattened(curves, [row], period, epoch, DURATION)
    folded = (time - epoch + 0.5 * period) % period - 0.5 * period
    return _event_depth_ppm(folded, flux, sigma, period, DURATION)


def test_a_drifted_period_is_corrected_and_every_sector_kept():
    row, curves = _row(PERIOD + 1.8e-4), _curves([2475.0, 3210.0, 3800.0])
    drifted = _depth(row, {2: curves[2]})
    refined, kept, dropped, shifts, alignment = _placed_sectors(row, [row], curves)
    assert drifted[0] < 0.25e6 * DEPTH, f"the drift must hide the transit for this test to mean anything: {drifted}"
    assert sorted(kept) == [1, 2, 3] and not dropped, f"kept {sorted(kept)}, dropped {dropped}"
    assert not alignment
    assert refined["pl_orbper"] == pytest.approx(PERIOD, abs=0.1 * DURATION / 600), f"shifts {shifts}"
    measured, error = _depth(refined, kept)
    assert measured == pytest.approx(1e6 * DEPTH, rel=0.05), f"{measured} +- {error} ppm"


def test_a_precise_ephemeris_is_left_alone():
    row, curves = _row(PERIOD, 1e-6), _curves([2475.0, 3210.0])
    refined, kept, dropped, shifts, alignment = _placed_sectors(row, [row], curves)
    assert refined is row and sorted(kept) == [1, 2] and not dropped and not shifts and not alignment


def test_a_sector_without_a_visible_transit_is_left_out():
    row, curves = _row(PERIOD), _curves([2475.0, 3210.0], depth=0.0)
    _, kept, dropped, _, _ = _placed_sectors(row, [row], curves)
    assert sorted(kept) == [1] and sorted(dropped) == [2], f"kept {sorted(kept)}, dropped {dropped}"


def test_a_light_curve_without_the_listed_transit_is_refused():
    with pytest.raises(ValueError, match="shows no transit"):
        _event_depths_ppm(_row(PERIOD), 24470.0, -7011.0, 488.0)
