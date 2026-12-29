"""Version-three prepared input: period measure attachment and changed-handoff refusal."""

from __future__ import annotations

import csv
import json
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from scipy.special import logsumexp

from trex.app import run
from trex.app.example import DEMONSTRATION_DRAWS, DEMONSTRATION_SUPERSAMPLING
from trex.evidence import mc_scenario
from trex.evidence.scenario_table import scenario_period_log_priors
from trex.evidence.nested_evidence import _selected_nested_estimator
from trex.evidence.period_posterior import PeriodMeasure, photometry_identity
from tests.fixtures.synthetic_observations import synthetic_portable_trex_inputs


def _measure_payload(time, flux, sigma):
    identity = photometry_identity(time, flux, sigma, sectors=[1, 2])
    return {
        "method": "trex-period-measure-v1",
        "reference_period_days": 3.2,
        "periods_days": [3.2],
        "log_weights": [0.0],
        "omitted_mass": 0.0,
        "origin": "prior-only",
        "support_complete": True,
        "search_terms": {
            "intrinsic_period_prior_included": False,
            "coverage_likelihood_included": False,
            "duration_likelihood_included": False,
            "g21_period_prior_included": False,
        },
        "observations": {
            **identity,
            "time_system": "BTJD_TDB",
            "shared_with_scenario_likelihood": True,
            "scenario_time_system": identity["time_system"],
            "scenario_photometry_domain": "native-shared-epoch",
        },
    }


def _write_input(tmp_path):
    scene, binding, time, flux, sigma, period = synthetic_portable_trex_inputs(tmp_path / "source")
    directory = tmp_path / "input"
    directory.mkdir()
    shutil.copyfile(scene.trilegal_cache, directory / "background.csv")
    np.savez(
        directory / "arrays.npz", time=time, flux=flux, sigma=sigma,
        bin_integration_days=binding["bin_integration_days"])
    payload = {
        "version": 3,
        "photometry_domain": "native-shared-epoch",
        "scene": {key: value for key, value in scene.to_dict().items() if key != "trilegal_cache"},
        "period_days": period,
        "binding": {
            "sector_weights": {str(key): value for key, value in binding["sector_weights"].items()},
            "exptime_days": binding["exptime_days"],
            "depth_ppm": binding["depth_ppm"],
            "random_seed": binding["random_seed"],
            "bin_integration_days": binding["bin_integration_days"],
        },
        "period_measure": _measure_payload(time, flux, sigma),
    }
    (directory / "trex-input.json").write_text(json.dumps(payload), encoding="utf-8")
    return directory, payload, time, flux, sigma


def test_version_three_input_attaches_the_complete_period_measure(tmp_path):
    directory, payload, time, _, _ = _write_input(tmp_path)

    bound, observed, _, _ = run.load_input(directory)

    measure = bound._require_scene()["measured"]["period_posterior"]
    assert isinstance(measure, PeriodMeasure)
    assert measure.reference_period_days == pytest.approx(payload["period_days"])
    np.testing.assert_array_equal(observed["time"], time)
    assert dict(bound._require_scene()["sector_weights"]) == {1: 3.0, 2: 1.0}


def test_version_three_input_refuses_a_digest_that_does_not_match_the_arrays(tmp_path):
    directory, payload, _, _, _ = _write_input(tmp_path)
    payload["period_measure"]["observations"]["dataset_digest"] = "0" * 64
    (directory / "trex-input.json").write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="dataset digest"):
        run.load_input(directory)


def test_changed_period_measure_refuses_the_retained_handoff_before_any_draw(tmp_path, capsys):
    directory, payload, _, _, _ = _write_input(tmp_path)
    output = tmp_path / "output"
    output.mkdir()
    checkpoint = output.with_name(output.name + ".escalation")
    checkpoint.mkdir(mode=0o700)
    bound, _, _, _ = run.load_input(directory)
    binding = {
        "inputs": {
            Path(path).name: digest
            for path, digest in bound._require_scene()["input_artifacts"].items()},
        "draws": 8,
        "nsamples": 20,
        "estimator": _selected_nested_estimator(),
    }
    retained = {
        "binding": {**binding, "period_measure": payload["period_measure"]},
        "state": {},
    }
    retained["binding"].pop("period_measure")
    (checkpoint / "monte-carlo.json").write_text(json.dumps(retained), encoding="utf-8")

    code = run.main([str(directory), str(output), "--draws", "8"])

    assert code == 2
    assert "period_measure" in capsys.readouterr().err


def test_reduced_prepared_period_measure_preserves_mc_limb_darkening_order(tmp_path, monkeypatch):
    """The checkpoint-enabled fixed run and the period row retain the same ordered events."""
    directory, delta, _, _, _ = _write_input(tmp_path)
    fixed = {key: value for key, value in delta.items() if key not in {"period_measure", "photometry_domain"}}
    fixed["version"] = 2

    def mc_events(name, prepared):
        (directory / "trex-input.json").write_text(json.dumps(prepared), encoding="utf-8")
        output = tmp_path / name
        code = run.main([str(directory), str(output), "--draws", "512", "--nsamples", "1"])
        assert code == run.EXIT_COMPLETED, name
        receipt = json.loads((output / "summary.json").read_bytes())
        return [event for event in receipt["calculation_provenance"]["limb_darkening"]
                if event.get("stage") == "monte-carlo"]

    monkeypatch.setenv("TREX_ESCALATION_DEADLINE_MONOTONIC", str(time.monotonic() + 300))
    reference = mc_events("reduced-fixed", fixed)
    assert (tmp_path / "reduced-fixed.escalation" / "initial-mc.npz").is_file()
    names = [event["scenario"] for event in reference]
    assert names.index("BEBx2P-eclipsed-secondary") < names.index("neighbor-0-source-100002-host-setup"), names
    assert mc_events("reduced-delta", delta) == reference


def test_period_mixture_summary_does_not_report_minimum_row_ess_as_sampling_error(tmp_path, monkeypatch):
    # Use the real scalar evaluator to keep this publication check independent of JIT setup.
    monkeypatch.setattr(mc_scenario, "HAS_JAX_TREX", False)
    directory, payload, time, flux, sigma = _write_input(tmp_path)
    time, flux, sigma = time[::4], flux[::4], sigma[::4]
    np.savez(directory / "arrays.npz", time=time, flux=flux, sigma=sigma,
             bin_integration_days=payload["binding"]["bin_integration_days"])
    payload["period_measure"] = {
        **_measure_payload(time, flux, sigma),
        "periods_days": [payload["period_days"], 5.1],
        "log_weights": np.log([0.25, 0.75]).tolist(),
    }
    (directory / "trex-input.json").write_text(json.dumps(payload), encoding="utf-8")
    output = tmp_path / "mixture"
    code = run.main([str(directory), str(output), "--draws", "448", "--nsamples", "1"])
    assert code == run.EXIT_COMPLETED, f"expected a usable two-period mixture, got exit {code}"

    summary = json.loads((output / "summary.json").read_bytes())
    marginalization = json.loads((output / "period-marginalization.json").read_bytes())
    assert [row["period_days"] for row in marginalization["per_period"]] == [3.2, 5.1], marginalization
    assert marginalization["same_seed_across_periods"] is True, marginalization
    assert summary["effective_sample_sizes"]["TP"] == marginalization["effective_sample_sizes"]["TP"], summary
    uncertainty = summary["sampling_uncertainty"]
    assert uncertainty["status"] == "unavailable", uncertainty
    assert uncertainty["reason"] == "shared-period-draws", uncertainty
    assert "fpp_standard_error" not in uncertainty and "nfpp_standard_error" not in uncertainty, uncertainty
    diagnostic, = (item for item in summary["diagnostics"] if item["name"] == "fpp-nfpp-sampling-uncertainty")
    assert "shared-period-draws" in diagnostic["message"], diagnostic


@pytest.mark.slow
def test_prepared_period_measure_matches_real_fixed_period_integrals(tmp_path):
    """Bounded CLI software check with the real scene, evidence and output writer."""
    directory, delta, _, _, _ = _write_input(tmp_path)
    period = delta["period_days"]
    other_period = 5.1
    masses = np.array([1 / 4, 3 / 4])
    fixed = {key: value for key, value in delta.items() if key not in {"period_measure", "photometry_domain"}}
    fixed["version"] = 2
    # The measure's photometry is unfolded; a fixed-period input has to say so itself.
    fixed["binding"] = {**fixed["binding"], "folding": {"odd_even_apart": True}}
    mixture = {
        **delta, "period_measure": {
            **delta["period_measure"], "periods_days": [period, other_period], "log_weights": np.log(masses).tolist(),
        },
    }

    def calculate(name, prepared):
        (directory / "trex-input.json").write_text(json.dumps(prepared), encoding="utf-8")
        output = tmp_path / name
        code = run.main([
            str(directory), str(output), "--draws", str(DEMONSTRATION_DRAWS),
            "--nsamples", str(DEMONSTRATION_SUPERSAMPLING),
        ])
        receipt = {path.name: json.loads(path.read_bytes()) for path in output.glob("*.json")}
        failure = receipt.get("failure.json", {})
        assert code == run.EXIT_COMPLETED, (
            f"{name}: expected exit {run.EXIT_COMPLETED}, got {code}; "
            f"{failure.get('error_type')}: {failure.get('reason')}"
        )
        with (output / "scenarios.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        labels = [(row["ID"], row["scenario"]) for row in rows]
        return receipt, labels, np.array([float(row["prob"]) for row in rows])

    single, single_labels, delta_prob = calculate("delta", delta)
    combined, combined_labels, combined_prob = calculate("mixture", mixture)
    primary, labels, fixed_prob = calculate("fixed", fixed)
    alternate, alternate_labels, _ = calculate("fixed-alternate", {**fixed, "period_days": other_period})
    assert labels == alternate_labels == single_labels == combined_labels

    fixed_rows = np.array([
        [float(row["mc_ln_evidence"]) for row in receipt["summary.json"]["scenario_monte_carlo_evidence"]]
        for receipt in (primary, alternate)
    ])
    assert np.any(np.isfinite(fixed_rows[:, 0])) and fixed_rows[0, 0] != fixed_rows[1, 0], fixed_rows[:, 0]
    measure = combined["period-marginalization.json"]
    assert [row["period_days"] for row in measure["per_period"]] == [period, other_period], measure
    np.testing.assert_array_equal(np.asarray(single["period-marginalization.json"]["per_period"][0]["lnZ"], float),
                                  fixed_rows[0])
    np.testing.assert_array_equal(np.asarray([row["lnZ"] for row in measure["per_period"]], float), fixed_rows)
    np.testing.assert_array_equal(delta_prob, fixed_prob)
    for field in ("FPP", "NFPP"):
        assert single["summary.json"][field] == primary["summary.json"][field], field
    assert single["summary.json"]["sampling_uncertainty"] == primary["summary.json"]["sampling_uncertainty"]
    fixed_priors = primary["summary.json"]["period_log_priors"]
    mc_rows = primary["summary.json"]["scenario_monte_carlo_evidence"]
    assert {row["scenario"] for row in mc_rows} == set(fixed_priors)
    priors_by_index = scenario_period_log_priors(period, len(labels))
    assert {row["scenario_index"] for row in mc_rows} == set(range(len(labels))), mc_rows
    for row in mc_rows:
        expected = priors_by_index[row["scenario_index"]]
        assert fixed_priors[row["scenario"]] == pytest.approx(expected, rel=0, abs=1e-15), row
        assert row["period_log_prior"] == pytest.approx(expected, rel=0, abs=1e-15), row

    priors = np.vstack([scenario_period_log_priors(value, len(labels)) for value in (period, other_period)])
    expected_lnZ = logsumexp(fixed_rows + priors, b=masses[:, None], axis=0)
    expected_prob = np.exp(expected_lnZ - logsumexp(expected_lnZ))
    np.testing.assert_allclose(np.asarray(measure["marginalized_lnZ"], float), expected_lnZ, rtol=0, atol=1e-12)
    np.testing.assert_allclose(combined_prob, expected_prob, rtol=1e-12, atol=0)
    assert combined["summary.json"]["FPP"] == pytest.approx(
        sum(prob for (_, label), prob in zip(labels, expected_prob) if label not in {"TP", "PTP", "DTP"}), rel=1e-12)
    assert combined["summary.json"]["NFPP"] == pytest.approx(
        sum(prob for (_, label), prob in zip(labels, expected_prob) if label in {"NTP", "NEB", "NEBx2P"}), rel=1e-12)

    def mc_events(receipt):
        # Completion order can differ across runs, but each measured event still counts.
        return Counter(
            json.dumps(event, sort_keys=True)
            for event in receipt["summary.json"]["calculation_provenance"]["limb_darkening"]
            if event.get("stage") == "monte-carlo"
        )

    reference_events = mc_events(primary)
    assert reference_events, "the fixed-period run must publish its measured MC limb darkening"
    for name, receipt in (("delta", single), ("mixture", combined)):
        events = mc_events(receipt)
        assert events == reference_events, (
            f"{name} reference-period MC limb darkening differs; "
            f"missing: {reference_events - events}; extra: {events - reference_events}"
        )
