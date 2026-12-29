"""Period-measure evaluation: complete support, failed rows and mixture checks."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.special import logsumexp

from trex.evidence.scenario_table import _SCENARIO_NAMES, scenario_period_log_priors
from trex.evidence.period_evidence import _save_cursor, evaluate_period_measure
from trex.evidence.period_posterior import PeriodMeasure


COUNT = 15


def _measure(periods, weights, *, omitted_mass=0.0, support_complete=True):
    masses = np.asarray(weights, dtype=float)
    masses = masses / masses.sum()
    log_weights = np.log(masses)
    return PeriodMeasure.from_mapping({
        "method": "trex-period-measure-v1",
        "reference_period_days": float(periods[0]),
        "periods_days": [float(value) for value in periods],
        "log_weights": [float(value) for value in log_weights],
        "omitted_mass": float(omitted_mass),
        "origin": "prior-only",
        "support_complete": bool(support_complete),
        "search_terms": {
            "intrinsic_period_prior_included": False,
            "coverage_likelihood_included": False,
            "duration_likelihood_included": False,
            "g21_period_prior_included": False,
        },
        "observations": {
            "dataset_digest": "a" * 64,
            "cadence_count": 10,
            "sectors": [1],
            "time_system": "BTJD_TDB",
            "flux_unit": "normalized-relative-aperture-flux",
            "shared_with_scenario_likelihood": True,
            "scenario_time_system": "phase-relative-days-from-transit-midpoint",
            "scenario_photometry_domain": "native-shared-epoch",
        },
    })


def _fits(count=COUNT):
    return {
        index: {
            "scenario_index": index,
            "scenario": _SCENARIO_NAMES.get(index, "N{0}".format(index)),
            "diagnostic_key": _SCENARIO_NAMES.get(index, "N{0}".format(index)),
            "source_id": "1",
            "neighbor_index": None,
            "status": "evaluated",
            "has_representative_draw": False,
            "mc_ln_evidence": -100.0,
            "ln_evidence": -100.0,
        }
        for index in range(count)
    }


def _evidence(period):
    values = np.full(COUNT, -100.0)
    values[0] = -0.4 - 0.05 * abs(period - 3.2)
    values[1] = -1.7
    values[3] = -2.4
    values[9] = -2.2
    return values


def test_finite_period_mixture_matches_an_independent_joint_normalization():
    periods = [1.5, 3.2, 11.0]
    masses = [0.2, 0.5, 0.3]
    calls = []

    def evidence(**kwargs):
        calls.append(kwargs["period_days"])
        kwargs["ess_out"].update({index: 5000.0 for index in range(COUNT)})
        kwargs["representative_fit_out"].update(_fits())
        return _evidence(kwargs["period_days"]), "ok"

    outcome = evaluate_period_measure(
        _measure(periods, masses),
        evidence_inputs={"period_days": 3.2},
        n_draws=64,
        random_seed=7,
        evidence_calculator=evidence,
        target_source_id="1",
    )

    matrix = np.vstack([_evidence(period) for period in periods])
    priors = np.vstack([scenario_period_log_priors(period, COUNT) for period in periods])
    log_masses = np.log(np.asarray(masses))
    log_masses -= logsumexp(log_masses)
    marginalized = logsumexp(matrix + priors + log_masses[:, None], axis=0)
    expected = np.exp(marginalized - logsumexp(marginalized))
    false_mask = np.ones(COUNT, dtype=bool)
    false_mask[[0, 3, 9]] = False
    expected_fpp = float(np.sum(expected[false_mask]))
    expected_nfpp = 0.0

    assert calls == periods
    assert outcome.status == "ok"
    np.testing.assert_allclose(outcome.lnZ, marginalized, rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(outcome.probs, expected, rtol=1e-13, atol=0.0)
    assert outcome.fpp == pytest.approx(expected_fpp, rel=1e-13, abs=1e-15)
    assert outcome.nfpp == pytest.approx(expected_nfpp, abs=1e-15)


def test_alias_reordering_does_not_change_the_marginalized_answer():
    periods = [1.5, 3.2, 11.0]
    masses = [0.2, 0.5, 0.3]

    def run(order):
        def evidence(**kwargs):
            kwargs["ess_out"].update({index: 5000.0 for index in range(COUNT)})
            kwargs["representative_fit_out"].update(_fits())
            return _evidence(kwargs["period_days"]), "ok"

        return evaluate_period_measure(
            _measure([periods[index] for index in order], [masses[index] for index in order]),
            evidence_inputs={"period_days": 3.2},
            n_draws=64,
            random_seed=7,
            evidence_calculator=evidence,
            target_source_id="1",
        )

    forward = run([0, 1, 2])
    reverse = run([2, 0, 1])
    np.testing.assert_allclose(reverse.lnZ, forward.lnZ, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(reverse.probs, forward.probs, rtol=0.0, atol=1e-13)
    assert reverse.fpp == pytest.approx(forward.fpp, rel=0.0, abs=1e-15)


def test_incomplete_support_defers_before_any_evidence_draw():
    calls = []

    def evidence(**kwargs):
        calls.append(kwargs)
        raise AssertionError("incomplete support must not evaluate evidence")

    outcome = evaluate_period_measure(
        _measure([3.2], [1.0], omitted_mass=1e-3),
        evidence_inputs={"period_days": 3.2},
        n_draws=64,
        random_seed=7,
        evidence_calculator=evidence,
        target_source_id="1",
    )

    assert calls == []
    assert outcome.status == "incomplete-period-support"
    assert outcome.lnZ is None
    assert "omits" in outcome.record["reason"]


def test_failed_row_is_retained_and_stops_the_partial_normalization():
    calls = []

    def evidence(**kwargs):
        calls.append(kwargs["period_days"])
        fits = _fits()
        if kwargs["period_days"] == 3.2:
            fits[0]["unresolved_numerical_failures"] = 2
            kwargs["representative_fit_out"].update(fits)
            return np.full(COUNT, -np.inf), "unresolved-numerical"
        kwargs["ess_out"].update({index: 5000.0 for index in range(COUNT)})
        kwargs["representative_fit_out"].update(fits)
        return _evidence(kwargs["period_days"]), "ok"

    outcome = evaluate_period_measure(
        _measure([1.5, 3.2, 11.0], [0.2, 0.5, 0.3]),
        evidence_inputs={"period_days": 3.2},
        n_draws=64,
        random_seed=7,
        evidence_calculator=evidence,
        target_source_id="1",
    )

    assert calls == [1.5, 3.2]
    assert outcome.status == "period-row-failed"
    assert outcome.failure_kind == "numerical"
    assert outcome.lnZ is None
    assert outcome.record["failed_period_days"] == pytest.approx(3.2)
    assert outcome.record["numerical_failures"]["TP"] == 2
    assert len(outcome.record["per_period"]) == 2


def test_structural_host_exclusion_is_not_reported_as_zero_sampled_weight():
    def evidence(**kwargs):
        fits = _fits()
        values = _evidence(kwargs["period_days"])
        values[1] = -np.inf
        fits[1]["status"] = "host-excluded"
        fits[1]["reason"] = "neighbour cannot reach the observed depth"
        kwargs["ess_out"].update({index: 5000.0 for index in range(COUNT) if index != 1})
        kwargs["representative_fit_out"].update(fits)
        return values, "ok"

    outcome = evaluate_period_measure(
        _measure([3.2], [1.0]),
        evidence_inputs={"period_days": 3.2},
        n_draws=64,
        random_seed=7,
        evidence_calculator=evidence,
        target_source_id="1",
    )

    assert outcome.status == "ok"
    assert outcome.record["per_period"][0]["structural_zero_scenarios"] == ["EB"]
    assert outcome.record["scenarios_with_zero_sampled_weight_at_every_period"] == []


def test_interrupted_period_rows_resume_in_order_with_identical_marginal_evidence(tmp_path):
    periods = [1.5, 3.2, 11.0]
    masses = [0.2, 0.5, 0.3]
    calls = []

    def evidence(**kwargs):
        calls.append(kwargs["period_days"])
        kwargs["ess_out"].update({index: 5000.0 for index in range(COUNT)})
        kwargs["representative_fit_out"].update(_fits())
        return _evidence(kwargs["period_days"]), "ok"

    reference = evaluate_period_measure(
        _measure(periods, masses), evidence_inputs={"period_days": 3.2}, n_draws=64,
        random_seed=7, evidence_calculator=evidence, target_source_id="1")
    calls.clear()

    def interrupted(**kwargs):
        if kwargs["period_days"] == 11.0:
            raise KeyboardInterrupt("simulated interruption in the last period")
        calls.append(kwargs["period_days"])
        kwargs["ess_out"].update({index: 5000.0 for index in range(COUNT)})
        kwargs["representative_fit_out"].update(_fits())
        return _evidence(kwargs["period_days"]), "ok"

    with pytest.raises(KeyboardInterrupt, match="simulated interruption"):
        evaluate_period_measure(
            _measure(periods, masses), evidence_inputs={"period_days": 3.2}, n_draws=64,
            random_seed=7, evidence_calculator=interrupted, target_source_id="1",
            checkpoint_directory=tmp_path, input_identity="scene-7")
    assert calls == [1.5, 3.2]
    calls.clear()

    resumed = evaluate_period_measure(
        _measure(periods, masses), evidence_inputs={"period_days": 3.2}, n_draws=64,
        random_seed=7, evidence_calculator=evidence, target_source_id="1",
        checkpoint_directory=tmp_path, input_identity="scene-7")
    assert calls == [11.0], "a resumed row must not be evaluated again"
    assert resumed.record["resumed_period_rows"] == 2
    np.testing.assert_allclose(resumed.lnZ, reference.lnZ, rtol=1e-13, atol=0.0)
    assert [row["period_days"] for row in resumed.record["per_period"]] == periods
    assert resumed.record["effective_sample_sizes"] == reference.record["effective_sample_sizes"]
    assert resumed.record["per_period"][0] == reference.record["per_period"][0]

    calls.clear()
    other = evaluate_period_measure(
        _measure(periods, masses), evidence_inputs={"period_days": 3.2}, n_draws=64,
        random_seed=7, evidence_calculator=evidence, target_source_id="1",
        checkpoint_directory=tmp_path, input_identity="other-scene")
    assert calls == periods, "another run's rows are not resumed"
    np.testing.assert_allclose(other.lnZ, reference.lnZ, rtol=1e-13, atol=0.0)
    cursor = tmp_path / "period_evidence_cursor.npz"
    cursor.write_bytes(b"not an archive")
    with pytest.raises(ValueError, match="corrupt or incomplete"):
        evaluate_period_measure(
            _measure(periods, masses), evidence_inputs={"period_days": 3.2}, n_draws=64,
            random_seed=7, evidence_calculator=lambda **_kwargs: pytest.fail("corrupt cursor must refuse"),
            target_source_id="1", checkpoint_directory=tmp_path, input_identity="other-scene")


def test_structural_host_exclusion_survives_period_resume(tmp_path):
    """A valid row may carry a structural -inf; the cursor must restore it, not refuse it."""
    periods = [1.5, 3.2, 11.0]
    masses = [0.2, 0.5, 0.3]
    calls = []

    def evidence(**kwargs):
        calls.append(kwargs["period_days"])
        values = _evidence(kwargs["period_days"])
        fits = _fits()
        fits[10]["status"] = "host-excluded"
        fits[10]["reason"] = "host outside the retained support"
        values[10] = -np.inf
        kwargs["ess_out"].update({index: 5000.0 for index in range(COUNT) if index != 10})
        kwargs["representative_fit_out"].update(fits)
        return values, "ok"

    reference = evaluate_period_measure(
        _measure(periods, masses), evidence_inputs={"period_days": 3.2}, n_draws=64,
        random_seed=7, evidence_calculator=evidence, target_source_id="1")

    def interrupted(**kwargs):
        if kwargs["period_days"] == 11.0:
            raise KeyboardInterrupt("simulated interruption in the last period")
        return evidence(**kwargs)

    with pytest.raises(KeyboardInterrupt, match="simulated interruption"):
        evaluate_period_measure(
            _measure(periods, masses), evidence_inputs={"period_days": 3.2}, n_draws=64,
            random_seed=7, evidence_calculator=interrupted, target_source_id="1",
            checkpoint_directory=tmp_path, input_identity="scene-7")
    calls.clear()
    resumed = evaluate_period_measure(
        _measure(periods, masses), evidence_inputs={"period_days": 3.2}, n_draws=64,
        random_seed=7, evidence_calculator=evidence, target_source_id="1",
        checkpoint_directory=tmp_path, input_identity="scene-7")
    assert calls == [11.0]
    assert resumed.record["resumed_period_rows"] == 2
    assert np.isneginf(resumed.lnZ[10]) and reference.lnZ[10] == resumed.lnZ[10]
    np.testing.assert_allclose(resumed.lnZ[:10], reference.lnZ[:10], rtol=1e-13, atol=0.0)


def test_cursor_refuses_a_string_structural_mask_before_resume(tmp_path):
    """A JSON string such as "false" must not coerce to True and admit an unmarked -inf."""
    periods = [1.5, 3.2, 11.0]
    masses = [0.2, 0.5, 0.3]

    def evidence(**kwargs):
        values = _evidence(kwargs["period_days"])
        fits = _fits()
        fits[10]["status"] = "host-excluded"
        fits[10]["reason"] = "host outside the retained support"
        values[10] = -np.inf
        kwargs["ess_out"].update({index: 5000.0 for index in range(COUNT) if index != 10})
        kwargs["representative_fit_out"].update(fits)
        return values, "ok"

    def interrupted(**kwargs):
        if kwargs["period_days"] == 3.2:
            raise KeyboardInterrupt("simulated interruption after the first period")
        return evidence(**kwargs)

    with pytest.raises(KeyboardInterrupt, match="simulated interruption"):
        evaluate_period_measure(
            _measure(periods, masses), evidence_inputs={"period_days": 3.2}, n_draws=64,
            random_seed=7, evidence_calculator=interrupted, target_source_id="1",
            checkpoint_directory=tmp_path, input_identity="scene-7")

    cursor = tmp_path / "period_evidence_cursor.npz"
    with np.load(cursor, allow_pickle=False) as stored:
        payload = json.loads(str(stored["metadata"].item()))
    structural = payload["rows"][0]["structural"]
    assert structural[10] is True, "the valid cursor must mark the excluded scenario structurally"
    structural[10] = "false"
    _save_cursor(cursor, {key: payload[key] for key in payload if key != "rows"}, payload["rows"])

    with pytest.raises(ValueError, match="row 0 is incomplete or malformed"):
        evaluate_period_measure(
            _measure(periods, masses), evidence_inputs={"period_days": 3.2}, n_draws=64,
            random_seed=7,
            evidence_calculator=lambda **_kwargs: pytest.fail(
                "a malformed structural mask must refuse before any evaluation"),
            target_source_id="1", checkpoint_directory=tmp_path, input_identity="scene-7")


def test_period_measure_refuses_an_incomplete_mass_before_evaluation():
    with pytest.raises(ValueError, match="complete normalized mass"):
        PeriodMeasure.from_mapping({
            "method": "trex-period-measure-v1",
            "reference_period_days": 3.2,
            "periods_days": [1.5, 3.2],
            "log_weights": [0.0, -0.5],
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
                "dataset_digest": "a" * 64,
                "cadence_count": 10,
                "sectors": [1],
                "time_system": "BTJD_TDB",
                "flux_unit": "normalized-relative-aperture-flux",
                "shared_with_scenario_likelihood": True,
                "scenario_time_system": "phase-relative-days-from-transit-midpoint",
                "scenario_photometry_domain": "native-shared-epoch",
            },
        })


def test_folded_reference_photometry_refuses_a_multi_period_measure():
    payload = _measure([1.5, 3.2], [0.5, 0.5]).identity_payload()
    payload["observations"]["scenario_photometry_domain"] = "folded-at-reference"
    with pytest.raises(ValueError, match="folded at the reference period"):
        PeriodMeasure.from_mapping(payload)


def test_same_photometry_search_posterior_is_refused_as_double_counted():
    with pytest.raises(ValueError, match="coverage likelihood"):
        PeriodMeasure.from_mapping({
            "method": "trex-period-measure-v1",
            "reference_period_days": 3.2,
            "periods_days": [3.2],
            "log_weights": [0.0],
            "omitted_mass": 0.0,
            "origin": "prior-only",
            "support_complete": True,
            "search_terms": {
                "intrinsic_period_prior_included": False,
                "coverage_likelihood_included": True,
                "duration_likelihood_included": True,
                "g21_period_prior_included": False,
            },
            "observations": {
                "dataset_digest": "a" * 64,
                "cadence_count": 10,
                "sectors": [1],
                "time_system": "BTJD_TDB",
                "flux_unit": "normalized-relative-aperture-flux",
                "shared_with_scenario_likelihood": True,
                "scenario_time_system": "phase-relative-days-from-transit-midpoint",
                "scenario_photometry_domain": "native-shared-epoch",
            },
        })
