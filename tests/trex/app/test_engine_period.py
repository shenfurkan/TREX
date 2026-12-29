"""Engine routing for a complete period measure: delta, mixture and deferrals."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.special import logsumexp

from trex.app import engine
from trex.evidence.scenario_table import _SCENARIO_NAMES, scenario_period_log_priors
from trex.evidence.period_posterior import PeriodMeasure, photometry_identity
from trex.foundation.errors import TrexEvidenceUnavailableError
from tests.fixtures.synthetic_observations import synthetic_portable_trex_inputs


def _inputs(tmp_path):
    scene, binding, time, flux, sigma, period = synthetic_portable_trex_inputs(tmp_path)
    scene.background_population = dict
    return scene, binding, time, flux, sigma, period


def _count(scene):
    return engine.N_TARGET_SCENARIOS + len(scene.resolved_neighbors) * engine.N_NEIGHBOR_SCENARIOS


def _fits(count):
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


def _evidence(period, reference=3.2, count=21):
    values = np.full(count, -100.0)
    values[0] = -0.4 - 0.05 * abs(period - reference)
    values[1] = -1.7
    values[3] = -2.4
    values[9] = -2.2
    return values


def _measure(periods, masses, time, flux, sigma):
    log_weights = np.log(np.asarray(masses, dtype=float) / np.sum(masses))
    identity = photometry_identity(time, flux, sigma, sectors=[1, 2])
    return PeriodMeasure.from_mapping({
        "method": "trex-period-measure-v1",
        "reference_period_days": 3.2,
        "periods_days": [float(value) for value in periods],
        "log_weights": [float(value) for value in log_weights],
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
    })


def _options(tmp_path, scene, binding, time, flux, sigma):
    return dict(
        scene=scene, time=time, flux=flux, sigma=sigma, period_days=3.2,
        depth_ppm=binding["depth_ppm"], exptime_days=binding["exptime_days"],
        bin_integration_days=binding["bin_integration_days"],
        sector_weights=binding["sector_weights"], random_seed=binding["random_seed"],
        n_draws=8, nsamples=4, n_jobs=1,
        escalation_checkpoint_directory=str(tmp_path / "checkpoint"),
    )


def _install_evidence(monkeypatch, count, calls):
    def evidence(**kwargs):
        period = float(kwargs["period_days"])
        calls.append(period)
        kwargs["ess_out"].update({index: 5000.0 for index in range(count)})
        kwargs["representative_fit_out"].update(_fits(count))
        return _evidence(period, count=count), "ok"

    monkeypatch.setattr(engine, "calc_target_evidences", evidence)
    return evidence


def test_one_period_delta_matches_the_fixed_period_engine_exactly(tmp_path, monkeypatch):
    scene, binding, time, flux, sigma, _ = _inputs(tmp_path)
    options = _options(tmp_path, scene, binding, time, flux, sigma)
    calls = []
    _install_evidence(monkeypatch, _count(scene), calls)

    fixed = engine.run_trex_vetting(**options)
    measure = _measure([3.2], [1.0], time, flux, sigma)
    delta = engine.run_trex_vetting(**options, period_posterior=measure)

    assert delta.status == fixed.status == "ok"
    assert delta.fpp == fixed.fpp
    assert delta.nfpp == fixed.nfpp
    np.testing.assert_array_equal(delta.probs, fixed.probs)
    assert delta.period_prior_period_days == 3.2
    assert delta.period_log_priors == fixed.period_log_priors
    fixed_lnz = np.asarray([row["ln_evidence"] for row in fixed.scenario_fits])
    delta_row = np.asarray(delta.period_marginalization["per_period"][0]["lnZ"])
    np.testing.assert_array_equal(delta_row, fixed_lnz)


def test_engine_mixture_matches_an_independent_joint_calculation(tmp_path, monkeypatch):
    scene, binding, time, flux, sigma, _ = _inputs(tmp_path)
    options = _options(tmp_path, scene, binding, time, flux, sigma)
    count = _count(scene)
    calls = []
    _install_evidence(monkeypatch, count, calls)

    periods = [1.5, 3.2, 11.0]
    masses = [0.2, 0.5, 0.3]
    result = engine.run_trex_vetting(
        **options, period_posterior=_measure(periods, masses, time, flux, sigma))

    matrix = np.vstack([_evidence(period, count=count) for period in periods])
    priors = np.vstack([scenario_period_log_priors(period, count) for period in periods])
    log_masses = np.log(np.asarray(masses))
    log_masses -= logsumexp(log_masses)
    marginalized = logsumexp(matrix + priors + log_masses[:, None], axis=0)
    expected = np.exp(marginalized - logsumexp(marginalized))
    false_mask = np.ones(count, dtype=bool)
    false_mask[[0, 3, 9]] = False
    expected_fpp = float(np.sum(expected[false_mask]))
    expected_nfpp = float(np.sum(expected[15:]))

    assert calls == periods
    assert result.status == "ok"
    np.testing.assert_allclose(result.probs, expected, rtol=1e-13, atol=0.0)
    assert result.fpp == pytest.approx(expected_fpp, rel=1e-13, abs=1e-15)
    assert result.nfpp == pytest.approx(expected_nfpp, rel=1e-13, abs=1e-15)


def test_engine_alias_reordering_keeps_the_answer_within_the_registered_tolerance(tmp_path, monkeypatch):
    scene, binding, time, flux, sigma, _ = _inputs(tmp_path)
    options = _options(tmp_path, scene, binding, time, flux, sigma)
    count = _count(scene)
    _install_evidence(monkeypatch, count, [])

    periods = [1.5, 3.2, 11.0]
    masses = [0.2, 0.5, 0.3]
    forward = engine.run_trex_vetting(
        **options, period_posterior=_measure(periods, masses, time, flux, sigma))
    reverse = engine.run_trex_vetting(
        **options,
        period_posterior=_measure(
            list(reversed(periods)), list(reversed(masses)), time, flux, sigma))

    np.testing.assert_allclose(reverse.probs, forward.probs, rtol=1e-13, atol=0.0)
    assert reverse.fpp == pytest.approx(forward.fpp, rel=1e-13, abs=1e-15)
    assert reverse.nfpp == pytest.approx(forward.nfpp, rel=1e-13, abs=1e-15)


def test_incomplete_period_support_defers_before_any_evidence_call(tmp_path, monkeypatch):
    scene, binding, time, flux, sigma, _ = _inputs(tmp_path)
    options = _options(tmp_path, scene, binding, time, flux, sigma)
    calls = []
    _install_evidence(monkeypatch, _count(scene), calls)
    measure = _measure([3.2], [1.0], time, flux, sigma)
    incomplete = PeriodMeasure.from_mapping({
        **measure.identity_payload(),
        "omitted_mass": 1e-3,
    })

    with pytest.raises(TrexEvidenceUnavailableError) as excinfo:
        engine.run_trex_vetting(**options, period_posterior=incomplete)

    assert calls == []
    record = excinfo.value.diagnostics["period_marginalization"]
    assert record["status"] == "incomplete-period-support"


def test_failed_period_row_defers_with_its_retained_record(tmp_path, monkeypatch):
    scene, binding, time, flux, sigma, _ = _inputs(tmp_path)
    options = _options(tmp_path, scene, binding, time, flux, sigma)
    count = _count(scene)
    calls = []

    def evidence(**kwargs):
        period = float(kwargs["period_days"])
        calls.append(period)
        fits = _fits(count)
        if period == 3.2:
            fits[0]["unresolved_numerical_failures"] = 2
            kwargs["representative_fit_out"].update(fits)
            return np.full(count, -np.inf), "unresolved-numerical"
        kwargs["ess_out"].update({index: 5000.0 for index in range(count)})
        kwargs["representative_fit_out"].update(fits)
        return _evidence(period, count=count), "ok"

    monkeypatch.setattr(engine, "calc_target_evidences", evidence)
    with pytest.raises(TrexEvidenceUnavailableError) as excinfo:
        engine.run_trex_vetting(
            **options,
            period_posterior=_measure([1.5, 3.2, 11.0], [0.2, 0.5, 0.3], time, flux, sigma))

    assert calls == [1.5, 3.2]
    diagnostics = excinfo.value.diagnostics
    assert diagnostics["numerical_failures"]["TP"] == 2
    record = diagnostics["period_marginalization"]
    assert record["status"] == "period-row-failed"
    assert record["failed_period_days"] == pytest.approx(3.2)
    assert len(record["per_period"]) == 2


def test_period_mode_refuses_a_fixed_period_resume(tmp_path, monkeypatch):
    scene, binding, time, flux, sigma, _ = _inputs(tmp_path)
    options = _options(tmp_path, scene, binding, time, flux, sigma)
    _install_evidence(monkeypatch, _count(scene), [])
    measure = _measure([3.2], [1.0], time, flux, sigma)

    with pytest.raises(ValueError, match="cannot resume"):
        engine.run_trex_vetting(**options, period_posterior=measure,
                                 escalation_state_in={"random_seed": binding["random_seed"]})


@pytest.mark.slow
def test_period_rows_resume_through_the_real_engine(tmp_path, monkeypatch):
    """A committed period row is reused, not recomputed, by the real engine.

    Reduced software budget (500 draws per scenario), not an evidence result.
    The real ``calc_target_evidences`` runs for every evaluated row; the
    wrapper only stops the second row before evaluation so the first row's
    cursor commit is exercised through ``run_trex_vetting``.
    """
    scene, binding, time, flux, sigma, _ = synthetic_portable_trex_inputs(tmp_path)
    options = dict(_options(tmp_path, scene, binding, time, flux, sigma), n_draws=500)
    periods = [1.5, 3.2]
    measure = _measure(periods, [0.4, 0.6], time, flux, sigma)
    real = engine.calc_target_evidences
    calls = []

    def observe(**kwargs):
        calls.append(float(kwargs["period_days"]))
        return real(**kwargs)

    monkeypatch.setattr(engine, "calc_target_evidences", observe)
    reference = engine.run_trex_vetting(**options, period_posterior=measure)
    assert calls == periods, "the uninterrupted engine must evaluate every period once"
    assert reference.status == "ok", reference.period_marginalization
    calls.clear()
    # The reference leg committed both rows; the interrupted leg needs its own
    # cursor so it starts with no committed row and can stop on the second.
    options["escalation_checkpoint_directory"] = str(tmp_path / "resume")

    def stop_before_second(**kwargs):
        calls.append(float(kwargs["period_days"]))
        if len(calls) == 2:
            raise KeyboardInterrupt("stop before the second period row")
        return real(**kwargs)

    monkeypatch.setattr(engine, "calc_target_evidences", stop_before_second)
    with pytest.raises(KeyboardInterrupt, match="second period row"):
        engine.run_trex_vetting(**options, period_posterior=measure)
    assert calls == [periods[0], periods[1]], "the first row must finish and commit"
    assert (tmp_path / "resume" / "period_evidence_cursor.npz").is_file()
    calls.clear()

    monkeypatch.setattr(engine, "calc_target_evidences", observe)
    resumed = engine.run_trex_vetting(**options, period_posterior=measure)

    assert calls == periods[1:], "a resumed row must not be evaluated again"
    record = resumed.period_marginalization
    assert record["resumed_period_rows"] == 1
    assert [row["period_days"] for row in record["per_period"]] == periods
    reference_record = reference.period_marginalization
    # The cursor round-trip stores JSON scalars, so the restored provenance
    # carries lists where the fresh row carries tuples; normalize both before
    # the exact record comparison.
    for position in range(len(periods)):
        assert json.loads(json.dumps(record["per_period"][position])) == json.loads(
            json.dumps(reference_record["per_period"][position]))
    np.testing.assert_array_equal(
        np.asarray(record["marginalized_log_evidences"]),
        np.asarray(reference_record["marginalized_log_evidences"]))
    assert resumed.effective_sample_sizes == reference.effective_sample_sizes
    np.testing.assert_array_equal(resumed.probs, reference.probs)
    assert resumed.fpp == reference.fpp and resumed.nfpp == reference.nfpp
