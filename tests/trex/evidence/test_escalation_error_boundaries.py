"""Real evidence routers must propagate broken calls and checkpoint failures."""

from unittest.mock import patch

import dynesty
import numpy as np
import pytest

from tests.trex.evidence.escalation_support import _base_kwargs, _binding_evidence
from trex.evidence import evidence_escalation_run, mc_importance, nested_controls
from trex.evidence import evidence_escalation_policy
from trex.foundation.errors import CheckpointInputMismatch


@pytest.mark.parametrize(
    ("error_type", "message"),
    [(CheckpointInputMismatch, "retained scenario belongs to another run"),
     (PermissionError, "checkpoint directory is read-only")],
    ids=["checkpoint-mismatch", "checkpoint-permission"],
)
@pytest.mark.parametrize("stage", ["first", "ensemble", "refinement"])
def test_nested_escalation_does_not_hide_a_checkpoint_failure(monkeypatch, tmp_path, stage, error_type, message):
    monkeypatch.setenv("TREX_NESTED_ESTIMATOR", "dynesty")
    # Keep the real model and evidence tolerance; no extra dynamic batches are
    # needed to reach the router's ensemble or refinement error boundary.
    run_nested = dynesty.DynamicNestedSampler.run_nested

    def base_run_only(sampler, **kwargs):
        return run_nested(sampler, maxbatch=0, **kwargs)

    monkeypatch.setattr(dynesty.DynamicNestedSampler, "run_nested", base_run_only)
    monkeypatch.setattr(evidence_escalation_run, "_MAXIMUM_ENSEMBLE_STANDARD_ERROR_NATS", 0.)
    monkeypatch.setattr(evidence_escalation_policy, "_MAXIMUM_ENSEMBLE_STANDARD_ERROR_NATS", 0.)
    calls = 0
    failed = False
    failure = error_type(message)
    nested_call = evidence_escalation_run._nested_call

    def integrate(plan, **kwargs):
        nonlocal calls, failed
        calls += 1
        if (failed or stage == "first"
                or (stage == "ensemble" and calls == 2)
                or (stage == "refinement" and "importance_posterior" in kwargs)):
            # A broken checkpoint filesystem does not recover on the next call.
            failed = True
            raise failure
        return nested_call(plan, **kwargs)

    lnz, ess = _binding_evidence()
    options = _base_kwargs(checkpoint_directory=tmp_path, n_live_points=16, n_jobs=1, nsamples=1, sigma=.1)
    with patch.object(evidence_escalation_run, "_nested_call", autospec=True, side_effect=integrate):
        with pytest.raises(error_type, match=message) as caught:
            evidence_escalation_run.run_nested_escalation(lnZ=lnz, ess=ess, **options)
    assert caught.value is failure


@pytest.fixture
def mc_importance_inputs(monkeypatch, tmp_path):
    monkeypatch.setattr(nested_controls, "_IMPORTANCE_DRAWS", 16)
    monkeypatch.setattr(nested_controls, "_IMPORTANCE_CENTRES", 4)
    points = np.random.default_rng(17).uniform(size=(4, 4))
    state = mc_importance.make_state(17, {1: points}, "synthetic-input")
    lnz, ess = _binding_evidence()
    options = _base_kwargs(checkpoint_directory=tmp_path, n_draws=16, nsamples=1)
    for name in ("support_state", "escalation_budget_floor", "random_seed"):
        del options[name]
    return dict(lnZ=lnz, ess=ess, state=state, input_identity="synthetic-input", **options)


@pytest.mark.parametrize(
    ("call", "error"),
    [("_population_blocks", TypeError("broken population builder")),
     ("_nested_call", PermissionError("could not write the checkpoint"))],
    ids=["population-defect", "checkpoint-write"],
)
def test_mc_importance_does_not_downgrade_execution_errors(mc_importance_inputs, call, error):
    with patch.object(mc_importance.escalation, call, autospec=True, side_effect=error):
        with pytest.raises(type(error), match=str(error)) as caught:
            mc_importance.run_mc_importance(**mc_importance_inputs)
    assert caught.value is error


def test_mc_importance_records_invalid_population_inputs(mc_importance_inputs):
    inputs = {**mc_importance_inputs, "plx": 50., "contrast_separations": np.array([.1, 1.])}
    result = mc_importance.run_mc_importance(**inputs)
    attempt = result["attempts"]["EB"]
    assert attempt["status"] == "unavailable" and "supplied together" in attempt["reason"], attempt
    np.testing.assert_array_equal(result["lnZ"], inputs["lnZ"])
    assert result["ess"] == inputs["ess"], result["ess"]
