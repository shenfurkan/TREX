"""The prior-robustness record states a fixed contract on retained probabilities."""

import numpy as np
import pytest

from trex.evidence.diagnostics import TrexResult
from trex.evidence.prior_robustness import prior_robustness

# Giacalone et al. (2021) target-planet scenarios: TP, PTP, DTP. The FPP sums
# every other scenario, so its complement is exactly these three slots.
TARGET_PLANET_INDICES = (0, 3, 9)
# A scene without a resolved neighbour ends at slot 14; a neighbour adds NTP,
# NEB and NEBx2P after it.
N_TARGET_SCENARIOS = 15

# Target-planet mass 0.70, resolved-neighbour mass 0.12, other target
# scenarios 12 x 0.015. Every value is stated here, not read from a run.
PROBS_18 = np.array([
    0.40, 0.015, 0.015, 0.20, 0.015, 0.015, 0.015, 0.015, 0.015,
    0.10, 0.015, 0.015, 0.015, 0.015, 0.015, 0.05, 0.04, 0.03,
])
PROBS_15 = np.array([
    0.40, 0.025, 0.025, 0.20, 0.025, 0.025, 0.025, 0.025, 0.025,
    0.10, 0.025, 0.025, 0.025, 0.025, 0.025,
])


def _result(probs, *, status="ok", fpp=None, nfpp=None):
    return TrexResult(
        status=status, probs=None if probs is None else np.array(probs, dtype=float),
        fpp=fpp, nfpp=nfpp, effective_sample_sizes={}, supplemental_nested_evidence={},
    )


@pytest.mark.parametrize("probs", [PROBS_18, PROBS_15], ids=["with-neighbour", "no-neighbour"])
def test_a_finite_normalized_vector_of_at_least_fifteen_slots_is_available(probs):
    assert prior_robustness(_result(probs))["status"] == "available"


@pytest.mark.parametrize(("probs", "status"), [
    (PROBS_18, "degenerate"),
    (PROBS_18[:N_TARGET_SCENARIOS - 1], "ok"),
    (np.where(np.arange(PROBS_18.size) == 4, np.nan, PROBS_18), "ok"),
    (np.where(np.arange(PROBS_18.size) == 4, np.inf, PROBS_18), "ok"),
    (np.zeros(PROBS_18.size), "ok"),
], ids=["non-ok-status", "fourteen-slots", "nan", "plus-inf", "zero-sum"])
def test_an_incomplete_or_non_finite_vector_is_unavailable(probs, status):
    record = prior_robustness(_result(probs, status=status))
    assert record["status"] == "unavailable"
    assert record["reason"]


def test_fpp_and_nfpp_follow_the_documented_scenario_definition():
    probs = PROBS_18.copy()
    record = prior_robustness(_result(probs))

    expected_fpp = 1.0 - probs[list(TARGET_PLANET_INDICES)].sum()
    expected_nfpp = probs[N_TARGET_SCENARIOS:].sum()
    assert record["fpp"] == pytest.approx(expected_fpp, abs=1e-12)
    assert record["nfpp"] == pytest.approx(expected_nfpp, abs=1e-12)
    # The same hand-built vector states both masses unambiguously.
    assert expected_fpp == pytest.approx(0.30, abs=1e-12)
    assert expected_nfpp == pytest.approx(0.12, abs=1e-12)


def test_a_scene_without_a_resolved_neighbour_reports_zero_neighbour_mass():
    record = prior_robustness(_result(PROBS_15))

    assert record["status"] == "available"
    assert record["nfpp"] == 0.0
    assert record["actions"]["masses"]["resolved-neighbour"] == 0.0
    # Slots 6-8 are STP, SEB and SEBx2P: the bound companion hosts this scene.
    assert record["actions"]["masses"]["companion-host"] == pytest.approx(
        PROBS_15[[6, 7, 8]].sum(), abs=1e-12)


def test_prior_robustness_leaves_the_retained_result_unchanged():
    result = _result(PROBS_18, fpp=0.30, nfpp=0.12)
    before_fpp, before_nfpp = result.fpp, result.nfpp
    before_probs = result.probs.copy()
    retained = result.probs

    prior_robustness(result)

    assert (result.fpp, result.nfpp, result.claim_eligible) == (before_fpp, before_nfpp, False)
    np.testing.assert_array_equal(result.probs, before_probs)
    assert result.probs is retained
