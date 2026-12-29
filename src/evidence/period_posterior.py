"""Marginalize prior-free scenario evidences over a supplied period measure.

TREX's fixed-period path applies the Giacalone et al. (2021), AJ 161, 24,
DOI ``10.3847/1538-3881/abc6af``, Sect. 2.4.1 period prior once at the observed
period.  A single-transit or duotransit candidate supplies a finite period
measure instead of a delta.  This module validates that measure, combines
caller-supplied per-period, prior-free scenario evidences with it and applies
the same period prior exactly once.  It does not infer a period posterior,
interpolate an evidence grid, or turn a prior weight into a likelihood: every
row must be a real evidence evaluation at that period.  A delta posterior
reproduces the fixed-period path exactly.

The period measure and per-period evidences remain caller-owned records.
Only the marginalization and its provenance are computed here.

Period-measure contract
-----------------------
A :class:`PeriodMeasure` is a finite set of period hypotheses with a complete,
normalized measure.  ``periods_days`` and ``log_weights`` are the support and
its natural-log mass [dimensionless].  ``omitted_mass`` must be zero within
:data:`PERIOD_MASS_TOLERANCE` for a finite decision.  The measure declares
whether it already contains the G21 scenario period prior (it must not), and
whether its masses contain the search intrinsic prior, coverage likelihood or
duration likelihood.  A same-photometry search posterior cannot be consumed:
the scenario likelihood evaluates those same cadences again, so its period
masses would count the search likelihood twice.  Only a prior-only measure, or
a posterior from independently identified observations, is admissible.

Observation identity is the digest of the exact phase-relative time, normalized
flux and per-cadence uncertainty arrays [days, relative flux].  The search
record's own time system (BTJD_TDB) and flux unit are retained as provenance;
the scenario likelihood always consumes ``phase-relative-days-from-transit-
midpoint`` and ``normalized-relative-aperture-flux``.

Term ledger
-----------
The search intrinsic period prior, coverage likelihood and duration likelihood
enter zero times in the TREX weights: they are either absent from the supplied
prior-only measure or, for an independent-observation posterior, computed from
different cadences.  The G21 scenario period prior enters exactly once, in
:func:`marginalize_period_evidences`.  Each per-period scenario evidence enters
once, and its own photometry enters that scenario likelihood once.  Scenario
probabilities are normalized after the period sum; FPP/NFPP are then formed
without reapplying the period prior.  A producer that cannot state this ledger
truthfully is refused rather than silently repaired.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.special import logsumexp

from trex.evidence.marginal_likelihoods import compute_fpp_nfpp
from trex.evidence.scenario_table import _SCENARIO_NAMES, scenario_period_log_priors
from trex.foundation._numerics import _normalize_probabilities
from trex.models.flux_calibration import validate_flux_uncertainty
from trex.populations.period_priors import PERIOD_PRIOR_HALF_WIDTH_DAYS


PERIOD_POSTERIOR_METHOD = "supplied-period-posterior-evidence-marginalization"
PERIOD_MEASURE_METHOD = "trex-period-measure-v1"
PERIOD_MASS_TOLERANCE = 1.0e-12
# Each hypothesis is weighted by the registered G21 +/-0.1 d bin. Closer
# hypotheses would multiply overlapping bins and count the same period prior
# mass twice; a producer must merge them into one support cell first.
PERIOD_MINIMUM_SEPARATION_DAYS = 2.0 * PERIOD_PRIOR_HALF_WIDTH_DAYS
PERIOD_SUPPORT_MIN_DAYS = 0.1
PERIOD_SUPPORT_MAX_DAYS = 50.0
PERIOD_MEASURE_ORIGINS = ("prior-only", "independent-observations")
PERIOD_SEARCH_TERMS = (
    "intrinsic_period_prior_included",
    "coverage_likelihood_included",
    "duration_likelihood_included",
    "g21_period_prior_included",
)
PERIOD_OBSERVATION_FIELDS = (
    "dataset_digest",
    "cadence_count",
    "sectors",
    "time_system",
    "flux_unit",
    "shared_with_scenario_likelihood",
    "scenario_time_system",
    "scenario_photometry_domain",
)


def photometry_identity(time, flux, sigma, sectors=None) -> dict:
    """Return the canonical identity of the scenario-likelihood photometry.

    Times are phase-relative days from the transit midpoint, flux and sigma are
    normalized relative aperture flux.  The digest covers the exact float64
    arrays that enter the likelihood. A shared scalar sigma binds exactly
    like the same positive uncertainty repeated for every cadence.
    """
    time, flux = np.asarray(time), np.asarray(flux)
    if (time.dtype.kind not in "iuf" or time.ndim != 1
            or time.shape != flux.shape or not np.all(np.isfinite(time))):
        raise ValueError("period-measure time must be finite 1-D days aligned to the flux")
    sigma = validate_flux_uncertainty(sigma, flux)
    digest = hashlib.sha256(b"trex-period-observations-v1")
    for value in (time, flux, np.broadcast_to(sigma, flux.shape)):
        values = np.asarray(value, dtype=np.float64)
        digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
        digest.update(values.tobytes())
    return {
        "dataset_digest": digest.hexdigest(),
        "cadence_count": int(time.size),
        "sectors": None if sectors is None else sorted(int(value) for value in sectors),
        "time_system": "phase-relative-days-from-transit-midpoint",
        "flux_unit": "normalized-relative-aperture-flux",
    }


@dataclass(frozen=True)
class PeriodMeasure:
    """A validated finite period support with a complete prior measure.

    ``origin`` is ``"prior-only"`` when the masses are independent of the
    vetting photometry, or ``"independent-observations"`` when they are a
    posterior from separately identified cadences.  The search-term flags make
    the producer state every prior and likelihood that entered the masses; the
    engine refuses a same-data posterior instead of silently double-counting
    the coverage or duration terms.
    """

    reference_period_days: float
    periods_days: np.ndarray
    log_weights: np.ndarray
    omitted_mass: float
    origin: str
    support_complete: bool
    search_terms: Mapping[str, bool]
    observations: Mapping[str, Any]
    provenance: Mapping[str, Any]

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "PeriodMeasure":
        """Build and validate one measure from its JSON-ready mapping."""
        if not isinstance(payload, Mapping):
            raise ValueError("period measure must be a mapping")
        missing = sorted({
            "method", "reference_period_days", "periods_days", "log_weights",
            "omitted_mass", "origin", "support_complete", "search_terms",
            "observations",
        } - set(payload))
        if missing:
            raise ValueError("period measure is missing: " + ", ".join(missing))
        if payload["method"] != PERIOD_MEASURE_METHOD:
            raise ValueError("unsupported period-measure method")
        for name in ("periods_days", "log_weights"):
            if not isinstance(payload[name], Sequence) or isinstance(payload[name], (str, bytes)):
                raise ValueError("period measure {0} must be an array".format(name))
        terms = payload["search_terms"]
        observations = payload["observations"]
        if not isinstance(terms, Mapping) or not isinstance(observations, Mapping):
            raise ValueError("period measure search_terms and observations must be mappings")
        if not isinstance(payload["support_complete"], bool):
            raise ValueError("period measure support_complete must be boolean")
        if not all(isinstance(value, bool) for value in terms.values()):
            raise ValueError("period measure search_terms values must be boolean")
        measure = cls(
            reference_period_days=float(payload["reference_period_days"]),
            periods_days=np.asarray(payload["periods_days"], dtype=float),
            log_weights=np.asarray(payload["log_weights"], dtype=float),
            omitted_mass=float(payload["omitted_mass"]),
            origin=str(payload["origin"]),
            support_complete=bool(payload["support_complete"]),
            search_terms={str(key): bool(value) for key, value in terms.items()},
            observations=dict(observations),
            provenance=dict(payload.get("provenance") or {}),
        )
        measure.validate()
        return measure

    def validate(self, scenario_photometry: Optional[Mapping[str, Any]] = None) -> None:
        """Refuse a malformed or self-contradictory measure before any draws.

        A well-formed but incomplete measure is not refused here; its
        ``completeness_issue`` makes the engine defer without evaluating a
        partial support.
        """
        reference = self.reference_period_days
        if isinstance(reference, bool) or not math.isfinite(reference) or reference <= 0.0:
            raise ValueError("period measure reference_period_days must be finite and positive [days]")
        periods = self.periods_days
        weights = self.log_weights
        if periods.ndim != 1 or weights.shape != periods.shape or periods.size == 0:
            raise ValueError("period measure requires matching nonempty 1-D periods and log weights")
        if (not np.isfinite(periods).all() or np.any(periods <= 0.0)
                or np.any(periods < PERIOD_SUPPORT_MIN_DAYS)
                or np.any(periods > PERIOD_SUPPORT_MAX_DAYS)):
            raise ValueError(
                "period measure periods must be finite and inside the G21 "
                "{0:g}-{1:g} d support".format(PERIOD_SUPPORT_MIN_DAYS, PERIOD_SUPPORT_MAX_DAYS))
        order = np.argsort(periods, kind="stable")
        if np.any(np.diff(periods[order]) <= 0.0):
            raise ValueError("period measure periods must be unique")
        if periods.size > 1 and np.any(np.diff(periods[order]) < PERIOD_MINIMUM_SEPARATION_DAYS):
            raise ValueError(
                "period measure hypotheses must be at least {0:g} d apart; "
                "merge overlapping G21 period bins into one support cell".format(
                    PERIOD_MINIMUM_SEPARATION_DAYS))
        if not np.any(periods == reference):
            raise ValueError("period measure reference_period_days must be one of its hypotheses")
        if not np.isfinite(weights).all():
            raise ValueError("period measure log weights must be finite")
        if abs(float(logsumexp(weights))) > PERIOD_MASS_TOLERANCE:
            raise ValueError(
                "period measure log weights must form a complete normalized mass; "
                "refusing to renormalize incomplete support")
        if (isinstance(self.omitted_mass, bool) or not math.isfinite(self.omitted_mass)
                or self.omitted_mass < 0.0):
            raise ValueError("period measure omitted_mass must be finite and non-negative")
        if self.origin not in PERIOD_MEASURE_ORIGINS:
            raise ValueError("period measure origin must be one of " + ", ".join(PERIOD_MEASURE_ORIGINS))
        if set(self.search_terms) != set(PERIOD_SEARCH_TERMS):
            raise ValueError("period measure search_terms must state every search prior and likelihood term")
        if self.search_terms["g21_period_prior_included"]:
            raise ValueError(
                "period measure already includes the G21 period prior; TREX applies it once")
        if self.origin == "prior-only" and any(
                self.search_terms[name] for name in PERIOD_SEARCH_TERMS[:3]):
            raise ValueError(
                "prior-only period measure cannot include a search prior, coverage likelihood or duration likelihood")
        observations = self.observations
        missing = sorted(set(PERIOD_OBSERVATION_FIELDS) - set(observations))
        if missing:
            raise ValueError("period measure observations are missing: " + ", ".join(missing))
        if observations["time_system"] != "BTJD_TDB":
            raise ValueError("period measure search observations must use BTJD_TDB")
        if observations["flux_unit"] != "normalized-relative-aperture-flux":
            raise ValueError("period measure search flux must be normalized-relative-aperture-flux")
        if observations["scenario_time_system"] != "phase-relative-days-from-transit-midpoint":
            raise ValueError(
                "period measure scenario_time_system must be phase-relative-days-from-transit-midpoint")
        domain = observations["scenario_photometry_domain"]
        if domain not in ("native-shared-epoch", "folded-at-reference"):
            raise ValueError(
                "period measure scenario_photometry_domain must be native-shared-epoch or "
                "folded-at-reference")
        if domain == "folded-at-reference" and periods.size > 1:
            raise ValueError(
                "a light curve folded at the reference period cannot be evaluated at another "
                "period; supply native-shared-epoch photometry or a one-period delta")
        cadences = observations["cadence_count"]
        if isinstance(cadences, bool) or not isinstance(cadences, (int, np.integer)) or cadences <= 0:
            raise ValueError("period measure cadence_count must be a positive integer")
        digest = observations["dataset_digest"]
        if not isinstance(digest, str) or not digest:
            raise ValueError("period measure dataset_digest must be a nonempty digest string")
        shared = observations["shared_with_scenario_likelihood"]
        if not isinstance(shared, bool):
            raise ValueError("period measure shared_with_scenario_likelihood must be boolean")
        if self.origin == "independent-observations" and shared:
            raise ValueError(
                "independent-observations period measure cannot share the scenario likelihood cadences")
        if scenario_photometry is not None:
            same = digest == scenario_photometry["dataset_digest"]
            if shared and int(cadences) != int(scenario_photometry["cadence_count"]):
                raise ValueError(
                    "period measure cadence_count {0} does not match the scenario likelihood {1}".format(
                        int(cadences), int(scenario_photometry["cadence_count"])))
            if shared and not same:
                raise ValueError(
                    "period measure declares shared observations but its dataset digest differs "
                    "from the scenario likelihood photometry")
            if self.origin == "independent-observations" and same:
                raise ValueError(
                    "independent-observations period measure has the scenario likelihood digest")

    def completeness_issue(self) -> Optional[str]:
        """Return why a finite decision cannot use this measure, or None."""
        if not self.support_complete:
            return "the producer did not declare the period support complete"
        if self.omitted_mass > PERIOD_MASS_TOLERANCE:
            return "period measure omits {0:.6g} of its mass".format(self.omitted_mass)
        return None

    def identity_payload(self) -> dict:
        """Return the complete measure as plain JSON-ready values for identity."""
        return {
            "method": PERIOD_MEASURE_METHOD,
            "reference_period_days": float(self.reference_period_days),
            "periods_days": [float(value) for value in self.periods_days],
            "log_weights": [float(value) for value in self.log_weights],
            "omitted_mass": float(self.omitted_mass),
            "origin": self.origin,
            "support_complete": bool(self.support_complete),
            "search_terms": dict(self.search_terms),
            "observations": {
                str(key): (list(value) if isinstance(value, (tuple, list)) else value)
                for key, value in self.observations.items()
            },
        }

    def record(self) -> dict:
        """Return the retained measure provenance, including the normalized mass."""
        record = self.identity_payload()
        record["n_periods"] = int(self.periods_days.size)
        record["provenance"] = dict(self.provenance)
        return record


def _validated_period_posterior(period_days, log_weights, *, require_normalized: bool = False):
    """Return sorted positive periods, normalized log weights and their order."""
    periods = np.asarray(period_days, dtype=float)
    weights = np.asarray(log_weights, dtype=float)
    if periods.ndim != 1 or weights.shape != periods.shape or periods.size == 0:
        raise ValueError("period posterior requires matching nonempty 1-D period and log-weight arrays")
    if not np.isfinite(periods).all() or np.any(periods <= 0.0):
        raise ValueError("period posterior periods must be finite and positive [days]")
    if not np.isfinite(weights).all():
        raise ValueError("period posterior log weights must be finite")
    order = np.argsort(periods, kind="stable")
    if np.any(np.diff(periods[order]) <= 0.0):
        raise ValueError("period posterior periods must be unique")
    periods, weights = periods[order], weights[order]
    if require_normalized:
        if abs(float(logsumexp(weights))) > PERIOD_MASS_TOLERANCE:
            raise ValueError(
                "period weights must form a complete normalized mass; "
                "refusing to renormalize incomplete support")
    return periods, weights - logsumexp(weights), order


def marginalize_period_evidences(
    lnZ_by_period,
    period_days: Sequence[float],
    log_weights: Sequence[float],
    *,
    require_normalized: bool = False,
    structural_zero=None,
) -> Tuple[np.ndarray, dict]:
    """Return per-scenario evidences marginalized over a supplied period posterior.

    ``lnZ_by_period`` has shape ``(n_periods, n_scenarios)`` and holds
    prior-free natural-log evidences evaluated at the matching period.  The
    period prior is applied at each period exactly as in
    :func:`trex.evidence.marginal_likelihoods.compute_fpp_nfpp`; the supplied
    log weights are normalized internally unless ``require_normalized`` demands
    an already complete mass.  The result is the log-sum over periods of
    ``log_weight + lnZ + log_period_prior`` for every scenario.

    Rows are sorted by period, so alias reordering cannot change the finite
    sum's rounding.  A one-period posterior at ``P`` returns exactly the
    fixed-period weighted evidences.  A scenario with zero period-prior density
    at every supplied period is reported as prior-unsupported; its marginalized
    value stays ``-inf`` rather than becoming a sampled zero.  A finite prior
    with ``-inf`` evidence is retained separately as zero sampled weight, which
    is a numerical/estimator state, not structural support.
    """
    values = np.asarray(lnZ_by_period, dtype=float)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("per-period evidences must be a nonempty (period, scenario) matrix")
    if np.isnan(values).any() or np.isposinf(values).any():
        raise ValueError("per-period evidences must be finite or negative infinity")
    periods, normalized, order = _validated_period_posterior(
        period_days, log_weights, require_normalized=require_normalized)
    if periods.size != values.shape[0]:
        raise ValueError("period posterior length must match the evidence rows")
    values = values[order]
    count = values.shape[1]
    priors = np.vstack([scenario_period_log_priors(period, count) for period in periods])
    supported = np.isfinite(priors)
    if structural_zero is None:
        structural = ~supported
    else:
        structural = np.asarray(structural_zero, dtype=bool)
        if structural.shape != values.shape:
            raise ValueError("structural_zero must match the per-period evidence matrix")
        structural = structural[order]
    sampled_zero = np.isneginf(values) & supported & ~structural
    log_joint = values + priors + normalized[:, None]
    marginalized = np.logaddexp.reduce(log_joint, axis=0)
    prior_joint = priors + normalized[:, None]
    marginalized_prior = np.logaddexp.reduce(prior_joint, axis=0)
    unsupported = [
        _SCENARIO_NAMES.get(index, "N{0}".format(index))
        for index in range(count)
        if not supported[:, index].any()
    ]
    zero_sampled = [
        _SCENARIO_NAMES.get(index, "N{0}".format(index))
        for index in range(count)
        if sampled_zero[:, index].any() and not np.isfinite(values[:, index]).any()
    ]
    record = {
        "method": PERIOD_POSTERIOR_METHOD,
        "n_periods": int(periods.size),
        "period_days": periods.tolist(),
        "normalized_log_weights": normalized.tolist(),
        "marginalized_log_evidences": marginalized.tolist(),
        "marginalized_scenario_log_priors": marginalized_prior.tolist(),
        "scenarios_without_period_prior_support": unsupported,
        "scenarios_with_zero_sampled_weight_at_every_period": zero_sampled,
        "period_prior_applied_per_period": True,
        "period_prior_applied_once": True,
        "posterior_inferred_here": False,
        "limitations": (
            "The supplied period posterior and per-period evidences are caller-owned. "
            "This is a conditional marginalization over that finite support, not a "
            "period search, evidence interpolation or calibration; a missing mode in "
            "the supplied support is not represented."
        ),
    }
    return marginalized, record


def compute_fpp_nfpp_period_marginal(
    lnZ_by_period,
    period_days: Sequence[float],
    log_weights: Sequence[float],
    effective_sample_sizes: Optional[Mapping[int, float]] = None,
    *,
    require_normalized: bool = False,
    structural_zero=None,
) -> Tuple[float, float, Optional[np.ndarray], str, dict]:
    """Return FPP, NFPP, probabilities, status and provenance for a period posterior.

    ``effective_sample_sizes`` is optional and, when supplied, describes the
    marginalized scenario estimates the caller passes to the same convergence
    gate as the fixed-period path.  The per-period estimator ESS is not
    combined here; the caller must retain and assess it separately.
    """
    values, record = marginalize_period_evidences(
        lnZ_by_period, period_days, log_weights, require_normalized=require_normalized,
        structural_zero=structural_zero)
    if record["scenarios_without_period_prior_support"]:
        probs, _ = _normalize_probabilities(values)
        record["status"] = "prior-unsupported"
        return float("nan"), float("nan"), probs, "prior-unsupported", record
    fpp, nfpp, probs, status = compute_fpp_nfpp(
        values, effective_sample_sizes, period_days=None
    )
    record["status"] = status
    return fpp, nfpp, probs, status, record


__all__ = [
    "PERIOD_MASS_TOLERANCE",
    "PERIOD_MEASURE_METHOD",
    "PERIOD_MEASURE_ORIGINS",
    "PERIOD_MINIMUM_SEPARATION_DAYS",
    "PERIOD_OBSERVATION_FIELDS",
    "PERIOD_POSTERIOR_METHOD",
    "PERIOD_SEARCH_TERMS",
    "PERIOD_SUPPORT_MAX_DAYS",
    "PERIOD_SUPPORT_MIN_DAYS",
    "PeriodMeasure",
    "compute_fpp_nfpp_period_marginal",
    "marginalize_period_evidences",
    "photometry_identity",
]
