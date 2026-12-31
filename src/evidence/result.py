"""The result object of one TREX calculation and its diagnostic record."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from trex.evidence.marginal_likelihoods import _SCENARIO_NAMES


PUBLIC_PROBABILITY_COLUMNS: Tuple[str, ...] = (
    "ID",
    "scenario",
    "M_s",
    "R_s",
    "P_orb",
    "inc",
    "b",
    "ecc",
    "w",
    "R_p",
    "M_EB",
    "R_EB",
    "prob",
)
ALIGNED_FIT_ARRAY_NAMES: Tuple[str, ...] = (
    "star_num",
    "u1",
    "u2",
    "fluxratio_EB",
    "fluxratio_comp",
)


@dataclass
class TrexDiagnostic:
    """A single diagnostic check result."""
    name: str
    status: str
    message: str
    value: Optional[float] = None
    threshold: Optional[float] = None


@dataclass
class TrexResult:
    """Complete TREX vetting result with diagnostics.

    Attributes:
        fpp: False-positive probability.
        nfpp: Nearby false-positive probability.
        probs: Per-scenario probability vector; None when required inputs or
            supported numerical evaluations are missing.
        status: Normalization status.
        diagnostics: List of diagnostic messages.
        degenerate: True if numerically degenerate.
        effective_sample_sizes: Kish effective sample size of every evaluated
            scenario's Monte Carlo weights, keyed by scenario name. It is the
            estimator's own convergence evidence and is retained whether or not
            the run met the floor.
        jax_batch_fallbacks: Per-scenario records of JAX batch likelihoods
            that raised and were re-evaluated with the NumPy reference path,
            keyed by scenario name. They disclose accelerator provenance that
            a transient runtime warning cannot preserve.
        input_identity: Digest of the bound scene and every scientific input
            the engine evaluated. This is the same value the Monte Carlo
            checkpoint carries, so a retained result identifies its inputs without
            that dictionary.
        period_prior_period_days: Observed transit period [days] the G21
            Sect. 2.4.1 scenario prior was evaluated at, or None when the
            caller supplied no period. Every stored ``lnZ`` remains prior-free.
        period_log_priors: Per-scenario natural-log period prior actually
            applied before normalization, keyed by scenario name.
        supplemental_nested_evidence: Estimator-labelled substitution records
            from nested sampling or MC-pilot importance, with disjoint scenario keys.
        sampling_uncertainty: Explicit joint FPP/NFPP draw-level sampling
            record from per-scenario evidence errors. A missing error makes the
            whole estimate ``unavailable`` rather than zero; population/model
            spread and missed support are not included.
        prior_robustness: Single-family scenario-prior leverage on FPP and the
            competing follow-up actions, or an explicit unavailable record. It
            never changes the probabilities.
    """
    fpp: Optional[float] = None
    nfpp: Optional[float] = None
    probs: Optional[np.ndarray] = None
    status: str = "not-run"
    effective_sample_sizes: Dict[str, float] = field(default_factory=dict)
    supplemental_nested_evidence: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    nested_evidence_escalation: Optional[Dict[str, Any]] = None
    jax_batch_fallbacks: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # The engine's digest of the bound scene and every scientific input it
    # evaluated. It is the same value its Monte Carlo checkpoint carries, so a
    # retained result identifies its inputs without the checkpoint dictionary.
    input_identity: Optional[str] = None
    period_prior_period_days: Optional[float] = None
    period_log_priors: Dict[str, float] = field(default_factory=dict)
    scenario_fits: List[Dict[str, Any]] = field(default_factory=list)
    # Scene neighbours that are retained for their aperture flux share but are
    # not admitted as eclipse hosts, with the scenario slots they would occupy.
    # The published status table declares those slots as host-ineligible so a
    # flux-only neighbour is never silently absent from the denominator.
    scene_excluded_scenarios: List[Dict[str, Any]] = field(default_factory=list)
    fit_evaluation: Dict[str, Any] = field(default_factory=dict)
    # Measured wall seconds per engine phase ("monte_carlo", "nested_escalation"),
    # or None for a phase that did not run in this call. A resumed escalation
    # carries the Monte Carlo phase's measurement from its checkpoint so the
    # accelerator share of a split run stays measurable.
    phase_wall_seconds: Dict[str, Optional[float]] = field(default_factory=dict)
    # CPU time, mean cores and peak memory of the phases measured in this call.
    phase_resources: Dict[str, Dict[str, float]] = field(default_factory=dict)
    # Optional compact per-scenario JAX profile captured for the first TP and
    # first EB scenario when TREX_PROFILE_TRACE was set; None otherwise.
    jax_profile: Optional[Dict[str, Any]] = None
    # Joint draw-level sampling uncertainty of the normalized FPP/NFPP. The
    # record is explicit about missing per-scenario evidence errors and never
    # substitutes zero; population/model spread is not part of this estimate.
    sampling_uncertainty: Dict[str, Any] = field(default_factory=dict)
    # Single-family scenario-prior leverage on this FPP and on the competing
    # follow-up actions. An additional diagnostic, never a decision.
    prior_robustness: Dict[str, Any] = field(default_factory=dict)
    # How much of the FPP rests on the uncalibrated difference image: the same result without its weight.
    pixel_evidence: Dict[str, Any] = field(default_factory=dict)
    # The same for Gaia's velocities, which weigh a star that orbits the target.
    velocity_evidence: Dict[str, Any] = field(default_factory=dict)
    diagnostics: List[TrexDiagnostic] = field(default_factory=list)
    degenerate: bool = False

    def top_scenarios(self, n: int = 5) -> List[Tuple[str, float]]:
        """Return top-n scenario names and probabilities."""
        if self.probs is None or len(self.probs) == 0:
            return []
        order = np.argsort(self.probs)[::-1]
        results = []
        for idx in order[:n]:
            prob = float(self.probs[idx])
            if prob <= 0.0:
                break
            name = _SCENARIO_NAMES.get(idx, f"N{idx}")
            results.append((name, prob))
        return results

    def _require_completed_fit_state(self) -> None:
        if (
            self.degenerate
            or self.status != "ok"
            or self.probs is None
            or not self.scenario_fits
            or len(self.scenario_fits) != len(self.probs)
            or not any(entry.get("has_representative_draw") for entry in self.scenario_fits)
        ):
            raise ValueError(
                "representative scenario fit state is unavailable for an incomplete or degenerate TREX result"
            )

    def to_probability_dataframe(self):
        """Return the ordered per-scenario probability and representative-fit table.

        Evaluated scenarios populate physical columns from their highest finite
        Monte Carlo log-likelihood draw; unevaluated or zero-support scenarios
        leave unmeasured draw parameters as ``NaN`` rather than fabricating
        zeros or solar defaults.
        """
        from pandas import DataFrame

        self._require_completed_fit_state()
        rows: List[Dict[str, Any]] = []
        for idx, entry in enumerate(self.scenario_fits):
            draw = entry.get("representative_draw") if entry.get("has_representative_draw") else None
            rows.append(
                {
                    "ID": entry.get("source_id"),
                    "scenario": entry.get("scenario"),
                    "M_s": float(draw["M_s"]) if draw is not None else float("nan"),
                    "R_s": float(draw["R_s"]) if draw is not None else float("nan"),
                    "P_orb": float(draw["P_orb"]) if draw is not None else float(entry.get("P_orb", float("nan"))),
                    "inc": float(draw["inc"]) if draw is not None else float("nan"),
                    "b": float(draw["b"]) if draw is not None else float("nan"),
                    "ecc": float(draw["ecc"]) if draw is not None else float("nan"),
                    "w": float(draw["w"]) if draw is not None else float("nan"),
                    "R_p": float(draw["R_p"]) if draw is not None else float("nan"),
                    "M_EB": float(draw["M_EB"]) if draw is not None else float("nan"),
                    "R_EB": float(draw["R_EB"]) if draw is not None else float("nan"),
                    "prob": float(self.probs[idx]),
                }
            )
        return DataFrame(rows, columns=list(PUBLIC_PROBABILITY_COLUMNS))

    def aligned_fit_arrays(self) -> Dict[str, np.ndarray]:
        """Return ``star_num``, ``u1``, ``u2``, ``fluxratio_EB``, and ``fluxratio_comp`` aligned to ``scenario_fits``."""
        self._require_completed_fit_state()
        count = len(self.scenario_fits)
        star_num = np.zeros(count, dtype=np.int64)
        u1 = np.full(count, np.nan, dtype=float)
        u2 = np.full(count, np.nan, dtype=float)
        fluxratio_eb = np.full(count, np.nan, dtype=float)
        fluxratio_comp = np.full(count, np.nan, dtype=float)
        for idx, entry in enumerate(self.scenario_fits):
            star_num[idx] = int(entry.get("star_num", 1))
            draw = entry.get("representative_draw") if entry.get("has_representative_draw") else None
            if draw is not None:
                u1[idx] = float(draw["u1"])
                u2[idx] = float(draw["u2"])
                if "secondary_to_host_flux_ratio" in draw:
                    r = float(draw["secondary_to_host_flux_ratio"])
                    c = float(draw["fluxratio_comp"])
                    secondary = r * c if draw["companion_is_host"] else r
                    target = 1.0 - c if draw["companion_is_host"] else 1.0
                    fluxratio_eb[idx] = secondary / (target + secondary)
                else:
                    fluxratio_eb[idx] = float(draw.get("fluxratio_EB", 0.0))
                fluxratio_comp[idx] = float(draw["fluxratio_comp"])
        return {
            "star_num": star_num,
            "u1": u1,
            "u2": u2,
            "fluxratio_EB": fluxratio_eb,
            "fluxratio_comp": fluxratio_comp,
        }

    def representative_models(self, time: np.ndarray) -> List[Optional[np.ndarray]]:
        """Replay actual MC draws in the observed aperture frame at relative days.

        Uses retained exposure/bin widths and the same planet/EB integration
        rules as the likelihood models. A scenario without a retained draw
        returns ``None``: a nested evidence estimate is not a fitted profile.
        This is model replay, not posterior inference or independent validation.
        """
        from trex.evidence.fit_replay import replay_representative_model

        self._require_completed_fit_state()
        required = ("exptime_days", "bin_integration_days", "nsamples")
        if any(name not in self.fit_evaluation for name in required):
            raise ValueError("retained exposure integration is unavailable for fit replay")
        options = {name: self.fit_evaluation[name] for name in required}
        return [
            replay_representative_model(time, entry, **options)
            if entry.get("has_representative_draw") else None
            for entry in self.scenario_fits
        ]
