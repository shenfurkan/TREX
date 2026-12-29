"""The no-draw check of prepared inputs through the engine's own admission."""

from __future__ import annotations

from time import monotonic

from trex.app.diagnosis import INPUT_ADMISSION, _log_input_report, failed_input_report


def inspect_inputs(scene, time, flux, sigma, period_days, depth_ppm, exptime_days, **controls):
    """Run the engine's input checks, never samplers or a network request.

    The seed, checkpoint and output-directory checks belong to the run itself.
    Ready means admissible inputs at this instant, not converged or valid FPP.
    No observation, catalog payload or posterior is copied into this report.
    """
    from trex.app.engine import (
        _TREX_DEFAULT_N_DRAWS, _TREX_DEFAULT_NSAMPLES, prepare_vetting_inputs,
    )

    started = monotonic()
    report = {"kind": "trex-input-health", "evidence_draws": 0,
              "stage": INPUT_ADMISSION,
              "n_draws": controls.get("n_draws", _TREX_DEFAULT_N_DRAWS),
              "nsamples": controls.get("nsamples", _TREX_DEFAULT_NSAMPLES)}
    try:
        prepared = prepare_vetting_inputs(scene, time, flux, sigma, period_days, depth_ppm, exptime_days, **controls)
        report.update(status="ready", cadences=len(prepared[0]),
                       neighbors=len(prepared[6]), next_action="Inputs are admissible; run TREX to assess evidence and convergence.",
                      wall_seconds=monotonic() - started)
    except (ValueError, TypeError, KeyError, OSError) as error:
        # Engine admission refuses malformed or missing inputs with these;
        # an unexpected defect must stay visible instead of becoming a report.
        return failed_input_report(error, stage=INPUT_ADMISSION, started=started)
    return _log_input_report(report)
