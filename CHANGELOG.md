# Changelog

Format follows Keep a Changelog. Versions follow Semantic Versioning.
Dates are release dates; the scenario framework and methods follow the cited
literature and the pages under `docs/`.

## [1.0.4] - 2026-12-20

### Added

- `python -m trex.toi` and `trex.toi.run_toi`: run every TOI of a TIC ID (or
  one selected TOI) from the NASA Exoplanet Archive TOI table and SPOC 2-minute
  light curves, including per-sector noise calibration, sibling-TOI masking,
  scene acquisition and `calc_probs`. `--prepare` builds the inputs and scene
  without computing.
- Gaia DR4/GSP-Spec evolved-host acquisition with calibrated Teff and one
  FLAME-Spec mass and radius solution, plus the G_RP TESS photometry fallback and a local-disk
  population metallicity fallback when measured composition is unavailable.
- Host-allocator trimming and bounded accelerator batch memory
  (`trex.runtime.memory`, `TREX_JAX_BATCH_MEMORY_BYTES`), owner-side checkpoint
  cost reasons, and earlier MAST invoke timeouts (600 s default).
- Local adaptive importance kernels, parallel scenario refinement, estimator
  `mc-pilot-defensive-v5`, orbit-inside-host exclusion with `host-excluded`
  records, and native wave staging plus windowed Kepler culling and float32
  limb-darkening kernels for accelerator throughput.
- `examples/toi.ipynb` replaces the earlier example notebooks and generator.
- `trex.toi` measures the transit depth from the light curve, uses the smaller of that and the
  archive's value, and records both in `inputs.json`.
- Between 0.60 and 0.80 solar masses the companion population passes gradually from the M-dwarf
  sample to the solar-type one; the companion frequency no longer steps at 0.60.
- The weight of an unresolved background star is at most one (Giacalone et al. 2021, Sect. 2.4.3).
- The heaviest draws of every refinement are evaluated twice; a value that changes is corrected
  and recorded.
- TREX refuses a result when the difference image places the event on a star that was excluded
  as its host.
- The target pixels now say which star dims: `trex.toi`, and `target.from_tic`
  when given `event`, compare the difference image with the detector response at
  every star and add each neighbour's log likelihood, relative to the target, to
  its scenarios. Before, neighbours were weighed by their light alone. Star
  positions carry an error of 0.07 pixel per axis, measured on confirmed planets.

### Changed

- The planet radius prior extends from 20 to 30 Earth radii with an exponential
  tapered tail.
- Monte Carlo model precision defaults to float32; `TREX_MC_PRECISION=float64`
  keeps the float64 reference. Checkpoints from earlier estimator versions do
  not resume under the current estimator.
- `trex.toi` folds the light curve on twice the period, and the `x2P` scenarios
  compare both eclipses of the binary with the odd and even transits. A curve
  folded on one period is compared with the average of the two eclipses; before,
  only one eclipse was compared and the other was ignored.
- Models of period P (planets and `EB` scenarios) evaluate the two halves of a
  2P fold once, on merged bins. Each phase bin uses the five-node Gauss rule of
  its exposure kernel instead of 15 nodes, and draws the partial fit rules out are
  no longer evaluated in full.
- `trex.toi` bins the light curve outside the transit at a quarter of T14, so a
  secondary eclipse keeps its shape; T14-wide bins erred by about 0.6 nats.
- `trex.toi` leaves out a sector whose transits the catalogue ephemeris cannot
  place within half of T14, and refuses a TOI with no sector left.
- A rerun reads its retained light curves without querying MAST.
- The estimate of an unfinished importance refinement now counts when deciding
  whether a scenario could still change the FPP or NFPP decision.
- The importance refinement sends the GPU 2,048 draws at a time instead of 128 on
  binned curves; its values are unchanged.
- A nested run resumed with current dynesty versions, or with another worker
  count, continues exactly as the uninterrupted run would.
- A TRILEGAL form that returns no result link is sent again up to twice, and the
  error then quotes the server's answer.
- Device selection uses every parity-passing accelerator instead of
  throughput ranking. Accelerator leases and the reserved CPU worker count were
  removed; devices are shared under `TREX_ACCELERATOR_MAX_DEVICES` and default
  worker count uses all visible CPUs.
- pip install trex now installs NVIDIA GPU support (jax[cuda12]) on Linux x86_64; trex[cuda12] still works.
- No-CUDA install of the same `trex` package uses `requirements-nocuda.txt` and `pip install --no-deps trex`.

### Fixed

- The first `trex.example` on a GPU compiled one kernel for more than three minutes. XLA's
  autotuner is now off for the windowed Monte Carlo kernels; results and the time of a real
  star are unchanged.
- The importance refinement adapts its proposal for up to 30 passes instead of 10.
  On precise curves it stopped before it reached the bulk of the evidence: some
  scenarios stayed unresolved and went to the much slower nested sampler, and one
  resolved value was 0.6 nats low, far outside its stated error.
- A `trex.toi` run stopped during refinement can be continued by repeating the
  command. Before, the saved work was refused as belonging to other inputs, because
  catalogue records read back from disk have another key order.
- Signals with periods between 25 and 50 days now get an FPP. Their twice-period
  binaries fell outside the period prior, which ended at 50 days.
- A target with a second Gaia source within 2 arcsec no longer stops: the source
  TIC v8 names is carried from Gaia DR2 to DR3 and taken as the target.
- The terminal shows why TREX stopped, not only the error's name.
- `trex.toi` exits 3, not 0, when a TOI is deferred or its status is not `ok`.
- `trex.run` refuses an output whose parent directory does not exist before it
  reads the inputs.

## [1.0.3] - 2026-12-14

### Added

- `prior_robustness` diagnostics: one-family-at-a-time scenario prior leverage
  on FPP, NFPP and follow-up action ranking, with declared family envelopes and
  simultaneous justified draws. This is a diagnostic, never a decision.
- MIST alternate release host with published SHA-256 verification and retrieval
  provenance, and a configurable TRILEGAL field area (0.1 to 10 deg^2).
- Overlapped nested proposal-density computation, per-device accelerator work
  totals, a persistent XLA cache indicator in admission records, and a reusable
  slow CI workflow.

### Changed

- Fixed-period runs stay the default; period marginalization remains opt-in.
- `docs/outputs.md` and `docs/api.md` document the complete summary key set and
  environment variables, enforced by `tests/test_docs_consistency.py`.
- Version references updated to 1.0.3 across package metadata and docs.

## [1.0.2] - 2026-12-07

### Added

- Retained SVO filter responses; native-band contrast curves convert to
  conservative TESS-band limits while preserving the original measurements.
- Extended Gaia and TIC neighbour photometry fallback, including retained TPF
  residual limits and a minimum effective sample size for TRILEGAL conditioning.
- Shared analytic eclipse kernel for batched binary likelihoods and ordered
  fallback across GSP-Spec backends after HTTP 403.

### Changed

- Unsupported temperature draws are rejected individually; proposal adaptation
  is stabilized across CPU and GPU without rounding evidence likelihoods.
- Package metadata, lockfile, citation and documentation updated for 1.0.2.

## [1.0.1] - 2026-12-02

### Added

- Python 3.12 through 3.14 support and a universal lockfile.
- Finite-period evidence marginalization (`period_measure` prepared inputs,
  `period-marginalization.json`, `period_posterior`), with changed input and
  output contracts; fixed-period runs remain the default.
- Native importance refinement with ordered float64 blocks, atomic cursor
  checkpoints and device-pilot screening; sampling uncertainty diagnostics.

### Changed

- Transit quadrature is built once per bound integrand; per-point uncertainties,
  contact handling and eccentric Roche geometry are covered by parity tests.
- MIST extinction, Gaia release-aware indexing and TRILEGAL resolved-source
  accounting updated; broad exception handlers narrowed at external boundaries.
- Version references updated to 1.0.1.

## [1.0.0] - 2026-11-24

### Added

- First 1.0 release of TREX: TRICERATOPS-framework false-positive probability
  for TESS light curves, including multi-band joint observations, preparation
  and doctor commands, JAX accelerator kernels, prepared-run checkpoints and
  documented outputs.
