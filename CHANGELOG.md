# Changelog

Format follows Keep a Changelog. Versions follow Semantic Versioning.
Dates are release dates; the scenario framework and methods follow the cited
literature and the pages under `docs/`.

## [Unreleased]

### Added

- Gaia's radial velocities weigh the explanations in which a star orbits the target. A star the size of a planet looks
  like a planet in the light curve, but it moves its host by several km/s, and Gaia DR3 tells how much a star's velocity
  scatters between visits. `trex.toi` reads it, `summary.json` shows its weight and the FPP without it
  (`velocity_evidence`). It works for stars of 3,900 to 8,000 K, G_RVS up to 12 and at least 10 visits; other stars get
  the same answer as before. `TargetScene` accepts the values as `target_velocity`.
- An eclipsing star may be as light as 0.075 solar masses, the size of Jupiter, when it orbits a star of at least 0.6 solar
  masses. The lightest used to be a tenth of the host, and a smaller one could only be explained as a planet: TOI-165 is
  such a star. These stars count 3/19 of what the mass-ratio law gives, the share measured by Triaud et al. (2017). A
  planet of 9 to 14 Earth radii without velocities can look a little less certain than before.
- A folded light curve can hold sectors with different exposure times. `exptime_days` accepts one value per point when
  `bin_integration_days` is per point too, and each point is averaged over its own exposure on every route, processor
  and graphics card. One exposure for the whole curve gives the same numbers as before.
- `trex.toi` says when Gaia's RUWE of the star is above 1.4, a sign of a possible unseen companion (`target-ruwe`).
  The probabilities do not use it.
- `summary.json` and the log say what each phase used: processor time, mean cores and peak memory (`phase_resources`).
- `summary.json` says which share of the light each neighbour was given, and when a neighbour without a measured colour
  counts only through its brightest possible colour (`aperture_flux_fraction_basis`).

### Fixed

- `trex.toi` set the light level outside the eclipses from the median of all points, the transits among them. The level came
  out too high, by 15 to 320 ppm on the stars checked, and every eclipse too shallow by as much; a shallow second eclipse
  could disappear. The level now comes from the points outside the eclipses.
- The fast refinement stage could miss part of a solution and still state a small error. A target is described by 125
  possible stars, and each one puts the same transit at another planet radius; a companion whose light dilutes the
  transit does the same. With a strong signal these are separate solutions, and the stage found only some of them. The
  planet scenarios of TOI-834 b came out 1.6 to 2.5 times too small, the main one of TOI-5962 b 1.4 times. The stage now
  learns the size of the crossing body against all the light in the image and, for planets, the speed of the transit.
  The target-planet evidence for TOI-834 and TOI-5962 agrees with independent integrations. For an eclipsing star
  beside an unresolved companion as bright as the target, it was still 14 % low on TOI-165, with a stated error of
  4 %. Correcting the photometric integral alone moved that star's FPP by 0.006.
- On a processor, a scenario whose nested sampling needed the two confirmation runs stopped the whole calculation with
  `type object 'FunctionCache' has no attribute 'loglike'`. The two ran side by side and shared one record in dynesty; they
  now run one after the other, each with every worker.
- A calculation stopped with `host aperture flux fraction must be finite and within (0, 1]` when a nearby star lay
  outside the photometric aperture in one of the sectors. That star now predicts a flat curve in the points of that
  sector, and the calculation continues.
- A calculation stopped with `neighbor upper aperture scene does not cover observed sector N` when a neighbour's light
  share had an upper limit in only some of the sectors. The sectors without a limit now keep the share itself.
- A star could not be prepared while IRSA, which serves the dust map, did not answer. NASA's SkyView serves the same map
  and is asked then.
- A busy TRILEGAL server was given up after a minute and a half, although it asks for a wait of a few minutes. TREX now
  tries again for about eight and a half minutes.

### Changed

- A planet may shine. In every planet scenario it can lose light while it is behind its star, by any amount from zero to
  the most its radius and orbit allow. KELT-9 b, a confirmed planet hotter than many stars, was called a false positive
  because of that dip. For cool or small planets nothing changes. A binary whose second eclipse is no deeper than a planet
  of that size could give is no longer exposed by that eclipse alone. Joint observations keep a dark planet.
- `trex.toi` widens the folded errors, by one factor for all points and scenarios, when the points outside the transit
  and half phase scatter more than their errors allow, for example because of scattered light. The factor is
  `folded_baseline_scatter_factor` in `inputs.json`.
- On a processor the refinement of scenarios with a companion or background star computes the light curve only near the
  eclipses. On processor and card it draws from the prior what a star with a stellar grid cannot teach it. Loading a
  crowded field takes less time, and so does recognising a calculation that can continue: the card no longer waits
  minutes for it.
- The precise stage on a card may use twice as many calls before it is given up and repeated on the processor. The old
  limit cut TOI-834 b a moment before the end.
- Preparing a star asks TRILEGAL for the background stars while the metallicity queries run, instead of after them.
- Preparing a star asks the metallicity catalogues, and opens the MIST stellar models, only for the star and the
  neighbours with enough light to make the event. The others never enter the calculation, their light still counts in the
  aperture, and the scene says why they were left out.
- The first Monte Carlo stage rules out more draws before the full calculation: the short calculation over the most
  telling points now also counts what the other points cost at least. The limit stays strict, so no draw that could
  matter is skipped.
- On a processor the importance refinement gives every core a block of draws at a time instead of one block to one core.
  The numbers are the same.
- Internal modules were split by subject and no longer import each other in a circle; the calculations are unchanged.
  Every import path in `docs/api.md` still works. Private modules moved, for example the JAX set-up to
  `trex.runtime._jax_runtime` and the joint integrands from `trex.accelerators` to `trex.evidence`.
- `run_observation_vetting` is imported from `trex.app.observation_vetting`; `trex.app.engine` no longer repeats it.

## [1.0.5] - 2026-12-28

### Fixed

- `trex.toi` removed the light of the other stars in the aperture twice: SPOC's PDCSAP flux already has it
  subtracted, and the engine subtracts it again. Every transit looked deeper by one over the target's share of the
  aperture (`CROWDSAP`): about 2 % for an isolated star, 77 % for TOI-1201. All `trex.toi` results of 1.0.4 and
  earlier carry this error.
- A prepared star continues after its folder was moved; a request that really differs names the field.
- Nested sampling on the graphics card no longer falls into a very slow tail near its call limit, and the limit leaves
  room to converge (TOI-482, TOI-1923, TOI-5374); the seven- and eight-dimensional ceilings keep one more complete
  deletion batch available (TOI-6101).
- A validated PRF grid and FITS product retained for the same sector and detector selection are reused, and a failed
  STScI PRF request names the network failure (TOI-6028).
- A sector whose transit lies off a constant period is folded on its own measured time.
- A resolved neighbour fainter than the retained TRILEGAL field's faintest star is checked against the query's declared magnitude limit instead of being refused for missing stellar parameters (TOI-5590).
- With joint observations, a neighbour whose nominal light share is too small for the depth but whose recorded upper
  share is not is now a possible host, as it already was on the folded route. Before, it was dropped (TOI-6794, TOI-4217).
  Results from `trex.toi` do not use this route and do not change. Known limit: the repair was checked on the real
  neighbours and light shares of those stars, but no real star with mixed exposure times has yet given an FPP through
  the joint route.
- A sector with no usable cadences for a timing-shifted ephemeris is recorded in the dropped-sector accounting instead of disappearing from both kept and dropped lists.

### Added

- `trex.toi` carries the 1-sigma errors of the target's mass, radius and temperature through every scenario.
- `trex.toi` finds and uses a public ExoFOP contrast table; `--no-contrast-lookup` turns that off. New bands:
  WIYN/NESSI 562 and 832 nm, Keck/NIRC2 Kcont.
- A warning when even the winning explanation fits the light curve badly.
- A warning when the light curve does not detect the listed transit. It gives the measured and listed depths and
  separates a curve too noisy to decide (TOI-6974) from one that contradicts the listed depth.

### Documentation

- The CLI start log record names the installed TREX version.
- Clarified which earlier `trex.toi` results need the aperture correction,
  how to identify the installed release and nested sampler, and how to
  distinguish a missing estimate from a paused calculation. These guide
  changes leave the computation unchanged.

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
- Host-allocator trimming (`trex.runtime.memory`), accelerator batches sized by the memory that is
  free (`TREX_JAX_BATCH_MEMORY_BYTES` sets a limit), owner-side checkpoint
  cost reasons, and earlier MAST invoke timeouts (600 s default).
- A refined scenario that falls short of the sample-size floor and matters to the result gets one more
  attempt with a fresh seed before nested sampling, which can take many minutes.
- Local adaptive importance kernels (every second one three times wider, to cover long tails), parallel scenario refinement, estimator
  `mc-pilot-defensive-v5`, orbit-inside-host exclusion with `host-excluded`
  records, and native wave staging plus windowed Kepler culling and float32
  limb-darkening kernels for accelerator throughput.
- `trex.toi` also runs a signal without a TOI number: `--period`, `--epoch`, `--duration` and `--depth`,
  or `run_toi(..., signal=...)`.
- `trex.toi` takes a high-resolution imaging limit (`--contrast-curve`, `--contrast-band`), and the Gemini speckle tables of
  ExoFOP are read as they are. It also keeps the folded light curve it fits (`folded_light_curve.csv`).
- The log's closing line of a command gives its CPU time and peak memory beside its wall time.
- `examples/toi.ipynb` replaces the earlier example notebooks and generator.
- `trex.toi` measures the transit depth from the light curve and uses it once it is a 3-sigma
  detection, otherwise the archive's value. A star counts as a possible host when it can supply the
  measured depth minus three of its errors, or the archive's depth if that is shallower. All of them are in `inputs.json`.
- Between 0.60 and 0.80 solar masses the companion population passes gradually from the M-dwarf
  sample to the solar-type one; the companion frequency no longer steps at 0.60.
- The weight of an unresolved background star is at most one (Giacalone et al. 2021, Sect. 2.4.3).
- On the native kernels, the heaviest draws of a refinement are evaluated twice: a value that changes
  is corrected and recorded, and one that is no longer a number stops the refinement.
- TREX refuses a result when the difference image prefers, by a factor above 1000, a star more than
  one TESS pixel from the target that was excluded as a host by its light or by the size of its orbit.
- The target pixels now say which star dims: `trex.toi`, and `target.from_tic`
  when given `event`, compare the difference image with the detector response at
  every star and add each neighbour's log likelihood, relative to the target, to
  its scenarios. Before, neighbours were weighed by their light alone. Star
  positions carry an error of 0.07 pixel per axis, measured on confirmed planets. This weight is not
  calibrated: `pixel_evidence` in `summary.json` gives an estimate of FPP and NFPP without it.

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
- Each phase bin uses the five-node Gauss rule of its exposure kernel instead of
  15 nodes, and draws the partial fit rules out are no longer evaluated in full.
- `trex.toi` bins the light curve outside the transit at a quarter of T14, so a
  secondary eclipse keeps its shape; T14-wide bins erred by about 0.6 nats.
- `trex.toi` looks for the transit in the light curve when the listed ephemeris is uncertain by more than a
  tenth of T14, sector by sector, and corrects the period and epoch from what it finds
  (`event_shift_days_by_sector`). Before, a planet whose listed period was slightly wrong was folded beside its
  transit. A sector whose transit is neither placed nor seen is left out, a TOI with no sector left is refused, and
  so is a light curve without the listed transit.
- `trex.toi` times the transit in each sector and replaces the period and epoch when the sectors drift apart. Before,
  sectors minutes apart smeared the ingress, and a known binary (TOI-1645) came out as a planet.
- When MAST's search by TIC number fails, the same row is found by its position.
- When the card's memory is full, nested sampling frees it and tries the card again; if a scenario still moves to the
  processor, the log says so. Before, it moved there silently and could take many times longer.
- The MIST stellar models are parsed once and kept beside their archive.
- A rerun reads its retained light curves without querying MAST.
- The estimate of an unfinished importance refinement now counts when deciding
  whether a scenario could still change the FPP or NFPP decision.
- A scenario whose Monte Carlo ESS is at least 3 is refined when it lies within 40 nats of the best
  evidence, not 100. In the recorded runs the skipped ones ended at least 39 nats below the
  best evidence. A scenario that need not be refined is no longer started in advance.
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
- Orbits that touch the star away from mid-transit are no longer cut. The inclination limit is now the
  closest approach of the full Kepler orbit; the earlier one lost about 0.5% of the transiting orbits on
  average and up to 25% for a single eccentric one.
- Odd and even transits are compared separately everywhere. Averaging them where they looked alike gave the
  scenarios at the observed period up to three times too much weight against those at twice the period.
- When no draw of a scenario gives a possible orbit, or a host is excluded with a tiny known probability
  against it, `sampling_uncertainty.unsampled_support` gives the FPP and NFPP range this leaves open, and a
  wide range is printed.
- Each folded point is diluted by the aperture shares of the sectors it holds, and a bin with few exposures
  is modelled with the spread of those exposures instead of the full bin width.
- A neighbour's upper light share is used only when its measured share cannot supply the depth.
- A background star or companion without a magnitude in a needed band stops the calculation with that reason
  instead of counting as impossible. Companions between 500 and 2000 K keep their faint light.
- A star too faint to show in the aperture gives a flat light curve, not a missing one.
- A resumed run refuses or recomputes work of another model precision, and an unchanged one with nested
  settings is no longer refused. A resumed period run accepts a scenario that drew no possible orbit.
- `trex.toi` keeps an earlier result when a rerun fails, lists TOIs it did not run in `not_run.json`, and
  exits 3 when there is one.
- `calc_probs` uses the bound exposure time when none is given, and raises `TrexEvidenceUnavailableError`,
  not `ValueError`, when the result has no complete FPP and NFPP.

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
