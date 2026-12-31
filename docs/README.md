# TREX

For a new reader: why a transit-like dip may not be a planet, what TREX
computes, and where to start. TREX estimates how likely it is that a
transit-like signal in TESS data comes from something other than a planet
orbiting the target star. For a signal you have already found and measured,
it reports the **false-positive probability (FPP)** and the part attributed
to resolved neighbours, the **nearby false-positive probability (NFPP)**.
A planet crossing a neighbouring star counts toward both. If TREX cannot
estimate the probabilities, use the [diagnosis](outputs.md#failurejson)
to identify the missing information or the failed step.

## What TREX covers

- TREX implements the TRICERATOPS scenario framework (Giacalone et al. 2021)
  for TESS light curves, with differences listed on the
  [differences page](differences-from-triceratops.md).
- It also supports multi-band ground-based transit photometry (the addition of
  TRICERATOPS+; Gomez Barrientos et al. 2025, AJ 170, 148,
  DOI 10.3847/1538-3881/ade68b) and high-resolution imaging contrast curves.
  Contrast curves existed in the original TRICERATOPS; no side-by-side
  TRICERATOPS+ benchmark has been run.
- In one comparison on two targets (LHS 3844 b and TOI-1333.01), shared
  prepared inputs, seed 1729 and 1,000,000 initial draws per scenario, TREX's
  isolated target-planet effective sample size was 17.7 and 16.5 times that of
  parallel TRICERATOPS 1.1.0. This is one scenario on two targets, not a speed
  measurement at matched accuracy.
- Batched likelihood evaluation uses a visible NVIDIA GPU by default and
  runs on the CPU otherwise. A [no-CUDA installation](installation.md#without-cuda)
  is available for the same package.

See the [differences page](differences-from-triceratops.md).

## Why this question comes up

TESS records the brightness of stars for weeks at a time. When a planet passes
in front of its star, the star dims slightly at a regular interval: a transit.
A dip of that shape is not proof of a planet, because several other
arrangements of stars produce similar dips:

- the target is itself an eclipsing binary, two stars passing in front of each
  other;
- a fainter star whose light falls in the same TESS pixels hosts the eclipse or
  transit. It can be an unresolved companion bound to the target or an
  unrelated star far behind it, and the target's own light makes its dip look
  shallower;
- a nearby star resolved in Gaia hosts the eclipse or transit, and part of its
  light falls in the target's aperture.

TREX compares a fixed inventory of such explanations with the measured light
curve and reports how much probability each one carries. FPP is the total
probability of every explanation except a planet on the target; NFPP is the
part of it that comes from resolved neighbours.

The output is conditional on the light curve, the stellar scene, the population
models, the priors and the scenario list you supply. It is not a statement that
a planet exists. TREX does not validate or confirm planets.

## Scope and standalone boundary

TREX is a standalone Python package. It does not import a survey pipeline, and
it does not need one to run: the two entry paths acquire a public TESS scene
from archives or accept an externally calibrated `TargetScene`.

- **TREX does** estimate conditional FPP and NFPP for a signal you have already
  identified and measured, evaluate the implemented astrophysical scenarios,
  retain its inputs and diagnostics, and expose a Python API and a prepared-file
  command line.
- **TREX does not** search for transits, choose a period or ephemeris, measure
  the depth or duration for a signal of your own, localise the source or
  measure a high-resolution contrast curve, or turn a probability into a
  validation or confirmation. The one-call TOI route reads catalogue
  ephemerides and prepares the TESS data and scene. A small FPP is not a
  detection.
- **The standalone boundary** is the `trex` package and its public imports
  (`trex.target`, `trex.scene`, `trex.engine`, and the documented helpers). A
  host application may call them, but TREX does not depend on the host's
  workspace layout, private records or candidate metadata.

These pages describe the development checkout. Compare your installed
version with the corresponding release tag and [changelog](../CHANGELOG.md).
If you used `trex.toi` before the aperture correction, review the
[aperture correction](inputs.md#flux-and-its-uncertainty) before interpreting
the probabilities. TREX is licensed under GPL-3.0-or-later. Bundled catalogue
tables keep their own attribution notices.

## What a run looks like

Every run needs a light curve, a stellar scene and the measured period and
depth. The light curve arrives by one of two routes:

| If you have | Use | Time basis | Flux model |
|---|---|---|---|
| Folded TESS photometry from one or more sectors | `target.from_tic` or `target.from_scene`, then `calc_probs`, or a version-1 prepared directory | Phase-folded TDB days from transit midpoint | One fixed calibrated `sigma`, shared by every point or supplied per point |
| Native-time observations in one or more passbands, not folded | `run_observation_vetting`, or `export_observation_input` then a version-2 prepared directory | Native TDB days relative to one shared split-JD reference | Each observation keeps its own band response, exposure quadrature, aperture shares and fixed fractional uncertainty |

Choose the folded route for the ordinary TESS vetting case: it is the route
with the packaged TESS limb-darkening table and TESS-band contrast handling.
Choose the joint route only when you have independent
observations whose passbands, exposures and apertures you can calibrate per
dataset; it evaluates the same scenarios but does not fold the data or reuse a
TESS sky-aperture model.

The scene is the same kind of object in both routes. The folded route uses the
target's and neighbours' per-sector aperture flux fractions and your
inverse-variance sector weights. The joint route declares one `datasets` record
per observation: its dataset ID, instrument-qualified band ID, aperture
identity, per-source aperture shares and band magnitudes. The scene's dataset
IDs, bands, apertures and shares must match the observations exactly.

Passbands are part of the input, not a label TREX converts. The folded route is
TESS-only. The joint route requires a physical `StellarLight` model for every
band, built from that band's response table. TREX packages the canonical TESS
response and readers for Roman/WFI, PLATO and local SVO tables; only TESS has a
packaged limb-darkening coefficient table. See
[Inputs](inputs.md#12-passbands-and-response-tables) for the readers and their
limits.

The measured period is always in days, and the depth is always in ppm. A folded
run also needs the native exposure, the phase-bin width and per-sector weights.
A joint run supplies the exposure inside each `Observation` and the conjunction
epoch relative to the shared TDB reference; it does not also take a separate
exposure, bin width or sector weights. See [Prepared runs](prepared-runs.md) for
both file layouts and [Python API](api.md#astroimagej-photometry) for the
AstroImageJ importer.

TREX draws simulated systems from astrophysical priors for each scenario and
computes how well each draw reproduces the light curve. It averages the
likelihood over the draws to get a scenario **evidence**, applies the scenario
period prior, and normalizes the evidences into probabilities. FPP sums every
modelled explanation except a planet on the target. NFPP sums the explanations
hosted by resolved neighbours.

The `python -m trex.run` command writes `summary.json` and `scenarios.csv` for
`status: ok`; the table has one row per modelled scenario and host, including
physically `host-excluded` neighbours at zero probability. A successful
period-marginalized run also leaves `period-marginalization.json`; a non-`ok`
period result is recorded as `failure.json`, not as that file. A raised refusal,
deferral or execution failure leaves `failure.json` instead when a new output
can be published, with no scenario table and no FPP/NFPP; an existing output is
left untouched, and a checkpoint pause leaves no output. A non-`ok` `TrexResult`
returned by `run_trex_vetting` is not written by the command: `calc_probs`
refuses to build a probability table for it and records the failure. Sampling
and refinement diagnostics are in `summary.json` (`effective_sample_sizes`,
`scenario_monte_carlo_evidence`, `scenario_evidence_refinement`,
`sampling_uncertainty`, `prior_robustness`).

## Install

Install TREX from PyPI with Python 3.12 to 3.14:

```bash
pip install trex            # NVIDIA GPU (CUDA 12), the default; with no visible GPU the same code runs on the CPU
```

To omit CUDA, [match the requirements to the TREX release](installation.md#without-cuda).
The [installation guide](installation.md) covers platform limits and how to
verify the installed version and visible devices.

## First run

This offline example uses invented data, a deliberately large flux uncertainty
and a reduced draw budget. It exercises the real engine and writes the same
kinds of files as a real run, but its numbers are not a result about a star. Run
it where `trex-demo` does not already exist; the example refuses to overwrite an
earlier run.

```bash
python -m trex.example trex-demo
python - <<'PY'
import json
from pathlib import Path
p = Path("trex-demo/result")
report = json.loads((p / "summary.json").read_text())
print("status:", report["status"])
print("FPP:", report["FPP"], "NFPP:", report["NFPP"])
print("scenarios:", p / "scenarios.csv")
PY
```

The example uses 4,096 draws per scenario. Production uses 1,000,000. At the
reduced budget the probabilities mean nothing; the files show what a run
produces on success or failure.

## How to read this documentation

Start with [Installation](installation.md) and the [Tutorial](tutorial.md),
or pick a task below. [Concepts](concepts.md) explains FPP and NFPP;
[How TREX works](how-trex-works.md) describes the calculation and its limits.

If you already know the field and need an interface:

- [Inputs](inputs.md): units, formats and validation rules.
- [Outputs](outputs.md): every field TREX writes.
- [Python API](api.md): signatures, returned objects and errors.
- [Prepared runs](prepared-runs.md): `python -m trex.run` for single-curve or joint observations.
- [Scenarios](scenarios.md): the 15 target and 3 per-neighbour scenarios.
- [Module and function reference](modules.md): what each module and public function does.
- [From a TIC ID](from-tic.md): the acquisition path and its sources.
- [From a scene](from-scene.md): the offline path and contrast curves.
- [Background population](background-population.md): TRILEGAL and the fallback.
- [FAQ and troubleshooting](faq.md): failure messages and what to do next.
- [Glossary](glossary.md): terms used across these pages.

[The documentation index](index.md) lists every page with a one-line
description. The Fezadan-hosted HTML viewer renders
these Markdown files for human readers; each Markdown file also stays available
at a fixed URL under `/docs/` for agents and plain-text readers.

## Common tasks

| I want to... | Start with |
|---|---|
| install TREX and check that it runs | [Installation](installation.md), then the first run above |
| analyse a TESS target from a TIC ID | [Tutorial](tutorial.md), then [From a TIC ID](from-tic.md) |
| use my own stellar scene | [From a scene](from-scene.md), with [Inputs](inputs.md) open |
| run from prepared files | [Prepared runs](prepared-runs.md) |
| use native-time observations from several passbands | [Prepared runs](prepared-runs.md#version-2-joint-observations), then [Python API](api.md#astroimagej-photometry) for the AstroImageJ importer |
| read a result | [Outputs](outputs.md), then [Concepts](concepts.md) |
| understand how a probability was computed | [How TREX works](how-trex-works.md) |
| find what a function or module does | [Module and function reference](modules.md) |
| fix an error or a deferred run | [FAQ and troubleshooting](faq.md) |
| compare TREX with TRICERATOPS, the TESS false-positive tool whose scenario framework TREX follows | [Source notes](differences-from-triceratops.md) |

## Citation and provenance

The scenario framework is Giacalone et al. (2021), *AJ* 161, 24,
<https://doi.org/10.3847/1538-3881/abc6af>. That paper defines the 15 target
scenarios, the three scenarios per resolved neighbour, and the FPP and NFPP
definitions TREX uses. TREX computes them with its own estimator, population
models and scene handling; [Relationship to TRICERATOPS](differences-from-triceratops.md)
records the source-level differences and the adopted upstream corrections.

The multi-band ground-based transit support follows the addition of
TRICERATOPS+ (Gomez Barrientos et al. 2025, *AJ* 170, 148,
<https://doi.org/10.3847/1538-3881/ade68b>); high-resolution imaging contrast
curves are from the original TRICERATOPS framework. No side-by-side
TRICERATOPS+ benchmark has been run. The two-target effective sample size
comparison is one scenario on two targets, not a speed measurement at matched
accuracy.

Please cite TREX as described in `CITATION.cff` in the TREX repository, and cite
the Giacalone et al. paper for the scenario framework. Individual model
components carry their own references, listed on the page that uses them.

## Reporting a TREX result

A report should let another reader reconstruct the calculation and judge its
limits. State:

- the TREX version or commit, the installed dependency versions and the
  hardware/backend;
- the light curve, its source, sectors, quality mask, cadence and the noise
  calibration actually applied;
- the scene, including the target parameters and provenance, every resolved
  neighbour, the aperture fractions, the unresolved bound and the background
  population (with its source and fallback status);
- the period, epoch, depth, duration, exposure, bin width, draw budget
  (`N = 1,000,000` for production), `nsamples` and seed;
- FPP, NFPP, the per-scenario probabilities and the ESS/refinement diagnostics;
- which scenarios dominate and which are unavailable, with their reasons;
- the conditional nature of the result.

A small FPP alone cannot establish that the object is a planet. When a
result is deferred, report which evidence was missing, insufficient or
unconverged. Leave both probabilities unavailable. For a paused prepared run,
keep the checkpoint and follow the [resume instructions](outputs.md#4-checkpoints-and-resume).

## Runtime

TREX uses a visible NVIDIA GPU by default. On CPU, 1,000,000 draws per
scenario take hours.
Twenty-four known stars took 5-35 minutes each on two shared T4 GPUs, excluding
downloads; ten of them are in the [README](../README.md#ten-known-tois-measured).
Runtime depends on the light curve, the scene, whether low-ESS
scenarios need refinement, and the hardware. The 4,096-draw example finishes
in minutes.

These are expectations from measured runs, not a benchmark. One synthetic input
does not establish general accuracy or CPU/GPU equivalence. The retained
records are the [full-budget CPU completion](measurements/quickstart-cpu-2026-11-10.md)
and the [earlier CPU pause](measurements/quickstart-cpu-2026-11-09.md); both use
invented data.
