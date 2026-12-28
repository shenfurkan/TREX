# TREX documentation index

TREX estimates conditional false-positive probabilities for detected signals
using the scenario framework of Giacalone et al. (2021). It does not validate
or confirm planets. These pages include [development changes](../CHANGELOG.md).
Check the installed version and the [aperture correction](inputs.md#flux-and-its-uncertainty)
when interpreting earlier `trex.toi` results.

TREX implements the TRICERATOPS scenario framework (Giacalone et al. 2021) for
TESS light curves, with differences listed on the
[differences page](differences-from-triceratops.md). It also supports
multi-band ground-based transit photometry (the addition of TRICERATOPS+;
Gomez Barrientos et al. 2025, AJ 170, 148, DOI 10.3847/1538-3881/ade68b) and
high-resolution imaging contrast curves; contrast curves existed in the
original TRICERATOPS, and no side-by-side TRICERATOPS+ benchmark has been run.
In one comparison on two targets (LHS 3844 b and TOI-1333.01), shared prepared
inputs, seed 1729 and 1,000,000 initial draws per scenario, TREX's isolated
target-planet effective sample size was 17.7 and 16.5 times that of parallel
TRICERATOPS 1.1.0; this is one scenario on two targets, not a speed measurement
at matched accuracy. Batched likelihood evaluation uses a visible NVIDIA GPU
by default and runs on the CPU otherwise. A [no-CUDA installation](installation.md#without-cuda)
is available. On CPU, 1,000,000 draws per scenario take hours.

## Reading order

| Page | Who it is for and what it answers |
|---|---|
| [Overview](README.md) | Why a transit-like dip may not be a planet, what TREX computes, and the first calls |
| [Installation](installation.md) | How to install for NVIDIA (default) or without CUDA, check what JAX sees, and verify an install |
| [Tutorial](tutorial.md) | A synthetic run end to end, a known TOI in one call, then a real target step by step |
| [From a TIC ID](from-tic.md) | Which archives `target.from_tic` queries, what it retains, and what it approximates |
| [Concepts](concepts.md) | Transits, false positives, scenarios, FPP/NFPP, priors, evidence, draws and ESS |
| [How TREX works](how-trex-works.md) | The complete calculation, priors, forward model, evidence, refinement and limits |
| [Inputs](inputs.md) | Units, formats and validation for light curves, joint observations, passbands, scenes and backgrounds |
| [Outputs](outputs.md) | How to read `summary.json`, `scenarios.csv`, `period-marginalization.json` and `failure.json` |
| [Scenarios](scenarios.md) | The 15 target scenarios and 3 per-neighbour scenarios: configuration, priors, availability, FPP membership |
| [Background population](background-population.md) | TRILEGAL, the population file, the recorded fallback and its interpretation limits |
| [Prepared runs](prepared-runs.md) | `python -m trex.run` for single-curve, joint-observation or period-measure input, resume and exit codes |
| [From a scene](from-scene.md) | Building and binding your own calibrated scene and contrast curve |
| [Relationship to TRICERATOPS](differences-from-triceratops.md) | Source-level differences from TRICERATOPS 1.1.0 and the adopted corrections |
| [FAQ and troubleshooting](faq.md) | Common questions, measured runtimes, deferrals and error messages |
| [Python API](api.md) | `target`, `TargetScene`, `run_trex_vetting`, `TrexResult`, AstroImageJ and Gaia inputs, constants, exceptions, environment variables |
| [Module and function reference](modules.md) | What each module and public function does, and where it sits in a run |
| [Glossary](glossary.md) | Every term and threshold in one place |

## Measurement records

These are execution records for one synthetic input, not real-target results or
general performance claims.

| Page | What it records |
|---|---|
| [Synthetic quick-start, CPU completion](measurements/quickstart-cpu-2026-11-10.md) | One full-budget CPU run on synthetic input, with its FPP, NFPP and limits |
| [Earlier CPU pause](measurements/quickstart-cpu-2026-11-09.md) | The superseded pause of an earlier frozen snapshot, retained as history |

## For agents and plain-text readers

- [llms.txt](llms.txt): a compact index for agent discovery, pointing at the
  Markdown pages above.
- On Fezadan, each page is available as raw Markdown under the same release
  path, for example [concepts.md](concepts.md).
- Pages use stable filenames; section anchors are ordinary Markdown headings.

The static `.md` files are the source of truth. No HTML rendering or content
negotiation is required to read them.

## Citation and licence

TREX is licensed under GPL-3.0-or-later; bundled catalogue tables keep their own
attribution notices. The scenario framework is Giacalone et al. (2021), *AJ*
161, 24, <https://doi.org/10.3847/1538-3881/abc6af>. Cite TREX as described in
`CITATION.cff` in the TREX repository, and the multi-band support as Gomez
Barrientos et al. (2025), *AJ* 170, 148,
<https://doi.org/10.3847/1538-3881/ade68b>.
