# TREX documentation index

TREX `1.0.3`. TREX estimates conditional false-positive probabilities for
TESS transit signals using the scenario framework of Giacalone et al. (2021).
It does not validate or confirm planets.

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
at matched accuracy. Batched likelihood evaluation can run on NVIDIA GPUs
through JAX when the cuda12 extra is installed and a compatible GPU is visible;
CPU is the default. See the [research note](../paper/rnaas/main.pdf).

Start with installation and the offline tutorial. For a measured signal,
use the TIC route to acquire a scene, or the prepared-run route if you already
have calibrated inputs. The output guide explains the result files.

## Start here

| Page | What it answers |
|---|---|
| [Overview](README.md) | Why a transit-like dip may not be a planet, what TREX computes, what a run looks like, install summary, first run, documentation map |
| [Installation](installation.md) | Python and platform requirements, pip and uv installs, dependencies, verification, reproducibility |
| [Tutorial](tutorial.md) | A synthetic run end to end, then the steps for a real target |
| [From a TIC ID](from-tic.md) | Which archives are queried, what is retained, and what is approximated |
| [Prepared runs](prepared-runs.md) | `python -m trex.run` for single-curve, joint-observation or period-measure input, resume and exit codes |
| [Outputs](outputs.md) | How to read `summary.json`, `scenarios.csv`, `period-marginalization.json` and `failure.json` |

## Using TREX

| Page | What it answers |
|---|---|
| [Inputs](inputs.md) | Units, formats and validation for the light curve, joint observations, passbands, scene, contrast curve and background population |
| [Python API](api.md) | `target`, `TargetScene`, `run_trex_vetting`, `TrexResult`, AstroImageJ, constants, exceptions, environment variables |
| [From a scene](from-scene.md) | Building and binding your own scene and contrast curve |
| [Concepts](concepts.md) | Transit candidates, FPP/NFPP, priors, evidence, draws and ESS |
| [How TREX works](how-trex-works.md) | The complete calculation, assumptions and limits |
| [Background population](background-population.md) | TRILEGAL, the population file, the recorded fallback and its interpretation limits |

## Reference

| Page | What it answers |
|---|---|
| [Scenarios](scenarios.md) | The 15 target scenarios and 3 per-neighbour scenarios: configuration, priors, availability, FPP membership |
| [Module and function reference](modules.md) | What each module and public function does, and where it sits in a run |
| [Glossary](glossary.md) | Every term and threshold in one place |
| [FAQ and troubleshooting](faq.md) | Common questions, error messages and what to check |
| [Relationship to TRICERATOPS](differences-from-triceratops.md) | Source-level differences and the adopted corrections, for provenance |
| [Research note](../paper/rnaas/main.pdf) | Two-target effective sample size comparison against TRICERATOPS 1.1.0, with its qualifications |

## Measurement records

| Page | What it records |
|---|---|
| [Synthetic quick-start, CPU completion](measurements/quickstart-cpu-2026-11-10.md) | One full-budget CPU run on synthetic input, with its FPP, NFPP and limits |
| [Earlier CPU pause](measurements/quickstart-cpu-2026-11-09.md) | The superseded pause of an earlier frozen snapshot, retained as history |

These are execution records for one synthetic input, not real-target results or
general performance claims.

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
`CITATION.cff` in the TREX repository.
