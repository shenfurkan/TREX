<p align="center">
  <img src="https://raw.githubusercontent.com/shenfurkan/TREX/main/docs/images/trex-header.svg" alt="TREX" width="640">
</p>

<p align="center">
  <a href="https://pypi.org/project/trex/"><img src="https://img.shields.io/pypi/v/trex" alt="PyPI version"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue.svg?logo=python&logoColor=white" alt="Python 3.12-3.14"></a>
  <br>
  <code>pip install trex</code>
</p>

TREX estimates how likely it is that a transit-like signal in TESS data comes
from something other than a planet orbiting the target star. For a signal you
have already found and measured, it reports a **false-positive probability
(FPP)** and a **nearby false-positive probability (NFPP)**. TREX is a standalone
Python package. It does not search for transits.

## What TREX is

- TREX implements the TRICERATOPS scenario framework (Giacalone et al. 2021)
  for TESS light curves, with the differences listed in the
  [differences page](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/differences-from-triceratops.md).
- It also supports multi-band ground-based transit photometry (the addition of
  TRICERATOPS+; Gomez Barrientos et al. 2025), and high-resolution imaging
  contrast curves.
- In [one comparison](paper/rnaas/main.pdf) on two targets (LHS 3844 b and
  TOI-1333.01), using shared prepared inputs, seed 1729 and 1,000,000 initial
  draws per scenario, TREX's isolated target-planet effective sample size was
  17.7 and 16.5 times that of parallel TRICERATOPS 1.1.0.
- Batched likelihood evaluation in the evidence calculation runs on NVIDIA GPUs
  through JAX when TREX is installed with the `cuda12` extra and a compatible
  GPU is visible; without one it runs on the CPU.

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

Before a signal is treated as a planet candidate, these explanations have to be
weighed against the planet explanation. TREX does that calculation.

## What TREX computes

TREX follows the scenario framework of Giacalone et al. (2021), the framework of
the TRICERATOPS tool: 15 scenarios in which the signal comes from the target, an
unresolved bound companion or an unresolved background star, plus three
scenarios for every resolved neighbour. For each scenario, TREX draws simulated
systems from astrophysical priors (1,000,000 draws per scenario in production),
measures how well each one reproduces your light curve, and averages the result
into an evidence. The normalized evidences become scenario probabilities.

- **FPP** is the total probability of every explanation except a planet on the
  target.
- **NFPP** is the part of FPP that comes from resolved neighbours.

Every result is conditional on what you supply: the light curve, the stellar
scene, the population models and the priors.

## What you need

1. A light curve of the signal with per-point flux uncertainties. The folded
   route takes a folded curve with times relative to the transit midpoint;
   calibrate the uncertainties at native cadence before folding, then supply the
   native exposure and phase-bin width. The joint-observation route takes
   native-time observations with one shared TDB reference, one epoch and, for
   each observation, its own band response, exposure quadrature, aperture shares
   and fixed fractional uncertainty; it does not fold the data.
2. A stellar scene: the target's mass, radius, temperature, TESS magnitude,
   parallax and metallicity; every resolved neighbour with its brightness
   difference and share of the aperture flux; a bound on unresolved companions;
   and a simulated background-star population for the field.
   `target.from_tic` can acquire this scene from public archives. A joint scene
   also declares one `datasets` record per observation, with matching band,
   aperture and source shares.
3. The measured period in days and depth in ppm.

For a known TESS TOI, `python -m trex.toi` prepares all three from the TIC
number alone (see below). Otherwise TREX does not find the signal, choose its
period or ephemeris, calibrate the noise, localise the source or measure a
high-resolution contrast curve; those steps come before TREX. The folded route is TESS-only. The joint route can use
another passband only with a matching physical light model; only TESS has a
packaged limb-darkening coefficient table.

## Install

TREX runs on Python 3.12, 3.13 and 3.14, on Linux or WSL.

```bash
pip install "trex[cuda12]"    # NVIDIA GPU (recommended)
pip install trex              # CPU only
```

[Installation](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/installation.md) covers supported platforms, optional
dependencies and how to check an install.

## Check the install

```bash
python -m trex.example trex-demo
```

This offline run uses synthetic data and 4,096 draws per scenario as a fast
installation check. Give it a directory that does not exist yet. It writes
`trex-demo/result/summary.json` (FPP, NFPP, status and diagnostics) and
`trex-demo/result/scenarios.csv` (one row per scenario).

## Running a known TOI from its TIC number

```bash
pip install "trex[cuda12]"
python -m trex.toi 76923707 toi-181
```

or, in Python or a notebook:

```python
from trex.toi import run_toi

stars = run_toi(76923707, "toi-181")   # {TOI: target}, one entry per TOI of the star
star = stars["181.01"]
print(star.FPP, star.NFPP)
star.probs                             # one row per scenario
```

For every TOI of the star, TREX takes the period, epoch, duration and depth
from the [NASA Exoplanet Archive TOI table](https://exoplanetarchive.ipac.caltech.edu/docs/API_TOI_columns.html),
downloads every SPOC 2-minute PDCSAP light curve, divides out each sector's
slow trend with the transits masked, removes the transits of the star's other
TOIs, calibrates the noise on the native cadences, folds and bins
the whole orbit, acquires the stellar scene and runs every scenario at
1,000,000 draws. Each TOI writes `TOI-<number>/inputs.json` (the catalogue row,
sectors and noise record), `scene/` and `result/`. `toi="181.01"` runs one TOI
only. `--prepare` (`prepare_only=True`) downloads and builds everything without
computing; a later run into the same directory starts from the probabilities,
so the downloads can run where there is network and the draws where there is a
GPU. The [notebook](https://github.com/shenfurkan/TREX/blob/v1.0.4/examples/toi.ipynb)
shows the same run. TOIs without a published period, or without SPOC 2-minute
data, are refused with the reason.

This route uses TESS data only. TESS pixels are 21 arcseconds wide, so a faint
neighbour inside the aperture can often produce the same dip as the target; a
high NFPP from this run is often what TESS alone allows rather than a verdict on
the planet: the confirmed planets TOI-5734 b and TOI-1432 b get NFPP 0.96 and 0.81.
Ground-based photometry that locates the event on the target, or
high-resolution imaging, is what lowers it. A short, V-shaped transit that
grazes its star can leave FPP high with NFPP near zero, because two similar stars
grazing each other at twice the period give the same shape: the confirmed planet
TOI-620 b gets FPP 0.62 from its TESS light curve, 0.59 of it from such binaries. A radial-velocity
measurement tells the two apart.

## Running any signal

**In Python, from a TIC ID.** The three steps, each shown in full in the
[Tutorial](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/tutorial.md):

```python
from pathlib import Path

from trex.models.noise import calibrate_trex_noise
from trex.target import target

# 1. Calibrate the noise on the native, unfolded light curve.
noise = calibrate_trex_noise(
    time_btjd, flux, sigma_native, sectors,
    period_days=PERIOD_DAYS, epoch_btjd=EPOCH_BTJD, duration_days=DURATION_DAYS,
    cadence_days_by_sector=cadence_days,
)
# 2. Acquire the stellar scene from public archives (Gaia DR3 neighbours, TRILEGAL).
star = target.from_tic(
    TIC_ID, SECTORS, output_dir=Path("scene"), depth_ppm=DEPTH_PPM,
    sector_weights=weights, exptime_days=EXPTIME_DAYS,
)
# 3. Fold and bin with the calibrated uncertainty, then compute the probabilities.
star.calc_probs(phase_days, flux_binned, sigma_binned, PERIOD_DAYS, exptime=EXPTIME_DAYS)
star.write_outputs(Path("result"))
```

[From a TIC ID](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/from-tic.md) explains what the acquisition queries and
retains; with your own calibrated scene, use `target.from_scene` instead.

**From prepared files, on the command line:**

```bash
python -m trex.doctor /path/to/prepared-input
python -m trex.run /path/to/prepared-input /path/to/new-result
```

The doctor checks the inputs without drawing any samples. Start the run once it
reports `inputs.status: ready`; otherwise follow its `reason` and
`next_action`. `trex.run` takes a folded single curve, native-time joint
observations or a period measure, resumes a paused run and reports the outcome
as an exit code. AstroImageJ tables are read first with
`trex.app.aij_loader.read_aij_observation`. See
[Prepared runs](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/prepared-runs.md).

With 1,000,000 draws per scenario, a run takes hours on a few CPU cores and
can take from tens of minutes to over an hour on a supported GPU; a crowded
field takes longer.

## Reading the result

- `status: ok` in `summary.json` means the run finished. `scenarios.csv` then
  lists one row per modelled scenario and host, including `host-excluded`
  neighbours at zero probability.
- If the evidence is missing, insufficient or has not converged, TREX writes
  `failure.json` with a deferred status and no FPP or NFPP. A deferral is a
  statement about convergence, not a probability of zero. Read its diagnosis
  before a new attempt, or resume a pause with the same inputs, settings and
  checkpoint directory.
- A scenario missing a required input prevents publication and is named in
  `unavailable_scenarios` or in `failure.json`; it is never a zero-probability
  row.
- A small FPP means the modelled false-positive scenarios carry little weight for the supplied data and scene.

[Read the output](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/outputs.md) explains every field.

## Documentation

- [Overview](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/README.md)
- [Tutorial](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/tutorial.md)
- [Concepts: FPP, NFPP, priors, evidence and draws](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/concepts.md)
- [How TREX works](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/how-trex-works.md)
- [Scenarios](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/scenarios.md)
- [Read the output](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/outputs.md)
- [FAQ and troubleshooting](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/faq.md)
- [Relationship to TRICERATOPS](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/differences-from-triceratops.md)
- [Research note](paper/rnaas/main.pdf)
- [Full documentation index](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/index.md)

## Help, credits and licence

For problems, [open an issue](https://github.com/shenfurkan/TREX/issues) with
the TREX version, command and error. Do not attach credentials or private data.
LLMs assisted with writing and revising TREX code; TREX does not use LLMs at
runtime.

TREX uses the TRICERATOPS scenario framework and does not require
TRICERATOPS to run. Cite the scenario framework as Giacalone et al. (2021),
*AJ* 161, 24, <https://doi.org/10.3847/1538-3881/abc6af>, and TREX as described
in [CITATION.cff](https://github.com/shenfurkan/TREX/blob/v1.0.4/CITATION.cff).

Thanks to [berrysauce](https://github.com/berrysauce/) for transferring the
`trex` package name on PyPI.

Licensed under GPL-3.0-or-later; see
[LICENSE](https://github.com/shenfurkan/TREX/blob/v1.0.4/LICENSE).
