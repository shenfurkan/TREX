<p align="center">
  <img src="https://raw.githubusercontent.com/shenfurkan/TREX/main/docs/images/trex-header.svg" alt="TREX" width="640">
</p>

<p align="center">
  <a href="https://pypi.org/project/trex/"><img src="https://img.shields.io/pypi/v/trex" alt="PyPI version"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue.svg?logo=python&logoColor=white" alt="Python 3.12-3.14"></a>
  <br>
  <code>pip install trex</code>
</p>

**Is it a planet, or something pretending to be one? TREX answers on your graphics card,
with far more samples where they count.**

- **Built for the GPU.** The heavy calculation runs on an NVIDIA graphics card. A 4 GB
  laptop card is enough.
- **More samples, in the right place.** 1,000,000 draws for every explanation, then up to
  1,000,000 more where the good solutions are: up to 30 million trial systems for the
  target star alone.
- **The same answer when you run it again.** Five runs on TOI-620 b gave an FPP of 0.078
  five times.
- **One command** for a known TOI: `python -m trex.toi 188876052 toi-5960`.

TREX estimates how likely it is that a transit-like signal in TESS data comes
from something other than a planet orbiting the target star. For a signal you
have already found and measured, it reports a **false-positive probability
(FPP)** and a **nearby false-positive probability (NFPP)**. It is a standalone
Python package. It implements the TRICERATOPS scenario framework (Giacalone
et al. 2021) for TESS light curves, with the differences listed on the
[differences page](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/differences-from-triceratops.md),
and supports multi-band ground-based transit photometry (the addition of
TRICERATOPS+; Gomez Barrientos et al. 2025) and high-resolution imaging
contrast curves. TREX does not search for transits or validate planets.

## TREX in plain words

Stars vary in brightness, and TESS measures it minute by minute. A planet
passing in front of a star makes a small, regular dip: a transit. A dip alone is
not proof of a planet: two stars orbiting and eclipsing each other produce a
similar shape, and a fainter star behind or beside the target can host the dip
while its light mixes with the target's inside the same TESS pixels.

TREX takes your measured dip and asks which explanation could produce it. It
simulates each many times, with different orbits, sizes and companion stars,
and records how often it reproduces the observed shape and depth. The result is
two probabilities. FPP is the total probability of every modelled explanation
except a planet on the target star. NFPP is the part from stars visible beside
the target.

Read them as weights, not verdicts. FPP 0.01 means only about 1% of the modelled
weight is false-positive; 0.3 means about a third; 0.9 means the false-positive
explanations dominate. It is like weighing a blurry photograph against a stack
of candidate originals: the best match gets the most weight, but a photo not in
the stack is never scored.

A high FPP or NFPP says the TESS data alone allow another explanation.
Ground-based transit photometry or high-resolution imaging checks whether the
dip is on the target and lowers NFPP; radial velocity tests whether the
companion is a star and lowers an eclipsing-binary FPP.

## Why TREX exists, and how it differs from TRICERATOPS

TREX started from a practical problem: for some stars, the answer changed every time the
calculation was run. The same planet, the same light curve, and one run said "very
promising" while the next said "probably not a planet". Telescope time is planned with
that number, so it should not depend on luck.

TRICERATOPS (Giacalone et al. 2021) asks the right question: list everything that could
make this dip, and weigh each explanation. TREX keeps that idea and its list of
scenarios. What we set out to change is how the weighing is done. We wanted a number that

- comes out the same when you run it again,
- uses as much of the public data as possible,
- and is not given at all when the calculation has not settled.

### Where the luck comes in

Imagine throwing a million darts at a wall with your eyes closed. Only the few that land
on the target tell you anything. For an easy star that is still enough. For a difficult
one, with very precise data or an unusual orbit, the target is tiny: perhaps four darts
hit it, and those four decide the result. Throw again, and four others decide.

TREX throws the first million the same way, looks at where the hits are, and then throws
a second million *there*. These are the draws that really counted, for the planet
scenario of three stars:

| 1,000,000 first draws | TRICERATOPS 1.1.0 | TREX | Ratio |
|---|---|---|---|
| LHS 3844 b | 117 | 2,073 | 17.7 |
| TOI-1333.01 | 95 | 1,566 | 16.5 |
| TOI-4603.01 | 3.7 | 548,000 | about 148,000 |

And this is what it does to the result, for one confirmed planet:

| TOI-620 b, same light curve, run again and again | FPP |
|---|---|
| TRICERATOPS 1.1.0, 1,000,000 draws, five runs | 0.03, 0.15, 0.15, 0.44, 0.74 |
| TRICERATOPS 1.1.0, 5,000,000 draws, five runs | 0.10, 0.12, 0.14, 0.18, 0.31 |
| TREX, five runs | 0.078, 0.078, 0.078, 0.078, 0.078 |

A steady answer is not automatically a right one. For TOI-4603 b, a confirmed planet, both
codes gave an FPP near one, TREX included. The two codes also need not agree, because
they do not make the same assumptions. The first table comes from a TREX prerelease that
took 3.5-9 times as long as TRICERATOPS in parallel mode; the 5,000,000-draw runs took
14-19 minutes each on four CPU cores.

### Why a graphics card

More samples are only useful if you can afford them. Each draw is a complete imaginary
system, with its stars, sizes and orbit, whose light curve has to be calculated and
compared with the real one. TREX does this for 15 explanations of the target and three
more for each neighbour that could be responsible.

A processor works through these a few at a time. A graphics card does thousands at once,
so we wrote the calculation for the card from the start of the light-curve model to the
final comparison. When we timed an earlier version on TOI-181 b, one processor-only run took
5.4-6.1 hours, and the same work took 23-33 minutes on a T4 card. That is what pays
for the second million draws. Without a card TREX still runs, slowly, and uses the same method.

### What we tried to do differently

**Say "I don't know" when that is the truth.** TREX counts how many draws really counted
in each scenario. If too few did, it tries harder, first with the second round and then
with a different method, nested sampling. If an important scenario still has not settled,
you get the reason instead of a probability.

**Look at the pictures, not only the light curve.** A TESS pixel is wide enough to hold
several stars. TREX compares the images taken in and out of transit and asks which star
got fainter. The idea is not ours: Bryson et al. (2013) describe it for Kepler, and
Hadjigeorghiou & Armstrong (2024) turned it into probabilities for TESS. TREX builds it
into the same calculation as the light curve.

**Compare odd and even transits.** Two similar stars circling each other every 20 days
eclipse twice per orbit and look like a 10-day planet. The two eclipses are rarely
identical, so TREX checks every other transit against the ones between.

**Let the data speak about the second eclipse.** An eclipsing binary should also dim when
the other star passes behind. TREX looks for that dip at the moment it is due. If TESS was
not observing then, the binary is not punished for it.

**Know the neighbourhood.** Neighbouring stars come from Gaia and are moved to where they
were on the night of the observation, because stars drift. The faint stars behind the
target are simulated for its own position in the sky, with the dust found there.

**Treat every star as itself.** Small stars do not have companions in the same way as stars
like the Sun, so TREX uses the companions counted around real M dwarfs. Triple systems
that would fly apart are left out. Each star has its own composition where it is known,
and each star of a pair its own brightness profile from centre to edge.

**Trust quiet data more than noisy data.** TREX measures the noise of every TESS sector
separately, so a bad month does not count as much as a good one.

**Do not make values up.** If a star's mass, radius or temperature is missing, TREX looks
in other catalogues and models. If nothing is found it says so; it does not quietly put in
the Sun's values.

**Make it easy to use.** For a known TOI, one command downloads the data, prepares it and
runs everything. Several inputs have a second archive to fall back on when the first is
down. The ten stars [measured below](#ten-known-tois-measured) took 6-25 minutes each once
their data were downloaded, on a 4 GB laptop card or on Kaggle's free ones.

### Every difference at a glance

This table follows the calculation from start to finish. It describes what each code does
as we read it, against the TRICERATOPS 1.1.0 source. Some rows may be deliberate choices of
its authors, and we have not measured how much each one alone changes an FPP. If we have
misread something, please tell us.

| Step | TRICERATOPS | TREX |
|---|---|---|
| Neighbour stars | TESS Input Catalog positions | Gaia DR3, moved to the date of the observation |
| Light-collecting aperture | a 5×5 pixel square when none is given | the aperture of the TESS pipeline, required |
| Combining sectors | equal weight | weighted by each sector's measured noise |
| Neighbour without mass, radius or temperature | estimated from its colours, then solar values | other catalogues or a stellar model; otherwise it is reported, never set to solar |
| Background stars | Gaia by default; the TRILEGAL option (the only source in 1.0.x) sends right ascension in degrees where hours are expected, so a star at 100 degrees is simulated at 60 | TRILEGAL at the star's own position |
| Dust in the TRILEGAL field | the server's default everywhere | read from a dust map for that field |
| Chance of a background star | star density times separation squared, at most one | expected number of stars in the circle, density times πr², at most one |
| Orbital-period prior | described in the paper; we found no call that applies it in 1.1.0 | applied once to every scenario; a binary at twice the period is weighed at twice the period |
| Binary statistics | Moe & Di Stefano (2017); one eccentricity law for every period above 10 days | the same source, with eccentricity that follows the period |
| Unseen companions of M dwarfs | scaled from the solar-type law | measured M-dwarf companions (Winters et al. 2019) |
| Companions of 0.60-0.80 solar-mass stars | the solar-type law, scaled | a gradual passage from the M-dwarf sample to the solar-type one |
| Triple systems | companions beyond a fixed period (10 or 2,500 days) | only triples that are dynamically stable |
| Eccentric orbits | as we read the code, the light curve uses 90° minus the angle that sets the impact parameter | the same angle for both |
| Second eclipse of a binary | rejected when it should exceed 1.5 sigma, whether or not it was observed | compared with the data at the time it should occur; if that time was not observed, the binary is not penalized |
| Near-twin binary at twice the period | the depth of the other eclipse is computed and not used | odd and even transits are compared separately |
| Limb darkening | solar metallicity for every star; a binary uses the primary's | each star's own metallicity where known; each star of a binary its own |
| Noise | one value for the curve | one per point; `trex.toi` measures it sector by sector |
| Binned light curves | exposure time only | exposure time and bin width |
| Which star dims | flux share and light curve | also the TESS images in and out of transit (Bryson et al. 2013; compare Hadjigeorghiou & Armstrong 2024) |
| Sampling | one round of random draws | 1,000,000 random draws, then up to 1,000,000 more where the evidence lies, then nested sampling if needed |
| Too few effective samples | not checked | refined; if they still matter, no FPP is reported |
| A calculation that fails in every scenario | FPP of one, with a warning | no FPP, and a record of the reason |
| FPP arithmetic | one minus the planet probability | direct sum of the false-positive scenarios |
| Repeating a run | draws follow the global random state | the same seed gives the same draws |
| Hardware | CPU, optionally parallel | NVIDIA GPU by default, one or several; CPU as the fallback |
| Getting the data | light curve supplied by the user | one command for a known TOI, with alternative archives for several inputs |

### Does the image comparison work?

We tested it on stars it was not developed on. Thirty TOIs with a
close neighbour were drawn at random by a rule written beforehand: 15 planets and 15
false positives traced to a neighbour. It pointed to the target for 14 of the 14 planets
it could measure, and to a neighbour for 11 of 13 false positives. The two misses,
TOI-1005 and TOI-1946, have neighbours 7 and 3 arcsec away, a fraction of a 21-arcsec
TESS pixel. Three stars gave no measurement. The 0.07-pixel position error TREX now
allows was then set from the planets among these stars; no answer changed.

### What is the same

The 15 target scenarios and three per neighbour, the definitions
of FPP and NFPP, the planet eccentricity law, the TESS limb-darkening table, and the
stellar mass-radius-temperature relations. For a circular orbit the two transit models
agree to about 4 parts in 100 million.

### Where TRICERATOPS is ahead

A single run is shorter (4-5 min against 17 min for
TOI-620, on different computers). It also handles Kepler and K2 data, takes several
contrast curves at once, including visible-band ones, accepts a companion table from
MOLUSC and a range of periods, and lets the user leave scenarios out. It can also give a number from incomplete inputs, where
TREX stops and asks for them.

The equations, sources and reasons are on the
[differences page](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/differences-from-triceratops.md).

## Install

```bash
pip install trex            # NVIDIA GPU (CUDA 12), the default; with no visible GPU the same code runs on the CPU
```

Without CUDA, use the no-CUDA requirements and install the same package
without dependencies:

```bash
pip install -r https://raw.githubusercontent.com/shenfurkan/TREX/v1.0.4/requirements-nocuda.txt
pip install --no-deps trex
```

The likelihood evaluation runs on NVIDIA GPUs by default and on the CPU
otherwise. On CPU, 1,000,000 draws per scenario take hours. TREX runs on Python
3.12, 3.13 and 3.14 on Linux or WSL; see
[Installation](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/installation.md)
for platform limits, the CPU timing note and how to switch installs.

## Check the install

```bash
python -m trex.example trex-demo
```

This offline run uses invented data and 4,096 draws per scenario as a small
installation check. The first run compiles TREX's kernels and keeps them for
later runs: on an 8-core laptop it took 34 seconds with its GPU (RTX 3050 Ti)
and about 4 minutes without CUDA; the next ones took 15 and 53 seconds. Give it a directory that does not exist yet. It writes
`trex-demo/result/summary.json` (status, FPP, NFPP and diagnostics) and
`trex-demo/result/scenarios.csv` (one row per scenario). To check what JAX sees,
run `python -c "import jax; print(jax.devices())"`; CPU devices are a supported
result. The offline example's probabilities are not a scientific result.

## Run a known TOI in one call

```bash
python -m trex.toi 188876052 toi-5960
```

or, in Python or a notebook:

```python
from trex.toi import run_toi

stars = run_toi(188876052, "toi-5960")   # {TOI: target}, one entry per TOI of the star
star = stars["5960.01"]
print(star.FPP, star.NFPP)
star.probs                                # one row per scenario
```

For every TOI of the star, TREX takes the period, epoch, duration and depth
from the NASA Exoplanet Archive TOI table, downloads every SPOC 2-minute PDCSAP
light curve that MAST returns for the TIC, divides out each sector's slow trend
with the transits masked, removes the transits of the star's other TOIs,
calibrates the noise on the native cadences, folds on twice the period so that
odd and even transits can be compared, bins the whole orbit,
acquires the stellar scene and runs every scenario at 1,000,000 draws. Each TOI
writes `toi-5960/TOI-5960.01/inputs.json` (the catalogue row, sectors and noise
record), `scene/` and `result/`. `toi="5960.01"` runs one TOI only.
`--prepare` (`prepare_only=True`) downloads and builds the inputs without
computing; a later run into the same directory reuses them and computes the
probabilities, so the downloads can run where there is network and the draws
where there is a GPU. The [example notebook](https://github.com/shenfurkan/TREX/blob/v1.0.4/examples/toi.ipynb)
shows the same run. TOIs without a published period, or without SPOC 2-minute
data, are not run.

This route uses TESS data only and every SPOC 2-minute sector MAST returns;
[FAQ](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/faq.md) explains how
to restrict a scene to chosen sectors. TESS pixels are 21 arcseconds wide, so
several stars share the aperture. TREX compares the pixels in and out of transit
to weigh which star dims ([Scenarios](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/scenarios.md)).
A star much closer than a pixel can stay ambiguous, and a companion too close to
see always does: a high FPP is then what TESS alone allows, not a verdict on the
planet.

## Reading the result

- `status: ok` in `result/summary.json` means the run finished. `result/scenarios.csv`
  then lists one row per modelled scenario and host, including `host-excluded`
  neighbours at zero probability. `prob` is the normalized probability of that
  row, not FPP.
- If the evidence is missing, insufficient or has not converged, TREX writes
  `result/failure.json` with a deferred status and no FPP or NFPP. A deferral is
  a statement about convergence, not a probability of zero. Read its diagnosis
  before a new attempt, or resume a pause with the same inputs, settings and
  checkpoint directory.
- A scenario missing a required input prevents publication and is named in
  `unavailable_scenarios` or in `failure.json`; it is never a zero-probability
  row.
- A small FPP means the modelled false-positive scenarios carry little weight
  for the supplied data and scene. FPP and NFPP are conditional on the inputs,
  the scenario list and the priors; they are not a planet validation.

[Read the output](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/outputs.md)
explains every field and how to read the scenario table.

## What TREX does not do

TREX is not a transit search and does not validate or confirm planets. For a
signal of your own you supply the period, ephemeris, depth and duration and
scale the noise with `calibrate_trex_noise`; TREX does not measure a
high-resolution contrast curve. The one-call TOI route reads the
TOI catalogue values and prepares the TESS data for you. It models a fixed
list of astrophysical scenarios, so an explanation outside that list receives
no probability. The folded route is TESS-only. The joint-observation route can
use another passband only with a matching physical light model; only TESS has a
packaged limb-darkening coefficient table.

## Running any signal

**In Python, from a TIC ID.** The three steps, each shown in full in the
[Tutorial](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/tutorial.md).
The names below are the arrays and constants your preparation produced; the
Tutorial defines each one.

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

[From a TIC ID](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/from-tic.md)
explains what the acquisition queries and retains; with your own calibrated
scene, use `target.from_scene` instead.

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

## Ten known TOIs, measured

Each row is one `python -m trex.toi` run at 1,000,000 draws per scenario, from
TESS data and public catalogues alone. Status is the TESS follow-up group's in the
NASA Exoplanet Archive. None was left out or replaced because of its result.

| TOI | Status | FPP | NFPP | Time | CPU time | RAM | GPU memory | Computer |
|---|---|---|---|---|---|---|---|---|
| 5960.01 | known planet | < 1e-15 | < 1e-15 | 6.4 min | 12 min | 3.0 GB | 2.9 GiB | laptop |
| 5793.01 | known planet | < 1e-15 | < 1e-15 | 8.1 min | 13 min | 3.6 GB | 1.6 GiB | laptop |
| 834.01 | known planet | < 1e-15 | < 1e-15 | 11.9 min | 55 min | 3.5 GB | 3.2 GiB | laptop |
| 490.01 | known planet | 0.0007 | < 1e-15 | 16.1 min | 19 min | 5.4 GB | - | Kaggle, 3 at once |
| 7058.01 | known planet | 0.0032 | < 1e-15 | 10.6 min | 18 min | 4.9 GB | - | Kaggle, 2 at once |
| 1201.01 * | confirmed planet | 0.013 | 3e-13 | 9.0 min | 15 min | 3.2 GB | 1.7 GiB | laptop |
| 620.01 | confirmed planet | 0.078 | < 1e-15 | 17.0 min | 23 min | 3.3 GB | 1.4 GiB | laptop, first run |
| 1432.01 * | confirmed planet | 0.115 | 2e-13 | 18.9 min | 24 min | 5.2 GB | - | Kaggle, 3 at once |
| 390.01 | false positive | 1.000 | 0.066 | 11.9 min | 24 min | 4.2 GB | - | Kaggle, 2 at once |
| 2541.01 * | false positive | 1.000 | 1.000 | 24.5 min | 51 min | 4.1 GB | - | Kaggle, 3 at once |

The laptop has an NVIDIA RTX 3050 Ti with 4 GB and 8 CPU threads and ran one star
at a time; Kaggle gives two T4 GPUs and 4 CPU threads, shared by the stars of one
session. TOI-620 ran first on the laptop, with no compiled GPU code yet; the four
after it could reuse part of it. Downloads are not included: on the laptop they
took 5-25 min per star and depend on the archives. On a CPU alone the same run
takes hours.

**Reading the FPP column.** Giacalone et al. (2021, Sec. 4.1) call a TOI validated when
NFPP < 0.001 and FPP < 0.015 (0.01 when written with two decimals), and a likely
planet when NFPP < 0.001 and FPP < 0.5. Those limits were set on TRICERATOPS results
and have not been calibrated for TREX. On that scale the eight planets above are six
in the first group and two, TOI-620 b and TOI-1432 b, in the second.

**The three planets above 0.01.** For TOI-1201 b and TOI-1432 b nearly all of the
remaining FPP, and for TOI-620 b about half, is a planet around an unseen companion
of the target; high-resolution imaging tests that. Most of the rest for TOI-620 b is
two similar stars grazing each other at twice the period, which radial velocities test.

\* The pixel comparison was developed on these three stars, so their agreement with
the known status is not independent evidence. Ten stars are too few for an accuracy
rate.

## Documentation map

- [Documentation index](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/index.md):
  every page in reading order.
- [Overview](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/README.md) and
  [Installation](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/installation.md)
- [Tutorial](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/tutorial.md) and
  [From a TIC ID](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/from-tic.md)
- [Concepts: FPP, NFPP, priors, evidence and draws](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/concepts.md)
- [How TREX works](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/how-trex-works.md)
- [Inputs](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/inputs.md) and
  [Outputs](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/outputs.md)
- [Scenarios](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/scenarios.md) and
  [Background population](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/background-population.md)
- [Prepared runs](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/prepared-runs.md) and
  [From a scene](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/from-scene.md)
- [Relationship to TRICERATOPS](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/differences-from-triceratops.md)
- [FAQ and troubleshooting](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/faq.md)
- [Python API](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/api.md),
  [Module reference](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/modules.md) and
  [Glossary](https://github.com/shenfurkan/TREX/blob/v1.0.4/docs/glossary.md)
- [Changelog](https://github.com/shenfurkan/TREX/blob/v1.0.4/CHANGELOG.md)

## Citing

Cite TREX as described in
[CITATION.cff](https://github.com/shenfurkan/TREX/blob/v1.0.4/CITATION.cff).
The scenario framework is Giacalone et al. (2021), *AJ* 161, 24,
<https://doi.org/10.3847/1538-3881/abc6af>. The multi-band ground-based transit
support follows Gomez Barrientos et al. (2025), *AJ* 170, 148,
<https://doi.org/10.3847/1538-3881/ade68b>.

## Help and licence

For problems, [open an issue](https://github.com/shenfurkan/TREX/issues) with
the TREX version, command and error. Do not attach credentials or private data.
LLMs assisted with writing and revising TREX code; TREX does not use LLMs at
runtime.

TREX is licensed under GPL-3.0-or-later; see
[LICENSE](https://github.com/shenfurkan/TREX/blob/v1.0.4/LICENSE). Thanks to
[berrysauce](https://github.com/berrysauce/) for transferring the `trex`
package name on PyPI.
