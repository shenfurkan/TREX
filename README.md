<p align="center">
  <img src="https://raw.githubusercontent.com/shenfurkan/TREX/main/docs/images/trex-header.svg" alt="TREX" width="640">
</p>

<p align="center">
  <a href="https://pypi.org/project/trex/"><img src="https://img.shields.io/pypi/v/trex" alt="PyPI version"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue.svg?logo=python&logoColor=white" alt="Python 3.12-3.14"></a>
  <br>
  <code>pip install trex</code>
</p>

**Is it a planet, or something pretending to be one?**

TESS finds thousands of stars that dim a little, again and again. Some have a planet
crossing in front of them. Others are two stars eclipsing each other, or a faint
neighbour whose light falls on the same pixels. From the light curve alone they can look the same.

TREX takes one such signal and weighs every explanation it knows against the data. It answers with a
probability: how likely is it that this is **not** a planet crossing this star? One command does
it, from the star's catalogue number to the result. Once the data are downloaded, a typical star takes
about 12 minutes on two shared NVIDIA T4 cards.

## What we are trying to do

Checking a candidate costs nights on large telescopes, and there are far more candidates than
nights. A false-positive probability helps decide who gets one. We want that number to be:

- **The same tomorrow.** It should depend on the star, not on the luck of the random numbers.
- **Built on everything already known.** The TESS images, every sector's own noise, the neighbours Gaia sees
  and the star's own measured properties, not only the folded light curve.
- **Honest.** When the data or the calculation cannot support a number, TREX gives the reason instead.
- **Within anyone's reach.** One command, public data, open code.

We did not start from zero. [TRICERATOPS](https://github.com/stevengiacalone/triceratops)
(Giacalone et al. 2021) asked the right question: list everything that could make this dip, and
weigh each explanation. TREX keeps that idea and its list of explanations, and reworks how the
weighing is done.

## Why a GPU

**The problem was luck.** For some stars the answer changed every time the calculation was run. The same
planet and the same light curve could look promising in one run and hopeless in the next:

| TOI-620 b, a confirmed planet, five runs each | FPP |
|---|---|
| TRICERATOPS 1.1.0, 1,000,000 draws | 0.03, 0.15, 0.15, 0.44, 0.74 |
| TRICERATOPS 1.1.0, 5,000,000 draws | 0.10, 0.12, 0.14, 0.18, 0.31 |
| TREX, an earlier version (one run today gives 0.067) | 0.078, 0.078, 0.078, 0.078, 0.078 |

**Where the luck comes in.** Imagine throwing a million darts at a wall with your eyes closed.
Only the few that land on the target tell you anything. For a difficult star, with very precise
data or an unusual orbit, perhaps four of them hit, and those four decide the result. Throw
again, and four others decide.

**What TREX does about it.** The depth and duration of the dip already say roughly how big the
planet and how tilted the orbit must be, so TREX aims part of its darts there and weights every
one so that aiming favours no answer. If too few still hit, it looks at where the hits are
and throws up to a million more at that spot. If even that is not enough, it switches to a slower method
that closes in on the target step by step (nested sampling).

**That is a lot of darts.** Every dart is a made-up star system with its own light curve, compared with the
real one. There are 15 explanations for the target and three more for every neighbour bright enough to
cause the dip, each with at least a million systems. The systems do not depend on each other, which is
exactly the work a GPU is good at: it calculates thousands of them at the same time.

Half of 24 known stars finished within about **12 minutes** on two NVIDIA T4 cards, two stars at a time. The average
was 16 minutes, the shortest 5 and the longest 35. Without a GPU the same calculation takes hours:

| Star | Two T4 cards, shared with a second star | Four processor cores |
|---|---|---|
| TOI-1201 b | 7 minutes | 3.1 hours |
| TOI-2541.01 | 5 minutes | 1.8 hours |

Downloading a star's data comes on top, 5-25 minutes where we timed it. A single TRICERATOPS run is
shorter: typically 1-7 minutes on four processor cores for eleven of the twelve stars it finished in the
[comparison below](#beside-triceratops), and 33 minutes for the other. The GPU does not make TREX
quicker than that. It pays for the extra work that makes the answer steady.

A steady answer is not automatically a right one. For TOI-4603 b, a confirmed planet, both codes gave an
FPP near one.

## Quick start

```bash
pip install trex
python -m trex.toi 188876052 toi-5960
```

The second line takes the TIC number of a star with a known TOI and a folder for the result. TREX
downloads the light curves, images and star catalogues, prepares them, and runs every
explanation. In Python or a notebook:

```python
from trex.toi import run_toi

stars = run_toi(188876052, "toi-5960")
star = stars["5960.01"]
print(star.FPP, star.NFPP)
```

The star needs TESS 2-minute light curves, and a known TOI needs a published period; otherwise TREX says so and stops.

TREX needs Linux and Python 3.12-3.14. Without an NVIDIA GPU the same code runs on the processor, but a full run
then takes hours. [Installation](docs/installation.md) covers other
systems and a smaller install without CUDA.
There is also an [example notebook](https://github.com/shenfurkan/TREX/blob/main/examples/toi.ipynb),
and `python -m trex.example trex-demo` checks your install
offline: about a minute on a laptop GPU, several minutes without one.

**Upgrading from 1.0.4 or earlier?** Run your stars again.
There `trex.toi` removed the light of neighbouring stars twice, which made transits look too deep. The [input guide](docs/inputs.md#flux-and-its-uncertainty)
explains the error and the [changelog](CHANGELOG.md) lists what else changed.

## Test your own candidate

Found a signal that has no TOI number? You need the star's TIC number and a few values from your
own search: the period and the time of one transit, each with its error, how long the transit
lasts and how deep it is.

```bash
python -m trex.toi 123456789 my-candidate \
    --period 4.21713 --period-error 0.00012 \
    --epoch 1683.352 --epoch-error 0.002 \
    --duration 2.9 --depth 850
```

| | Unit |
|---|---|
| `--period` | days |
| `--epoch` | mid-time of any one transit, BJD - 2457000 (the TESS time in the light-curve files) |
| `--duration` | hours, from first to last contact |
| `--depth` | parts per million |
| `--period-error`, `--epoch-error` | their 1-sigma errors in days |

**Give the errors.** TESS often returns to a star years later. A period that is wrong by one minute then puts the
transits hours away from where they are expected, and a real planet can look like a false positive.
With the errors, TREX leaves out the sectors it cannot line up; without them it can only warn you.

TREX does the rest as it does for a known TOI: it downloads the data, removes the transits of
the star's other TOIs, measures the noise, collects the neighbours and weighs the
explanations. The result is in `my-candidate/candidate/result/`. In Python:

```python
from trex.toi import run_toi

signal = dict(period_days=4.21713, period_error_days=0.00012, epoch_btjd=1683.352,
              epoch_error_days=0.002, duration_hours=2.9, depth_ppm=850)
star = run_toi(123456789, "my-candidate", signal=signal)["candidate"]
print(star.FPP, star.NFPP)
```

This route needs a TESS 2-minute light curve of the star. If you only have your own light curve, for example
from the full-frame images, the [Tutorial](docs/tutorial.md) shows how to prepare it step by step. TREX can also
combine TESS with ground-based transits in other colours (following TRICERATOPS+, Gomez Barrientos et
al. 2025) and use high-resolution imaging; see [Inputs](docs/inputs.md) and
[Prepared runs](docs/prepared-runs.md).

## What you get

| | Meaning |
|---|---|
| **FPP** | False-positive probability: how likely it is that the signal is anything other than a planet transiting the target star |
| **NFPP** | The part of FPP attributed to resolved neighbouring stars, including planets transiting those stars |

0.01 means that about 1% of the weight lies on the other explanations, 0.9 that they
dominate. `result/scenarios.csv` lists every explanation with its own probability, so you
can see *what* TREX suspects and which observation would settle it: imaging for a hidden
companion, radial velocities for a second star, a ground-based transit for a neighbour.

If the evidence is missing or the calculation has not settled, TREX gives neither
probability. The reason and the next step are in `result/failure.json` when present. If the run stopped before writing a
result, check the command's error message. [Reading the output](docs/outputs.md)
explains how to distinguish a refusal, a failed calculation and a pause.

A low FPP is strong support, not a confirmation. A high one does not say "no planet"; it says
that the TESS data alone leave another explanation open.

## What TREX does differently

- **It looks at the images, not only the light curve.** Several stars can share one TESS pixel. TREX
  compares the images in and out of transit to see which star got fainter. The idea
  follows Bryson et al. (2013) and Hadjigeorghiou & Armstrong (2024); TREX makes it part of the same
  calculation.
- **It compares odd and even transits.** Two similar stars that circle each other every 20 days
  look like a 10-day planet. Their two eclipses are rarely identical, so TREX checks one against
  the other.
- **It lets the data speak about the second eclipse.** TREX looks for it at the moment it is due. If
  TESS was not observing then, the explanation is not punished for it.
- **It asks whether the star moves.** A small star can be the size of Jupiter, and light alone does not
  weigh it. It does pull its host back and forth by kilometres per second. Where Gaia measured the
  host's velocity often enough, TREX weighs that too.
- **It knows the neighbourhood.** Neighbours come from Gaia and are moved to where they were on the
  date of the observation. The stars behind the target are simulated for its own place in the sky, with
  the dust found there.
- **It treats every star as itself.** Small stars have the companions counted around real small
  stars, and each star has its own composition where it is known.
- **It trusts quiet data more than noisy data.** The noise of every TESS sector is measured separately.
- **It does not make values up.** A missing mass or temperature is looked for in other catalogues. If
  none has it, TREX says so.
- **It can be repeated.** The same seed on the same inputs gives the same draws.

How much the aiming helps, counted in draws that actually carried weight for the planet explanation
(a prerelease of TREX, one run per star):

| | TRICERATOPS 1.1.0 | TREX |
|---|---|---|
| LHS 3844 b | 117 | 2,073 (aiming alone) |
| TOI-1333.01 | 95 | 1,566 (aiming alone) |
| TOI-4603.01 | 3.7 | 548,000 (with the second round) |

<details>
<summary><b>Every difference, step by step</b></summary>

This is what each code does as we read it, against the TRICERATOPS 1.1.0 source. Some rows may be
deliberate choices of its authors, and we have not measured how much each one alone changes an
FPP. If we have misread something, please tell us. Equations and sources are on the
[differences page](docs/differences-from-triceratops.md).

| Step | TRICERATOPS | TREX |
|---|---|---|
| Neighbour stars | TESS Input Catalog positions | Gaia DR3, moved to the date of the observation |
| Light-collecting aperture | a 5×5 pixel square when none is given | the aperture of the TESS pipeline, required |
| Light of other stars in the aperture | the user must supply a curve that still contains it | `trex.toi` puts back what the TESS pipeline subtracted, so it is removed once, not twice |
| Combining sectors | equal weight | weighted by each sector's measured noise |
| Timing of the transits | the user supplies the folded light curve | `trex.toi` measures the transit time in every sector and corrects the period and epoch when the sectors drift apart |
| Neighbour without mass, radius or temperature | estimated from its colours, then solar values | other catalogues or a stellar model; otherwise it is reported, never set to solar |
| Target mass, radius and temperature uncertainty | one fixed value per star | `trex.toi` carries the selected host's reported 1σ intervals as a joint grid when all three exist |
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
| A planet's own light | none: a planet is dark | a hot planet may lose light behind its star, up to the most its size and orbit allow; a binary whose second eclipse is that shallow is not exposed by it |
| Motion of the target star | not used | Gaia DR3's scatter between velocity visits weighs every explanation in which a star orbits the target (3,900-8,000 K, G_RVS up to 12, at least 10 visits) |
| Near-twin binary at twice the period | the depth of the other eclipse is computed and not used | odd and even transits are compared separately |
| Limb darkening | solar metallicity for every star; a binary uses the primary's | each star's own metallicity where known; each star of a binary its own |
| Noise | one value for the curve | one per point; `trex.toi` measures it sector by sector and once more on the folded curve |
| Binned light curves | exposure time only | exposure time and bin width |
| Which star dims | flux share and light curve | also the TESS images in and out of transit (Bryson et al. 2013; compare Hadjigeorghiou & Armstrong 2024); this weight is not calibrated, so the FPP without it is reported beside the result |
| Sampling | one round of random draws | 1,000,000 draws, partly aimed by the measured depth and duration, then up to 1,000,000 more where the evidence lies, then nested sampling if needed |
| Too few effective samples | not checked | refined; if they still matter, no FPP is reported |
| A calculation that fails in every scenario | FPP of one, with a warning | no FPP, and a record of the reason |
| FPP arithmetic | one minus the planet probability | direct sum of the false-positive scenarios |
| Repeating a run | draws follow the global random state | the same seed gives the same draws |
| Hardware | CPU, optionally parallel | NVIDIA GPU by default, one or several; CPU as the fallback |
| Getting the data | light curve supplied by the user | one command for a known TOI, with alternative archives for several inputs |
| High-resolution imaging | a contrast curve supplied by the user | `trex.toi` takes a supplied curve or finds the star's ExoFOP public measured sensitivity table and names the table it used |

</details>

**What stays the same:** the explanations themselves, the definitions of FPP and NFPP, how
planet orbits are drawn, and the relations between a star's mass, size and temperature.

**Where TRICERATOPS is ahead:** a single run is shorter, it also handles Kepler and K2 data, it accepts
visible-band imaging and a companion table from MOLUSC, and it lets you leave explanations out.

## Ten known TOIs, measured

Does it work on stars whose nature is already known? We ran one command per star, with 1,000,000 draws per
explanation and only TESS data and public catalogues. No star was left out or replaced because of
its result.

| TOI | Known as | FPP | NFPP | Minutes |
|---|---|---|---|---|
| 5960.01 | planet | 3e-13 | < 1e-15 | 10.8 |
| 5793.01 | planet | 3e-12 | < 1e-15 | 13.3 |
| 834.01 | planet | < 1e-15 | < 1e-15 | 7.2 |
| 490.01 | planet | 0.0011 | < 1e-15 | 9.1 |
| 7058.01 | planet | 0.10 | < 1e-15 | 11.8 |
| 1201.01 * | planet | 0.033 | 2e-12 | 7.6 |
| 620.01 | planet | 0.071 | < 1e-15 | 26.8 |
| 1432.01 * | planet | 0.043 | 1e-12 | 11.7 |
| 390.01 | false positive | 1.000 | 0.00085 | 18.0 |
| 2541.01 * | false positive | 1.000 | 1.000 | 5.9 |

Both tables were measured on 1 January 2027 with the 1.0.6 development build, running up to two
prepared targets at a time on two T4 cards. The times exclude preparation and downloads.

For comparison, Giacalone et al. (2021) call a signal validated when FPP < 0.015 and NFPP < 0.001,
and a likely planet when FPP < 0.5 and NFPP < 0.001. Those limits were set for TRICERATOPS and have not
been calibrated for TREX.

**Refinement is faster on this set.** The 24 runs took a combined 319 minutes, down from 403
minutes for the 31 December development build. TOI-834 took 7 rather than 36 minutes and TOI-5793
took 13 rather than 37. TOI-620 took 27 rather than 18 minutes: its fast estimate for one
eclipsing-binary scenario failed the reliability check, and nested sampling added nine minutes.

**1.0.6 is less sure of some planets than 1.0.5 was.** Of the sixteen planets in this table and the next, 1.0.5 gave
eight an FPP below 0.015; 1.0.6 gives six. TOI-6546 and TOI-7058 moved up. 1.0.5 set
the light level outside the eclipses a little too high, which could hide the shallow second dip of a small star:
TOI-6546 gives 0.03 with that level and 0.35 with the right one. 1.0.5 also had no eclipsing star lighter than a tenth of
its host: TOI-7058 went from 0.03 to 0.10 when those were added. The data had not ruled these stars out.

**This is not an independent test.** We ran these stars again and again while we repaired TREX. That it catches all
eight false positives in the two tables does not say how many unknown ones it would catch.

\* The image comparison was developed on these three stars, so they are not independent evidence for
it. We then tested it on thirty other TOIs with a close neighbour, drawn by a rule written beforehand: it pointed
to the target for all 14 planets it could measure, and to a neighbour for 11 of 13 false positives.
The two it missed have neighbours 3 and 7 arcseconds away, well inside one 21-arcsecond pixel.

### Beside TRICERATOPS

We gave both programs the same fourteen known stars, a light curve folded from
the same sectors and one million draws per scenario, with the aperture light
removed once. TRICERATOPS 1.1.0 ran five times with different random numbers on
light curves prepared with version 1.0.5. TREX ran once, in its present version,
and sets the light level outside the eclipses itself. The cells show FPP,
with NFPP where it changes the reading. TOI-1358 and 1536 stopped in TRICERATOPS
itself (`lnZ_SEB`).

| TOI | Known as | TREX | TRICERATOPS, five runs |
|---|---|---|---|
| 6101.01 | planet | 0.000083 | 0 in all (max 1e-14) |
| 6434.01 | planet | 0.0033 | 0.0011 - 0.0077, NFPP 5e-6 |
| 6546.01 * | planet | 0.37 | 0.0077 - 0.081 |
| 5797.01 | planet | 0.031 | 1 in three, 0 in two |
| 2548.01 | planet | 0.026 | 0 in all (max 4e-9) |
| 7496.01 | planet | 0.12, NFPP 4.9e-5 | 0.38 - 0.43, NFPP 0.36 - 0.42 |
| 5374.01 | planet | 0.507 | 6e-11 - 0.99 |
| 5820.01 | planet | 0.476 | 0.0047 - 0.999, NFPP up to 0.999 |
| 1645.01 | false positive | 1.000 | 1 in all |
| 4217.01 | false positive | 1.000 | ~1 in all, NFPP 0.998 |
| 1358.01 | false positive | 1.000 | stopped with an error |
| 1536.01 | false positive | 1.000 | stopped with an error |
| 3217.01 * | false positive | 1.000, NFPP 0.285 | 0.24 - 0.73, NFPP 0.0006 - 0.0037 |
| 5962.01 | false positive | 0.969, NFPP 0.961 | 0.70 - 0.95, NFPP 0.10 - 0.85 |

All six false positives had TREX FPP above 0.96. Of the eight planets,
seven fell below the quoted likely-planet limits
in TREX; TRICERATOPS did so in all five runs for four of them (TOI-6101, 6434, 6546, 2548).
For TOI-5374 the light curve also supports a planet around an unresolved companion star.
TREX used in-transit and out-of-transit images in these runs. Fourteen stars cannot establish a
population rate.

\* The sectors of these two stars disagree by several minutes. TREX aligned them; the light curve given to TRICERATOPS was
not aligned.

## Where we are heading

We want most stars to finish in under 15 minutes (19 of the 24 above already do), a proper
calibration on many more stars, and support for other telescopes. The physics of a transit is the same whoever is watching.
TESS is today's data; Roman is the next we have in mind.

## Documentation

The links below follow this checkout. For an installed release, use its matching
tag from the [release tags](https://github.com/shenfurkan/TREX/tags),
and check the [changelog](CHANGELOG.md) for subsequent corrections.

| | |
|---|---|
| Start here | [Installation](docs/installation.md), [Tutorial](docs/tutorial.md), [Reading the output](docs/outputs.md), [FAQ](docs/faq.md) |
| Understand it | [Concepts](docs/concepts.md), [Scenarios](docs/scenarios.md), [How TREX works](docs/how-trex-works.md), [Differences from TRICERATOPS](docs/differences-from-triceratops.md) |
| Use it in depth | [From a TIC ID](docs/from-tic.md), [From a scene](docs/from-scene.md), [Inputs](docs/inputs.md), [Background population](docs/background-population.md), [Python API](docs/api.md) |
| Everything | [Index](docs/index.md), [Modules](docs/modules.md), [Glossary](docs/glossary.md), [Changelog](CHANGELOG.md) |

## Citing

Cite TREX as described in
[CITATION.cff](https://github.com/shenfurkan/TREX/blob/main/CITATION.cff).
The scenario framework is Giacalone et al. (2021), *AJ* 161, 24,
<https://doi.org/10.3847/1538-3881/abc6af>. The multi-band ground-based transit
support follows Gomez Barrientos et al. (2025), *AJ* 170, 148,
<https://doi.org/10.3847/1538-3881/ade68b>.

## Help and licence

Something not working, or a mistake in the science?
[Open an issue](https://github.com/shenfurkan/TREX/issues) with the command you ran and the message you got.

TREX is licensed under GPL-3.0-or-later; see
[LICENSE](https://github.com/shenfurkan/TREX/blob/main/LICENSE). Thanks to
[berrysauce](https://github.com/berrysauce/) for transferring the `trex`
package name on PyPI.
