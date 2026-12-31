# How TREX differs from TRICERATOPS

TREX uses the scenario framework of TRICERATOPS (Giacalone et al. 2021,
AJ 161, 24, DOI 10.3847/1538-3881/abc6af, hereafter G21): Bayesian evidences for
a fixed inventory of astrophysical scenarios that could produce a transit-like
signal, normalized into a false-positive probability (FPP) and a nearby
false-positive probability (NFPP). This page lists where TREX computes it
differently, why, and whether a matched-input comparison can remove the
difference. Each entry describes the current code.
The differences listed before the TRICERATOPS+ section were checked against the
source of TRICERATOPS 1.1.0; where 1.0.20 differed, the entry says so. The
TRICERATOPS+ section describes that fork and TREX's coverage of it.

Both probabilities are conditional on the inputs, assumptions and modelled
scenarios. TREX does not validate or confirm planets. For an introduction to
FPP, NFPP, priors, evidence, draws and effective sample size, see the
[tutorial](tutorial.md).

"Matched input" means both engines receive the same light curve, uncertainty,
exposure, stellar parameters, neighbours and background population.

## What is unchanged

- **Scenario set.** The G21 scenarios for the target: TP, EB, EBx2P (target);
  PTP, PEB, PEBx2P (unresolved bound companion, planet or eclipse on the primary);
  STP, SEB, SEBx2P (unresolved bound companion as host); DTP, DEB, DEBx2P
  (unresolved background star dilutes the target; planet or eclipse on the
  target); BTP, BEB, BEBx2P (unresolved background star as host). For every
  resolved neighbour, the three scenarios NTP, NEB and NEBx2P.
- **Definitions.** FPP is the normalized probability of every scenario except the
  target-hosted planet scenarios TP, PTP and DTP. NFPP is the normalized
  probability of the resolved-neighbour scenarios.
- **Stellar relations.** TREX retains the reference mass-radius-temperature
  scenario spline nodes. Sharing the nodes does not independently calibrate
  them as stellar measurements. The related review is Torres, Andersen &
  Giménez (2010), A&ARv 18, 67, DOI 10.1007/s00159-009-0025-1.
- **Limb-darkening lookup** inside the TRICERATOPS grid bounds: the same packaged
  Claret (2017, A&A 600, A30, DOI 10.1051/0004-6361/201629705) table, the same
  nearest metallicity plane and the nearest node; only a host exactly halfway
  between two nodes can get a different one of the two. The TRICERATOPS data
  file is vendored with its MIT licence notice; the Claret table carries its CDS
  attribution notice. The 49 metal-poor nodes absent from that table take
  coefficients from the Kostogryz et al. (2022, A&A 666, A60,
  DOI 10.1051/0004-6361/202243722) MPS-ATLAS supplement; no existing node is
  changed.

## Evidence estimator

| | TRICERATOPS | TREX |
|---|---|---|
| Monte Carlo draws | prior draws; non-transiting draws contribute zero weight | prior draws plus defensive importance proposals conditioned on the observed depth and duration, with importance weights (Hesterberg 1995, Technometrics 37, 185, DOI 10.1080/00401706.1995.10484303). The target integral is unchanged; the realized variance depends on the proposal. |
| Convergence check | none | the effective sample size (ESS) of evaluated scenarios' weights is reported. TREX may attempt refinement of eligible scenarios with ESS below 100, using nested sampling (Skilling 2006, Bayesian Analysis 1, 833, DOI 10.1214/06-BA127; dynesty, Speagle 2020, MNRAS 493, 3132, DOI 10.1093/mnras/staa278) or defensive importance sampling. The latter uses the scenario's native JAX kernel on an admitted accelerator or on the CPU, and a float64 scalar CPU integrand when no native callback exists. Attempted refinement need not succeed. |
| Unconverged result | no equivalent ESS-based routing | if scenarios below the ESS floor still hold more than 10⁻³ of the normalized probability, TREX does not report an FPP. A sampled scenario with no finite weight can also force deferral. The realized residual is a routing heuristic, not a bound on FPP error. |
| Draw budget | user-chosen | 1,000,000 draws per scenario in production; smaller budgets are for software tests and do not start nested refinement. |

On an admitted GPU an eligible scenario is tried first with the BlackJAX
nested-slice route and falls back to dynesty; a CPU run uses dynesty.
`TREX_NESTED_ESTIMATOR` selects one of them explicitly. The
escalation route runs BlackJAX at 3,200 live points, with a logical-call
ceiling derived from the run's live count (eight rounded-up whole-million reservations:
24,000,000 at 3,200 live in four or five dimensions, 32,000,000 in six and seven, 40,000,000
in eight). The preregistered 4-D Gaussian known-Z control met
48/50 within 0.1 nat in each of two independent 50-seed cohorts (fresh local
and remote); the 1-D exponential control met 100/100 within 0.1 nat. The
reported error in the pooled Gaussian control was about 10% below the observed
run-to-run scatter, and the route used about eight times the logical likelihood
calls of the lower-live control. These synthetic controls do not calibrate real
scenes, multimodal likelihoods or GPU execution.

The adapter now implements native BlackJAX recovery at complete initialization
and rank-deletion boundaries. The live set, dead history, volume accounting,
continuation key and cumulative logical calls are restored together. Deadlines
are checked between native dispatches; an in-flight batch cannot be interrupted
by this API. A hard kill can replay work since the last durable boundary, never
another independent evidence draw. A retained numerical failure is not retried
as if it were a clean pause. Completed BlackJAX results use the same trusted,
input-bound recovery policy instead of a dynesty-shaped surrogate.
After an unclean recovery, unknown uncommitted physical calls are not guessed:
call counts are completed-work lower bounds and physical counts are unavailable.

Native callbacks also implement the characterized-host joint-row or continuous
stellar measure and the normalized Gaussian linear-baseline likelihood
(additive or multiplicative), including the determinant and aperture-coordinate
mapping. Discrete stellar rows retain their joint M/R/Teff association; continuous
mass/logg/logTeff labels assume independent supplied marginals, with radius
derived from the same mass/gravity draw. Interior tail quantiles are no longer
clamped to 1e-8. These are implementation changes awaiting remote numerical
parity and restore checks, not new calibration results or a default-estimator
change. Characterized hosts still exclude simultaneous unresolved populations
and the explicit photon-atmosphere model; use only the documented supported
model combinations, not a central-star substitute. The public engine still
refuses the BlackJAX + native-baseline combination; that path remains
dynesty-only.

Neither baseline marginalization nor host-label integration marginalizes
limb-darkening/model discrepancy or supplies missing stellar covariance.
A fixed Gaussian basis is not a general activity/red-noise model. Population
domain and field/extinction restrictions still apply; fallback count deficits
do not establish the direction of a normalized FPP change. No software check
establishes calibrated FPP or population coverage.

Why: a probability computed from a handful of effective draws can be wrong by
orders of magnitude while looking precise. A high ESS still cannot prove that a
mode missed by both the proposal and the nested sampler is absent.

Switchable for comparison: the production path cannot turn this off. The
low-level `compute_fpp_nfpp` can normalize without the ESS routing, for
diagnostics only.

## Numerics

- Evidences and probabilities are computed in log space (log-mean-exp,
  log-sum-exp), as TRICERATOPS does since 1.1.0; 1.0.20 normalized in linear
  space, where a very small evidence can underflow to zero. TREX reports NaN or
  +∞ as a numerical failure instead of turning it into a finite weight.
- FPP is the direct sum of the false-positive probabilities, not
  `1 − (P_TP + P_PTP + P_DTP)`, reducing cancellation for a very small FPP.
  TRICERATOPS uses the subtraction form.
- Each scenario has its own random stream. Record the seed, inputs, software and
  hardware for reproducibility; the same seed does not promise bitwise identity
  across backends. The streams do not reproduce TRICERATOPS draws for that seed.

These choices are not switchable on the production path. Different random
streams also change a finite-draw estimate even without arithmetic failure.

## Likelihood

- **Secondary eclipse.** TREX evaluates both eclipses of an eclipsing binary at
  the observed times, with the secondary at its eccentric phase. TRICERATOPS
  constrains the EB models with a 1.5σ upper limit on the predicted secondary
  depth (G21 Sect. 2.4) instead of evaluating the secondary at the observed
  times. Consequence: if the secondary phase was never observed, TREX does not
  penalize the EB, so its FPP can be higher than TRICERATOPS' for the same data.
- **A planet's own light.** TREX lets a planet lose light while it is behind its
  star, up to the most its radius and orbit allow (Wong et al. 2021, AJ 162, 127,
  DOI 10.3847/1538-3881/ac0c7d, Eqs. 1-2), and averages over the depth. TRICERATOPS' planet gives no light. Consequence: a very hot giant
  whose second dip is seen is not called a false positive for it, and a binary
  whose second eclipse is that shallow is not exposed by it.
- **Odd and even transits in the x2P scenarios.** An `x2P` scenario is a binary
  with orbital period `2P`, whose two eclipses alternate as the odd and even
  transits. `trex.toi` folds the light curve at `2P`, so both eclipses must
  match the depth and time of their own transits. On a curve folded at `P`,
  where a point at phase `t` stacks `t` and `t + P`, TREX averages the full
  binary model over both; native joint observations keep true times.
  TRICERATOPS takes a curve folded at `P` and evaluates its near-twin
  `x2P` branch at `t` only: `lnL_EB_twin` computes the depth of the other
  eclipse and does not use it. Consequence: a twin binary whose other eclipse
  is deep, or shifted in time, is not penalized there, and `x2P` evidences
  differ.
- **Per-body limb darkening.** The eclipsed secondary star uses its own
  atmosphere coefficients, not the primary's.
- **Uncertainties.** TREX accepts a scalar or one uncertainty per point. The
  caller must calibrate the uncertainties on native-time photometry before
  folding, including any supported time-correlated-noise correction. TREX does
  not automatically estimate β from a folded light curve. `trex.toi`, which does
  this calibration itself, also compares the folded points outside the transit and
  half phase with their median and widens every error by one factor when they scatter more than
  their errors allow. TRICERATOPS takes one
  scalar σ. Matched comparison: give both engines the same scalar σ.
- **Integration time.** TREX integrates the model over the native exposure and,
  for phase-folded binned data, over each bin's own width. TRICERATOPS integrates
  the transit over the exposure only, and estimates the secondary depth without it. Matched comparison: unbinned data with
  `bin_integration_days = 0`.
- **Forward model.** TREX uses NumPy for the scalar CPU reference flux
  (Mandel & Agol 2002, ApJ 580, L171, DOI 10.1086/345520) and batched JAX
  kernels where available, with exact Keplerian geometry for bound orbits
  (`e < 1`). TRICERATOPS uses PyTransit and passes it 90° minus the argument of
  periastron it drew, while its impact parameter uses the drawn angle; an
  eccentric orbit with the same label can therefore give a different curve in the
  two codes. Circular orbits agree. The NumPy path can re-evaluate draws from a
  failed Monte Carlo batch; TREX no longer uses `batman` at runtime.

## Populations and priors

- **Orbital-period prior.** G21 Sect. 2.4.1 defines a period prior for each
  scenario. TREX applies it once, at normalization, and does not fold it into
  the stored evidences. The `x2P` scenarios evaluate the same prior at `2P`,
  with the binary law continued to 100 d so that observed periods up to 50 d
  have a result. TRICERATOPS defines these priors and does not apply them.
- **Binary eccentricity.** Moe & Di Stefano (2017, ApJS 230, 15,
  DOI 10.3847/1538-4365/aa6fb6) Eq. 17 for P > 10 d instead of a fixed
  exponent; `e^-0.8` for P <= 10 d; circular at P <= 2 d, and at most
  `1 − (P / 2 d)^(-2/3)` above it (their Eq. 3).
- **EB mass ratio.** The q < 0.95 (EB) and q ≥ 0.95 (EBx2P) partition of G21 is
  kept; q support follows the mass of each drawn host, not the target's. Around
  primaries of at least 0.6 M☉ the secondary may be as light as 0.075 M☉, the size
  of Jupiter; G21 stops at 0.1 M☉. These stars count 3/19 of the law (Triaud et al.
  2017, A&A 608, A129, DOI 10.1051/0004-6361/201730993).
- **Bound companions, solar-type and heavier primaries.** Moe & Di Stefano (2017)
  period distribution, period-dependent mass-ratio and twin fractions, and the
  Eq. 23 companion frequency corrected for the drawn q support, capped at one
  companion per primary as in G21. Primaries above 40 M☉ are refused rather than
  extrapolated.
- **Bound companions of M dwarfs.** A log-normal semi-major axis moment-matched
  to Winters et al. (2019, AJ 157, 216, DOI 10.3847/1538-3881/ab05dc), 0.324
  companions per primary before the part whose companion would be too light to be
  a star is removed, the field-binary q^0.25 law of Reggiani & Meyer (2013,
  A&A 553, A124, DOI 10.1051/0004-6361/201321631), and an isotropic projection
  of circular orbits for the imaging constraint. Between 0.60 and 0.80 M☉ this
  population passes linearly in primary mass into the solar-type one, whose
  calibration begins at 0.80 M☉.
- **Hierarchical stability.** Bound-companion draws are masked with the Mardling
  & Aarseth (2001, MNRAS 321, 398, DOI 10.1046/j.1365-8711.2001.03974.x) Eq. 90
  criterion instead of fixed period cuts.
- **Planet radius prior.** The G21 broken law for every planet scenario,
  including DTP, BTP and NTP; the M-dwarf branch uses M★ ≤ 0.63 M☉, the boundary
  G21 gives for its stellar relations. Above the G21 range's 20 R⊕ TREX
  continues the upper segment to 30 R⊕ with an exponential taper (scale 0.5407
  R⊕), whose high-mass tail mass is the 22/4,832 (0.455%) confirmed transiting
  planets above 20 R⊕ in NASA Exoplanet Archive PSCompPars, rather
  than truncating at 20 R⊕; this extension is a TREX modeling choice beyond the
  G21 fit.
- **Background stars.** The background prior is the natural log of the expected
  number of stars, density × πr² for the retained query radius, at most one as in
  G21 Sect. 2.4.3. TRICERATOPS uses density × r², without the π, with the same
  limit. TRICERATOPS works from a fixed 0.1 deg² TRILEGAL field (G21 Sect. 2.4); TREX uses
  the retained query's own simulated area, so a query with a different area
  does not silently change the prior. Every retained TRILEGAL star (Girardi et
  al. 2005, A&A 436, 895, DOI 10.1051/0004-6361:20042352) can be drawn, and
  each star's own [M/H] sets its limb darkening.
- **Background field position and extinction (corrected upstream defects).**
  TRICERATOPS 1.1.0 takes its background stars from Gaia unless
  `background_population_source="trilegal"` is chosen; 1.0.20 has only the
  TRILEGAL route. On that route it passes the target right ascension in
  degrees to the TRILEGAL 1.6 form's `eq_alpha` field, which TRILEGAL reads in
  hours (modulo 24). The simulated field can therefore sit away from the
  target: RA' = (RA mod 24) × 15°. It also leaves TRILEGAL's
  `extinction_infty` at the server's 0.0378 mag default for every field. TREX
  submits the target field in Galactic longitude and latitude in degrees and
  sets `extinction_infty` from the SFD98 map (Schlegel, Finkbeiner & Davis
  1998, ApJ 500, 525, DOI 10.1086/305772) with `A_V = 2.742 E(B-V)`
  (Schlafly & Finkbeiner 2011, ApJ 737, 103, DOI 10.1088/0004-637X/737/2/103,
  Table 6). That conversion is calibrated at high Galactic latitude with
  E(B-V)_SFD < 1; inside the plane it is an extrapolation. TREX refuses a
  TRILEGAL web record that lacks that field or extinction.

None of these is switchable to the TRICERATOPS form; that is why a
matched-input comparison reports joint differences rather than a single cause.

## Stellar light

- **Companion flux.** A background star's flux comes from its catalogue TESS
  magnitude. For a companion TREX by default uses radius² times the
  blackbody surface brightness integrated over the TESS photon response,
  instead of TRICERATOPS' empirical mass-to-flux spline. This is a blackbody
  surrogate, not a stellar atmosphere. A caller can explicitly bind a
  separate stellar-atmosphere model.
- **Eclipsing-binary dilution.** An eclipsing binary's light is assigned to the
  image it belongs to: the combined light of the pair for SEB and BEB, and the
  target or primary plus its secondary for DEB and PEB, with the bound companion
  or background star only diluting that image.
- **Limb darkening outside the TRICERATOPS grid.** A host inside a complete
  four-node cell of Claret (2017) table 25 is interpolated bilinearly in Teff
  and log g at its nearest metallicity plane. A host below 3500 K whose nearest
  plane is solar uses the Claret (2017) table 15 PHOENIX-COND coefficients where
  a complete cell exists. Anything else keeps the TRICERATOPS nearest-node rule
  and is flagged. Nothing is extrapolated and metallicity is not interpolated.

## Scene

- **Neighbours and aperture.** TREX takes a scene: Gaia-resolved neighbours and
  per-sector aperture flux fractions, with sector weights from the
  photometric uncertainties. TRICERATOPS queries the TIC and models the
  aperture with a Gaussian PSF. Matched comparison: supply both engines the same
  flux fractions.
- **Acquisition from a TIC ID.** Both engines start from a TIC ID and a list of
  sectors. TRICERATOPS `target()` queries the TIC within `search_radius`
  pixels (10 pixels, 202.5 arcsec, by default), takes Tmag, mass, radius, Teff and
  parallax from the TIC, projects TIC J2000 positions through each sector's
  TESScut FFI WCS, and in `calc_depths` places a 0.75-pixel Gaussian on each star
  inside the caller's aperture or, without one, a 5x5-pixel box on the target;
  the flux ratios of the sectors are averaged with equal weight. TREX
  `target.from_tic` takes Gaia DR3 sources out to the radius at which a star's
  0.75-pixel Gaussian still reaches the pipeline aperture (farthest aperture
  corner plus four standard deviations, with a minimum search radius) propagated
  to each sector's observation epoch, the
  SPOC pipeline aperture and WCS from each sector's target-pixel file, Stassun et
  al. (2019) TESS magnitudes from Gaia photometry through the same 0.75-pixel
  Gaussian, and per-sector flux fractions weighted by each sector's measured
  inverse variance. Target parameters come from Gaia DR3 GSP-Phot and FLAME or the
  TIC v8 Cool Dwarf List, neighbour parameters from FLAME, the TIC, Gaia
  GSP-Phot, StarHorse, SHBoost or a MIST G+parallax measure, and each source's
  metallicity where available from APOGEE DR17, GALAH DR3, calibrated GSP-Spec
  or SHBoost. Every archive response is retained. Matched comparison: build the
  TREX scene, then supply the same flux fractions to TRICERATOPS.
- **Which star dims.** With `trex.toi`, or when `from_tic` is given the transit,
  TREX subtracts the in-transit from the out-of-transit target-pixel image and
  fits the TESS pixel response at each Gaia position (Bryson et al. 2013, PASP
  125, 889, DOI 10.1086/671767). A neighbour's scenarios carry the log-likelihood
  difference between its position and the target's. A star's place in the image is
  taken to be known to 0.07 pixel (1.5 arcsec) per axis, the scatter found about 14
  confirmed planet hosts beyond the pixel noise, so a neighbour within a few
  arcseconds is weighed cautiously. TRICERATOPS 1.1.0 has no such
  term: it weighs neighbours by their flux share and the light curve. Turning
  the position of the lost light into a probability for each star is not new:
  Bryson & Morton (2017, KSCI-19108) did it for Kepler difference images and
  Hadjigeorghiou & Armstrong (2024, MNRAS 527, 4018, DOI 10.1093/mnras/stad3286)
  for TESS photometric centroids. TREX puts it into the same evidence as the
  light curve. The weight is not calibrated, so `pixel_evidence` in
  `summary.json` also gives an estimate of FPP and NFPP without it.
- **Whether the target moves.** TREX weighs every scenario in which a star orbits
  the target by how well the velocity it implies fits the scatter between Gaia
  DR3's visits (Katz et al. 2023, A&A 674, A5, DOI 10.1051/0004-6361/202244220).
  TRICERATOPS 1.1.0 has no such term. `velocity_evidence` in `summary.json` also
  gives the FPP without it. The method and its limits are in
  [How TREX works](how-trex-works.md#the-targets-velocity-scatter).
- **Timing of the transits.** TRICERATOPS takes a light curve that the user has
  folded. `trex.toi` folds it itself: it times the transit in every sector and
  replaces the listed period and epoch when the sectors drift apart. Sectors
  folded minutes apart smear the ingress into a shape that no circular orbit
  has, which wrongly rules out an eclipsing binary.
- **Missing data and approximations.** A missing target metallicity, parallax
  or background population is not replaced by a solar default. An unavailable
  TRILEGAL query inside the LSST-simulation footprint can use that recorded
  fallback for the same field, with its limitation. On the default
  reference-grid path, a neighbour without its own metallicity can instead use
  the target's measured metallicity as an explicitly recorded approximation.
  This is not a measurement of the neighbour. With the optional physical
  stellar-light model, a resolved source needs its own atmosphere inputs.
  Without a measured contrast curve the scene must state the catalog resolution
  limit; no curve is invented. Missing required inputs can make a scenario
  unavailable or cause the run to be refused. An omitted scenario is not
  evidence that it is absent.
- **Neighbours without catalogue mass and radius.** TREX does not fill in
  solar values for a resolved neighbour. A neighbour with a catalogue TESS magnitude and
  its 1σ error can carry a `stellar_parameter_distribution`: the retained
  TRILEGAL field, reweighted on that observed apparent magnitude (Girardi et
  al. 2005, A&A 436, 895, §2.3). Its correlated mass, radius and Teff are then
  used for that neighbour's scenarios. The record names the method and its
  limitation: a model-based single-star field conditional, not a measurement.
  For Gaia neighbours without catalogue physics, TREX first uses MIST where
  the G/parallax and extinction inputs are in domain. Otherwise it conditions
  the field on T inferred from Gaia photometry (Stassun et al. 2019, AJ 158,
  138, §2.3.1). The colour branch combines measurement error and relation
  scatter; the no-colour branch averages over a magnitude interval rather than
  treating the colourless error as Gaussian.
  A neighbour bright enough to explain the measured depth still needs
  fixed parameters or a usable distribution. On the TIC acquisition path,
  `ARTIFACT`, `DUPLICATE` and `SPLIT` disqualify a TIC row as a source of
  host parameters; this does not remove a resolved Gaia source from the
  aperture scene. A caller-built scene can mark a source as dilution-only
  with `eclipse_host_eligible: false`.
- **Target stellar uncertainty.** A TIC scene whose selected host carries
  reported 1σ mass, radius and temperature intervals also supplies a joint
  125-node Gauss-Hermite `target_distribution` instead of one fixed target
  point (`trex.toi` records this measure under `target_stellar_measure`). The
  same per-draw target sample then enters the target, bound-companion and
  diluted scenarios. It requires the reference TESS light and support inside
  the bound-companion mass domain; the target metallicity is still required.
  The grid assumes independent catalogue intervals; covariance is not
  reported or modelled and no inflation of formal errors is applied. Missing
  or non-positive intervals keep the fixed target values.
- **Contrast-curve band.** TREX evaluates companion contrasts in the TESS band.
  Without a curve the scene states the catalog resolution limit; `python -m trex.toi` also looks up the star's public
  ExoFOP measured sensitivity tables in a retained band when no explicit curve is supplied.
  `target.from_tic` and `target.from_scene` accept a measured TESS-band curve
  directly, or a curve in a retained native band (`Keck/NIRC2.Brgamma`,
  `Keck/NIRC2.J`, `Keck/NIRC2.Kcont`, `Gemini/Zorro.EO_562`,
  `Gemini/Zorro.EO_832`, `Gemini/Alopeke.EO_562`, `Gemini/Alopeke.EO_832`,
  `WIYN/NESSI.NB562`, `WIYN/NESSI.NB832`, `GAIA/GAIA3.G`), converted
  once at acquisition or scene binding to a conservative TESS-effective limit
  using the retained photon response and measured host Teff/R; any other band
  is refused.
  Scene token and curve validation are in `src/acquisition/contrast_curve.py`, with
  retained bands in `src/stellar_light/contrast_bands.py` and conversion
  in `src/populations/companion_imaging.py`. `calc_probs` does not read a
  contrast-curve file (`src/app/target.py`).
- **Metallicity provenance.** A target metallicity must come with its source,
  uncertainty and retrieval record. Values asserted by a caller are accepted
  only with a citation.

## TRICERATOPS+

TRICERATOPS+ (Gomez Barrientos et al. 2025, AJ 170, 148,
DOI 10.3847/1538-3881/ade68b) is a fork of TRICERATOPS at commit `bc4c449`
(package version 1.0.17). It adds multi-band ground-based transit light curves
to the TESS likelihood (`tess_palomar.tex:327-333`; fork `triceratops.py:624-632`,
`marginal_likelihoods.py:177-230`) and uses high-resolution imaging contrast
curves that were already part of TRICERATOPS (Giacalone et al. 2021,
Section 2.4.3). No side-by-side TRICERATOPS+ benchmark has been run; the
comparison in the research note is against TRICERATOPS 1.1.0, not TRICERATOPS+.

| TRICERATOPS+ feature | TRICERATOPS+ source | TREX coverage | TREX owner (file:line) or not covered |
|---|---|---|---|
| Multi-band ground transit log-likelihood summed with the TESS log-likelihood | `tess_palomar.tex:327-333`; `triceratops.py:624-632`; `marginal_likelihoods.py:177-230` | Covered through the joint-observation route, with one likelihood per observation. | `src/app/observation_vetting.py`; `src/models/joint_likelihood.py`; `docs/prepared-runs.md` |
| Fixed band labels g, r, i, z, J, H, K (up to 7 external files) | `readme.md:37-57`; `marginal_likelihoods.py:182-194` | Not a fixed label list; TREX requires an instrument-qualified response ID (a bare filter letter is refused) and a compiled `StellarLight` grid for each band. Packaged readers cover canonical TESS, Roman/WFI effective area and PLATO transmission; a local SVO VOTable reader is also available. | `src/photometry/observations.py`; `src/acquisition/passbands.py`; `src/stellar_light/preparation.py`; `src/app/observation_vetting.py` |
| Band-specific limb darkening and flux ratios | `tess_palomar.tex:329-331`; `marginal_likelihoods.py:48-104,185-206` | Covered per band by that band's `StellarLight` atmosphere grid (photon flux, limb darkening/angular profile, pair flux ratio) using each body's own T, M, R, [M/H], A_V. Only canonical TESS has a packaged quadratic limb-darkening coefficient table; other bands use prepared PHOENIX angular profiles. | `src/stellar_light/components.py`; `src/evidence/joint_observations.py`; `src/stellar_light/host_limb_darkening.py`; `src/stellar_light/preparation.py` |
| Per-band aperture dilution of resolved/background stars | `tess_palomar.tex:335`; `triceratops.py:707-732` | Covered per dataset: each `Observation` has its own `aperture_id` and per-source `source_shares`; scene datasets must match. The model predicts `1 + share * (intrinsic - 1)` per dataset. The background population can declare a band column and target magnitude. | `src/models/joint_likelihood.py`; `src/evidence/joint_observations.py`; `src/populations/background.py`; `src/acquisition/target_scene.py` |
| Folded 3-column external tables (time from mid-transit days, flux, error); scalar mean sigma; exposure = minimum time spacing | `readme.md:37-43`; `marginal_likelihoods.py:209-213` | Covered by a different input model: the TREX joint route keeps native TDB times relative to one shared split-JD reference and one shared epoch, an explicit `ExposureResponse` per observation, scalar or per-point sigma, exposure lineage, and an optional Gaussian baseline; it does not fold. | `src/photometry/observations.py`; `src/models/joint_likelihood.py`; `src/app/aij_loader.py` |
| AstroImageJ table importer | `marginal_likelihoods.py:209` (three-column `np.loadtxt` only) | Covered as a TREX loader; not covered by TRICERATOPS+. | `src/app/aij_loader.py` |
| One contrast-curve file with `filt` TESS, Vis, J, H, K | `triceratops.py:645-649,1220` | Covered for one measured curve at scene binding: TESS direct; retained native bands converted conservatively to a TESS-equivalent curve with measured host Teff/R; other bands refused; the scene must state a catalog resolution limit without a curve. A Vis-band curve is not covered (no retained response). | `src/app/target.py`; `src/acquisition/contrast_curve.py`; `src/stellar_light/contrast_bands.py`; `src/populations/companion_imaging.py` |
| Automatic SDSS target magnitude estimation from TIC B, V, J when missing | `tess_palomar.tex:333` | Not covered; joint scene datasets declare their own band target magnitude and population column. | `src/acquisition/target_scene.py`; `src/populations/background.py` |

TRICERATOPS+ sums external band log-likelihoods into the TESS log-likelihood
using folded external curves, fixed per-filter limb-darkening tables, band
mass-flux splines and external-curve renormalization through a per-band flux
ratio (`triceratops.py:707-732`). TREX uses
native-time per-observation data with one shared epoch, per-observation exposure
and aperture identity, prepared per-band `StellarLight` atmosphere grids, and a
conservative TESS-equivalent conversion for retained contrast bands.

### Depth units

In the TRICERATOPS+ fork, `calc_depths(tdepth)` documents `tdepth` in ppm
(`triceratops/triceratops.py:520`), but the implementation computes fractional
depth: `tdepths[i] = 1 - (flux_ratios[i] - tdepth) / flux_ratios[i]`, then sets
values greater than 1 to zero (`:587-588`). Its example passes `0.00019`
(`examples/kepler_example.ipynb`), and `examples/TOI4051_01_example.ipynb`
passes `2677e-6`. TRICERATOPS 1.1.0 documents `tdepth` as fractional
(`triceratops-1.1.0.py:725-726`) and uses the same
`aperture_depth / flux_ratios` calculation with the greater-than-1 zeroing
(`:805-818`). Given a
ppm-scale value, every star's depth is set to zero and `calc_probs` returns at
once with all scenarios equal; measured on TOI-682.01 with a ppm input, FPP was
0.75 in 2 ms with no warning.

TREX takes `depth_ppm` in ppm. `target.from_tic` requires a finite depth in
`(0, 1e6)` and raises `ValueError("depth_ppm must be finite in (0, 1e6)")`
(`src/acquisition/scene.py`; `docs/inputs.md`). `bind_scene`
requires `0 < depth_ppm < 1e6` and otherwise raises
`ValueError("positive depth/exposure, non-negative scalar bin width and positive per-bin widths are required")`
(`src/app/target.py`). Pre-draw engine admission checks that `depth_ppm`
is finite and positive and otherwise raises
`ValueError("depth_ppm must be finite and positive")` (`src/app/engine.py`;
`src/evidence/mc_target.py`). Out-of-domain values are refused.
`depth_ppm` only positions proposals and selects depth-capable neighbours, not
the likelihood (`docs/inputs.md`).

## Execution

- CPU and GPU execution, with batched JAX scenario evaluation where available.
  The full-budget synthetic quick-start produced FPP 1.082e-5 on four x86-64
  CPUs and 1.08e-5 on an earlier T4 GPU run; that is one synthetic input,
  not a general backend-equality or accuracy claim.
- Checkpoints and resume: the prepared-input command can resume a run paused
  during refinement (exit code 75) with the same checkpoint, inputs and
  controls. dynesty and the BlackJAX route keep separate native
  checkpoints; the estimator is part of the resume binding.
- `python -m trex.run` distinguishes lifecycle exits: `0` completed with FPP
  and NFPP; `1` execution failure (including numerical or required-record
  publication failure); `2` input/checkpoint/output refusal; `3` raised
  unresolved evidence; `75` checkpoint pause. A `TrexResult` returned non-`ok`
  by `run_trex_vetting` has no probability table; the target's `calc_probs`
  records it as a failure, so the command writes `failure.json`, not a non-`ok`
  summary.
- With a new output, the prepared-input command retains `failure.json` for
  handled input/checkpoint refusals and raised calculation failures or
  deferrals, including the original exception and diagnostics, when publication
  succeeds. Refusals leave existing outputs untouched. An existing empty output
  is resumable only with a retained Monte Carlo handoff; calculation failures
  and deferrals leave it empty for continuation. A pause creates no new output.
  Completed, failed and deferred outputs are never overwritten.
- Required-record creation, serialization or write errors propagate, chained
  to the original error, and exit `1`; there is no fallback output directory
  or guarantee of a file when publication fails. Direct library calls raise
  exceptions rather than returning CLI exit codes and do not automatically
  publish `failure.json`; callers explicitly use `target.write_outputs` for
  the target's retained failure record.

## Known limits

- Scenario populations not modelled (for example hierarchical triples beyond
  one companion) are absent from both numerator and denominator; the net
  effect on FPP has no fixed sign.
- The M-dwarf eclipsing-binary q law is the solar-type Moe & Di Stefano law;
  it is uncalibrated for M dwarfs.
- Limb-darkening coefficient uncertainty is not marginalized independently
  of the host parameters; coefficients follow each target-distribution node's
  temperature, mass and radius.
- The background-imaging mask cannot exclude companions inside the inner
  working angle or beyond the measured contrast curve.
- Background stars have no retained sky positions, so an individual simulated
  star cannot be cross-matched against a Gaia neighbour in the aperture.
- A recorded TRILEGAL-LSST fallback population can have same-cone counts below
  Gaia DR3 counts; its effect on a particular FPP is not measured.
- ESS and nested-sampling agreement cannot rule out a mode missed by both.
- From a TIC ID, aperture flux shares follow catalog magnitudes through a fixed
  0.75-pixel Gaussian; the TESS PRF varies with camera, CCD and field position.

## References

The citations above are the ones the implementation relies on. Additional
references for the estimator and priors appear in
[How TREX works](how-trex-works.md#12-references-used-by-the-implementation).
