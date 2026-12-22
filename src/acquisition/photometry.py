"""Gaia DR3 to TESS magnitude relation (Stassun et al. 2019, TIC v8).

Stassun et al. (2019), AJ 158, 138, DOI 10.3847/1538-3881/ab3467, Sect. 2.3.1:
Eq. (1) T = G + c3 x^3 + c2 x^2 + c1 x + c0 with x = G_BP - G_RP is valid for
-0.2 < x < 3.5, and TICv8 extrapolates the same polynomial to -1.0 < x < 6.0
with 0.1 mag added to its error. Without a color in that domain, Eq. (2)
T = G - 0.430 (a solar-color star, x = 0.82) applies with a conservative
0.6 mag scenario width, "valid for all but the reddest M dwarfs"; that width
is not a Gaussian sigma and does not replace the Eq. (1) colour-domain bound.

Provenance boundary: Eq. (1) was fitted to PHOENIX synthetic colors in the
Gaia DR2 passbands for unreddened stars. Applying it to Gaia DR3 photometry
assumes the DR2->DR3 passband change is negligible at the relation's ~0.1 mag
systematic level; no DR3-specific transfer is applied, and colors are used as
observed (not de-reddened).

When Gaia G is missing but G_RP is measured, the same Eq. (1) TESS magnitude
minus Gaia G_RP was measured on 40,000 random Gaia DR3 stars with G_RP < 17.5
(ESA Gaia archive, https://gea.esac.esa.int/archive/, retrieved 2026-12-21):
the offset is 0.069 mag and 95% of the difference lies in 0.042-0.171 mag.
The empirical offset is not a published Stassun et al. coefficient and its 95%
range is not a Gaussian sigma.
"""

import math
from typing import NamedTuple


class _Stassun2019Coeffs(NamedTuple):
    c3: float
    c2: float
    c1: float
    c0: float


STASSUN_2019_G_TO_T_COEFFS = _Stassun2019Coeffs(c3=-0.00522555, c2=0.0891337, c1=-0.633923, c0=0.0324473)

# Open color intervals (mag): Eq. (1)'s validity and TICv8's extrapolation.
STASSUN_2019_EQ1_VALID_BP_RP = (-0.2, 3.5)
STASSUN_2019_EQ1_TIC_EXTRAPOLATED_BP_RP = (-1.0, 6.0)
STASSUN_BP_RP_MIN, STASSUN_BP_RP_MAX = STASSUN_2019_EQ1_TIC_EXTRAPOLATED_BP_RP
STASSUN_2019_EQ2_G_MINUS_T = 0.430
# Empirical TESS-minus-G_RP offset: Stassun et al. (2019) Eq. (1) T minus Gaia
# G_RP on 40,000 random Gaia DR3 stars with G_RP < 17.5 (ESA Gaia archive,
# https://gea.esac.esa.int/archive/, retrieved 2026-12-21). The 95% interval
# is an empirical coverage range, not a Gaussian sigma.
GAIA_RP_TESS_OFFSET_MAG = 0.069
GAIA_RP_TESS_OFFSET_95_PERCENT = (0.042, 0.171)
GAIA_RP_TESS_RELATION = "gaia-rp-stassun2019-offset"
# Conservative scenario half-width covering the measured 95% interval around the offset.
GAIA_RP_TESS_SCENARIO_HALF_WIDTH_MAG = max(
    GAIA_RP_TESS_OFFSET_MAG - GAIA_RP_TESS_OFFSET_95_PERCENT[0],
    GAIA_RP_TESS_OFFSET_95_PERCENT[1] - GAIA_RP_TESS_OFFSET_MAG,
)

# Eq. (2)'s error. Consumers use it as the half-width of a magnitude scenario
# interval, not as a Gaussian sigma; it does not cover the reddest M dwarfs.
STASSUN_2019_EQ2_CONSERVATIVE_ERROR_MAG = 0.6
# Model and empirical G-V relations differ by at most ~0.1 mag (Sect. 2.3.1): the
# relation's accuracy for measured-G sources, not a bound on any one source.
STASSUN_2019_RELATION_ACCURACY_MAG = 0.1
# Brightest T that Eq. (1) assigns inside TICv8's extrapolated colour domain. Its colour slope
# never vanishes there (negative discriminant), so the supremum sits at BP-RP = 6.0: G - T < 1.691 mag.
# A source with no valid colour may be that red: Eq. (2)'s 0.6 mag error excludes the reddest M
# dwarfs, which TICv8 covers with its Cool Dwarf list instead (Sect. 2.3.1).
STASSUN_2019_EQ1_DOMAIN_MAX_G_MINUS_T = -(
    ((STASSUN_2019_G_TO_T_COEFFS.c3 * STASSUN_BP_RP_MAX + STASSUN_2019_G_TO_T_COEFFS.c2) * STASSUN_BP_RP_MAX
     + STASSUN_2019_G_TO_T_COEFFS.c1) * STASSUN_BP_RP_MAX + STASSUN_2019_G_TO_T_COEFFS.c0)
# The opposite (blue) edge, BP-RP = -1.0: G - T > -0.761 mag. With the red edge it bounds the T a
# source of unknown colour can have under the relation TICv8 adopts for every colour it admits.
STASSUN_2019_EQ1_DOMAIN_MIN_G_MINUS_T = -(
    ((STASSUN_2019_G_TO_T_COEFFS.c3 * STASSUN_BP_RP_MIN + STASSUN_2019_G_TO_T_COEFFS.c2) * STASSUN_BP_RP_MIN
     + STASSUN_2019_G_TO_T_COEFFS.c1) * STASSUN_BP_RP_MIN + STASSUN_2019_G_TO_T_COEFFS.c0)
# Riello et al. (2021), A&A 649, A3, arXiv:2012.01916, "Sources with poor SSCs"
# (aa39587.tex:740): the on-board detection assigns no window to sources fainter
# than G ~ 21, so a Gaia DR3 source was observed at G <= ~21 even when its G was
# withheld (fewer than ten G transits or unreliable SSCs; aa39587.tex:742, 813).
GAIA_ONBOARD_DETECTION_FAINT_G_MAG = 21.0
STASSUN_2019_EQ2_APPLICABILITY = (
    "Stassun et al. (2019) Sect. 2.3.1 Eq. (2): solar-color offset with a 0.6 mag "
    "conservative error, stated valid for all but the reddest M dwarfs"
)
# TIC v8 Appendix A TESSFlag values whose Tmag is the Eq. (2) offset of G
# ("goffs", "gaiaoffset"); such a row has no independent TESS measurement.
TIC_EQ2_TESS_FLAGS = frozenset(("goffs", "gaiaoffset"))


def tess_magnitude_from_gaia_photometry(g_mag: object, bp_mag: object, rp_mag: object) -> tuple[float | None, str | None]:
    """TICv8 TESS magnitude and the label of the relation used.

    Labels: ``stassun2019-eq1`` (color inside Eq. (1)'s validity interval),
    ``stassun2019-eq1-tic-extrapolated`` (inside TICv8's extrapolation only),
    ``stassun2019-eq2-no-valid-color`` (no color in the extrapolation domain,
    whether BP/RP is missing or the color lies outside it, as in TICv8) and
    ``gaia-rp-stassun2019-offset`` (G missing and G_RP present, using the
    measured T = G_RP + 0.069 mag offset). Both interval bounds are exclusive.
    A missing G with a missing G_RP gives ``(None, None)``. A measured G keeps
    the Eq. (1)/Eq. (2) path even when G_RP is present. Inputs are magnitudes
    as numbers or numeric strings; booleans and non-finite values count as
    missing.
    """
    magnitude = _finite_float(g_mag)
    bp = _finite_float(bp_mag)
    rp = _finite_float(rp_mag)
    if magnitude is None:
        if rp is None:
            return None, None
        return rp + GAIA_RP_TESS_OFFSET_MAG, GAIA_RP_TESS_RELATION
    if bp is not None and rp is not None:
        color = bp - rp
        if STASSUN_BP_RP_MIN < color < STASSUN_BP_RP_MAX:
            c = STASSUN_2019_G_TO_T_COEFFS
            tess_mag = magnitude + ((c.c3 * color + c.c2) * color + c.c1) * color + c.c0
            valid_lower, valid_upper = STASSUN_2019_EQ1_VALID_BP_RP
            relation = "stassun2019-eq1" if valid_lower < color < valid_upper else "stassun2019-eq1-tic-extrapolated"
            return tess_mag, relation
    return magnitude - STASSUN_2019_EQ2_G_MINUS_T, "stassun2019-eq2-no-valid-color"


def _tic_direct_tess_conditioning(tic_entry):
    """TIC v8 conditioning record when its TESS magnitude is an independent measurement."""
    if not isinstance(tic_entry, dict):
        return None
    flag = str(tic_entry.get("tess_flag") or "").strip().lower()
    tmag = _finite_float(tic_entry.get("tess_mag"))
    tmag_error = _finite_float(tic_entry.get("tess_mag_error"))
    if tmag is None or tmag_error is None or tmag_error <= 0 or flag in TIC_EQ2_TESS_FLAGS:
        return None
    return tmag, tmag_error, {
        "relation": "tic-v8-tess-magnitude",
        "photometry_source": "tic-v8-tess-magnitude",
        "tess_mag": tmag,
        "tess_mag_error": tmag_error,
    }


def _tic_tess_conditioning(tic_entry):
    """TIC v8 conditioning for a resolved star without a usable Gaia G.

    TIC v8 (Stassun et al. 2019, AJ 158, 138, Sect. 2.3.1) publishes both the
    Gaia DR2 G it used and a TESS magnitude. A "goffs"/"gaiaoffset" Tmag is
    Eq. (2)'s G - 0.430, so the measured G and its error are used with the
    relation-domain interval; a TIC row with an independently measured Tmag is
    conditioned on that magnitude instead. The TIC 0.6 mag error on a G-offset
    row is a scenario half-width, not a Gaussian sigma, and is never divided
    into the likelihood as one.
    """
    if not isinstance(tic_entry, dict):
        raise ValueError("no measured Gaia G and no TIC v8 row for this host")
    direct = _tic_direct_tess_conditioning(tic_entry)
    if direct is not None:
        return direct
    tmag = _finite_float(tic_entry.get("tess_mag"))
    tmag_error = _finite_float(tic_entry.get("tess_mag_error"))
    g = _finite_float(tic_entry.get("gaia_g_mag"))
    g_error = _finite_float(tic_entry.get("gaia_g_error"))
    measured_tess = tmag is not None and tmag_error is not None and tmag_error > 0
    if g is not None and g_error is not None and g_error > 0:
        return g - STASSUN_2019_EQ2_G_MINUS_T, g_error, {
            "relation": "stassun2019-eq2-no-valid-color",
            "photometry_source": "tic-v8-gaia-dr2-g",
            "g_mag": g,
            "g_error": g_error,
            "relation_scenario_half_width_mag": STASSUN_2019_EQ2_CONSERVATIVE_ERROR_MAG,
        }
    if measured_tess:
        return tmag, tmag_error, {
            "relation": "tic-v8-tess-magnitude",
            "photometry_source": "tic-v8-tess-magnitude",
            "tess_mag": tmag,
            "tess_mag_error": tmag_error,
        }
    raise ValueError("no measured Gaia G and no usable TIC v8 magnitude and error")


def _rp_tess_conditioning(row, rp):
    """Gaia DR3 G_RP conditioning when Gaia G is missing."""
    rp_error = _finite_float(row.get("phot_rp_mean_mag_error"))
    if rp_error is None or rp_error <= 0:
        raise ValueError("Gaia G_RP host conditioning needs a positive measured G_RP uncertainty")
    tmag, relation = tess_magnitude_from_gaia_photometry(None, None, rp)
    return tmag, rp_error, {
        "relation": relation,
        "photometry_source": "gaia-dr3",
        "rp_mag": rp,
        "rp_error": rp_error,
        "rp_tess_offset_mag": GAIA_RP_TESS_OFFSET_MAG,
        "relation_scenario_half_width_mag": GAIA_RP_TESS_SCENARIO_HALF_WIDTH_MAG,
        "relation_95_percent_interval_mag": list(GAIA_RP_TESS_OFFSET_95_PERCENT),
    }


def gaia_tess_conditioning(row, tic_entry=None):
    """Apparent TESS magnitude and 1σ measurement error [mag] from Gaia photometry.

    Stassun et al. (2019), AJ 158, 138, §2.3.1, Eqs. (1)–(2): inside the
    relation domain combine the 0.006 mag formal scatter with the paper's
    0.1 mag extrapolation allowance when applicable. For a colorless source the
    returned 1σ error is the measured G uncertainty only; Eq. (2)'s 0.6 mag is
    a conservative scenario half-width for all but the reddest M dwarfs
    (``relation_scenario_half_width_mag`` below), not a Gaussian sigma and not a
    substitute for the Eq. (1) colour-domain bound. When Gaia G is missing but
    G_RP is present, the empirical ``T = G_RP + 0.069`` relation is used and
    the returned 1σ error is the measured G_RP uncertainty; the measured 95%
    interval (0.042-0.171 mag) is retained as a scenario interval, not a
    Gaussian sigma.

    ``tic_entry`` is the retained TIC v8 row for the same star, used when
    the Gaia row has no measured G (or no positive G error): a resolved host
    whose archival backend omitted G still has the TIC G or TESS magnitude.
    A direct TIC v8 TESS magnitude takes precedence over the G_RP offset; when
    neither G nor G_RP is present, the TIC row is used and otherwise the call
    raises ``ValueError``.
    """
    g, bp, rp = (_finite_float(row.get(f"phot_{band}_mean_mag")) for band in ("g", "bp", "rp"))
    g_error = _finite_float(row.get("phot_g_mean_mag_error"))
    if g is not None and (g_error is None or g_error <= 0):
        if tic_entry is not None:
            return _tic_tess_conditioning(tic_entry)
        raise ValueError("Gaia host conditioning needs a measured G and positive G uncertainty")
    if g is None:
        if tic_entry is not None:
            direct = _tic_direct_tess_conditioning(tic_entry)
            if direct is not None:
                return direct
        rp_error = _finite_float(row.get("phot_rp_mean_mag_error"))
        if rp is not None and rp_error is not None and rp_error > 0:
            return _rp_tess_conditioning(row, rp)
        if tic_entry is not None:
            return _tic_tess_conditioning(tic_entry)
        if rp is None:
            raise ValueError(
                "Gaia host conditioning needs a measured G, or G_RP when G is missing, and a positive uncertainty")
        raise ValueError("Gaia G_RP host conditioning needs a positive measured G_RP uncertainty")
    tmag, relation = tess_magnitude_from_gaia_photometry(g, bp, rp)
    if tmag is None or g_error is None or g_error <= 0:
        raise ValueError("Gaia host conditioning needs a measured G and positive G uncertainty")
    inputs = {"relation": relation, "g_mag": g, "g_error": g_error, "photometry_source": "gaia-dr3"}
    if relation == "stassun2019-eq2-no-valid-color":
        inputs["relation_scenario_half_width_mag"] = STASSUN_2019_EQ2_CONSERVATIVE_ERROR_MAG
        return tmag, g_error, inputs
    bp_error, rp_error = (
        _finite_float(row.get(f"phot_{band}_mean_mag_error")) for band in ("bp", "rp")
    )
    if bp is None or rp is None or bp_error is None or bp_error <= 0 or rp_error is None or rp_error <= 0:
        raise ValueError("Gaia color host conditioning needs measured BP and RP uncertainties")
    color = bp - rp
    c = STASSUN_2019_G_TO_T_COEFFS
    slope = (3 * c.c3 * color + 2 * c.c2) * color + c.c1
    # The catalog does not provide inter-band covariances.
    measurement_error = math.hypot(g_error, slope * bp_error, slope * rp_error)
    scatter = math.hypot(0.006, 0.1) if relation == "stassun2019-eq1-tic-extrapolated" else 0.006
    inputs.update(bp_mag=bp, rp_mag=rp, bp_error=bp_error, rp_error=rp_error)
    return tmag, math.hypot(measurement_error, scatter), {**inputs, "relation_scatter_mag": scatter}


def _finite_float(value: object) -> float | None:
    """A finite magnitude from a number or numeric string, or ``None``."""
    if isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None
