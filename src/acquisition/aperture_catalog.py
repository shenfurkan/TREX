"""Catalogue light in an aperture: TESS magnitudes and Gaussian PSF shares."""

import math
from fractions import Fraction

import numpy as np

from trex.acquisition.photometry import STASSUN_2019_EQ1_DOMAIN_MAX_G_MINUS_T, STASSUN_2019_EQ2_G_MINUS_T
from trex.acquisition.tpf import ApertureSceneError


class MissingCatalogPhotometry(ApertureSceneError):
    """The catalogue lacks a required measured flux, not a failed calculation."""


CATALOG_METHOD_ID = "giacalone2021-gaussian-psf-catalog-flux-ratio-v1"
CATALOG_METHOD_REFERENCE = "10.3847/1538-3881/abc6af"
# Giacalone et al. (2021), Sec. 2.1: "we adopt a standard deviation of 0.75
# pixels for all stars, regardless of CCD location".
GIACALONE_2021_PSF_SIGMA_PIXELS = Fraction(3, 4)
# Stassun et al. (2019), TIC v8 Gaia-to-TESS magnitude relation.
TESS_MAGNITUDE_RELATION_REFERENCE = "10.3847/1538-3881/ab3467"


def gaussian_psf_aperture_throughput(aperture_mask, x_pixel, y_pixel, sigma_pixels):
    """Return the fraction of a unit-flux circular Gaussian PSF inside the aperture.

    Pixel ``(row j, column i)`` spans ``[i - 1/2, i + 1/2] x [j - 1/2, j + 1/2]``
    in the zero-based astropy convention, so the integral of the separable
    Gaussian over each pixel is a product of two error-function differences.
    """
    from scipy.special import erf

    sigma = float(sigma_pixels)
    if not math.isfinite(sigma) or sigma <= 0.0:
        raise ApertureSceneError("Gaussian PSF width must be positive and finite")
    if not math.isfinite(float(x_pixel)) or not math.isfinite(float(y_pixel)):
        raise ApertureSceneError("Gaussian PSF centre must be finite")
    rows, columns = np.nonzero(np.asarray(aperture_mask, dtype=bool))
    half = float(Fraction(1, 2))
    scale = sigma * math.sqrt(2.0)
    along_x = half * (erf((columns + half - x_pixel) / scale) - erf((columns - half - x_pixel) / scale))
    along_y = half * (erf((rows + half - y_pixel) / scale) - erf((rows - half - y_pixel) / scale))
    return float(math.fsum((along_x * along_y).tolist()))


def catalog_tess_magnitudes(sources):
    """Return each source's (TESS magnitude, Stassun et al. relation).

    The first source is the target: its TESS magnitude sets every relative flux
    and must be measured. A source without a finite G magnitude uses the
    measured G_RP offset when G_RP is present; a source with neither magnitude
    is refused, named, because no retained epoch-matched observation bounds its
    TESS flux.
    """
    from .photometry import tess_magnitude_from_gaia_photometry

    magnitudes, unavailable = [], []
    for index, row in enumerate(sources):
        source_id = str(row.get("source_id") or "unknown-source")
        magnitude, relation = tess_magnitude_from_gaia_photometry(
            row.get("phot_g_mean_mag"), row.get("phot_bp_mean_mag"), row.get("phot_rp_mean_mag"))
        if magnitude is not None and relation is not None and math.isfinite(float(magnitude)):
            magnitudes.append((float(magnitude), relation))
            continue
        if index == 0:
            unavailable.append("{0} (target lacks measured G and G_RP magnitudes)".format(source_id))
        else:
            unavailable.append(
                "{0} (no measured G or G_RP magnitude and no epoch-matched TESS-band flux ceiling)".format(source_id))
    if unavailable:
        raise MissingCatalogPhotometry(
            "archival Gaia source(s) {0} have neither a measured G nor G_RP magnitude in the retained Gaia DR3 "
            "rows. Gaia omits a mean G magnitude for sources with fewer than 10 valid G transits and after the "
            "poor-SSC photometric filter (Gaia Collaboration et al. 2021, A&A 649, A1, Sec. 7.1.2; Riello et al. "
            "2021, A&A 649, A3, Sec. 8.2; Gaia EDR3/DR3 known issues); a measured G_RP is used when present, but "
            "these sources have neither magnitude. A Gaia DR2 catalogue G from the TIC is a measurement at the "
            "2014-2016 epoch, not an upper bound on the source's TESS-epoch flux: a variable source can brighten "
            "by more than the 0.1 mag DR2-to-DR3 G-band scatter, and no retained TESS-band measurement or "
            "background model bounds that flux. The catalog flux-ratio scene cannot model these sources".format(
                ", ".join(unavailable)))
    return magnitudes


# Flux ratio between the brightest Eq. (1) colour-domain T and Eq. (2)'s solar-colour T (3.19x).
EQ2_BRIGHT_END_FLUX_FACTOR = 10.0 ** (0.4 * (STASSUN_2019_EQ1_DOMAIN_MAX_G_MINUS_T - STASSUN_2019_EQ2_G_MINUS_T))


def colourless_aperture_upper_fraction(aperture_flux, total=1.0):
    """Bright-end share holding other aperture fluxes fixed, not a credibility limit."""
    bright = aperture_flux * EQ2_BRIGHT_END_FLUX_FACTOR
    return bright / (total - aperture_flux + bright)


def catalog_source_contributions(aperture, positions, magnitudes, relative_fluxes, sector):
    """Giacalone et al. (2021) Sec. 2.1 flux shares: catalog flux times Gaussian-PSF aperture throughput.

    Returns ``(contributions, total)``; ``relative_fluxes`` are linear TESS
    fluxes relative to the target, ``total`` their summed aperture flux.
    A non-target source placed by Stassun Eq. (2) (no valid colour) also carries
    ``aperture_flux_fraction_upper_95``: its fraction at the brightest T that Eq. (1)
    assigns in TICv8's colour domain. That is a domain bound, not a 95% statistical
    limit; the key is the one host scenarios read for a source's upper fraction.
    """
    sigma = float(GIACALONE_2021_PSF_SIGMA_PIXELS)
    throughputs = [gaussian_psf_aperture_throughput(aperture, source["x_pixel"], source["y_pixel"], sigma)
                   for source in positions]
    aperture_fluxes = [flux * throughput for flux, throughput in zip(relative_fluxes, throughputs)]
    total = math.fsum(aperture_fluxes)
    if not math.isfinite(total) or total <= 0.0:
        raise ApertureSceneError("no modeled catalog source flux falls inside the sector {0} SPOC aperture".format(sector))
    contributions = []
    for source, (magnitude, relation), flux, throughput, aperture_flux in zip(
            positions, magnitudes, relative_fluxes, throughputs, aperture_fluxes):
        contributions.append({
            "source_id": source["source_id"], "is_target": bool(source["is_target"]),
            "x_pixel": float(source["x_pixel"]), "y_pixel": float(source["y_pixel"]),
            "tess_mag": magnitude, "tess_mag_relation": relation, "relative_total_flux": flux,
            "aperture_throughput": throughput, "relative_aperture_flux": aperture_flux,
            "aperture_flux_fraction": aperture_flux / total,
        })
        if relation == "stassun2019-eq2-no-valid-color" and not source["is_target"]:
            contributions[-1]["aperture_flux_fraction_upper_95"] = colourless_aperture_upper_fraction(
                aperture_flux, total)
    return contributions, total
