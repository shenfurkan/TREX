"""Gaia's radial-velocity scatter as evidence for or against a star orbiting the target.

Gaia publishes no single velocities, but its combined error, visit count and
goodness of fit give the scatter between visits and the noise of one visit
(Katz et al. 2023, A&A 674, A5, DOI 10.1051/0004-6361/202244220). A stellar
companion on the transit's period moves the target by several km/s; a planet
does not. The visits' phases are unknown, so they are averaged over.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional

import numpy as np
from scipy.special import logsumexp
from scipy.stats import chi2, ncx2

from trex.foundation.constants import G, Msun

# Katz et al. (2023) add this calibration floor [km/s] to the published median-velocity error.
_ERROR_FLOOR_KM_S = 0.113
# The domain in which Katz et al. (2023) state the variability indices can be used.
_MINIMUM_VISITS = 10
_TEMPLATE_TEFF_K = (3900.0, 8000.0)
_FAINTEST_GRVS_MAG = 12.0
# Quantiles of the extra scatter of 1,086 transiting-planet hosts inside that domain (NASA Exoplanet Archive
# hosts, Gaia DR3), in units of one visit's noise: activity, rotation and wide companions scatter a
# planet's star too. In these units the distribution does not depend on brightness.
_HOST_SHARES = (0.0, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 1.0)
_HOST_EXTRA_SCATTER = (0.0, 0.0, 0.21, 0.38, 0.54, 0.67, 0.91, 1.17, 1.89, 2.5, 4.96, 16.09)
_NODES = 80
_PHASE_DRAWS = 200_000
_AMPLITUDES_KM_S = np.concatenate(([0.0], np.geomspace(0.05, 500.0, 100)))
_CM_PER_KM = 1.0e5
_SECONDS_PER_DAY = 86400.0

GAIA_VELOCITY_FIELDS = ("rv_nb_transits", "radial_velocity_error_km_s", "rv_renormalised_gof",
                        "rv_template_teff_k", "grvs_mag")


class VelocityScatter:
    """ln L(reflex amplitude K) - ln L(no companion) for one target's Gaia DR3 velocities."""

    def __init__(self, visits: int, scatter_km_s: float, noise_km_s: float) -> None:
        self.visits, self.scatter_km_s, self.noise_km_s = int(visits), float(scatter_km_s), float(noise_km_s)
        # Large extra scatter and visits that happen to share a phase decide the far tails, so nodes crowd there.
        steps = (np.arange(_NODES) + 0.5) / _NODES
        log_share = np.log(2.0 * steps / _NODES)
        variance = self.noise_km_s**2 * (1.0 + np.interp(1.0 - steps**2, _HOST_SHARES, _HOST_EXTRA_SCATTER)**2)
        phases = 2.0 * np.pi * np.random.default_rng(0).random((_PHASE_DRAWS, self.visits), dtype=np.float32)
        spread = np.quantile(np.var(np.sin(phases), axis=1), steps**2)[:, None] * self.visits
        freedom = self.visits - 1
        statistic = freedom * self.scatter_km_s**2 / variance
        log_density = log_share - np.log(variance)
        quiet = logsumexp(chi2.logpdf(statistic, freedom) + log_density)
        moving = ncx2.logpdf(statistic, freedom, _AMPLITUDES_KM_S[1:, None, None]**2 * spread / variance)
        self._ratios = np.append(0.0, logsumexp(
            np.nan_to_num(moving, nan=-np.inf) + log_density + log_share[:, None], axis=(1, 2)) - quiet)

    @classmethod
    def from_gaia(cls, row: Optional[Mapping[str, Any]]) -> tuple[Optional["VelocityScatter"], Optional[str]]:
        """The scatter of one retained Gaia row, or the reason why it cannot be used."""
        values = {name: (row or {}).get(name) for name in GAIA_VELOCITY_FIELDS}
        if any(value is None or not math.isfinite(value) for value in values.values()):
            return None, "Gaia DR3 gives no combined radial velocity for this star"
        visits, error, fit, teff, magnitude = values.values()
        if visits < _MINIMUM_VISITS:
            return None, f"Gaia saw the star's velocity {visits:.0f} times, fewer than {_MINIMUM_VISITS}"
        if not _TEMPLATE_TEFF_K[0] <= teff <= _TEMPLATE_TEFF_K[1]:
            return None, f"Gaia's velocity scatter is not calibrated at {teff:.0f} K"
        if magnitude > _FAINTEST_GRVS_MAG:
            return None, f"Gaia's velocity scatter is not calibrated at G_RVS {magnitude:.1f}"
        freedom = visits - 1
        # Katz et al. (2023) Eq. 1 inverted, and the cube-root normalization behind the published goodness of fit.
        squared = (error**2 - _ERROR_FLOOR_KM_S**2) * 2.0 * visits / math.pi
        reduced = (1.0 - 2.0 / (9.0 * freedom) + fit * math.sqrt(2.0 / (9.0 * freedom)))**3
        if squared <= 0.0 or reduced <= 0.0:
            return None, "Gaia's velocity error is at its calibration floor"
        return cls(int(visits), math.sqrt(squared), math.sqrt(squared / reduced)), None

    def log_likelihood_ratio(self, amplitude_km_s):
        """Dimensionless ln-likelihood ratio at reflex amplitudes [km/s]."""
        return np.interp(np.asarray(amplitude_km_s, dtype=float), _AMPLITUDES_KM_S, self._ratios)

    def log_evidence_weight(self, log_weights, host_mass, companion_mass, period_days, light_ratio, companion_share):
        """ln of the mean likelihood ratio over one scenario's weighted draws of a star orbiting the target, and its error.

        Masses are solar; ``light_ratio`` is the eclipsing star's light over the target's, which pulls the blended
        lines the other way, and ``companion_share`` the light share of an unresolved third star, which does not move.
        """
        log_weights = np.asarray(log_weights, dtype=float)
        used = np.isfinite(log_weights)
        if not used.any():
            return 0.0, 0.0
        host, companion, light, share = (np.broadcast_to(value, used.shape)[used] for value in (
            host_mass, companion_mass, light_ratio, companion_share))
        speed = (2.0 * np.pi * G * Msun * (host + companion) / (period_days * _SECONDS_PER_DAY))**(1.0 / 3.0) / _CM_PER_KM
        amplitude = speed * np.abs(companion - light * host) / (host + companion) / (1.0 + light) * (1.0 - share)
        weights = log_weights[used] - logsumexp(log_weights[used])
        ratios = self.log_likelihood_ratio(amplitude)
        mean = logsumexp(weights + ratios)
        # Delta-method error of a self-normalized weighted mean: few effective draws carry these weights.
        error = math.sqrt(float(np.sum((np.exp(weights) * np.expm1(ratios - mean))**2)))
        return float(mean), error

    def record(self) -> dict:
        return {"status": "available", "visits": self.visits, "scatter_km_s": self.scatter_km_s,
                "noise_km_s": self.noise_km_s, "source": "Gaia DR3"}
