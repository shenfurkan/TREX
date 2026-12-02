"""Roche-bounded binary eccentricity on every EB slot: CPU vs native float64.

Moe & Di Stefano (2017), ApJS 230, 15, Eq. 3 (retained TeX
``binstat_ApJv3.tex:150-152``) bounds the detached binary prior at
``e_max(P) = 1 - (P / 2 d)**(-2/3)``.  The scalar nested transform and every
native EB twin must draw the same eccentricity and report the same likelihood
for the same unit point, with no draw above the bound.

All observations are analytic target-neutral fixture photometry at reduced
size (two eight-point eclipse windows, one exposure sample); this is a
numerical software comparison, not an evidence calibration or a candidate
claim.
"""

import os

import numpy as np
import pytest

from trex.accelerators import _jax_models as models
from trex.evidence.nested_evidence import (
    _EclipsingPairIntegrand,
    background_star_population,
    bound_companion_population,
)
from tests.fixtures.synthetic_observations import (
    synthetic_trex_background_integrand_population,
    synthetic_trex_eb_integrand_case,
)

# Physical period each slot models; EBx2P slots observe half of it.
PERIOD_DAYS = 3.0
DRAWS = 1000
SEED = 20261130
# (label, population kind, hosted, use_2xP): the EB/PEB/SEB/DEB/BEB families.
SLOTS = (
    ("EB", "fixed", False, False),
    ("EBx2P", "fixed", False, True),
    ("PEB", "bound", False, False),
    ("PEBx2P", "bound", False, True),
    ("SEB", "bound", True, False),
    ("SEBx2P", "bound", True, True),
    ("DEB", "background", False, False),
    ("DEBx2P", "background", False, True),
    ("BEB", "background", True, False),
    ("BEBx2P", "background", True, True),
)
_GPU_REQUIRED = pytest.mark.skipif(
    os.environ.get("EXONYM_REQUIRE_GPU") != "1",
    reason="physical GPU acceptance requires an approved GPU host")
DEVICES = ("cpu", pytest.param("gpu:0", marks=_GPU_REQUIRED),
           pytest.param("gpu:1", marks=_GPU_REQUIRED))


def _trimmed_scene():
    """The synthetic EB scene cut to eight points in each eclipse window."""
    scene = synthetic_trex_eb_integrand_case(PERIOD_DAYS)
    half = scene["time"].size // 2
    keep = np.r_[0:8, half:half + 8]
    scene["time"], scene["flux"] = scene["time"][keep], scene["flux"][keep]
    sigma = scene["sigma"]
    scene["sigma"] = sigma[keep] if np.ndim(sigma) else sigma
    return scene


def _population(kind):
    if kind == "fixed":
        return None
    if kind == "bound":
        return bound_companion_population(1.0, 1.0, 50.0, resolution_limit_arcsec=1.0)
    return background_star_population(
        synthetic_trex_background_integrand_population(), simulated_area_sq_deg=1.0,
        target_tess_mag=10.0, resolution_limit_arcsec=1.0,
    )


@pytest.mark.parametrize("label,kind,hosted,use_2xP", SLOTS, ids=[slot[0] for slot in SLOTS])
@pytest.mark.parametrize("execution_device", DEVICES)
def test_roche_eccentricity_and_likelihood_agree_cpu_jax(
    label, kind, hosted, use_2xP, execution_device,
):
    population = _population(kind)
    scalar = _EclipsingPairIntegrand(
        **_trimmed_scene(), host_mass=1.0, host_radius=1.0, bin_integration_days=0.0,
        nsamples=1, population=population,
        n_dimensions=4 if population is None else 4 + population.n_dimensions,
        hosted=hosted, target_feh=0.0, use_2xP=use_2xP,
    )
    platform, _, index = execution_device.partition(":")
    device = models.jax.devices(platform)[int(index or 0)]
    native = scalar.jax_unit_integrand(device=device)
    points = np.random.default_rng(SEED).uniform(size=(DRAWS, scalar.n_dimensions))
    limit = 1.0 - (PERIOD_DAYS / 2.0) ** (-2.0 / 3.0)
    assert scalar.eccentricity_limit == pytest.approx(limit, rel=1e-15)
    cpu = np.asarray([scalar.prior_transform(point) for point in points])
    native_values = np.asarray(models.jax.jit(models.jax.vmap(native.prior_transform))(
        models.jax.device_put(points, device)))
    assert cpu.dtype == native_values.dtype == np.float64
    above = np.count_nonzero(cpu[:, 1] > limit) + np.count_nonzero(native_values[:, 1] > limit)
    print(f"{label} on {execution_device}: e_max={limit:.12g}; max CPU/JAX e="
          f"{cpu[:, 1].max():.12g}/{native_values[:, 1].max():.12g}; above={above}/{2 * DRAWS}")
    assert above == 0, f"{above} of {2 * DRAWS} draws above Eq. 3 bound {limit} on {label}"
    np.testing.assert_allclose(native_values, cpu, rtol=1e-12, atol=1e-14)

    expected = np.asarray([scalar.log_likelihood(value) for value in cpu])
    result = models.jax.jit(models.jax.vmap(native.evaluate))(models.jax.device_put(points, device))
    assert result.log_integrand.devices() == {device}
    assert result.log_integrand.dtype == np.float64
    assert np.asarray(result.numerically_valid).all()
    np.testing.assert_array_equal(np.isneginf(result.log_integrand), np.isneginf(expected))
    finite = np.isfinite(expected)
    # EBx2P's q >= 0.95 branch plus the transit band leaves a few percent supported.
    assert np.count_nonzero(finite) > 32, f"{label} exercised too few supported draws"
    np.testing.assert_allclose(np.asarray(result.log_integrand)[finite], expected[finite],
                               rtol=1e-4, atol=1e-10)
