"""Compare both implementations with independent TRICERATOPS 1.0.20 / PyTransit 2.2 curves.

Giacalone et al. (2021), DOI 10.3847/1538-3881/abc6af. The reference contains
the geometry, exposure grid and fluxes for the two possible host assignments.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from trex.accelerators import _jax_models as models
from trex.foundation.physical_constants import PARTS_PER_MILLION
from trex.models.likelihoods import simulate_EB, simulate_TP


@pytest.fixture(scope="module")
def reference():
    path = Path(__file__).parents[2] / "fixtures" / "triceratops_forward_model_reference.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("family,ratio,companion_host", [
    ("TP", 0.0, False),
    *((family, ratio, host) for family in ("TP", "EB")
      for ratio in (0.05, 0.30, 0.70, 0.95) for host in (False, True)),
])
def test_diluted_light_curve_matches_triceratops(reference, family, ratio, companion_host):
    case, = (row for row in reference["cases"][family]
             if row["companion_fluxratio"] == ratio and row["companion_is_host"] is companion_host)
    inputs = reference["inputs"]
    star = inputs["system"]
    time = np.asarray(inputs["time_days"])
    orbit = (star["period_days"], star["inc_deg"], inputs["a_cm"], star["R_s"],
             star["u1"], star["u2"], inputs["exptime_days"])
    options = dict(ecc=star["ecc"], argp_deg=star["argp_deg"], nsamples=star["nsamples"],
                   companion_fluxratio=ratio, companion_is_host=companion_host)
    if family == "TP":
        args = (star["rp_earth"], *orbit)
        cpu = simulate_TP(time, *args, **options)
        accelerated = models._simulate_tp_jax(models.jnp.asarray(time), *args, **options)
        limit_ppm = 0.1
    else:
        binary = inputs["eclipsing_binary"]
        args = (binary["r_eb_solar"], binary["eb_fluxratio"], *orbit)
        options.update(u1_EB=star["u1"], u2_EB=star["u2"])
        cpu, _ = simulate_EB(time, *args, **options)
        accelerated = models._simulate_eb_jax(models.jnp.asarray(time), *args, **options)
        limit_ppm = 1.0
    for backend, flux in (("CPU", cpu), ("JAX", accelerated)):
        assert np.shape(flux) == time.shape == np.shape(case["flux"])
        error_ppm = np.max(np.abs(np.asarray(flux) - case["flux"])) * PARTS_PER_MILLION
        assert error_ppm < limit_ppm, (backend, error_ppm)
