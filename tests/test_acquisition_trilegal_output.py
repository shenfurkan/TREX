"""A TRILEGAL population is cached only when the loader can read every star."""

import pytest

from trex.acquisition.trilegal_errors import TRILEGAL_ENDPOINT, TrilegalUnavailableError
from trex.acquisition.trilegal_output import trilegal_output_to_csv

BODY = "TESS Mact logg logTe [M/H]\n12 1 4.4 3.76 -0.1\n#TRILEGAL normally terminated\n"


def test_population_keeps_cell_text_and_drops_only_the_footer():
    csv, count = trilegal_output_to_csv(BODY)
    assert count == 1 and csv == "TESS,Mact,logg,logTe,[M/H]\n12,1,4.4,3.76,-0.1\n"


def test_positioned_population_keeps_resolved_rows_out_of_anonymous_draws(tmp_path):
    import numpy as np

    from trex.evidence.mc_population import _draw_background_star
    from trex.populations.background import load_trilegal_population

    # The first star is across the RA wrap, only 0.72 arcsec from the Gaia
    # source. The second is 3.6 arcsec away, outside the shared 2 arcsec rule.
    body = ("TESS Mact logg logTe [M/H] ra dec\n"
            "12 1 4.4 3.76 -0.1 359.9998 0\n"
            "13 0.8 4.5 3.70 -0.2 0.001 0\n#TRILEGAL normally terminated\n")
    path = tmp_path / "trilegal_cache.csv"

    def draw(table):
        _, log_prior, masses, _, _ = _draw_background_star(
            np.random.default_rng(1729), 4096, table, 0.1, 11.0, None, None, 1.0)
        return log_prior, int(np.count_nonzero(masses == 1.0))

    path.write_text(trilegal_output_to_csv(body)[0])
    unmatched = load_trilegal_population(path, 11.0)
    # A position-free cache keeps the G21 treatment: every simulated star is a
    # possible unresolved host, exactly as an all-unresolved declaration.
    absent_prior, absent = draw(unmatched)
    unmatched["unresolved_mask"] = np.ones(2, dtype=bool)
    before_prior, before = draw(unmatched)
    np.testing.assert_array_equal(absent_prior, before_prior)
    assert absent == before, (absent, before)
    print(f"Resolved row draws before matching: {before}/4096")

    matched, count = trilegal_output_to_csv(body, resolved_sources=[("gaia-neighbor", 0.0, 0.0)])
    path.write_text(matched)
    table = load_trilegal_population(path, 11.0)
    after_prior, after = draw(table)
    print(f"Resolved row draws after matching: {after}/4096")
    assert count == 2, count
    assert before > 0 and after == 0, (before, after)
    np.testing.assert_array_equal(table["resolved_match"], [True, False])
    np.testing.assert_array_equal(table["mass_solar"], [1.0, 0.8])
    np.testing.assert_allclose(after_prior - before_prior, -np.log(2.0), rtol=1e-13, atol=0)


def test_coordinate_matching_refuses_a_positionless_web_response():
    with pytest.raises(TrilegalUnavailableError, match="requires per-star ICRS ra and dec"):
        trilegal_output_to_csv(BODY, resolved_sources=[("gaia-neighbor", 0.0, 0.0)])


@pytest.mark.parametrize("body, message", [
    (BODY.split("#")[0], "termination"),
    (BODY.replace("12 1", "nan 1"), "non-finite"),
    (BODY.replace(" [M/H]", "").replace(" -0.1", ""), r"\[M/H\]"),
    (BODY.replace("-0.1", "x"), r"non-numeric \[M/H\]"),
    (BODY + "#TRILEGAL normally terminated\n", "repeats"),
    (BODY.replace("3.76", "3.76,1"), "comma"),
    ("TESS Mact logg logTe [M/H]\n#TRILEGAL normally terminated\n", "no simulated stars"),
])
def test_population_refuses_what_the_loader_could_not_read(body, message):
    with pytest.raises(TrilegalUnavailableError, match=message):
        trilegal_output_to_csv(body)


def test_refusal_without_transport_failure_names_its_own_provider():
    default = TrilegalUnavailableError("busy", retryable=True).to_manifest()
    assert default["endpoint"] == TRILEGAL_ENDPOINT and default["retryable"] is True
    dust = TrilegalUnavailableError("no map", endpoint="https://irsa.ipac.caltech.edu", category="provider")
    record = dust.to_manifest()
    assert record["endpoint"] == "https://irsa.ipac.caltech.edu" and record["retryable"] is False
    assert record["exception_class"] == "TrilegalUnavailableError" and record["diagnostic_chain"] == ["no map"]
