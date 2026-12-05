"""Gaia table identity has one owner; DR4 is refused, never silently remapped."""

from urllib.parse import parse_qs, urlsplit

import pytest

from trex.acquisition.gaia_crossmatch import query_gaia_neighborhood
from trex.acquisition.gaia_release import DR4_REFUSAL_REASON, GAIA_RELEASE, gaia_table
from trex.acquisition.gaia_sources import GAIA_DR3_SOURCE_TABLE, fetch_gaia_sources
from trex.acquisition.gspspec import GSP_SPEC_TABLE, fetch_gspspec
from trex.acquisition.neighbor_tables import (
    GAIA_DR3_AP_TABLE,
    SHBOOST_TABLE,
    STARHORSE_EDR3_TABLE,
    fetch_neighbor_table,
)

_DR3_TABLES = {
    "source": "gaiadr3.gaia_source",
    "astrophysical_parameters": "gaiadr3.astrophysical_parameters",
    "dr2_neighbourhood": "gaiadr3.dr2_neighbourhood",
    "shboost": "gaiadr3_contrib.shboost2024",
    "starhorse": "gaiaedr3_contrib.starhorse_1_1",
}


class _Service:
    """Record every ADQL GET URL; answer nothing so only the query is exercised."""

    ESA_GAIA_TAP_URL = "https://esa.example/tap"
    AIP_GAIA_TAP_URL = "https://aip.example/tap"

    def __init__(self):
        self.urls = []
        self.transport_failures = []

    def _http_get_bytes(self, url, media_type):
        self.urls.append(url)
        return None

    def queries(self):
        parameters = [parse_qs(urlsplit(url).query) for url in self.urls]
        return [query["QUERY"][0] for query in parameters if "QUERY" in query]


def test_roles_resolve_to_the_reviewed_dr3_tables():
    assert GAIA_RELEASE == "dr3"
    for role, table in _DR3_TABLES.items():
        assert gaia_table(role) == table, (role, gaia_table(role))
    assert (GAIA_DR3_SOURCE_TABLE, GSP_SPEC_TABLE, GAIA_DR3_AP_TABLE) == (
        _DR3_TABLES["source"],
        _DR3_TABLES["astrophysical_parameters"],
        _DR3_TABLES["astrophysical_parameters"],
    )
    assert (SHBOOST_TABLE, STARHORSE_EDR3_TABLE) == (
        _DR3_TABLES["shboost"], _DR3_TABLES["starhorse"],
    )


def test_dr4_is_refused_with_its_recorded_reason():
    with pytest.raises(ValueError) as refused:
        gaia_table("source", release="dr4")
    message = str(refused.value)
    assert "DR4" in message and "parallax zero-point" in message and "RUWE" in message, message
    assert message == DR4_REFUSAL_REASON
    with pytest.raises(ValueError, match="unknown Gaia release"):
        gaia_table("source", release="dr5")
    with pytest.raises(ValueError, match="unknown Gaia table role"):
        gaia_table("nonexistent")


def test_real_query_builders_keep_the_same_dr3_adql(tmp_path):
    from trex.acquisition.transport import AcquisitionError

    source_service = _Service()
    with pytest.raises(AcquisitionError):
        fetch_gaia_sources(1.0, 2.0, 60.0, tmp_path / "cone", source_service)
    assert source_service.queries(), source_service.urls
    assert f"FROM {_DR3_TABLES['source']} AS gs WHERE 1=CONTAINS(" in source_service.queries()[0]

    spec_service = _Service()
    record, rows, failure = fetch_gspspec(tmp_path / "spec", spec_service, ["123"])
    assert rows is None and record["table"] == _DR3_TABLES["astrophysical_parameters"]
    assert spec_service.queries()[0].startswith(
        f"SELECT source_id, teff_gspspec, teff_gspspec_lower, teff_gspspec_upper, "
        f"logg_gspspec, logg_gspspec_lower, logg_gspspec_upper, mh_gspspec, "
        f"mh_gspspec_lower, mh_gspspec_upper, flags_gspspec "
        f"FROM {_DR3_TABLES['astrophysical_parameters']} WHERE source_id IN (123)"
    ), spec_service.queries()[0]

    neighbourhood_service = _Service()
    record, rows, failure = query_gaia_neighborhood(
        tmp_path / "neighbourhood", neighbourhood_service, "dr3_source_id", ["123"], "rid",
    )
    assert rows is None and record["table"] == _DR3_TABLES["dr2_neighbourhood"]
    assert f"FROM {_DR3_TABLES['dr2_neighbourhood']} WHERE dr3_source_id IN (123)" in (
        neighbourhood_service.queries()[0]
    )

    def neighbor_query(table):
        service = _Service()
        record, rows, failure = fetch_neighbor_table(
            tmp_path / table.replace(".", "_"), service, table=table,
            columns=("source_id", "value"), source_ids=["123"],
            response_name="response.xml", backends=[("esa", service.ESA_GAIA_TAP_URL)],
        )
        assert rows is None and failure is None, record
        return record["query"]

    assert neighbor_query(_DR3_TABLES["astrophysical_parameters"]) == (
        f"SELECT source_id, value FROM {_DR3_TABLES['astrophysical_parameters']} "
        "WHERE source_id IN (123)"
    )
    assert neighbor_query(_DR3_TABLES["shboost"]) == (
        f"SELECT source_id,value FROM {_DR3_TABLES['shboost']} WHERE source_id=123"
    )
    assert neighbor_query(_DR3_TABLES["starhorse"]) == (
        f"SELECT source_id, value FROM {_DR3_TABLES['starhorse']} WHERE source_id IN (123)"
    )
