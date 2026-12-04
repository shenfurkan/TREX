"""Standalone acquisition of an original, source-associated LAMOST measurement."""

import json
from urllib.parse import urlencode

import pytest
from astropy.io.votable import from_table, writeto
from astropy.io.votable.tree import Info
from astropy.table import MaskedColumn, Table

from trex.acquisition.metallicity import acquire_metallicity
from trex.acquisition.transport import AcquisitionError, AcquisitionTransport, NetworkPolicy

TARGET = {"source_id": "991", "ra_deg": 81.0, "dec_deg": 21.0, "reference_epoch_jyear": 2016.0,
          "pmra_mas_per_year": 0.0, "pmdec_mas_per_year": 0.0}


def _response(path, *, ra=81.0, mask_error=False):
    table = Table(rows=[{
        "ObsID": 271, "RA1deg": ra, "DE1deg": 21.0, "FiberType": "Obj",
        "n_offset": 0, "snrg": 30.0, "snri": 20.0, "[Fe/H]": -0.31,
    }])
    table["e_[Fe/H]"] = MaskedColumn([0.04], mask=[mask_error])
    document = from_table(table)
    document.get_first_table().name = "V/153/stellar4"
    url = "https://vizier.cds.unistra.fr/viz-bin/votable?" + urlencode({
        "-source": "V/153/stellar4", "-c": "81 21", "-c.rs": "5", "-out.max": "unlimited",
    })
    document.infos.extend([Info(name="request", value=url), Info(name="request_date", value="2026-02-01T00:00:00")])
    writeto(document, str(path))
    return path


def test_original_response_resolves_target_offline(tmp_path):
    response = _response(tmp_path / "original.vot")
    transport = AcquisitionTransport(NetworkPolicy(allow_network=False))
    output = tmp_path / "out"
    record = acquire_metallicity(output, tmp_path / "cache", transport, ["991"],
                                 target=TARGET, lamost_response=response)
    provenance = record["sources"]["991"]["provenance"]
    assert (provenance["source"], provenance["quantity"], provenance["obs_id"]) == (
        "lamost-dr4", "[Fe/H]", 271), provenance
    assert (provenance["value_dex"], provenance["uncertainty_dex"]) == (-0.31, 0.04), provenance
    assert (output / provenance["binding"]["response"]).read_bytes() == response.read_bytes(), provenance


def test_supplied_abundance_bypasses_live_and_retained_target_lookup(tmp_path):
    supplied = {"source": "caller-supplied", "quantity": "[Fe/H]", "value_dex": 0.11,
                "uncertainty_dex": 0.07, "citation": "Synthetic observation"}
    output = tmp_path / "out"
    transport = AcquisitionTransport(NetworkPolicy(allow_network=False))
    record = acquire_metallicity(output, tmp_path / "cache", transport, ["991"], target=TARGET,
                                 target_metallicity=supplied, lamost_response=tmp_path / "absent.vot")
    assert record["sources"]["991"] == {"status": "measured", "provenance": supplied}, record
    assert "lamost" not in record, record


@pytest.mark.parametrize(("ra", "mask_error", "near_neighbor", "reason", "status"), [
    (81.001, False, False, "no LAMOST DR4 row", "no-association"),
    (81.0, True, False, "positive reported uncertainty", "rejected"),
    (81.0, False, True, "ambiguous with a Gaia neighbour", "rejected"),
])
def test_retained_evidence_cannot_admit_wrong_ambiguous_or_unmeasured_source(
    tmp_path, ra, mask_error, near_neighbor, reason, status,
):
    response = _response(tmp_path / "original.vot", ra=ra, mask_error=mask_error)
    neighbors = [{**TARGET, "source_id": "992", "dec_deg": 21.0 + 1 / 3600}] if near_neighbor else []
    output = tmp_path / "out"
    transport = AcquisitionTransport(NetworkPolicy(allow_network=False))
    with pytest.raises(AcquisitionError, match=reason):
        acquire_metallicity(output, tmp_path / "cache", transport, ["991"], target=TARGET,
                            neighbors=neighbors, lamost_response=response)
    records = [json.loads(path.read_text()) for path in output.glob("lamost_dr4_*.json")]
    assert len(records) == 1 and records[0]["status"] == status, records
    assert "provenance" not in records[0], records


def test_provider_refusal_records_unavailability_instead_of_no_association(tmp_path):
    from trex.acquisition.lamost_dr4 import acquire_lamost_dr4

    transport = AcquisitionTransport(NetworkPolicy(allow_network=False))
    record, failure = acquire_lamost_dr4(tmp_path, transport, TARGET, [])
    assert record["status"] == "unavailable" and "disabled by policy" in record["reason"], record
    assert failure is None and "response" not in record, record
    assert json.loads((tmp_path / record["record_path"]).read_text()) == record, record
