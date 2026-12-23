"""The Gaia release owner for TREX's archive table identities.

One explicit release selects every physical Gaia table used by acquisition.
DR3 is the default release. DR4 is admitted only for the RVS association and
FLAME-Spec mass and radius roles that require a unique epoch-consistent DR3-DR4 match;
other DR4 tables are refused rather than silently mapping a DR4 row onto a
DR3-calibrated pipeline.
"""

GAIA_RELEASE = "dr3"

# The DR3 parallax zero-point and RUWE calibrations adopted here were derived on
# DR3; applying them to DR4 rows would misstate the astrometric uncertainty
# while the tables themselves changed identity.
DR4_REFUSAL_REASON = (
    "Gaia DR4 is not enabled: the DR3 parallax zero-point and RUWE calibrations "
    "adopted by this pipeline do not apply to DR4; enabling it needs a "
    "release-specific calibration and data-model review"
)

_DR3_TABLES = {
    "source": "gaiadr3.gaia_source",
    "astrophysical_parameters": "gaiadr3.astrophysical_parameters",
    "dr2_neighbourhood": "gaiadr3.dr2_neighbourhood",
    "shboost": "gaiadr3_contrib.shboost2024",
    "starhorse": "gaiaedr3_contrib.starhorse_1_1",
}
# Gaia DR4 documentation 1.0, Sections 25.4.6 (ap_rvs) and 25.7: only the RVS
# association and FLAME-Spec mass and radius inputs are admitted, gated by the unique
# epoch-consistent dr3_neighbourhood counterpart.
_DR4_TABLES = {
    "dr3_neighbourhood": "gaiadr4.dr3_neighbourhood",
    "ap_rvs": "gaiadr4.ap_rvs",
}


def gaia_table(role: str, *, release: str = GAIA_RELEASE) -> str:
    """Return the physical ADQL table for one logical Gaia role.

    Args:
        role: Logical table role: ``source``, ``astrophysical_parameters``,
            ``dr2_neighbourhood``, ``shboost`` or ``starhorse`` for DR3;
            ``dr3_neighbourhood`` or ``ap_rvs`` for DR4.
        release: Explicit archive release selecting the table identity. Only
            ``"dr3"`` and the two association-gated DR4 RVS roles are enabled.

    Returns:
        The physical ``schema.table`` name used verbatim in every ADQL string.

    Raises:
        ValueError: For an unknown role, an unknown release, or a DR4 role
            whose astrometry or calibration is not admitted; DR4 refusals carry
            their recorded reason instead of a guessed table.
    """
    if release == "dr4" and role in _DR4_TABLES:
        return _DR4_TABLES[role]
    if release != "dr3":
        raise ValueError(
            DR4_REFUSAL_REASON if release == "dr4" else f"unknown Gaia release {release!r}"
        )
    try:
        return _DR3_TABLES[role]
    except KeyError:
        raise ValueError(f"unknown Gaia table role {role!r}") from None


__all__ = ["GAIA_RELEASE", "DR4_REFUSAL_REASON", "gaia_table"]
