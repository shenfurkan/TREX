"""The TRILEGAL request form of one field, and the field a retained request covers."""

import math


# The field is submitted in Galactic coordinates. TRICERATOPS 1.0.20
# (funcs.query_TRILEGAL) sends ``gal_coord=2`` with the right ascension in
# degrees as ``eq_alpha``, which TRILEGAL reads in hours (modulo 24): the
# simulated field lies at RA' = (RA mod 24) x 15 deg instead of the target.
# Star counts of populations submitted that way match Gaia DR3 counts of the
# shifted field, not of the target (10-40x apart). Galactic longitude and
# latitude are degrees by definition, so ``gal_coord=1`` with ``gc_l``/``gc_b``
# leaves no unit choice; VESPA submits the field the same way (Morton et al.
# 2016, ApJ 822, 86).
# Records carry FIELD_SUBMISSION, and a population without it is never reused.
FIELD_SUBMISSION = "galactic-lb-deg"
_FIELD_EXTINCTION_FORM_FORMAT = ".4f"
# The provider's form accepts a field of at most 10 deg^2 ("max=10 deg&sup2;",
# https://stev.oapd.inaf.it/cgi-bin/trilegal_1.6).
MAXIMUM_FIELD_AREA_SQ_DEG = 10.0
# The reference query simulates the 0.1 deg^2 field of Giacalone et al. (2021),
# AJ 161, 24, Sec. 2.3; DOI 10.3847/1538-3881/abc6af.
REFERENCE_FIELD_AREA_SQ_DEG = 0.1


def galactic_field(ra_deg, dec_deg):
    """Return the Galactic (l, b) in degrees of an ICRS position given in degrees."""
    from astropy import units as u
    from astropy.coordinates import SkyCoord

    galactic = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs").galactic
    return float(galactic.l.deg), float(galactic.b.deg)


def is_galactic_field_record(record):
    """Return whether a TRILEGAL record was submitted at the target's field with its extinction.

    A record written before the field-extinction amendment has no
    ``field_extinction``: its form carried the server's 0.0378 mag default for
    every field, so it is never resumed, reused or bound.  The submitted form's
    ``extinction_infty`` must equal the recorded map value rounded as it was
    for submission. Subtracting the two floats can wrongly reject the exact
    form value at a decimal midpoint.
    """
    if not isinstance(record, dict) or record.get("field_submission") != FIELD_SUBMISSION:
        return False
    extinction = record.get("field_extinction")
    if not isinstance(extinction, dict) or extinction.get("status") != "available":
        return False
    try:
        stated = float(extinction["av_infinity_mag"])
        submitted = float(dict(record["submitted_form"])["extinction_infty"])
    except (KeyError, TypeError, ValueError):
        return False
    return (math.isfinite(stated) and stated >= 0.0
            and submitted == float(format(stated, _FIELD_EXTINCTION_FORM_FORMAT)))


def _field_fields(ra_deg, dec_deg):
    if ra_deg is None or dec_deg is None:
        return {}
    gc_l, gc_b = galactic_field(ra_deg, dec_deg)
    return {"field_submission": FIELD_SUBMISSION, "gc_l_deg": gc_l, "gc_b_deg": gc_b}


def _field_area_sq_deg(value):
    """Return a field area [deg^2] inside the provider form's accepted range.

    The submitted form carries the area as text; a request declares it as a
    number. Both are checked here, before submission or record writing.
    """
    from trex.foundation._validation import real_scalar

    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError as exc:
            raise ValueError("TRILEGAL field area must be a finite number of square degrees") from exc
    area = real_scalar(value, "TRILEGAL field area")
    if not 0.0 < area <= MAXIMUM_FIELD_AREA_SQ_DEG:
        raise ValueError("TRILEGAL field area must be in (0, 10] square degrees")
    return area


def form_overrides(ra_deg, dec_deg, extinction_infty, *, field_area_sq_deg=REFERENCE_FIELD_AREA_SQ_DEG):
    """Return the form values for a field centred on the target.

    Field size, photometric system, magnitude limit and binary setting follow
    TRICERATOPS 1.0.20; the centre is submitted in Galactic degrees (see
    FIELD_SUBMISSION).  ``extinction_infty`` is the field's total V-band
    extinction at infinity from the dust map (``trex.acquisition.dust_map``),
    the value TRILEGAL uses to normalize its disc extinction layer; the
    server's 0.0378 mag default is never submitted.  ``field_area_sq_deg`` is
    the simulated sky area [deg^2]; the reference query uses 0.1 deg^2, and a
    wider field is a sampling decision the caller declares.
    """
    from trex.foundation._validation import real_scalar

    value = real_scalar(extinction_infty, "field extinction")
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("field extinction must be finite and nonnegative")
    area = _field_area_sq_deg(field_area_sq_deg)
    gc_l, gc_b = galactic_field(ra_deg, dec_deg)
    return {"gal_coord": "1", "gc_l": "{0:.6f}".format(gc_l), "gc_b": "{0:.6f}".format(gc_b),
            "field": "{0:g}".format(area), "photsys_file": TRILEGAL_TESS_PHOTSYS_FILE,
            "icm_lim": "1", "mag_lim": "21", "binary_kind": "0",
            "extinction_infty": format(value, _FIELD_EXTINCTION_FORM_FORMAT)}


# TRILEGAL 1.6 (https://stev.oapd.inaf.it/trilegal)
# offers the documented Roman2024 photometric system: all WFI filters, Vega,
# mean of all detectors from the Roman technical information effective areas
# (March 2024), per the provider's systems page
# https://stev.oapd.inaf.it/cmd_3.9/photsys.html.
# The system nickname follows the provider's tab_mag_odfnew convention.
# TRILEGAL_ROMAN_COLUMNS is the expected WFI filter set (wavelength order); no
# acquisition path checks a returned header against it yet, so the first live
# Roman population must compare its returned columns before any use.
TRILEGAL_TESS_PHOTSYS_FILE = "tab_mag_odfnew/tab_mag_TESS_2mass.dat"
TRILEGAL_ROMAN_SYSTEM = "Roman2024"
TRILEGAL_ROMAN_PHOTSYS_FILE = "tab_mag_odfnew/tab_mag_Roman2024.dat"
TRILEGAL_ROMAN_COLUMNS = ("F062", "F087", "F106", "F129", "F146", "F158", "F184", "F213")


def roman_form_overrides(ra_deg, dec_deg, extinction_infty, *, magnitude_limit):
    """TRILEGAL form values for a Roman/WFI-native background population.

    ``magnitude_limit`` is the simulation's own faint limit in the Roman
    system [mag], declared by the caller because it is not the target's
    selection depth and must be measured or chosen for the field. The field,
    extinction calibration and binary setting match ``form_overrides``.
    """
    from trex.foundation._validation import real_scalar

    limit = real_scalar(magnitude_limit, "TRILEGAL Roman magnitude limit")
    if not 0.0 < limit <= 32.0:
        raise ValueError("TRILEGAL Roman magnitude limit must be in (0, 32] mag")
    values = form_overrides(ra_deg, dec_deg, extinction_infty)
    values["photsys_file"] = TRILEGAL_ROMAN_PHOTSYS_FILE
    values["mag_lim"] = "{0:g}".format(limit)
    return values
