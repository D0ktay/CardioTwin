"""
Pure helper functions that connect review_data.ReviewScreen/ReviewItem
to the Streamlit UI but do not depend on Streamlit.

This file deliberately does not import Streamlit -- the widget rendering
itself (streamlit_app.py > tab_registration) is not tested, but pure
logic such as "which field goes to which widget type", "do not call the
LLM again if the same set of files is uploaded again", and "which values
flow into tab_patient after confirmation" lives here and can be verified
with unit tests without running Streamlit.
"""

import hashlib

from patient_profile.covariate_mapping import AdjustedPatientParams
from patient_profile.schema import PatientCoreParameters

# sex/known_av_block_degree -- the only two fields with a fixed set of
# options in the schema (see the descriptions in schema.py); all remaining
# PatientCoreParameters fields are numeric (number_input), and
# ascites_present is boolean (checkbox).
SELECT_FIELD_OPTIONS: dict[str, list[str]] = {
    "sex": ["male", "female"],
    "known_av_block_degree": ["none", "first", "second", "third"],
}

CHECKBOX_FIELDS: frozenset[str] = frozenset({"ascites_present"})

# "(unknown)" -- an explicit third option added to select fields so that the
# difference between value=None (the report does not contain this
# information at all) and the user having actually picked an option is not
# lost -- otherwise None would silently be rounded to SELECT_FIELD_OPTIONS[0]
# (e.g. "male"), which would be an incorrect/fabricated data entry.
UNKNOWN_OPTION = "(unknown)"


def widget_kind_for_field(field_name: str) -> str:
    """
    Maps ReviewItem.field_name to the widget that will be used on the
    Streamlit side: "number" | "select" | "checkbox".
    """
    if field_name in SELECT_FIELD_OPTIONS:
        return "select"
    if field_name in CHECKBOX_FIELDS:
        return "checkbox"
    return "number"


def select_options_with_unknown(field_name: str) -> list[str]:
    """SELECT_FIELD_OPTIONS[field_name] with UNKNOWN_OPTION prepended."""
    return [UNKNOWN_OPTION] + SELECT_FIELD_OPTIONS[field_name]


def select_index_for_value(field_name: str, value) -> int:
    """If value is among the options, its index (in the list that includes
    UNKNOWN_OPTION); otherwise (None or an unrecognised value) 0 (UNKNOWN_OPTION)."""
    options = SELECT_FIELD_OPTIONS[field_name]
    if value in options:
        return 1 + options.index(value)
    return 0


def hash_uploaded_files(file_contents: list[bytes]) -> str:
    """
    An order-sensitive hash based on the content (not the file name) of
    the uploaded files -- used as a cache key so that LLM extraction (a
    paid/slow API call) is not called again when the same set of files
    (in the same order) is uploaded again. Being order-sensitive is
    deliberate: if the same two files are uploaded in a different order
    (e.g. because of temporal_merge.py's "last uploaded wins" fallback)
    the result can in theory differ, so it deserves a different cache
    key.
    """
    hasher = hashlib.sha256()
    for content in file_contents:
        hasher.update(content)
        hasher.update(b"\x00")
    return hasher.hexdigest()


def build_confirmed_patient_params(adjusted: AdjustedPatientParams, core: PatientCoreParameters) -> dict:
    """
    Merges into a single dictionary the 8 fields of AdjustedPatientParams
    (weight_kg/renal_function/hepatic_function/baseline_hr/baseline_sbp/
    baseline_dbp/potassium_mEqL/calcium_mgdL -- matching
    src/worldmodel/patient.py > Patient one-to-one) + age/height_cm/
    known_av_block_degree taken directly from core_parameters (without
    going through the covariate calculation, because there is no formula
    for them).

    This dictionary is the single source feeding the value= parameters of
    the sliders in streamlit_app.py > tab_patient (see step 0 design
    decision #3/#5). age/height_cm may be None (if the report does not
    contain this information at all) -- the caller (tab_patient) must
    fall back to its own fixed default for None fields; this function
    does not make up defaults.
    """
    return {
        "weight_kg": adjusted.weight_kg,
        "renal_function": adjusted.renal_function,
        "hepatic_function": adjusted.hepatic_function,
        "baseline_hr": adjusted.baseline_hr,
        "baseline_sbp": adjusted.baseline_sbp,
        "baseline_dbp": adjusted.baseline_dbp,
        "potassium_mEqL": adjusted.potassium_mEqL,
        "calcium_mgdL": adjusted.calcium_mgdL,
        "age": core.age.value,
        "height_cm": core.height_cm.value,
        "known_av_block_degree": core.known_av_block_degree.value,
        "adjustment_log": adjusted.adjustment_log,
    }


def resolve_conflicts_overridden_by_edits(conflicts: list[dict], edits: dict) -> list[dict]:
    """
    If the user has manually edited a conflicting field on the review
    screen (entered a new value), that is now the user's deliberate
    decision -- it is removed from the conflict list (otherwise
    ready_to_confirm could never become True, even after the user
    resolves the conflict). Unedited conflicts stay exactly as they are
    -- only the fields the user touched count as "resolved".
    """
    edited_fields = set(edits.keys())
    return [c for c in conflicts if c.get("field") not in edited_fields]
