"""
Data structure for the user review screen -- not UI code. The Streamlit
side (`streamlit_app.py`) reads this structure and displays it; this file
only holds the frontend-independent data model that feeds the review
screen.

Mandatory flow: no data may be sent to the `covariate_mapping.py`
functions without user confirmation -- `build_review_screen()` produces
this but does not apply it; `confirm_and_apply()` calls
`apply_patient_covariates()` only when `ready_to_confirm=True` and the
user has actually confirmed (`user_confirmed=True`).
"""

from typing import Literal, Optional

from pydantic import BaseModel

from patient_profile.covariate_mapping import AdjustedPatientParams, apply_patient_covariates
from patient_profile.schema import PatientCoreParameters, PatientProfile
from patient_profile.validation import validate_profile

# Which subset of Category A is "required" (must be populated, or entered
# manually by the user, before going into the simulation) -- the remaining
# Category A fields (e.g. baseline_qtc, magnesium) are used when present,
# but the simulation can still run if they are missing (they are already
# optional/defaulted in the existing Patient dataclass).
REQUIRED_FIELD_NAMES = ("age", "sex", "weight_kg", "baseline_heart_rate", "baseline_bp_systolic")


class ReviewItem(BaseModel):
    field_name: str
    value: Optional[float | int | str | bool] = None
    source_quote: Optional[str] = None
    source_document: Optional[str] = None
    validation_status: Literal["ok", "out_of_range", "conflict", "missing"]
    editable: bool = True


class ReviewScreen(BaseModel):
    patient_id: str
    items: list[ReviewItem]
    conflicts: list[dict]
    ready_to_confirm: bool


def _validation_status_for(field_name: str, field_status: dict, conflicted_fields: set[str]) -> Literal[
    "ok", "out_of_range", "conflict", "missing"
]:
    if field_name in conflicted_fields:
        return "conflict"
    return field_status.get(field_name, "missing")


def build_review_screen(patient_id: str, profile: PatientProfile, conflicts: list[dict]) -> ReviewScreen:
    """
    `profile` -- the output of temporal_merge.merge_profiles() (if a single
    file was uploaded it can also be used without merging). `conflicts` --
    the conflict list returned by the same function.
    """
    validation_report = validate_profile(profile)
    field_status = validation_report["field_status"]
    conflicted_fields = {c["field"] for c in conflicts if "field" in c}

    items: list[ReviewItem] = []
    for field_name in PatientCoreParameters.model_fields:
        ef = getattr(profile.core_parameters, field_name)
        status = _validation_status_for(field_name, field_status, conflicted_fields)
        items.append(
            ReviewItem(
                field_name=field_name,
                value=ef.value,
                source_quote=ef.source_quote,
                source_document=ef.source_document,
                validation_status=status,
            )
        )

    all_conflicts = conflicts + [
        {"rule": issue["rule"], "detail": issue["detail"]} for issue in validation_report["consistency_issues"]
    ]

    required_ok = all(
        getattr(profile.core_parameters, name).value is not None and name not in conflicted_fields
        for name in REQUIRED_FIELD_NAMES
    )
    no_unresolved_conflicts = len(conflicts) == 0
    ready_to_confirm = required_ok and no_unresolved_conflicts

    return ReviewScreen(
        patient_id=patient_id,
        items=items,
        conflicts=all_conflicts,
        ready_to_confirm=ready_to_confirm,
    )


def confirm_and_apply(
    review_screen: ReviewScreen,
    profile: PatientProfile,
    base_pk_params: dict,
    user_confirmed: bool,
) -> AdjustedPatientParams:
    """
    Unconfirmed data is never sent to `covariate_mapping.py` -- this
    function enforces that requirement. `user_confirmed` represents the
    user having actually pressed the "confirm" button on the review screen
    (it will be a session_state flag on the Streamlit side).
    """
    if not review_screen.ready_to_confirm:
        raise ValueError(
            "The review screen is not ready (a required field is missing or there is an unresolved conflict) -- "
            "it cannot be sent to covariate_mapping."
        )
    if not user_confirmed:
        raise ValueError("User confirmation has not been given -- it cannot be sent to covariate_mapping.")
    return apply_patient_covariates(profile, base_pk_params)
