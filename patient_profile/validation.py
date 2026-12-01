"""
Validation layer -- physiologically possible range checks and
cross-field consistency checks.

Important: These ranges are not "normal" (clinical reference ranges);
they are "physiologically possible" limits -- the aim is to weed out
impossible values that can arise from data entry/OCR/LLM errors (e.g.
age=-5, heart rate=900). Alarm thresholds (e.g. "treat K>5.5 as
hyperkalaemia") are a separate, clinical layer -- not within the scope
of this file.

Validation never automatically corrects/deletes data (immutable) -- it
only attaches a status label ("ok" | "out_of_range" | "missing") to each
field. The decision (accept/reject/correct the data) is left to the user
(see review_data.py).
"""

from typing import Literal

from patient_profile.schema import PatientCoreParameters, PatientProfile

ValidationStatus = Literal["ok", "out_of_range", "missing"]

# Physiologically possible limits (not the normal range -- see the module
# docstring). (age: years, weight_kg/height_cm: kg/cm, serum_creatinine/
# bilirubin_total/albumin: mg/dL or g/dL, inr: unitless ratio,
# baseline_heart_rate: bpm, baseline_bp_*: mmHg, potassium/calcium: mEq/L
# or mg/dL, baseline_ejection_fraction: %, baseline_qtc: ms,
# hepatic_encephalopathy_grade: ordinal grade from 0 to 4.)
PHYSIOLOGICAL_RANGES: dict[str, tuple[float, float]] = {
    "age": (0, 120),
    "weight_kg": (1, 300),
    "height_cm": (30, 250),
    "serum_creatinine": (0.1, 15),
    "bilirubin_total": (0.1, 30),
    "albumin": (1, 6),
    "inr": (0.5, 10),
    "baseline_heart_rate": (20, 250),
    "baseline_bp_systolic": (50, 250),
    "baseline_bp_diastolic": (30, 150),
    "potassium": (1.5, 9),
    "magnesium": (0.5, 5),
    "calcium": (4, 15),
    "baseline_ejection_fraction": (5, 80),
    "baseline_qtc": (250, 700),
    "hepatic_encephalopathy_grade": (0, 4),
}

# Fields with a fixed set of options (for which the notion of a numeric
# Range is meaningless) -- the low<=value<=high logic of
# PHYSIOLOGICAL_RANGES cannot be applied to them; a separate set
# Membership check is required.
#
# Bug note (the situation before this dictionary was added): these fields
# were not evaluated anywhere -- because of the
# `field_status.get(field_name, "missing")` fallback in review_data.py >
# _validation_status_for(), they were always shown as "missing" (Not
# found) on the review screen even when the value was actually populated
# (e.g. sex="male"). It is also possible for the LLM to copy the value
# verbatim from a Turkish report (such as "Erkek") without translating it
# to the schema's "male"/"female" hint -- in that case the value exists
# but is outside the expected set, and this must be flagged as
# "out_of_range" (outside the expected set) rather than "missing" so that
# the user sees it on the review screen and corrects it.
CATEGORICAL_FIELD_OPTIONS: dict[str, frozenset[str]] = {
    "sex": frozenset({"male", "female"}),
    "known_av_block_degree": frozenset({"none", "first", "second", "third"}),
}

# Boolean fields -- neither "range" nor "set membership"; only a type
# check (is it really a bool) is required.
BOOLEAN_FIELDS: frozenset[str] = frozenset({"ascites_present"})


def _is_numeric(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_core_parameters(core: PatientCoreParameters) -> dict[str, ValidationStatus]:
    """
    Returns a status for every field of PatientCoreParameters -- the
    numeric fields in PHYSIOLOGICAL_RANGES (range check), the categorical
    fields in CATEGORICAL_FIELD_OPTIONS (set membership) and the boolean
    field in BOOLEAN_FIELDS (type check). Make sure these three sets
    Together cover all fields of PatientCoreParameters -- a field that is
    not covered always appears as "Not found" regardless of its value,
    because of review_data.py's "missing" fallback (see the bug note in
    the CATEGORICAL_FIELD_OPTIONS comment in this module).
    """
    report: dict[str, ValidationStatus] = {}
    for field_name in PatientCoreParameters.model_fields:
        ef = getattr(core, field_name)
        if field_name in PHYSIOLOGICAL_RANGES:
            low, high = PHYSIOLOGICAL_RANGES[field_name]
            if ef.value is None:
                report[field_name] = "missing"
            elif _is_numeric(ef.value) and (low <= ef.value <= high):
                report[field_name] = "ok"
            elif _is_numeric(ef.value):
                report[field_name] = "out_of_range"
            else:
                # if it is expected to be numeric but is not (the schema
                # already prevents this, but for extra safety) treat it as missing.
                report[field_name] = "missing"
        elif field_name in CATEGORICAL_FIELD_OPTIONS:
            if ef.value is None:
                report[field_name] = "missing"
            elif ef.value in CATEGORICAL_FIELD_OPTIONS[field_name]:
                report[field_name] = "ok"
            else:
                report[field_name] = "out_of_range"
        elif field_name in BOOLEAN_FIELDS:
            if ef.value is None:
                report[field_name] = "missing"
            elif isinstance(ef.value, bool):
                report[field_name] = "ok"
            else:
                report[field_name] = "out_of_range"
    return report


def cross_field_consistency_checks(profile: PatientProfile) -> list[dict]:
    """
    Checks concerned not with the range of a single field but with
    consistency between fields. These do not reject the data either --
    they only flag it (it is added to the `conflicts`/`inconsistencies`
    list and the user sees it on the review screen).
    """
    issues: list[dict] = []
    core = profile.core_parameters
    age = core.age.value
    sex = core.sex.value
    pregnancy = profile.flags.pregnancy_status.value
    ef_percent = core.baseline_ejection_fraction.value
    chronic_names = [c.name.lower() for c in profile.flags.chronic_conditions]

    is_pregnant_status = pregnancy is not None and pregnancy not in ("not_pregnant", "unknown")

    if age is not None and age < 1 and is_pregnant_status:
        issues.append({
            "rule": "age_pregnancy_conflict",
            "detail": f"age={age} is inconsistent with pregnancy_status={pregnancy} (a patient under 1 year old cannot be pregnant).",
        })

    if sex == "male" and is_pregnant_status:
        issues.append({
            "rule": "sex_pregnancy_conflict",
            "detail": f"sex=male is inconsistent with pregnancy_status={pregnancy}.",
        })

    if ef_percent is not None and _is_numeric(ef_percent) and ef_percent < 20:
        heart_failure_mentioned = any(
            "kalp yetmezliği" in name or "heart failure" in name for name in chronic_names
        )
        if not heart_failure_mentioned:
            issues.append({
                "rule": "low_ef_without_heart_failure_history",
                "detail": (
                    f"baseline_ejection_fraction={ef_percent}% (below 20%, severely reduced) "
                    "but heart failure is not mentioned in the chronic condition list -- an inconsistency; "
                    "not rejected, only flagged."
                ),
            })

    return issues


def validate_profile(profile: PatientProfile) -> dict:
    """
    Full validation report: a status for each Category A field +
    cross-field consistency issues. Does not modify the raw `profile`.
    """
    return {
        "field_status": validate_core_parameters(profile.core_parameters),
        "consistency_issues": cross_field_consistency_checks(profile),
    }
