"""
Covariate mapping -- pure deterministic Python functions, completely
Independent of the LLM. There is no LLM call in this file; only numeric
formulas (Cockcroft-Gault, Child-Pugh, allometric scaling) and an
integration function that maps their output onto the existing
`src/worldmodel/patient.py > Patient` parameters (renal_function/
hepatic_function, 0-1 scale).

Architectural note (the mismatch identified in step 0): the existing
system stores `renal_function`/`hepatic_function` as abstract 0-1 scores
(not raw creatinine/bilirubin). This module provides conversion functions
that bridge clinical scores such as CrCl/Child-Pugh onto that abstract
scale -- these are not exact clinical formulas but documented
approximations made to fit the existing architecture (see each function's
docstring).
"""

from dataclasses import dataclass, field
from typing import Literal

from patient_profile.schema import PatientProfile

# ---------------------------------------------------------------------------
# Cockcroft-Gault (creatinine clearance -- CrCl, an estimate of how much
# blood the kidneys filter per minute, mL/min)
# ---------------------------------------------------------------------------


def cockcroft_gault(age: int, weight_kg: float, serum_creatinine: float, sex: str) -> float:
    """
    Calculates creatinine clearance (mL/min).
    Formula: CrCl = ((140 - age) * weight_kg) / (72 * serum_creatinine)
             result * 0.85 for a female patient
    Unit: serum_creatinine must be in mg/dL.

    Note: The formula is a classic clinical formula validated only for
    the binary "male"/"female" distinction -- if sex is anything other
    than these two (e.g. "unknown"), the 0.85 correction is not applied
    (male-equivalent default); this is a deliberate approximation and
    should be documented in the style of CALIBRATION_REPORT.md.
    """
    if age is None or weight_kg is None or serum_creatinine is None or sex is None:
        raise ValueError("All parameters required for Cockcroft-Gault must be provided")
    if serum_creatinine <= 0:
        raise ValueError("serum_creatinine cannot be zero or negative")
    crcl = ((140 - age) * weight_kg) / (72 * serum_creatinine)
    if sex == "female":
        crcl *= 0.85
    return crcl


def crcl_to_renal_function(crcl_ml_min: float, reference_crcl: float = 100.0) -> float:
    """
    Converts CrCl to the existing system's 0-1 renal_function scale.
    Reference: CrCl 100 mL/min = normal function (renal_function=1.0);
    this value is used as the "normal" reference clearance in many renal
    dose adjustment guidelines (KDIGO, FDA renal impairment guidance).
    It is clamped at 0 (so that it does not produce a negative/meaningless
    value); at the upper end (renal_function>1, superfunction) there is no
    Cap -- no place using renal_function>1 was found in the rest of the
    project (the organ_function_adjusted_ke formula also behaves
    consistently, mathematically, with an input >1: ke becomes faster
    than normal), so capping was not considered necessary.

    Approximation warning: this is a PROPORTIONAL/LINEAR bridge; the real
    clearance-function relationship may not be exactly linear (because of
    renal reserve). Ideal alternative (not implemented, future work):
    bypass the existing `renal_function` layer entirely and adjust `ke` by
    multiplying CrCl directly with `Drug.renal_clearance_fraction` -- this
    reduces two separate "proportional scaling-down" steps
    (CrCl->renal_function->ke) to a single step and would probably be
    more accurate. For now we proceed with the simple bridge (see the
    project conversation, the decision after step 0).
    """
    return max(0.0, crcl_ml_min / reference_crcl)


# ---------------------------------------------------------------------------
# Child-Pugh (hepatic function score -- an ordinal score from 5 to 15
# points based on 5 clinical criteria, divided into classes A/B/C)
# ---------------------------------------------------------------------------


def _child_pugh_points_bilirubin(bilirubin_mg_dl: float) -> int:
    if bilirubin_mg_dl < 2:
        return 1
    if bilirubin_mg_dl <= 3:
        return 2
    return 3


def _child_pugh_points_albumin(albumin_g_dl: float) -> int:
    if albumin_g_dl > 3.5:
        return 1
    if albumin_g_dl >= 2.8:
        return 2
    return 3


def _child_pugh_points_inr(inr: float) -> int:
    if inr < 1.7:
        return 1
    if inr <= 2.3:
        return 2
    return 3


def _child_pugh_points_ascites(ascites_present: bool) -> int:
    """
    Standard Child-Pugh grades ascites into 3 levels: "none / mild-
    controlled / moderate-severe (refractory)" (1/2/3 points). Our schema
    (step 2) only has a BOOLEAN `ascites_present` -- so we can never reach
    the 3-point (severe/refractory) end; we can only assign 1 (none) or 2
    (present, severity unknown). This is a scope limitation that must be
    honestly acknowledged -- it can be fixed if a "severity" field is
    added to the schema in the future.
    """
    return 2 if ascites_present else 1


def _child_pugh_points_encephalopathy(grade: int) -> int:
    if grade == 0:
        return 1
    if grade <= 2:
        return 2
    return 3


def child_pugh_score(
    bilirubin_total: float,
    albumin: float,
    inr: float,
    ascites_present: bool,
    hepatic_encephalopathy_grade: int,
) -> int:
    """
    Standard Child-Pugh scoring (5 criteria, 1-3 points each, total
    5-15). If any of the five inputs is None it cannot be calculated -- it
    does not silently produce a partial score from incomplete data.
    """
    if None in (bilirubin_total, albumin, inr, ascites_present, hepatic_encephalopathy_grade):
        raise ValueError("All 5 criteria must be provided for the Child-Pugh score")
    return (
        _child_pugh_points_bilirubin(bilirubin_total)
        + _child_pugh_points_albumin(albumin)
        + _child_pugh_points_inr(inr)
        + _child_pugh_points_ascites(ascites_present)
        + _child_pugh_points_encephalopathy(hepatic_encephalopathy_grade)
    )


def child_pugh_class(score: int) -> Literal["A", "B", "C"]:
    """5-6 = A (mild), 7-9 = B (moderate), 10-15 = C (severe)."""
    if score <= 6:
        return "A"
    if score <= 9:
        return "B"
    return "C"


def child_pugh_to_hepatic_function(score: int) -> float:
    """
    Warning: This is not a formula validated in the literature --
    Child-Pugh is an ordinal score, not a continuous clearance
    measurement. This mapping is a conservative approximation made to fit
    the existing system's 0-1 scale; it claims no clinical precision.
    Class A (5-6 points): mild/no impairment    → hepatic_function 0.9-1.0
    Class B (7-9 points): moderate impairment   → hepatic_function 0.5-0.7
    Class C (10-15 points): severe impairment   → hepatic_function 0.2-0.4
    Within each class, linear interpolation is applied across the scale as the score increases.
    """
    if score <= 6:
        return 1.0 - (score - 5) * 0.05  # 5->1.0, 6->0.95
    elif score <= 9:
        return 0.7 - (score - 7) * 0.10  # 7->0.7, 9->0.5
    else:
        return max(0.2, 0.4 - (score - 10) * 0.04)  # 10->0.4, 15->0.2


# ---------------------------------------------------------------------------
# Allometric PK scaling
# ---------------------------------------------------------------------------


def allometric_scale(
    reference_clearance: float, reference_weight_kg: float, patient_weight_kg: float, exponent: float = 0.75
) -> float:
    """
    Standard allometric scaling: Cl_patient = Cl_reference * (W_patient / W_reference) ** exponent
    The exponent is usually 0.75 for clearance and usually 1.0 for volume of distribution --
    choose the exponent correctly for the parameter you are scaling, and call
    the function per parameter.

    Integration note: `apply_patient_covariates()` does not call this
    function automatically -- because the existing Drug model (see
    src/worldmodel/pk.py) is already scaled by weight via
    `vd_per_kg`/`ke_mean` (`vd = vd_per_kg * weight_kg` inside
    plasma_concentration()). Applying this function automatically risks
    applying the same weight effect twice (once here, once in pk.py).
    That is why it was left as a separate helper function -- it can be
    used in the future if a drug's parameters are given "relative to a
    reference patient" (not per-kg, but for a single reference weight)
    (e.g. paediatric extrapolation); it is not needed for the current
    drug set (all already per-kg).
    """
    return reference_clearance * (patient_weight_kg / reference_weight_kg) ** exponent


# ---------------------------------------------------------------------------
# Integration: PatientProfile -> existing Patient parameters
# ---------------------------------------------------------------------------


@dataclass
class AdjustedPatientParams:
    """
    Patient-specific parameters (or population-average defaults if none
    could be found) that can be mapped directly onto the fields accepted
    by src/worldmodel/patient.py > Patient.
    """

    weight_kg: float
    renal_function: float
    hepatic_function: float
    baseline_hr: float
    baseline_sbp: float
    baseline_dbp: float
    potassium_mEqL: float
    calcium_mgdL: float
    adjustment_log: list[str] = field(default_factory=list)


def apply_patient_covariates(profile: PatientProfile, base_pk_params: dict) -> AdjustedPatientParams:
    """
    `base_pk_params` -- population-average defaults (e.g. the
    `configs/patients.yaml > hasta_a` fields): weight_kg, renal_function,
    hepatic_function, baseline_hr, baseline_sbp, baseline_dbp,
    potassium_mEqL, calcium_mgdL.

    For each field: if the patient profile has sufficient data, a
    patient-specific value is calculated/used; if not, the default
    (`base_pk_params`) is used unchanged and this is explicitly written
    to `adjustment_log` -- no adjustment is silently skipped.
    """
    core = profile.core_parameters
    log: list[str] = []

    # --- Direct 1:1 field mappings (no formula required) ---
    def _direct_or_default(extracted_value, default_value, label: str, unit: str = ""):
        if extracted_value is not None:
            log.append(f"{label}: taken from patient data ({extracted_value}{unit}).")
            return extracted_value
        log.append(f"{label}: no patient data, population-average default used ({default_value}{unit}).")
        return default_value

    weight_kg = _direct_or_default(core.weight_kg.value, base_pk_params["weight_kg"], "weight_kg", " kg")
    baseline_hr = _direct_or_default(
        core.baseline_heart_rate.value, base_pk_params["baseline_hr"], "baseline_hr", " bpm"
    )
    baseline_sbp = _direct_or_default(
        core.baseline_bp_systolic.value, base_pk_params["baseline_sbp"], "baseline_sbp", " mmHg"
    )
    baseline_dbp = _direct_or_default(
        core.baseline_bp_diastolic.value, base_pk_params["baseline_dbp"], "baseline_dbp", " mmHg"
    )
    potassium = _direct_or_default(core.potassium.value, base_pk_params["potassium_mEqL"], "potassium_mEqL", " mEq/L")
    calcium = _direct_or_default(core.calcium.value, base_pk_params["calcium_mgdL"], "calcium_mgdL", " mg/dL")

    # --- Renal: CrCl (Cockcroft-Gault) -> renal_function ---
    if None not in (core.age.value, weight_kg, core.serum_creatinine.value, core.sex.value):
        crcl = cockcroft_gault(core.age.value, weight_kg, core.serum_creatinine.value, core.sex.value)
        renal_function = crcl_to_renal_function(crcl)
        log.append(
            f"renal_function: derived from Cockcroft-Gault CrCl={crcl:.1f} mL/min "
            f"(renal_function={renal_function:.2f}, reference CrCl=100 mL/min)."
        )
    else:
        renal_function = base_pk_params["renal_function"]
        log.append(
            "renal_function: required data (age/weight/creatinine/sex) is missing, "
            f"renal adjustment not applied, default clearance is used (renal_function={renal_function})."
        )

    # --- Hepatic: Child-Pugh -> hepatic_function ---
    if None not in (
        core.bilirubin_total.value,
        core.albumin.value,
        core.inr.value,
        core.ascites_present.value,
        core.hepatic_encephalopathy_grade.value,
    ):
        score = child_pugh_score(
            core.bilirubin_total.value,
            core.albumin.value,
            core.inr.value,
            bool(core.ascites_present.value),
            int(core.hepatic_encephalopathy_grade.value),
        )
        hepatic_function = child_pugh_to_hepatic_function(score)
        log.append(
            f"hepatic_function: derived from Child-Pugh score={score} (class {child_pugh_class(score)}) "
            f"(hepatic_function={hepatic_function:.2f})."
        )
    else:
        hepatic_function = base_pk_params["hepatic_function"]
        log.append(
            "hepatic_function: at least one of the 5 required Child-Pugh criteria is missing, "
            f"hepatic adjustment not applied, default is used (hepatic_function={hepatic_function})."
        )

    return AdjustedPatientParams(
        weight_kg=weight_kg,
        renal_function=renal_function,
        hepatic_function=hepatic_function,
        baseline_hr=baseline_hr,
        baseline_sbp=baseline_sbp,
        baseline_dbp=baseline_dbp,
        potassium_mEqL=potassium,
        calcium_mgdL=calcium,
        adjustment_log=log,
    )
