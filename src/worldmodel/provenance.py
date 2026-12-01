"""
Data Source Traceability (Audit Trail)

"The source of the data must be known; it must not be a black box." This
module sorts where every parameter used in a simulation comes from into
three categories:

  - "literature"  -> from a published source (FDA label, peer-reviewed
                     study, textbook) -- see CALIBRATION_REPORT.md
  - "assumption"  -> an illustrative value whose direction/mechanism is
                     grounded in real physiology but whose exact number
                     requires calibration
  - "user input"  -> the patient's own data (weight, baseline heart rate,
                     etc.) -- not a model parameter but a value entered for
                     this specific patient

The classification must be kept consistent with the table in
CALIBRATION_REPORT.md -- if one is updated the other must be updated too
(both present the same truth in different forms -- one a human-readable
report, the other a programmatic query).
"""

from .patient import Patient, Drug

# --- Source of the drug-specific PK/PD parameters (matched by display_name) ---
# Note: matching is by display_name because the Drug object does not
# separately carry which yaml entry it came from -- even if only
# dose_mg/ec50 are changed with dataclasses.replace in Streamlit,
# display_name stays the same, so this match remains stable.
# (The esmolol and digoxin keys below are the display_name values of
# configs/drugs.yaml, which are frozen in tests/golden -- they must stay
# identical to the YAML.)

_LITERATURE = "literature"
_ASSUMPTION = "assumption"
_USER_INPUT = "user input"

DRUG_PARAMETER_PROVENANCE: dict[str, dict[str, tuple[str, str]]] = {
    "Esmolol (literature-calibrated)": {
        "dose_mg_per_kg": (_LITERATURE, "FDA prescribing information -- 0.5 mg/kg bolus"),
        "ka": (_LITERATURE, "Wiest 1991 -- distribution half-life ~2 min"),
        "ke_mean": (_LITERATURE, "Wiest 1991, FDA label -- elimination half-life ~9 min"),
        "vd_per_kg": (_LITERATURE, "published adult/paediatric PK studies"),
        "emax_hr": (_ASSUMPTION, "illustrative -- requires calibration"),
        "emax_sbp": (_ASSUMPTION, "illustrative -- requires calibration"),
        "ec50": (_LITERATURE, "Reilly et al. (Eur J Clin Pharmacol) -- the infusion-rate EC50 "
                              "(113 mcg/kg/min) was converted to a plasma concentration by "
                              "derivation (Css=infusion/clearance), not measured directly -- see "
                              "CALIBRATION_REPORT.md §1a"),
        "keo_hr": (_ASSUMPTION, "illustrative -- not from the literature"),
        "keo_sbp": (_ASSUMPTION, "illustrative -- not from the literature"),
        "renal_clearance_fraction": (_LITERATURE, "esmolol is metabolized by erythrocyte esterases, independently of the kidneys"),
        "hepatic_clearance_fraction": (_LITERATURE, "same -- independent of the liver"),
    },
    "Nicardipine (literature-calibrated)": {
        "dose_mg_per_kg": (_LITERATURE, "Drugs.com / DailyMed label -- 30 mcg/kg IV bolus"),
        "ka": (_LITERATURE, "Clinical Pharmacokinetics 2006 -- alpha t1/2 2.7 min"),
        "ke_mean": (_LITERATURE, "Clinical Pharmacokinetics 2006 -- beta t1/2 44.8 min"),
        "vd_per_kg": (_LITERATURE, "Clinical Pharmacokinetics 2006 -- non-compartmental Vd"),
        "emax_hr": (_ASSUMPTION, "illustrative -- requires calibration"),
        "emax_sbp": (_ASSUMPTION, "illustrative -- requires calibration"),
        "ec50": (_ASSUMPTION, "illustrative -- requires calibration"),
    },
    "Dobutamine (literature-calibrated, bolus-equivalent approximation)": {
        "dose_mg_per_kg": (_ASSUMPTION, "bolus-equivalent approximation -- in clinical practice dobutamine is given only as an infusion (no longer used, see infusion_rate_mcg_per_kg_min)"),
        "ka": (_ASSUMPTION, "assumption of a ~1 min equilibration time -- not a literature value (no longer used)"),
        "ke_mean": (_LITERATURE, "Kates & Leier 1978 -- t1/2 ~2.5 min"),
        "vd_per_kg": (_LITERATURE, "Kates & Leier 1978 -- ~0.2 L/kg"),
        "emax_hr": (_ASSUMPTION, "illustrative -- requires calibration"),
        "emax_sbp": (_ASSUMPTION, "illustrative -- requires calibration"),
        "ec50": (_ASSUMPTION, "illustrative -- requires calibration"),
        "infusion_rate_mcg_per_kg_min": (_ASSUMPTION, "'classic 5 mcg/kg/min infusion' -- paediatric ICU study (weak name attribution), not derived from a real dose-response study"),
    },
    "Sodium Nitroprusside (literature-calibrated, bolus-equivalent approximation)": {
        "dose_mg_per_kg": (_ASSUMPTION, "bolus-equivalent approximation -- in clinical practice nitroprusside is given only as an infusion (no longer used, see infusion_rate_mcg_per_kg_min)"),
        "ka": (_ASSUMPTION, "assumption of a ~1.4 min equilibration time -- not a literature value (no longer used)"),
        "ke_mean": (_LITERATURE, "FDA label -- circulatory half-life ~2 min"),
        "vd_per_kg": (_LITERATURE, "FDA label -- coincides with the extracellular fluid volume"),
        "emax_hr": (_ASSUMPTION, "illustrative -- requires calibration"),
        "emax_sbp": (_ASSUMPTION, "illustrative -- requires calibration -- Gregoire et al. (see below) gave an ER50, they did not give the Emax magnitude"),
        "ec50": (_LITERATURE, "📚 literature but A weak category (not to be confused with the direct-adult category of esmolol/Kessler): "
                               "Gregoire et al., PMC4516882 (\"A hemodynamic model to guide blood pressure control "
                               "during deliberate hypotension with sodium nitroprusside in children\") -- a PAEDIATRIC "
                               "population, extrapolated to an adult patient (all patient profiles of this project "
                               "are adults). ER50 was given separately for two subgroups (high 0.34, low 0.103 mcg/kg/min) "
                               "-- their arithmetic mean (0.2215 mcg/kg/min) was used as a single representative point "
                               "(an assumption, loss of information). It was converted to 0.0032 mg/L with the same "
                               "Css=R/Cl conversion as esmolol Phase 3 (§1a). Additional limitation: the source measured MAP, "
                               "we represent systolic pressure (emax_sbp) -- not exactly the same measure. See CALIBRATION_REPORT.md Gap #1."),
        "infusion_rate_mcg_per_kg_min": (_ASSUMPTION, "median of the FDA-approved dose range (0.3-10 mcg/kg/min) -- not derived from a real dose-response study (such as Kessler 1987 or esmolol Phase 3), a single-point illustrative value taken from the regulatory range. In the same confidence category as the nicardipine/dobutamine EC50 values: ⚠️ illustrative"),
    },
    "Digoxin (literature-calibrated -- sensitive to renal function)": {
        "dose_mg_per_kg": (_LITERATURE, "standard IV loading dose range (~10-15 mcg/kg)"),
        "ka": (_ASSUMPTION, "assumption of a ~30 min equilibration time -- not a literature value"),
        "ke_mean": (_LITERATURE, "standard textbook -- t1/2 ~36 hours"),
        "vd_per_kg": (_LITERATURE, "standard textbook -- ~7.3 L/kg"),
        "emax_hr": (_ASSUMPTION, "illustrative -- requires calibration"),
        "emax_sbp": (_ASSUMPTION, "illustrative -- requires calibration"),
        "ec50": (_ASSUMPTION, "illustrative -- requires calibration"),
        "renal_clearance_fraction": (_LITERATURE, "standard textbook -- ~65% excreted unchanged by the kidneys"),
    },
    "Example Vasodilator": {
        "dose_mg": (_ASSUMPTION, "entirely illustrative/made up -- no literature calibration has been done yet"),
        "ka": (_ASSUMPTION, "entirely illustrative"),
        "ke_mean": (_ASSUMPTION, "entirely illustrative"),
        "vd_per_kg": (_ASSUMPTION, "entirely illustrative"),
        "emax_hr": (_ASSUMPTION, "entirely illustrative"),
        "emax_sbp": (_ASSUMPTION, "entirely illustrative"),
        "ec50": (_ASSUMPTION, "entirely illustrative"),
    },
}

# --- Source of the patient fields -- these are not model parameters but
# patient data: all "user input" (or the physiological normal default if
# that field was not entered) ---
PATIENT_FIELD_PROVENANCE: dict[str, str] = {
    "weight_kg": "patient data",
    "height_cm": "patient data",
    "baseline_hr": "patient data",
    "baseline_sbp": "patient data",
    "renal_function": "patient data (normal=1.0 is assumed if not entered)",
    "hepatic_function": "patient data (normal=1.0 is assumed if not entered)",
    "potassium_mEqL": "patient data (the normal midpoint=4.25 is assumed if not entered)",
    "calcium_mgdL": "patient data (the normal midpoint=9.5 is assumed if not entered)",
    "comorbidity": "patient data (healthy/None is assumed if not entered)",
}


def provenance_report(patient: Patient, drug: Drug) -> list[dict]:
    """
    Lists the source of every parameter used when a simulation is run with
    this patient+drug combination.

    Returns: [{"parameter", "value", "source_type", "detail"}, ...]
    source_type: "literature" / "assumption" / "user input"
    """
    report = []

    drug_params = DRUG_PARAMETER_PROVENANCE.get(drug.display_name)
    if drug_params is None:
        report.append({
            "parameter": "(all drug parameters)",
            "value": drug.display_name,
            "source_type": "unclassified",
            "detail": "This drug is not defined in the DRUG_PARAMETER_PROVENANCE table -- "
                      "it is probably a custom/experimental Drug object.",
        })
    else:
        for param_name, (source_type, detail) in drug_params.items():
            value = getattr(drug, param_name, None)
            if value is not None:
                report.append({
                    "parameter": param_name, "value": value,
                    "source_type": source_type, "detail": detail,
                })

    for field_name, detail in PATIENT_FIELD_PROVENANCE.items():
        value = getattr(patient, field_name, None)
        report.append({
            "parameter": field_name, "value": value,
            "source_type": _USER_INPUT, "detail": detail,
        })

    return report


SOURCE_TYPE_LABEL = {
    _LITERATURE: "Literature",
    _ASSUMPTION: "Assumption",
    _USER_INPUT: "Patient Data",
    "unclassified": "Unclassified",
}
