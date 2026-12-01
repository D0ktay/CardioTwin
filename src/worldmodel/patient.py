"""
Patient and Drug data models.

These are "dataclasses" — clean boxes that only carry data and contain no
logic. The logic (the equations) lives in pk.py and pd.py.
This separation matters: it keeps data and behaviour from getting mixed up.
"""

from dataclasses import dataclass
import numpy as np
import yaml


@dataclass
class Patient:
    name: str
    weight_kg: float
    height_cm: float
    age: int
    blood_type: str
    baseline_hr: float       # baseline heart rate (bpm) -- how many times per minute the heart beats at rest
    baseline_sbp: float      # baseline systolic blood pressure (mmHg) -- the high blood pressure value, measured while the heart contracts (systole)
    baseline_dbp: float      # baseline diastolic blood pressure (mmHg) -- the low blood pressure value, measured while the heart relaxes (diastole)
    baseline_spo2: float     # baseline oxygen saturation (%) -- how much of the haemoglobin in the blood is carrying oxygen
    # Renal (kidney) / hepatic (liver) function (0-1, normal=1.0, 0=complete
    # failure). Optional for backward compatibility -- old patient profiles
    # do not contain these fields; normal (1.0) function is assumed by default.
    # How strongly a drug is affected by these parameters is defined on the
    # Drug itself (Drug.renal_clearance_fraction/hepatic_clearance_fraction) --
    # not every drug is eliminated to the same extent by the kidneys/liver
    # (see drugs.yaml > digoxin vs esmolol).
    renal_function: float = 1.0
    hepatic_function: float = 1.0
    # Electrolyte/lab values -- normal range: potassium 3.5-5.0 mEq/L,
    # calcium 8.5-10.5 mg/dL. The defaults are the MIDPOINT of the normal
    # range (backward compatibility: old patient profiles do not have these
    # fields and normal is assumed by default -- the multiplier functions in
    # pd.py were designed to give multiplier=1.0 exactly at the midpoint, so
    # the existing behaviour is not broken).
    potassium_mEqL: float = 4.25
    calcium_mgdL: float = 9.5
    # Chronic comorbidity -- the patient's underlying cardiovascular
    # condition, independent of drugs/electrolytes. None = healthy.
    # "heart_failure" (systolic heart failure) / "hypertension" (chronic
    # high blood pressure) -- see
    # integrate_drug_with_circadapt.py > apply_comorbidity_to_circadapt.
    comorbidity: str | None = None
    # The degree of the patient's known, previously diagnosed AV block (a
    # delay in the heart's electrical conduction) -- "none" | "first" |
    # "second" | "third" | None (unknown/no record). It has the same name and
    # value set as the field in the extraction schema of the patient_profile
    # module (patient_profile/schema.py > known_av_block_degree) -- this is
    # that module's first real link to src/worldmodel/patient.py. Only
    # "third" (third-degree/complete block) is wired into the simulation
    # logic (see the use of discrete_av_block_mask in simulation.py) -- for
    # "first"/"second" no number requiring a magnitude estimate was made up;
    # this is a deliberate scope limit (see CALIBRATION_REPORT.md Gap #3).
    # None/"none" -- normal behaviour, unchanged (backward compatible).
    known_av_block_degree: str | None = None

    @property
    def bsa(self) -> float:
        """Body surface area (Mosteller formula) — genuinely used in clinical dosing."""
        return np.sqrt((self.height_cm * self.weight_kg) / 3600)

    @property
    def has_abnormal_electrolytes(self) -> bool:
        """Used so that recommend_dose() can generate an automatic warning."""
        return not (3.5 <= self.potassium_mEqL <= 5.0) or not (8.5 <= self.calcium_mgdL <= 10.5)


@dataclass
class Drug:
    display_name: str
    dose_mg: float
    ka: float
    ke_mean: float
    vd_per_kg: float
    emax_hr: float
    emax_sbp: float
    ec50: float
    # Weight-based dosing -- if given, (dose_mg_per_kg * weight) is used
    # instead of dose_mg. Optional for backward compatibility: old
    # configurations do not contain dose_mg_per_kg and keep working with a
    # fixed dose_mg.
    dose_mg_per_kg: float | None = None
    # "beta_blocker" / "vasodilator" / "positive_inotrope" -- determines which
    # physiological mechanism the CircAdapt integration ties the drug to.
    drug_class: str | None = None
    # Optional micro rate constants (1/hour) and central volume of
    # distribution (L/kg) for the two-compartment IV bolus model. If all of
    # them are given, pk_model="two_compartment" can be selected in
    # simulation.py; otherwise the one-compartment model with
    # ka/ke_mean/vd_per_kg continues to be used.
    k10: float | None = None
    k12: float | None = None
    k21: float | None = None
    vd_central_per_kg: float | None = None
    # Effect-site (effect-compartment) equilibration rate constants (1/hour)
    # -- to model the heart rate and blood pressure effects "catching up"
    # with the plasma concentration at different rates. If None, the
    # undelayed (old) behaviour applies: the effect is computed directly
    # from the plasma concentration.
    keo_hr: float | None = None
    keo_sbp: float | None = None
    # How much of total elimination goes through the kidneys/liver (0-1).
    # Determines the effect of Patient.renal_function/hepatic_function on ke
    # -- see pk.py > organ_function_adjusted_ke.
    # None/0.0: this drug is not affected by organ function (e.g. esmolol is
    # metabolized by erythrocyte esterases -- independently of the
    # kidneys/liver). Writing 0.0 instead of leaving it None makes it
    # explicit that "not affected" is a deliberate modelling decision (not a
    # forgotten field).
    renal_clearance_fraction: float = 0.0
    hepatic_clearance_fraction: float = 0.0
    # Continuous IV infusion PK model (see pk.py > plasma_concentration_infusion) --
    # for drugs that are given only by continuous infusion in clinical practice,
    # with no real bolus dose, such as dobutamine/nitroprusside. If both are None
    # (default, backward compatibility): the drug keeps going through the existing
    # bolus path (plasma_concentration(), via dose_mg/dose_mg_per_kg/ka) --
    # Behaviour does not change. If infusion_rate_mcg_per_kg_min is set,
    # simulation.py > get_plasma_concentration() calls the infusion formula instead
    # of the bolus one (dose_mg/dose_mg_per_kg/ka are then not used but not deleted
    # -- so that the backward-compatible bolus behaviour can be restored).
    infusion_rate_mcg_per_kg_min: float | None = None
    # None = infinite/continuous infusion (not stopped during the simulation) --
    # in clinical practice dobutamine/nitroprusside typically continue without
    # interruption for the whole monitored period, which is why this is the
    # default (see the pk.py > plasma_concentration_infusion docstring, the
    # "infinite infusion" limiting case).
    infusion_duration_hr: float | None = None


def load_patients(path: str) -> dict[str, Patient]:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return {key: Patient(**vals) for key, vals in raw.items()}


def load_drugs(path: str) -> dict[str, Drug]:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return {key: Drug(**vals) for key, vals in raw.items()}


# Besides the Drug dataclass fields, configs/drugs_verified.yaml also contains
# traceability (provenance) fields -- these are not part of Drug, so they must
# be separated out before Drug(**vals) is called.
_PROVENANCE_FIELDS = {"rxcui", "source_url", "retrieved_date", "calibration_notes"}


def load_drug_interactions(path: str) -> list[dict]:
    """
    Reads configs/drug_interactions.yaml -- the raw list form of the known
    drug-pair interactions (drug_a, drug_b, factor, mechanism, source).
    simulation.py > build_interaction_matrix() converts it, according to the
    index order of the selected drugs, into the {(i, j): factor} dict that
    run_polypharmacy_simulation() expects.
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return raw or []


def load_drug_pk_interactions(path: str) -> list[dict]:
    """
    Reads configs/drug_pk_interactions.yaml -- the raw list form of the
    PK-level (clearance/AUC) drug-drug interactions (perpetrator_drug,
    victim_drug, mechanism, auc_ratio, source). Deliberately separate from
    the PD-level (effect-multiplier) interactions in
    configs/drug_interactions.yaml -- see simulation.py >
    build_pk_interaction_matrix(), pk.py > pk_interaction_adjusted_ke().
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return raw or []


def load_verified_drugs(path: str) -> dict[str, dict]:
    """
    Reads configs/drugs_verified.yaml. For each entry it returns both a
    working Drug object and, separately, the source of that data (RxNorm
    RxCUI, openFDA source_url, retrieval date, calibration note):

        {"esmolol": {"drug": Drug(...), "provenance": {"rxcui": "49737", ...}}, ...}

    This is the difference from load_drugs() -- in drugs.yaml the source
    information only exists as a YAML comment (a human can read it, a
    program cannot); here source_url/retrieved_date are data fields,
    accessible programmatically (needed for the audit trail).
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    result = {}
    for key, vals in raw.items():
        provenance = {field: vals[field] for field in _PROVENANCE_FIELDS if field in vals}
        drug_fields = {k: v for k, v in vals.items() if k not in _PROVENANCE_FIELDS}
        result[key] = {"drug": Drug(**drug_fields), "provenance": provenance}
    return result
