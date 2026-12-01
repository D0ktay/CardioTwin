"""
Integrating the Drug PK/PD Model with CircAdapt
================================================

This script transfers the "drug effect" (the change in heart rate and
blood pressure) produced by the PK/PD engine in src/worldmodel into
CircAdapt's real cardiovascular mechanics simulation.

Flow:
  1. PK model -> plasma concentration over time
  2. PD model -> from concentration to effect fraction (Emax)
  3. Effect fraction -> change in heart rate and blood pressure
  4. Heart rate change -> in CircAdapt this is always applied through
     General.t_cycle (the cardiac cycle duration). The blood pressure
     change, on the other hand, is connected to a different mechanism
     depending on the drug class (see apply_drug_effect_to_circadapt):
       - beta_blocker / positive_inotrope -> Patch.Sf_act (ventricular
         contractility) -- the direction (increase/decrease) comes
         automatically from the sign of sbp_fraction. Additionally
         (Phase 5) Timings.c_tau_av1 (AV node conduction delay) -- the
         Same parameter used by the patient's electrolyte status
         (apply_patient_electrolytes_to_circadapt), so an AV-slowing drug
         + hyperkalaemia now truly accumulate through the same physical
         pathway.
       - vasodilator -> ArtVen.p0[0] (CiSy = systemic circulation
         resistance); contractility/AV conduction are not touched.
     Because the CircAdapt model's absolute heart rate/blood pressure is
     not calibrated one-to-one to the patient profile, all of these are
     applied relatively (fractionally) -- only the proportional change
     Caused by the drug is transferred.
  5. The LV pressure/volume curves of the drug-free (baseline) and
     on-drug simulations are plotted side by side for comparison.

Important (a CircAdapt API gotcha -- it took experimentation to find):
  model[component][parameter] returns a `circadapt.components.Parameter`
  object. If you take it, modify an element inside it
  (`arr[idx] = value`), and then assign the same object back
  (`model[component][parameter] = arr`), the change is silently
  Reverted -- the model always returns to the value first read. Correct
  usage: do only the element assignment and do not assign back
  (`arr = model[b][p]; arr[idx] = value` is enough; there is no third
  line). This meant that the Sf_act changes in earlier phases of the
  project were in fact never applied -- fixed in this file (see
  README.md > "Known CircAdapt API Behaviours").
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from worldmodel.patient import load_patients, load_drugs
from worldmodel.pk import plasma_concentration
from worldmodel.pd import (
    emax_effect, apply_effect_to_vitals,
    potassium_av_conduction_factor, calcium_contractility_factor,
    AV_NODE_SENSITIVE_DRUG_CLASSES, AV_BLOCK_THRESHOLD_MULTIPLIER, AV_BLOCK_ESCAPE_RHYTHM_HR,
)

from circadapt import VanOsta2024
from circadapt.error import CircAdaptException


def run_stable(model, warm_up_beats: int = 5) -> None:
    """
    Wrapper around model.run(stable=True) -- CircAdapt's own solver (a
    compiled, platform-specific C++ extension) can become numerically
    Unstable and produce NaN for some patient/drug combinations
    (`circadapt.error.ModelCrashed`). This is a known CircAdapt
    behaviour, caused by compiler/floating-point differences, in which
    the same parameters can stay stable on one platform (e.g. Windows)
    and crash on another (e.g. Linux) -- the library's own documentation
    also recommends catching and handling this error; it is not a case
    that "should never happen".

    If the first attempt crashes/stays unstable, it makes the model do a
    "warm-up" round with a few fixed beats (stable=False) and tries again
    -- giving the ODE solver a gentler starting point instead of "run
    until stable" straight away can fix some borderline-stability cases.
    If the second attempt also fails, it re-raises the original error as
    is -- the caller (Streamlit) catches it and shows the user a readable
    message, and the application as a whole does not crash.
    """
    try:
        model.run(stable=True)
    except CircAdaptException:
        model.run(n_beats=warm_up_beats, stable=False)
        model.run(stable=True)


# Positions of the ventricular walls in the Patch.Sf_act array
# (array order: pLa0, pRa0, pLv0, pSv0, pRv0 -- verified in the installation test)
VENTRICLE_WALL_INDICES = [2, 3, 4]  # pLv0, pSv0, pRv0

# ArtVen['objects'] = ['Model.CiSy', 'Model.CiPu'] -- i.e. in the p0/q0/k
# arrays index 0 = systemic circulation (CiSy), index 1 = pulmonary (CiPu).
# Verified with print(model['ArtVen']).
SYSTEMIC_ARTVEN_INDEX = 0

# The standard reference body surface area used in clinical practice to make
# cardiac output (CO) comparable between patients (a widely accepted constant
# used in the "normalised to 1.73 m²" notation of renal clearance and in the
# cardiac index (CI = CO/BSA) literature -- not made up, a clinical
# convention). We scale PFC.q0 relative to this reference (see
# calibrate_circadapt_to_patient).
REFERENCE_BSA_M2 = 1.73

# Temporary switch (2026-08-25): the q0/BSA fix is ready in the code and
# verified with an isolated script (see the calibrate_circadapt_to_patient
# docstring), but `data/transient_dataset_large/dataset.npz` (the data JEPA
# was trained on) has not yet been regenerated with this fix. While this flag
# is on (off by default), places that call CircAdapt live, such as
# Streamlit's "JEPA World Model" tab, produce a "true" value that is
# Inconsistent with the physics JEPA learned (measured: for Patient A CO_true
# comes out as 5.66 while the model stays fixed at 5.09 -- the model is not
# broken, it is just being compared against a different physics). Once the
# data has been regenerated and JEPA retrained, this flag should be set to
# True permanently and the line removed -- then the data/model/live comparison
# will all three use the same physics.
#
# Read from an environment variable (not just a constant assignable in
# Python): `scripts/generate_transient_dataset.py` distributes data generation
# across 6 parallel processes, and on Windows every worker imports the modules
# From scratch -- saying `idwc.APPLY_BSA_Q0_FIX = True` in the main process
# does not propagate to the workers (measured: the data generated with the
# flag on in the main process came out exactly the same as that generated with
# the flag off). An environment variable, however, is inherited by the child
# processes.
APPLY_BSA_Q0_FIX = os.environ.get("VIVAX_APPLY_BSA_Q0_FIX", "0") == "1"


def calibrate_circadapt_to_patient(model, patient, apply_bsa_q0_fix=None):
    """
    apply_bsa_q0_fix: if None, the module constant `APPLY_BSA_Q0_FIX` is
        used (the behaviour does not change). If True/False is given
        explicitly, the physics is selected for that run.

        Why A parameter (JEPA 2.1, 31 August 2026): the application now
        has models trained with different physics side by side. v1/v2/v3
        were trained with the old physics (`transient_dataset_large`);
        JEPA 2.1 with the new physics. Flipping the flag globally would
        Silently break the three old models -- the model would be
        compared against the new physics while the reference is produced
        with the old physics. This mistake was made once before. The
        physics is now selected per model.

    Fix 1 (heart rate): transfers the patient's own baseline heart rate
    (patient.baseline_hr, from configs/patients.yaml) to CircAdapt.

    The bug found: before this function was added, CircAdapt's baseline
    heart rate was always its own generic default (General.t_cycle=0.85s,
    i.e. ~70.6 bpm) -- whichever patient was selected (Patient A: 78 bpm,
    Patient B: 85 bpm) the "baseline" in the CircAdapt output always came
    out the same (~71 bpm), because apply_drug_effect_to_circadapt applied
    Only the drug's fractional effect on top of CircAdapt's own generic
    t_cycle and never read the patient's real baseline. Verified: even
    though hasta_a and hasta_b have different baseline_hr, run_baseline()
    returned 70.6 bpm for both.

    The fix: this function is called before the drug effect is applied and
    sets General.t_cycle to `60/patient.baseline_hr` -- i.e. CircAdapt is
    first calibrated to the patient's own baseline, and the drug's
    fractional effect is then superimposed on this personalised baseline.
    Numerical stability was verified by hand across the whole realistic
    heart rate range (Streamlit slider limits 50-110 bpm) -- CircAdapt's
    fixed-duration (in seconds, not a fraction of the cycle) systole/
    diastole timing parameters (tr, td, time_act) cause no problem in
    this range.

    Fix 2 (cardiac output / PFC.q0 -- 2026-08-25): CircAdapt's
    PressureFlowControl (PFC) component carries a separate target flow
    parameter called `q0` (discovered with `print(model['PFC'])` -- `p0`
    is only the pressure target, `q0` the flow target). This parameter
    was not read/modified anywhere in the project -- i.e. All patients
    (weight from 40 kg to 130 kg, whatever their height) were being
    calibrated to CircAdapt's generic default target flow (q0=8.5e-5 m³/s
    ≈ 5.10 L/min). The bug found: this means PFC (whose docstring is
    "Pressure Flow Control by fitting ArtVen resistance and total volume")
    "fits" back, for every patient, to the same cardiac output operating
    point, independent of the patient's body size -- measured: the CO in
    `data/transient_dataset_large/dataset.npz` came out as mean=5.094
    std=0.004 L/min (0.08% variation) across all 780 patients (40-130 kg,
    3 comorbidities); i.e. CO was effectively constant and did not
    reflect real patient diversity at all. This also explains why the CO
    R² of the downstream JEPA model was unstable/meaningless (see the
    project memory: when the true variance of CO is ~zero, R² is
    extremely sensitive to noise).

    The fix: we scale `q0` by the patient's body surface area (BSA,
    Mosteller formula, `Patient.bsa`) relative to `REFERENCE_BSA_M2`
    (1.73 m², clinical convention) -- based on the clinical approach in
    which the cardiac index (CI=CO/BSA) stays approximately constant.
    VERIFIED with an isolated script (with fresh `VanOsta2024()`
    instances, three different BSAs): with q0 fixed, CO comes out as
    Exactly 5.100 L/min for 50/76/110 kg patients; when q0 is scaled by
    BSA, CO separates in a physiologically meaningful way as 4.255 ->
    5.667 -> 7.196 L/min (EDV also changes plausibly as 106->124->145 mL,
    and the model did not crash/become unstable at either extreme).

    All CircAdapt entry points (run_baseline, run_with_drug,
    run_with_multiple_drugs) call this function -- so that anyone writing
    a new integration does not repeat the same mistake.
    """
    model["General"]["t_cycle"] = 60.0 / patient.baseline_hr
    bsa_fix = APPLY_BSA_Q0_FIX if apply_bsa_q0_fix is None else bool(apply_bsa_q0_fix)
    if bsa_fix:
        q0 = model["PFC"]["q0"]
        q0[0] = q0[0] * (patient.bsa / REFERENCE_BSA_M2)
    return model


def apply_drug_effect_to_circadapt(model, drug_class: str, hr_fraction: float,
                                    sbp_fraction: float):
    """
    hr_fraction: new_heart_rate / baseline_heart_rate (e.g. 0.8 = a 20% drop in heart rate)
    sbp_fraction: new_SBP / baseline_SBP (can be <1 or >1 depending on the drug class --
        the direction already comes from the sign of emax_hr/emax_sbp in drugs.yaml)

    Heart rate is always applied through General.t_cycle. The blood
    pressure effect, on the other hand, is connected to different, real
    CircAdapt parameters depending on the drug class (the names were not
    guessed; they were discovered with print(model[component])):
      - "beta_blocker" / "positive_inotrope": Patch.Sf_act (ventricular
        contractility). sbp_fraction<1 -> contractility decreases
        (beta-blocker), sbp_fraction>1 -> it increases (positive
        inotrope) -- the same formula; the direction comes automatically
        from the sign.
      - "vasodilator": ArtVen.p0[0] (the reference pressure of the
        systemic circulation resistance). Because the PressureFlowControl
        (PFC) component normally "fits" the ArtVen resistance
        automatically to its own target (see the
        circadapt/components/global_functions.py docstring: "Pressure
        Flow Control by fitting ArtVen resistance and total volume"), PFC
        is temporarily disabled for this simulation -- otherwise the
        manual resistance change is silently reverted during
        stabilisation (verified).

    Phase 5 -- AV node conduction delay (Timings.c_tau_av1): drugs in the
    "beta_blocker" and "positive_inotrope" classes (esmolol, digoxin,
    dobutamine) affect both the sinus node rate (t_cycle) and AV node
    conduction -- real physiology: beta-1 agonism (dobutamine) speeds up
    both, while the increased vagal tone of digoxin slows down both. The
    same hr_fraction is applied to the same parameter (c_tau_av1) used by
    apply_patient_electrolytes_to_circadapt() -- the CircAdapt counterpart
    of the inconsistency found in the statistical engine in Phase 4 (the
    drug and electrolyte effects went through completely separate
    parameters, with no interaction between them at all): now an
    AV-node-slowing drug and hyperkalaemia really accumulate through the
    same physical pathway (c_tau_av1), rather than being two separate
    mechanisms unaware of each other. Verified with an isolated script:
    the c_tau_av1 mutation is both cumulative (successive calls multiply)
    and persistent after model.run(stable=True) (unlike ArtVen.p0, there
    is no PFC-like "revert" mechanism).

    Honest limitation (measured with an isolated script, not a guess):
    CircAdapt is a 0D/lumped circulation model -- it does not model the
    physiology of a real AV block (dropped beats, interrupted conduction),
    only the indirect haemodynamic consequence of c_tau_av1 (through LV
    filling timing). We scaled c_tau_av1 up in isolation by 2x/5x/10x and
    measured: at 2x there is no visible difference in EDV (120.26 ->
    120.25 mL), at 5x there is a real difference (120.26 -> 135.59 mL,
    Pmax 117.96 -> 112.08 mmHg), at 10x the model crashes numerically
    (ModelCrashed). So the mechanism is real and works, but at the default
    patient/drug magnitudes (hyperkalaemia slope 0.3, single drug dose)
    the c_tau_av1 change produced stays below this visible-difference
    threshold -- it cannot capture a SUDDEN/discrete event (complete AV
    block) as in case reports anyway, and at the currently calibrated
    magnitudes even its continuous haemodynamic consequence is mostly not
    measurable (see CALIBRATION_REPORT.md §5c-5d).
    """
    t_cycle_base = model["General"]["t_cycle"]
    model["General"]["t_cycle"] = t_cycle_base / hr_fraction

    if drug_class in ("beta_blocker", "positive_inotrope"):
        sf_act = model["Patch"]["Sf_act"]
        sf_act[VENTRICLE_WALL_INDICES] = sf_act[VENTRICLE_WALL_INDICES] * sbp_fraction

        c_tau_av1 = model["Timings"]["c_tau_av1"]
        c_tau_av1[0] = c_tau_av1[0] / hr_fraction
    elif drug_class == "vasodilator":
        model["PFC"]["is_active"] = False
        p0 = model["ArtVen"]["p0"]
        p0[SYSTEMIC_ARTVEN_INDEX] = p0[SYSTEMIC_ARTVEN_INDEX] * sbp_fraction
    else:
        raise ValueError(f"Unknown drug_class: {drug_class!r}")

    return model


def apply_patient_electrolytes_to_circadapt(model, patient):
    """
    Applies the patient's own electrolyte status (independent of the
    drug) to the CircAdapt model:
      - Potassium -> Timings.c_tau_av1 (AV conduction delay coefficient).
        Changing `Timings.tau_av` directly does not work -- tau_av is
        recalculated at every step from the formula
        `c_tau_av0 + c_tau_av1 * t_cycle` (a "law"), so a manual
        assignment is silently reverted (found by trial, just like the
        Sf_act/ArtVen bugs). The correct usage is to change the
        coefficient (c_tau_av1).
      - Calcium -> Patch.Sf_act (ventricular contractility).

    For a patient at the normal midpoint (K=4.25, Ca=9.5) the multipliers
    are exactly 1.0, so this function is a NO-OP -- it does not break
    backward compatibility.
    """
    k_factor = potassium_av_conduction_factor(patient.potassium_mEqL)
    if k_factor != 1.0:
        c_tau_av1 = model["Timings"]["c_tau_av1"]
        c_tau_av1[0] = c_tau_av1[0] * k_factor

    ca_factor = calcium_contractility_factor(patient.calcium_mgdL)
    if ca_factor != 1.0:
        sf_act = model["Patch"]["Sf_act"]
        sf_act[VENTRICLE_WALL_INDICES] = sf_act[VENTRICLE_WALL_INDICES] * ca_factor

    return model


# Disease profile multipliers -- these are illustrative, not calibrated from
# a specific patient cohort/study. The direction and mechanism are based on
# real physiology (systolic HF = reduced contractility; chronic HTN =
# increased systemic resistance + raised pressure setpoint).
HEART_FAILURE_CONTRACTILITY_FACTOR = 0.6      # ventricular Sf_act decreases by 40%
HYPERTENSION_RESISTANCE_FACTOR = 1.3          # systemic resistance increases by 30%


def apply_comorbidity_to_circadapt(model, comorbidity: str | None):
    """
    Applies the patient's chronic comorbidity (independent of the drug/
    electrolytes; the patient's underlying cardiac/vascular condition) to
    the CircAdapt model.

    - "heart_failure" (systolic heart failure): lowers the Patch.Sf_act
      (contractility) of the ventricular walls -- since the very
      Definition of systolic HF is "reduced contractility/ejection
      fraction", this is the most direct mechanism representing the
      disease itself.
    - "hypertension" (chronic hypertension): raises both the systemic
      vascular resistance (ArtVen.p0[0]) and PressureFlowControl's own
      target pressure (PFC.p0) together. Raising only ArtVen.p0 is not
      enough -- PFC normally "fits" back to its own fixed target
      (discovered by trial, verified: if ArtVen.p0 is raised on its own,
      PFC neutralises it). Raising PFC.p0 as well represents a chronic
      adaptation in which "this patient's body accepts the new (high)
      pressure as normal" -- deliberately a different modelling decision
      from the acute vasodilator scenario (where PFC is temporarily
      Disabled), because here we want a heart that has adapted to a new
      equilibrium state, not an acute perturbation without PFC. Verified
      end to end: raising ArtVen.p0 alone does not change the SyArt
      pressure (91.49->91.49 mmHg), but the two together produce a
      persistent rise (91.49->118.94 mmHg).
    """
    if comorbidity == "heart_failure":
        sf_act = model["Patch"]["Sf_act"]
        sf_act[VENTRICLE_WALL_INDICES] = sf_act[VENTRICLE_WALL_INDICES] * HEART_FAILURE_CONTRACTILITY_FACTOR
    elif comorbidity == "hypertension":
        p0_artven = model["ArtVen"]["p0"]
        p0_artven[SYSTEMIC_ARTVEN_INDEX] = p0_artven[SYSTEMIC_ARTVEN_INDEX] * HYPERTENSION_RESISTANCE_FACTOR
        p0_pfc = model["PFC"]["p0"]
        p0_pfc[0] = p0_pfc[0] * HYPERTENSION_RESISTANCE_FACTOR
    elif comorbidity is not None:
        raise ValueError(f"Unknown comorbidity: {comorbidity!r}")

    return model


def compute_drug_effect(patient, drug, t_peak_hours: float = None):
    """Runs the PK/PD chain and returns the heart rate/blood pressure at peak effect."""
    t = np.linspace(0, 8.0, 500)
    conc = plasma_concentration(
        t, drug.dose_mg, drug.ka, drug.ke_mean, patient.weight_kg, drug.vd_per_kg,
        dose_mg_per_kg=drug.dose_mg_per_kg,
    )

    if t_peak_hours is None:
        peak_idx = int(np.argmax(conc))
    else:
        peak_idx = int(np.argmin(np.abs(t - t_peak_hours)))

    effect_fraction = emax_effect(conc[peak_idx], drug.ec50, sensitivity=1.0)
    hr_drug, sbp_drug = apply_effect_to_vitals(
        patient.baseline_hr, patient.baseline_sbp, effect_fraction,
        drug.emax_hr, drug.emax_sbp,
    )
    return {
        "t_peak_hours": t[peak_idx],
        "conc_peak": conc[peak_idx],
        "effect_fraction": float(effect_fraction),
        "hr_drug": float(hr_drug),
        "sbp_drug": float(sbp_drug),
    }


def cumulative_av_conduction_multiplier(patient, drugs, drug_effects):
    """
    `apply_patient_electrolytes_to_circadapt()`/`apply_drug_effect_to_circadapt()`
    Before these are called, produces the cumulative `Timings.c_tau_av1`
    multiplier that these calls would generate in CircAdapt -- without
    Touching the model at all, as a pure calculation. This exists for the
    discrete_av_block (Gap #3) pre-check: in the isolated experiment in
    Step 0, when this multiplier reaches between 5x and 7x CircAdapt
    Crashes numerically (ModelCrashed) -- so the model must never be
    Called with this value (see pd.py > AV_BLOCK_THRESHOLD_MULTIPLIER and
    its use in run_comparison/run_polypharmacy_comparison).

    drugs/drug_effects: lists matched in the same order -- drug_effects
    are the dictionaries (containing "hr_drug") returned by
    `compute_drug_effect()`. It can also be called for a single drug as
    ([drug], [drug_effect]).

    The formula is exactly the same as the mutations that
    `apply_patient_electrolytes_to_circadapt`/`apply_drug_effect_
    to_circadapt` apply to the model (it starts with k_factor, then
    accumulates multiplicatively by 1/hr_fraction for each AV-sensitive
    drug in turn -- consistent with the `run_with_multiple_drugs`
    behaviour that "the effect of two negative chronotropes is greater
    Than the SUM").
    """
    multiplier = potassium_av_conduction_factor(patient.potassium_mEqL)
    for drug, effect in zip(drugs, drug_effects):
        drug_class = drug.drug_class or "beta_blocker"
        if drug_class in AV_NODE_SENSITIVE_DRUG_CLASSES:
            hr_fraction = effect["hr_drug"] / patient.baseline_hr
            multiplier /= max(hr_fraction, 1e-6)
    return multiplier


def run_baseline(patient=None, apply_bsa_q0_fix=None):
    """
    apply_bsa_q0_fix: passed on to `calibrate_circadapt_to_patient`; if
    None, the module constant is used (the behaviour does not change).

    If patient is given, the "baseline" is no longer a generic healthy
    heart but a heart reflecting this PATIENT'S own electrolyte status
    And chronic comorbidity -- e.g. even the "drug-free" baseline of a
    hyperkalaemic patient shows slowed AV conduction; even the baseline
    of a patient with heart failure shows low contractility. For a
    healthy patient at the normal midpoint (K=4.25, Ca=9.5,
    comorbidity=None) this is a NO-OP and the old behaviour is preserved.
    """
    model = VanOsta2024()
    if patient is not None:
        calibrate_circadapt_to_patient(model, patient, apply_bsa_q0_fix=apply_bsa_q0_fix)
        apply_patient_electrolytes_to_circadapt(model, patient)
        apply_comorbidity_to_circadapt(model, patient.comorbidity)
    run_stable(model)
    return model


def run_with_drug(patient, drug, drug_effect):
    model = VanOsta2024()
    calibrate_circadapt_to_patient(model, patient)
    apply_patient_electrolytes_to_circadapt(model, patient)
    apply_comorbidity_to_circadapt(model, patient.comorbidity)

    hr_fraction = drug_effect["hr_drug"] / patient.baseline_hr
    sbp_fraction = drug_effect["sbp_drug"] / patient.baseline_sbp
    # Older configurations may not have drug_class --
    # fall back to the default beta_blocker behaviour for backward compatibility.
    drug_class = drug.drug_class or "beta_blocker"

    apply_drug_effect_to_circadapt(model, drug_class, hr_fraction, sbp_fraction)

    run_stable(model)
    return model


def lv_pressure_volume(model):
    p = model["Cavity"]["p"][:, "cLv"] / 133.322
    v = model["Cavity"]["V"][:, "cLv"] * 1e6
    t = model["Solver"]["t"] * 1e3
    return t, p, v


def build_comparison_figure(t_base, p_base, v_base, t_drug, p_drug, v_drug,
                             drug_display_name, hr_base, hr_drug):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(t_base, p_base, color="steelblue", label=f"Baseline ({hr_base:.0f} bpm)")
    axes[0].plot(t_drug, p_drug, color="crimson", label=f"{drug_display_name} ({hr_drug:.0f} bpm)")
    axes[0].set_xlabel("Time (ms)")
    axes[0].set_ylabel("Left ventricular pressure (mmHg)")
    axes[0].set_title("LV Pressure — Drug-Free vs On Drug")
    axes[0].legend()

    axes[1].plot(v_base, p_base, color="steelblue", label="Baseline")
    axes[1].plot(v_drug, p_drug, color="crimson", label=drug_display_name)
    axes[1].set_xlabel("Left ventricular volume (mL)")
    axes[1].set_ylabel("Left ventricular pressure (mmHg)")
    axes[1].set_title("Pressure-Volume Relationship (PV Loop)")
    axes[1].legend()

    plt.tight_layout()
    return fig


def run_with_multiple_drugs(patient, drugs, drug_effects):
    """
    Applies more than one drug to the same CircAdapt model instance, in
    Turn -- each drug targets the mechanism of its own drug_class.

    This amounts to calling apply_drug_effect_to_circadapt more than
    once, and deliberately so: on every call General.t_cycle is divided
    starting from its own previous value, i.e. the heart rate effects of
    two drugs accumulate multiplicatively (the effect of two negative
    chronotropes is greater than the sum -- realistic "dangerous
    combination" behaviour). Likewise, two beta-blockers/positive
    inotropes in succession each multiply Patch.Sf_act by their own
    sbp_fraction (it accumulates). Drugs of different classes (e.g. a
    beta-blocker + a vasodilator), on the other hand, affect two
    Different parameters (Sf_act and ArtVen.p0) at the same time -- each
    touches only its own mechanism and does not override the other.
    """
    model = VanOsta2024()
    calibrate_circadapt_to_patient(model, patient)
    apply_patient_electrolytes_to_circadapt(model, patient)
    apply_comorbidity_to_circadapt(model, patient.comorbidity)

    for drug, drug_effect in zip(drugs, drug_effects):
        hr_fraction = drug_effect["hr_drug"] / patient.baseline_hr
        sbp_fraction = drug_effect["sbp_drug"] / patient.baseline_sbp
        drug_class = drug.drug_class or "beta_blocker"
        apply_drug_effect_to_circadapt(model, drug_class, hr_fraction, sbp_fraction)

    run_stable(model)
    return model


# Step 4.1 -- measured (not assumed) per-parameter safe ranges for
# CircAdapt. The method is the same as for the existing
# AV_BLOCK_THRESHOLD_MULTIPLIER (c_tau_av1): an isolated single-parameter
# sweep from the hasta_a baseline with
# `scripts/circadapt_parameter_crash_thresholds.py` (upward) and
# `scripts/circadapt_parameter_crash_thresholds_downward.py` (downward,
# pushing the parameter towards zero) -- see CALIBRATION_REPORT.md §9,
# N_DRUG_AUDIT.md Suspicion F.
#
# Important finding: General.t_cycle (heart rate -- every drug, regardless of
# its class, affects it) turned out to be far more fragile than the other
# parameters -- it crashes at 3.0x (compared with 7.0x for c_tau_av1 and 100x
# for Sf_act). Until now there was a pre-check only for c_tau_av1 (AV block);
# there was none at all for t_cycle -- i.e. an N=2-3 combination of strong
# negative chronotropes could crash CircAdapt without a pre-check (see
# run_polypharmacy_comparison).
#
# (low, high) -- a safety margin slightly inside the first measured crash
# (c_tau_av1's own margin: stable at 5x / crash at 7x -> threshold 3.0 -- the
# Same proportional caution was applied here too).
T_CYCLE_MULTIPLIER_SAFE_RANGE = (0.20, 2.5)      # measured crash: <=0.15x, >=3.0x
SF_ACT_MULTIPLIER_SAFE_RANGE = (0.12, 40.0)      # measured crash: <=0.10x, >=100.0x
# ArtVen.p0[0]: the whole range 0.01x-500x was tested and it never crashed --
# this does not mean "infinitely safe", only that it did not crash in the
# tested range. A limit is set anyway (so as not to behave silently in an
# unmeasured region), at the most extreme points tested.
ARTVEN_P0_MULTIPLIER_SAFE_RANGE = (0.01, 500.0)


def cumulative_parameter_multipliers(patient, drugs, drug_effects) -> dict:
    """
    `apply_patient_electrolytes_to_circadapt()` / `apply_comorbidity_to_circadapt()`
    / `apply_drug_effect_to_circadapt()` -- before these are called,
    produces the cumulative multipliers that these calls would generate in
    CircAdapt -- without touching the model at all, as a pure calculation
    -- for all target parameters. The generalised form of
    `cumulative_av_conduction_multiplier()` (c_tau_av1 only) -- it repeats
    the AV-block pre-check pattern of step 0 for `General.t_cycle`,
    `Patch.Sf_act` and `ArtVen.p0[0]` as well (see N_DRUG_AUDIT.md
    Suspicion F, step 4.1).

    drugs/drug_effects: lists matched in the same order (see
    cumulative_av_conduction_multiplier).

    Returns: {"t_cycle": ..., "Sf_act": ..., "ArtVen.p0": ..., "c_tau_av1": ...}
    -- each is the cumulative multiplier of that parameter to be applied
    to CircAdapt (1.0 = no change).
    """
    t_cycle_multiplier = 1.0
    sf_act_multiplier = 1.0
    artven_p0_multiplier = 1.0

    if patient.comorbidity == "heart_failure":
        sf_act_multiplier *= HEART_FAILURE_CONTRACTILITY_FACTOR
    elif patient.comorbidity == "hypertension":
        artven_p0_multiplier *= HYPERTENSION_RESISTANCE_FACTOR

    sf_act_multiplier *= calcium_contractility_factor(patient.calcium_mgdL)

    for drug, effect in zip(drugs, drug_effects):
        drug_class = drug.drug_class or "beta_blocker"
        hr_fraction = max(effect["hr_drug"] / patient.baseline_hr, 1e-6)
        sbp_fraction = max(effect["sbp_drug"] / patient.baseline_sbp, 1e-6)

        # t_cycle -- applied unconditionally for every drug inside
        # apply_drug_effect_to_circadapt() (regardless of drug_class), so it is
        # unconditional here too.
        t_cycle_multiplier /= hr_fraction

        if drug_class in AV_NODE_SENSITIVE_DRUG_CLASSES:
            sf_act_multiplier *= sbp_fraction
        elif drug_class == "vasodilator":
            artven_p0_multiplier *= sbp_fraction

    return {
        "t_cycle": t_cycle_multiplier,
        "Sf_act": sf_act_multiplier,
        "ArtVen.p0": artven_p0_multiplier,
        # c_tau_av1 -- dry: the existing cumulative_av_conduction_multiplier()
        # (§8, AV block) itself is called; the logic is not repeated here.
        "c_tau_av1": cumulative_av_conduction_multiplier(patient, drugs, drug_effects),
    }


def circadapt_instability_risk(multipliers: dict) -> str | None:
    """
    If any of the multipliers returned by
    `cumulative_parameter_multipliers()` is outside its measured safe
    range, returns the name of the responsible parameter (priority order:
    c_tau_av1 > t_cycle > Sf_act > ArtVen.p0 -- c_tau_av1 is checked first
    because it carries the clinically most meaningful interpretation --
    AV block). None if none is exceeded.
    """
    if multipliers["c_tau_av1"] >= AV_BLOCK_THRESHOLD_MULTIPLIER:
        return "c_tau_av1"
    lo, hi = T_CYCLE_MULTIPLIER_SAFE_RANGE
    if not (lo <= multipliers["t_cycle"] <= hi):
        return "t_cycle"
    lo, hi = SF_ACT_MULTIPLIER_SAFE_RANGE
    if not (lo <= multipliers["Sf_act"] <= hi):
        return "Sf_act"
    lo, hi = ARTVEN_P0_MULTIPLIER_SAFE_RANGE
    if not (lo <= multipliers["ArtVen.p0"] <= hi):
        return "ArtVen.p0"
    return None


def run_polypharmacy_comparison(patient, drugs):
    """Runs the PK/PD + CircAdapt chain end to end for more than one drug."""
    drug_effects = [compute_drug_effect(patient, drug) for drug in drugs]

    baseline_model = run_baseline(patient)
    t_base, p_base, v_base = lv_pressure_volume(baseline_model)
    hr_base = 60.0 / baseline_model["General"]["t_cycle"]
    tau_av_base_ms = float(baseline_model["Timings"]["tau_av"][0]) * 1000

    # Generalised pre-check (step 4.1/4.2, N_DRUG_AUDIT.md Suspicion F) --
    # instead of only c_tau_av1 (AV block), we compute in advance, without
    # Touching the model at all, the cumulative multiplier of all target
    # parameters to be applied to CircAdapt (t_cycle, Sf_act, ArtVen.p0,
    # c_tau_av1). Previously only c_tau_av1 was checked -- but t_cycle turned
    # out to be far more fragile (it crashes at 3.0x) and had no pre-check at
    # all, i.e. an N=2-3 combination of strong negative chronotropes could
    # silently crash CircAdapt.
    multipliers = cumulative_parameter_multipliers(patient, drugs, drug_effects)
    unstable_parameter = circadapt_instability_risk(multipliers)
    av_block_triggered = patient.known_av_block_degree == "third" or unstable_parameter == "c_tau_av1"

    if av_block_triggered or unstable_parameter is not None:
        # CircAdapt is not touched at all (because it would crash) -- a real
        # haemodynamic trace (p/v) cannot be computed for the "on-drug/combined"
        # state. Reusing the baseline curves here would be misleading (if read
        # without checking the av_block_triggered/instability_triggered flag,
        # it would give the false impression that "the on-drug state is the
        # same as baseline") -- so arrays filled with np.nan, of the same
        # Shape as the baseline (but independent of the baseline, carrying no
        # data) are used. The caller (see streamlit_app.py) must not plot these
        # curves/CALL `.max()`/`.min()` on them when one of these flags is True.
        nan_p_drug = np.full_like(p_base, np.nan)
        nan_v_drug = np.full_like(v_base, np.nan)
        # AV block (c_tau_av1) -- there is a clinically meaningful escape rhythm
        # (see the AV_BLOCK_ESCAPE_RHYTHM_HR docstring). There is no such
        # clinical counterpart for the crash of the other parameters
        # (t_cycle/Sf_act/ArtVen.p0) -- in that case the best estimate we have
        # is the combined (additive) sum of the hr_drug values computed by the
        # PK/PD chain (without CircAdapt); it is explicitly flagged that this is
        # Only a statistical estimate (instability_triggered=True,
        # unstable_parameter).
        if av_block_triggered:
            hr_drug_model = AV_BLOCK_ESCAPE_RHYTHM_HR
        else:
            hr_drug_model = patient.baseline_hr - sum(
                patient.baseline_hr - effect["hr_drug"] for effect in drug_effects
            )
        return {
            "drug_effects": drug_effects,
            "t_base": t_base, "p_base": p_base, "v_base": v_base,
            "t_drug": t_base, "p_drug": nan_p_drug, "v_drug": nan_v_drug,
            "hr_base": hr_base, "hr_drug_model": hr_drug_model,
            "tau_av_base_ms": tau_av_base_ms, "tau_av_drug_ms": None,
            "av_block_triggered": av_block_triggered,
            "instability_triggered": unstable_parameter is not None,
            "unstable_parameter": unstable_parameter,
            "parameter_multipliers": multipliers,
        }

    combo_model = run_with_multiple_drugs(patient, drugs, drug_effects)
    t_combo, p_combo, v_combo = lv_pressure_volume(combo_model)
    hr_combo = 60.0 / combo_model["General"]["t_cycle"]

    return {
        "drug_effects": drug_effects,
        "t_base": t_base, "p_base": p_base, "v_base": v_base,
        "t_drug": t_combo, "p_drug": p_combo, "v_drug": v_combo,
        "hr_base": hr_base, "hr_drug_model": hr_combo,
        # Phase 5 -- AV node conduction delay (the CircAdapt counterpart of the
        # quantity seen as the PR interval in real clinical practice), in ms.
        # In the isolated verification this turned out to be a far more
        # Sensitive metric than EDV/LV pressure -- see CALIBRATION_REPORT.md §6.
        "tau_av_base_ms": tau_av_base_ms,
        "tau_av_drug_ms": float(combo_model["Timings"]["tau_av"][0]) * 1000,
        "av_block_triggered": False,
        "instability_triggered": False,
        "unstable_parameter": None,
        "parameter_multipliers": multipliers,
    }


def run_comparison(patient, drug):
    """Runs the PK/PD + CircAdapt chain end to end and returns the raw results."""
    drug_effect = compute_drug_effect(patient, drug)

    baseline_model = run_baseline(patient)
    t_base, p_base, v_base = lv_pressure_volume(baseline_model)
    hr_base = 60.0 / baseline_model["General"]["t_cycle"]
    tau_av_base_ms = float(baseline_model["Timings"]["tau_av"][0]) * 1000

    # Consistency with step 4.2: run_polypharmacy_comparison() now uses the
    # generalised pre-check (t_cycle/Sf_act/ArtVen.p0/c_tau_av1) -- the
    # single-drug path (N=1) must go through the same check, otherwise at N=1
    # (e.g. a single strong negative chronotrope at an excessive dose) the
    # t_cycle threshold would still be left unchecked.
    multipliers = cumulative_parameter_multipliers(patient, [drug], [drug_effect])
    unstable_parameter = circadapt_instability_risk(multipliers)
    av_block_triggered = patient.known_av_block_degree == "third" or unstable_parameter == "c_tau_av1"

    if av_block_triggered or unstable_parameter is not None:
        # see the same branch in run_polypharmacy_comparison -- because a real
        # p/v trace cannot be computed, arrays filled with np.nan and independent
        # of the baseline are used (copying the baseline data would be misleading).
        nan_p_drug = np.full_like(p_base, np.nan)
        nan_v_drug = np.full_like(v_base, np.nan)
        hr_drug_model = AV_BLOCK_ESCAPE_RHYTHM_HR if av_block_triggered else drug_effect["hr_drug"]
        return {
            "drug_effect": drug_effect,
            "t_base": t_base, "p_base": p_base, "v_base": v_base,
            "t_drug": t_base, "p_drug": nan_p_drug, "v_drug": nan_v_drug,
            "hr_base": hr_base, "hr_drug_model": hr_drug_model,
            "tau_av_base_ms": tau_av_base_ms, "tau_av_drug_ms": None,
            "av_block_triggered": av_block_triggered,
            "instability_triggered": unstable_parameter is not None,
            "unstable_parameter": unstable_parameter,
            "parameter_multipliers": multipliers,
        }

    drug_model = run_with_drug(patient, drug, drug_effect)
    t_drug, p_drug, v_drug = lv_pressure_volume(drug_model)
    hr_drug_model = 60.0 / drug_model["General"]["t_cycle"]

    return {
        "drug_effect": drug_effect,
        "t_base": t_base, "p_base": p_base, "v_base": v_base,
        "t_drug": t_drug, "p_drug": p_drug, "v_drug": v_drug,
        "hr_base": hr_base, "hr_drug_model": hr_drug_model,
        # Phase 5 -- see the same field in run_polypharmacy_comparison.
        "tau_av_base_ms": tau_av_base_ms,
        "tau_av_drug_ms": float(drug_model["Timings"]["tau_av"][0]) * 1000,
        "av_block_triggered": False,
        "instability_triggered": False,
        "unstable_parameter": None,
        "parameter_multipliers": multipliers,
    }


def main():
    base = os.path.dirname(__file__)
    patients = load_patients(os.path.join(base, "configs", "patients.yaml"))
    drugs = load_drugs(os.path.join(base, "configs", "drugs.yaml"))

    patient = patients["hasta_a"]
    drug = drugs["beta_bloker"]

    print(f"Patient: {patient.name} | Drug: {drug.display_name}")

    print("\nRunning the CircAdapt baseline (drug-free) simulation...")
    print("Running the CircAdapt on-drug simulation...")
    r = run_comparison(patient, drug)
    drug_effect = r["drug_effect"]

    print(f"Peak effect t={drug_effect['t_peak_hours']:.2f} hours, "
          f"concentration={drug_effect['conc_peak']:.3f} mg/L, "
          f"effect fraction={drug_effect['effect_fraction']:.2f}")
    print(f"Expected heart rate: {patient.baseline_hr} -> {drug_effect['hr_drug']:.1f} bpm")
    print(f"Expected SBP:        {patient.baseline_sbp} -> {drug_effect['sbp_drug']:.1f} mmHg")

    fig = build_comparison_figure(
        r["t_base"], r["p_base"], r["v_base"],
        r["t_drug"], r["p_drug"], r["v_drug"],
        drug.display_name, r["hr_base"], r["hr_drug_model"],
    )
    out_path = os.path.join(base, "circadapt_drug_integration_sonucu.png")
    fig.savefig(out_path, dpi=150)

    print(f"\nSUCCESS! Plot saved: {out_path}")
    print(f"Baseline maximum LV pressure: {r['p_base'].max():.1f} mmHg")
    print(f"On-drug maximum LV pressure:  {r['p_drug'].max():.1f} mmHg")
    print(f"Baseline LVEDV: {r['v_base'].max():.1f} mL | On-drug LVEDV: {r['v_drug'].max():.1f} mL")


if __name__ == "__main__":
    main()
