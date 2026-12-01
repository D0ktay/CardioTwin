"""
Comorbidity Comparison — Same Dose, Different Heart, Different Outcome
=====================================================================

Until now everyone started with a "healthy baseline" heart.
In real hospitals, pre-existing conditions such as heart failure and
hypertension FUNDAMENTALLY change the drug response -- which is exactly
why, in real clinical practice, doses are tailored to the patient.

This script runs the SAME esmolol dose on three different hearts:
healthy, systolic heart failure, chronic hypertensive.
"""

import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from worldmodel.patient import load_patients, load_drugs
from integrate_drug_with_circadapt import run_comparison

PATIENT_KEYS = ["hasta_a", "hasta_e_kalp_yetmezligi", "hasta_f_hipertansif"]
COLORS = {"hasta_a": "steelblue", "hasta_e_kalp_yetmezligi": "crimson", "hasta_f_hipertansif": "darkorange"}


def main():
    base = os.path.dirname(__file__)
    patients = load_patients(os.path.join(base, "configs", "patients.yaml"))
    drugs = load_drugs(os.path.join(base, "configs", "drugs.yaml"))
    drug = drugs["beta_bloker"]  # esmolol -- same dose, three different patients

    print(f"Drug: {drug.display_name} ({drug.dose_mg_per_kg} mg/kg -- SAME DOSE, THREE DIFFERENT PATIENTS)\n")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    results = {}

    print(f"{'Patient':<45} {'Baseline LV peak':<18} {'On-drug LV peak':<18} {'Baseline LVEDV':<18} {'On-drug LVEDV'}")
    for key in PATIENT_KEYS:
        patient = patients[key]
        r = run_comparison(patient, drug)
        results[key] = r
        print(f"{patient.name:<45} {r['p_base'].max():<18.1f} {r['p_drug'].max():<18.1f} "
              f"{r['v_base'].max():<18.1f} {r['v_drug'].max():.1f}")

        axes[0].plot(r["t_drug"], r["p_drug"], color=COLORS[key],
                     label=f"{patient.name}\n({r['hr_drug_model']:.0f} bpm)")
        axes[1].plot(r["v_drug"], r["p_drug"], color=COLORS[key], label=patient.name)

    print(f"\nThe same esmolol dose produces COMPLETELY DIFFERENT haemodynamic outcomes depending on the patient's comorbidity:")
    hf = results["hasta_e_kalp_yetmezligi"]
    htn = results["hasta_f_hipertansif"]
    healthy = results["hasta_a"]
    print(f"  - LVEDV increase in the healthy patient: {healthy['v_drug'].max() - healthy['v_base'].max():+.1f} mL")
    print(f"  - LVEDV increase in the heart failure patient: {hf['v_drug'].max() - hf['v_base'].max():+.1f} mL "
          f"(an already dilated ventricle is stretched even further -- risk of acute decompensation)")
    print(f"  - LV peak pressure in the hypertensive patient: {htn['p_drug'].max():.1f} mmHg "
          f"(high pressure is still needed against the high afterload; the beta-blocker cannot fully compensate for this)")

    axes[0].set_xlabel("Time (ms)")
    axes[0].set_ylabel("Left ventricular pressure (mmHg)")
    axes[0].set_title(f"LV Pressure — Same Dose, Different Patient ({drug.display_name})")
    axes[0].legend(fontsize=7)

    axes[1].set_xlabel("Left ventricular volume (mL)")
    axes[1].set_ylabel("Left ventricular pressure (mmHg)")
    axes[1].set_title("PV Loop — Same Dose, Different Patient")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    out_path = os.path.join(base, "compare_comorbidity_effects_sonucu.png")
    plt.savefig(out_path, dpi=150)
    print(f"\nSUCCESS! Plot saved: {out_path}")


if __name__ == "__main__":
    main()
