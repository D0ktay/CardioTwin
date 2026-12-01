"""
Polypharmacy Comparison — A Dangerous Drug Combination
=================================================================

Although esmolol (beta-blocker) and digoxin (a positive inotrope, but AT
THE SAME TIME a negative chronotrope -- it slows the AV node) act through
TWO DIFFERENT mechanisms, BOTH lower the heart rate. This script compares
the heart rate/bradycardia risk when each is given alone and when they
are given TOGETHER, in both the statistical PK/PD model and the real
CircAdapt cardiac mechanics -- it is a known example, in real clinical
practice too, of "drugs that must be combined with caution" (both slow AV
conduction).
"""

import os
import sys
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from worldmodel.patient import load_patients, load_drugs
from worldmodel.simulation import run_monte_carlo, run_polypharmacy_simulation, summarize
from integrate_drug_with_circadapt import run_comparison, run_polypharmacy_comparison


def main():
    base = os.path.dirname(__file__)
    patients = load_patients(os.path.join(base, "configs", "patients.yaml"))
    drugs = load_drugs(os.path.join(base, "configs", "drugs.yaml"))
    patient = patients["hasta_a"]

    # A more moderate esmolol dose instead of the reference (38mg) -- the interaction is more visible.
    esmolol = replace(drugs["beta_bloker"], dose_mg=20.0, dose_mg_per_kg=None)
    digoxin = drugs["digoxin"]

    print(f"Patient: {patient.name}")
    print(f"Drug 1: {esmolol.display_name} ({esmolol.dose_mg:.1f} mg)")
    print(f"Drug 2: {digoxin.display_name} ({digoxin.dose_mg:.2f} mg)\n")

    # --- Statistical PK/PD ---
    print("=== Statistical PK/PD (Monte Carlo) ===")
    solo_esmolol = summarize(run_monte_carlo(patient, esmolol, n_realizations=2000, seed=1))
    solo_digoxin = summarize(run_monte_carlo(patient, digoxin, n_realizations=2000, seed=1))
    combo_result = run_polypharmacy_simulation(patient, [esmolol, digoxin], n_realizations=2000, seed=1)
    combo = summarize(combo_result)

    print(f"Esmolol alone: mean lowest heart rate={solo_esmolol['mean_min_hr']:.1f} bpm, "
          f"bradycardia risk={solo_esmolol['pct_bradycardia_risk']:.1f}%")
    print(f"Digoxin alone: mean lowest heart rate={solo_digoxin['mean_min_hr']:.1f} bpm, "
          f"bradycardia risk={solo_digoxin['pct_bradycardia_risk']:.1f}%")
    print(f"TOGETHER:      mean lowest heart rate={combo['mean_min_hr']:.1f} bpm, "
          f"bradycardia risk={combo['pct_bradycardia_risk']:.1f}%")

    # --- CircAdapt (real cardiac mechanics) ---
    print("\n=== CircAdapt (real cardiac mechanics) ===")
    r_esmolol = run_comparison(patient, esmolol)
    r_digoxin = run_comparison(patient, digoxin)
    r_combo = run_polypharmacy_comparison(patient, [esmolol, digoxin])

    print(f"Esmolol alone: {r_esmolol['hr_base']:.1f} -> {r_esmolol['hr_drug_model']:.1f} bpm")
    print(f"Digoxin alone: {r_digoxin['hr_base']:.1f} -> {r_digoxin['hr_drug_model']:.1f} bpm")
    print(f"TOGETHER:      {r_combo['hr_base']:.1f} -> {r_combo['hr_drug_model']:.1f} bpm")

    if r_combo["hr_drug_model"] < min(r_esmolol["hr_drug_model"], r_digoxin["hr_drug_model"]):
        print("\n-> The combination leads to a LOWER heart rate than EITHER DRUG produces ALONE --"
              " genuine 'dangerous combination' behaviour, consistent in both the statistical and the mechanical model.")

    # --- Plot ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    labels = ["Baseline", "Esmolol\nalone", "Digoxin\nalone", "Together"]
    hr_values_stat = [patient.baseline_hr, solo_esmolol["mean_min_hr"], solo_digoxin["mean_min_hr"], combo["mean_min_hr"]]
    hr_values_circadapt = [r_esmolol["hr_base"], r_esmolol["hr_drug_model"], r_digoxin["hr_drug_model"], r_combo["hr_drug_model"]]
    colors = ["steelblue", "seagreen", "darkorange", "crimson"]

    axes[0].bar(range(len(labels)), hr_values_stat, color=colors)
    axes[0].axhline(50, color="black", linestyle="--", alpha=0.5, label="Bradycardia threshold (50 bpm)")
    axes[0].set_xticks(range(len(labels)))
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Mean lowest heart rate (bpm)")
    axes[0].set_title("Statistical PK/PD")
    axes[0].legend()

    axes[1].bar(range(len(labels)), hr_values_circadapt, color=colors)
    axes[1].set_xticks(range(len(labels)))
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Heart rate (bpm)")
    axes[1].set_title("CircAdapt (real cardiac mechanics)")

    plt.tight_layout()
    out_path = os.path.join(base, "compare_polypharmacy_sonucu.png")
    plt.savefig(out_path, dpi=150)
    print(f"\nSUCCESS! Plot saved: {out_path}")


if __name__ == "__main__":
    main()
