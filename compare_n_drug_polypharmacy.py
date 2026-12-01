"""
N-Drug Polypharmacy Comparison (STEP 7.2)
================================================

The version of compare_polypharmacy.py (Esmolol+Digoxin, specific to N=2)
generalised to N drugs -- it runs and compares an N=5 drug combination
(mixed-direction: 3 negative chronotropes + 2 positive chronotropes) on
both the statistical PK/PD side (additive + Loewe) and the real CircAdapt
cardiac mechanics side. Aim: to show that the end-to-end N-drug chain also
works correctly outside Streamlit (e.g. in the context of an automated
script/CI).
"""

import os
import sys
from dataclasses import replace

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from worldmodel.patient import load_patients, load_drugs
from worldmodel.simulation import run_polypharmacy_simulation, run_polypharmacy_simulation_loewe, summarize
from integrate_drug_with_circadapt import run_comparison, run_polypharmacy_comparison


def main():
    base = os.path.dirname(__file__)
    patients = load_patients(os.path.join(base, "configs", "patients.yaml"))
    drugs = load_drugs(os.path.join(base, "configs", "drugs.yaml"))
    patient = patients["hasta_a"]

    # N=5, mixed-direction: esmolol/digoxin/nicardipine lower the heart rate,
    # the dobutamine/nitroprusside side acts in a different direction
    # (nicardipine is in fact SLIGHTLY rate-raising through reflex tachycardia)
    # -- exercises ADR-4's grouping+difference logic in a real N=5 scenario.
    combo = [
        replace(drugs["beta_bloker"], dose_mg=15.0, dose_mg_per_kg=None),
        drugs["digoxin"],
        replace(drugs["nicardipine"], dose_mg=1.0, dose_mg_per_kg=None),
        replace(drugs["dobutamine"], dose_mg=3.0, dose_mg_per_kg=None),
        drugs["vazodilator"],
    ]

    print(f"Patient: {patient.name}")
    for i, d in enumerate(combo):
        print(f"Drug {i+1}: {d.display_name} ({d.dose_mg:.2f} mg) [{d.drug_class}], emax_hr={d.emax_hr}")

    print("\n=== Statistical PK/PD (Monte Carlo, N=5) ===")
    additive = summarize(run_polypharmacy_simulation(patient, combo, n_realizations=500, seed=1))
    print(f"Additive:                    mean lowest heart rate={additive['mean_min_hr']:.1f} bpm, "
          f"bradycardia risk={additive['pct_bradycardia_risk']:.1f}%")
    try:
        loewe = summarize(run_polypharmacy_simulation_loewe(patient, combo, n_realizations=500, seed=1))
        print(f"Loewe (grouping+difference): mean lowest heart rate={loewe['mean_min_hr']:.1f} bpm, "
              f"bradycardia risk={loewe['pct_bradycardia_risk']:.1f}%")
    except ValueError as e:
        loewe = None
        print(f"Loewe could not be calculated: {e}")

    print("\n=== CircAdapt (real cardiac mechanics, N=5) ===")
    r_combo = run_polypharmacy_comparison(patient, combo)
    if r_combo.get("instability_triggered") or r_combo.get("av_block_triggered"):
        print(f"WARNING: the numerical stability limit was exceeded "
              f"(unstable_parameter={r_combo.get('unstable_parameter')}, "
              f"av_block_triggered={r_combo.get('av_block_triggered')}) -- "
              f"CircAdapt was not run at all, hr_drug_model={r_combo['hr_drug_model']:.1f} bpm "
              "(statistical estimate only).")
    else:
        print(f"Baseline -> Combined: {r_combo['hr_base']:.1f} -> {r_combo['hr_drug_model']:.1f} bpm")

    # --- Plot ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    labels = ["Baseline", "Additive\n(N=5)"] + (["Loewe\n(N=5)"] if loewe else [])
    hr_values_stat = [patient.baseline_hr, additive["mean_min_hr"]] + ([loewe["mean_min_hr"]] if loewe else [])
    colors = ["steelblue", "seagreen", "darkorange"][:len(labels)]

    axes[0].bar(range(len(labels)), hr_values_stat, color=colors)
    axes[0].axhline(50, color="black", linestyle="--", alpha=0.5, label="Bradycardia threshold (50 bpm)")
    axes[0].set_xticks(range(len(labels)))
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Mean lowest heart rate (bpm)")
    axes[0].set_title("Statistical PK/PD (N=5, mixed-direction)")
    axes[0].legend()

    circadapt_labels = ["Baseline", "CircAdapt\n(N=5 together)"]
    circadapt_values = [r_combo["hr_base"], r_combo["hr_drug_model"]]
    axes[1].bar(range(len(circadapt_labels)), circadapt_values, color=["steelblue", "crimson"])
    axes[1].set_xticks(range(len(circadapt_labels)))
    axes[1].set_xticklabels(circadapt_labels)
    axes[1].set_ylabel("Heart rate (bpm)")
    axes[1].set_title("CircAdapt (real cardiac mechanics, N=5)")

    plt.tight_layout()
    out_path = os.path.join(base, "compare_n_drug_polypharmacy_sonucu.png")
    plt.savefig(out_path, dpi=150)
    print(f"\nSUCCESS! Plot saved: {out_path}")


if __name__ == "__main__":
    main()
