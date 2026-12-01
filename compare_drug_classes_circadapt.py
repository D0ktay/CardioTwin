"""
Comparing the Effect of Three Drug Classes on CircAdapt
===============================================================

The apply_drug_effect_to_circadapt function in
integrate_drug_with_circadapt.py now connects to a DIFFERENT CircAdapt
mechanism depending on the drug class (beta_blocker / vasodilator /
positive_inotrope). This script runs all three in turn on the same
patient and compares them side by side: the change in LV pressure, LVEDV
and heart rate.
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from worldmodel.patient import load_patients, load_drugs
from integrate_drug_with_circadapt import run_comparison, run_baseline, lv_pressure_volume

DRUG_KEYS = ["beta_bloker", "nicardipine", "dobutamine"]
COLORS = {"beta_bloker": "crimson", "nicardipine": "seagreen", "dobutamine": "darkorange"}


def main():
    base = os.path.dirname(__file__)
    patients = load_patients(os.path.join(base, "configs", "patients.yaml"))
    drugs = load_drugs(os.path.join(base, "configs", "drugs.yaml"))
    patient = patients["hasta_a"]

    print(f"Patient: {patient.name}\n")

    baseline_model = run_baseline(patient)
    t_base, p_base, v_base = lv_pressure_volume(baseline_model)
    hr_base = 60.0 / baseline_model["General"]["t_cycle"]
    lvedv_base = v_base.max()
    p_peak_base = p_base.max()

    results = {}
    for key in DRUG_KEYS:
        drug = drugs[key]
        print(f"--- Running {drug.display_name} (drug_class={drug.drug_class}) ---")
        r = run_comparison(patient, drug)
        results[key] = r
        print(f"  Heart rate: {hr_base:.1f} -> {r['hr_drug_model']:.1f} bpm")
        print(f"  LV peak pressure: {p_peak_base:.1f} -> {r['p_drug'].max():.1f} mmHg")
        print(f"  LVEDV: {lvedv_base:.1f} -> {r['v_drug'].max():.1f} mL\n")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # 1) LV pressure - time
    axes[0].plot(t_base, p_base, color="steelblue", linewidth=2, label=f"Baseline ({hr_base:.0f} bpm)")
    for key in DRUG_KEYS:
        r = results[key]
        drug = drugs[key]
        axes[0].plot(r["t_drug"], r["p_drug"], color=COLORS[key],
                     label=f"{drug.display_name} ({r['hr_drug_model']:.0f} bpm)")
    axes[0].set_xlabel("Time (ms)")
    axes[0].set_ylabel("Left ventricular pressure (mmHg)")
    axes[0].set_title("LV Pressure")
    axes[0].legend(fontsize=8)

    # 2) LVEDV bar chart
    labels = ["Baseline"] + [drugs[k].display_name for k in DRUG_KEYS]
    lvedv_values = [lvedv_base] + [results[k]["v_drug"].max() for k in DRUG_KEYS]
    bar_colors = ["steelblue"] + [COLORS[k] for k in DRUG_KEYS]
    axes[1].bar(range(len(labels)), lvedv_values, color=bar_colors)
    axes[1].set_xticks(range(len(labels)))
    axes[1].set_xticklabels(["Baseline", "Beta-\nblocker", "Vaso-\ndilator", "Positive\ninotrope"])
    axes[1].set_ylabel("LVEDV (mL)")
    axes[1].set_title("End-Diastolic Volume")

    # 3) Heart rate bar chart
    hr_values = [hr_base] + [results[k]["hr_drug_model"] for k in DRUG_KEYS]
    axes[2].bar(range(len(labels)), hr_values, color=bar_colors)
    axes[2].set_xticks(range(len(labels)))
    axes[2].set_xticklabels(["Baseline", "Beta-\nblocker", "Vaso-\ndilator", "Positive\ninotrope"])
    axes[2].set_ylabel("Heart rate (bpm)")
    axes[2].set_title("Heart Rate")

    plt.tight_layout()
    out_path = os.path.join(base, "compare_drug_classes_sonucu.png")
    plt.savefig(out_path, dpi=150)
    print(f"SUCCESS! Plot saved: {out_path}\n")

    # --- Unexpected but physiologically consistent findings ---
    print("=" * 70)
    print("NOTES (interview/presentation material):")
    print("=" * 70)

    dob = results["dobutamine"]
    if dob["p_drug"].max() <= p_peak_base and dob["v_drug"].max() < lvedv_base:
        print(
            "- Dobutamine (positive inotrope) INCREASES contractility, but LV peak\n"
            "  pressure is almost unchanged/slightly lower compared with baseline. Reason:\n"
            "  the accompanying tachycardia (heart rate {:.0f}->{:.0f} bpm) shortens the\n"
            "  diastolic filling time, LVEDV falls ({:.1f}->{:.1f} mL) and the reduced\n"
            "  preload largely offsets the effect of the increased contractility on\n"
            "  pressure. It is not a simple relationship like 'stronger contraction =\n"
            "  higher pressure' -- rate and preload are interlocked here.".format(
                hr_base, dob["hr_drug_model"], lvedv_base, dob["v_drug"].max()
            )
        )

    bb = results["beta_bloker"]
    if bb["p_drug"].max() > p_peak_base:
        print(
            "- The beta-blocker (esmolol) DECREASES contractility, but LV peak pressure\n"
            "  still rises ({:.1f}->{:.1f} mmHg). Reason: because the heart rate slows\n"
            "  considerably ({:.0f}->{:.0f} bpm) the diastolic filling time lengthens, LVEDV\n"
            "  increases markedly ({:.1f}->{:.1f} mL) and the Frank-Starling\n"
            "  mechanism compensates for the reduced contractility.".format(
                p_peak_base, bb["p_drug"].max(), hr_base, bb["hr_drug_model"],
                lvedv_base, bb["v_drug"].max()
            )
        )

    nic = results["nicardipine"]
    print(
        "- Nicardipine (vasodilator) does not touch contractility at all (it only\n"
        "  lowers the ArtVen systemic resistance), yet LV peak pressure falls\n"
        "  markedly ({:.1f}->{:.1f} mmHg) -- a pure afterload effect, not to be\n"
        "  confused with the contractility/rate effects of esmolol/dobutamine.".format(
            p_peak_base, nic["p_drug"].max()
        )
    )


if __name__ == "__main__":
    main()
