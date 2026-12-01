"""
The Effect of Electrolyte/Lab Data on the Heart
============================================================

Potassium and calcium are a new dimension in which real patient data,
beyond "just weight", enters the simulation: COMPLETELY independently of
the drug, the patient's own lab values directly affect the electrical/
mechanical behaviour of the heart.

  - Hyperkalaemia (K>5.0 mEq/L) -> AV conduction delay (Timings.c_tau_av1) increases
  - Hypocalcaemia/hypercalcaemia (Ca outside the normal range) -> contractility
    (Patch.Sf_act) decreases/increases

This script compares the same "drug-free baseline" heart across three
different patient lab profiles: normal, hyperkalaemic, hypocalcaemic.
"""

import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from worldmodel.patient import load_patients
from integrate_drug_with_circadapt import run_baseline, lv_pressure_volume

PATIENT_KEYS = ["hasta_a", "hasta_c_hiperkalemi", "hasta_d_hipokalsemi"]
COLORS = {"hasta_a": "steelblue", "hasta_c_hiperkalemi": "crimson", "hasta_d_hipokalsemi": "darkorange"}


def main():
    base = os.path.dirname(__file__)
    patients = load_patients(os.path.join(base, "configs", "patients.yaml"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    print(f"{'Patient':<35} {'K (mEq/L)':<12} {'Ca (mg/dL)':<12} {'AV delay (ms)':<20} {'LV peak (mmHg)'}")
    for key in PATIENT_KEYS:
        patient = patients[key]
        model = run_baseline(patient)
        t, p, v = lv_pressure_volume(model)
        tau_av_ms = model["Timings"]["tau_av"][0] * 1000

        print(f"{patient.name:<35} {patient.potassium_mEqL:<12.2f} {patient.calcium_mgdL:<12.2f} "
              f"{tau_av_ms:<20.1f} {p.max():.1f}")

        axes[0].plot(t, p, color=COLORS[key], label=f"{patient.name}\n(AV delay={tau_av_ms:.0f}ms)")
        axes[1].plot(v, p, color=COLORS[key], label=patient.name)

    axes[0].set_xlabel("Time (ms)")
    axes[0].set_ylabel("Left ventricular pressure (mmHg)")
    axes[0].set_title("LV Pressure — by Electrolyte Status (drug-free)")
    axes[0].legend(fontsize=7)

    axes[1].set_xlabel("Left ventricular volume (mL)")
    axes[1].set_ylabel("Left ventricular pressure (mmHg)")
    axes[1].set_title("PV Loop — by Electrolyte Status")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    out_path = os.path.join(base, "compare_electrolyte_effects_sonucu.png")
    plt.savefig(out_path, dpi=150)
    print(f"\nSUCCESS! Plot saved: {out_path}")


if __name__ == "__main__":
    main()
