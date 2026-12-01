"""
HR vs SBP Effect Timing Separation (Keo Model)
====================================================

The heart rate (HR) and blood pressure (SBP) effects are no longer
calculated from the same, undelayed plasma concentration, but from
SEPARATE curves filtered with their own keo (effect-site equilibration
rate) values. This script shows visually that, for esmolol, these two
curves peak at different times (relative to the plasma concentration).
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from worldmodel.patient import load_patients, load_drugs
from worldmodel.pk import plasma_concentration
from worldmodel.pd import effect_compartment_concentration, emax_effect


def main():
    base = os.path.dirname(__file__)
    patients = load_patients(os.path.join(base, "configs", "patients.yaml"))
    drugs = load_drugs(os.path.join(base, "configs", "drugs.yaml"))

    patient = patients["hasta_a"]
    drug = drugs["beta_bloker"]

    t = np.linspace(0, 0.5, 1000)  # first 30 minutes -- esmolol is very fast
    conc = plasma_concentration(
        t, drug.dose_mg, drug.ka, drug.ke_mean, patient.weight_kg, drug.vd_per_kg,
        dose_mg_per_kg=drug.dose_mg_per_kg,
    )

    ce_hr = effect_compartment_concentration(conc, drug.keo_hr, t)
    ce_sbp = effect_compartment_concentration(conc, drug.keo_sbp, t)

    effect_hr = emax_effect(ce_hr, drug.ec50)
    effect_sbp = emax_effect(ce_sbp, drug.ec50)

    t_peak_conc = t[np.argmax(conc)]
    t_peak_hr = t[np.argmax(effect_hr)]
    t_peak_sbp = t[np.argmax(effect_sbp)]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(t * 60, conc, color="gray", linestyle="--", label="Plasma concentration")
    axes[0].plot(t * 60, ce_hr, color="steelblue", label=f"Effect site (HR, keo={drug.keo_hr:.0f}/h)")
    axes[0].plot(t * 60, ce_sbp, color="crimson", label=f"Effect site (SBP, keo={drug.keo_sbp:.0f}/h)")
    axes[0].axvline(t_peak_conc * 60, color="gray", linestyle=":", alpha=0.5)
    axes[0].set_xlabel("Time (minutes)")
    axes[0].set_ylabel("Concentration (mg/L)")
    axes[0].set_title("Plasma vs Effect-Site Concentration")
    axes[0].legend(fontsize=8)

    axes[1].plot(t * 60, effect_hr, color="steelblue", label=f"Heart rate effect (peak t={t_peak_hr*60:.1f} min)")
    axes[1].plot(t * 60, effect_sbp, color="crimson", label=f"Blood pressure effect (peak t={t_peak_sbp*60:.1f} min)")
    axes[1].axvline(t_peak_hr * 60, color="steelblue", linestyle=":", alpha=0.5)
    axes[1].axvline(t_peak_sbp * 60, color="crimson", linestyle=":", alpha=0.5)
    axes[1].set_xlabel("Time (minutes)")
    axes[1].set_ylabel("Effect fraction (0-1)")
    axes[1].set_title(f"{drug.display_name} — Heart Rate vs Blood Pressure Effect Timing")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    out_path = os.path.join(base, "keo_effect_separation_sonucu.png")
    plt.savefig(out_path, dpi=150)

    print(f"SUCCESS! Plot saved: {out_path}")
    print(f"Plasma peak time:           {t_peak_conc*60:.2f} min")
    print(f"Heart rate effect peak:     {t_peak_hr*60:.2f} min (keo_hr={drug.keo_hr}/h, faster equilibration)")
    print(f"Blood pressure effect peak: {t_peak_sbp*60:.2f} min (keo_sbp={drug.keo_sbp}/h, slower equilibration)")


if __name__ == "__main__":
    main()
