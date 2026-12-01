"""
One-Compartment vs Two-Compartment PK Model Comparison
=================================================================

Overlays the plasma concentration curves produced for esmolol by two
models that are both derived from the same literature half-lives
(distribution ~2 min, elimination ~9 min) but use different mathematical
formulations.

Why there is a difference: the one-compartment model assumes an ORAL/
absorption phase (ka) (C=0 at t=0, then it rises), whereas the
two-compartment model assumes a true IV BOLUS (it peaks at t=0 with
C=dose/Vc, then falls at two different rates -- first fast distribution,
then slow elimination). Because esmolol is given clinically as an IV
bolus, the second model is the physiologically more accurate
representation; the first (with ka) was only a practical approximation
(see README.md > Data Sources).
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from worldmodel.patient import load_patients, load_drugs
from worldmodel.pk import plasma_concentration, plasma_concentration_two_compartment


def main():
    base = os.path.dirname(__file__)
    patients = load_patients(os.path.join(base, "configs", "patients.yaml"))
    drugs = load_drugs(os.path.join(base, "configs", "drugs.yaml"))

    patient = patients["hasta_a"]
    drug = drugs["beta_bloker"]

    t = np.linspace(0, 1.0, 500)  # first 1 hour -- esmolol is very short-acting

    conc_1c = plasma_concentration(
        t, drug.dose_mg, drug.ka, drug.ke_mean, patient.weight_kg, drug.vd_per_kg,
        dose_mg_per_kg=drug.dose_mg_per_kg,
    )
    conc_2c = plasma_concentration_two_compartment(
        t, drug.dose_mg, drug.k10, drug.k12, drug.k21, drug.vd_central_per_kg,
        dose_mg_per_kg=drug.dose_mg_per_kg, weight_kg=patient.weight_kg,
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(t * 60, conc_1c, label="One-compartment (oral/absorption approximation, ka)",
            color="steelblue")
    ax.plot(t * 60, conc_2c, label="Two-compartment (true IV bolus)",
            color="crimson")
    ax.set_xlabel("Time (minutes)")
    ax.set_ylabel("Plasma concentration (mg/L)")
    ax.set_title(f"{drug.display_name} — PK Model Comparison ({patient.name})")
    ax.legend()

    plt.tight_layout()
    out_path = os.path.join(base, "compare_pk_models_sonucu.png")
    plt.savefig(out_path, dpi=150)

    print(f"SUCCESS! Plot saved: {out_path}")
    print(f"One-compartment peak: {conc_1c.max():.4f} mg/L, t={t[np.argmax(conc_1c)]*60:.2f} min")
    print(f"Two-compartment peak: {conc_2c.max():.4f} mg/L, t={t[np.argmax(conc_2c)]*60:.2f} min (t=0, IV bolus)")


if __name__ == "__main__":
    main()
