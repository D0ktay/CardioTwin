"""Visualization helpers — produces a 'spaghetti plot' with matplotlib."""

import matplotlib.pyplot as plt
from .simulation import SimulationResult
from .patient import Patient, Drug


def plot_results(result: SimulationResult, patient: Patient, drug: Drug,
                  save_path: str | None = None, label: str | None = None):
    """
    label: text to use in the title instead of "{drug name} {dose}mg" --
        in the polypharmacy (N drugs) scenario a single Drug object does
        not represent the title well enough (see streamlit_app.py), so the
        caller can join the names of several drugs and pass them here.
        If None (single drug, the existing/old behaviour) it is generated
        automatically from drug.display_name and drug.dose_mg.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    n_runs = result.hr_runs.shape[0]
    for i in range(n_runs):
        axes[0].plot(result.t, result.hr_runs[i], color="steelblue", alpha=0.05)
        axes[1].plot(result.t, result.sbp_runs[i], color="indianred", alpha=0.05)

    axes[0].plot(result.t, result.hr_runs.mean(axis=0), color="navy", linewidth=2, label="Mean response")
    axes[1].plot(result.t, result.sbp_runs.mean(axis=0), color="darkred", linewidth=2, label="Mean response")

    axes[0].axhline(patient.baseline_hr, color="gray", linestyle="--", label="Baseline heart rate")
    axes[1].axhline(patient.baseline_sbp, color="gray", linestyle="--", label="Baseline blood pressure")

    drug_label = label if label is not None else f"{drug.display_name} {drug.dose_mg}mg"
    axes[0].set_title(f"Heart Rate Response — {patient.name} ({patient.weight_kg}kg, {patient.height_cm}cm)\n"
                       f"{n_runs} virtual trials, {drug_label}")
    axes[0].set_xlabel("Time (hours)")
    axes[0].set_ylabel("Heart rate (bpm)")
    axes[0].legend()

    axes[1].set_title("Systolic Blood Pressure Response")
    axes[1].set_xlabel("Time (hours)")
    axes[1].set_ylabel("Blood pressure (mmHg)")
    axes[1].legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Chart saved: {save_path}")
    return fig
