"""
hasta_a + esmolol (beta_bloker) icin uctan uca karsilastirma:
  1) PK/PD Monte Carlo + referans iz (hr, sbp zaman serisi)
  2) CircAdapt gercek (atim-atim) trajectory -- EF/CO/HR/EDV/ESV
  3) JEPA 2.1 rollout -- ayni alanlarin ogrenilmis tahmini

Sadece Docker (linux) icinde calisir -- CircAdapt macOS'ta yok.
Sonuc data/tmp/esmolol_comparison.json'a yazilir.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch

from worldmodel.patient import load_patients, load_drugs
from worldmodel.simulation import run_monte_carlo, run_reference_trace, summarize
from worldmodel.clinical_metrics import ejection_fraction, cardiac_output
from transient_integration import run_transient_trajectory
from generate_dynamics_dataset import resample_trajectory
from worldmodel.learned_dynamics.model import Encoder, GoalConditionedPredictor, DecoderHead, get_device
from worldmodel.learned_dynamics.state_repr import (
    build_patient_covariate_vector, build_state_vector, NormStats, SCALAR_TARGET_FIELDS,
)

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")

JEPA21_WINDOW_MIN = 40.0
JEPA21_FRAME_INTERVAL_MIN = 10.0 / 60.0
JEPA21_EFFECT_LAG_TAU_S = 40.0
JEPA_MODEL_DIR_V21 = os.path.join(BASE_DIR, "models", "jepa21")


def load_jepa21(device):
    with open(os.path.join(JEPA_MODEL_DIR_V21, "model_config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    encoder = Encoder(state_dim=cfg["state_dim"], hidden_dim=cfg["hidden_dim"],
                       embedding_dim=cfg["embedding_dim"]).to(device)
    goal_predictor = GoalConditionedPredictor(embedding_dim=cfg["embedding_dim"],
                                               hidden_dim=cfg["hidden_dim"],
                                               fixed_alpha=cfg.get("fixed_alpha")).to(device)
    decoder = DecoderHead(embedding_dim=cfg["embedding_dim"], hidden_dim=cfg["hidden_dim"]).to(device)
    encoder.load_state_dict(torch.load(os.path.join(JEPA_MODEL_DIR_V21, "encoder.pt"), map_location=device))
    goal_predictor.load_state_dict(torch.load(os.path.join(JEPA_MODEL_DIR_V21, "goal_predictor.pt"), map_location=device))
    decoder.load_state_dict(torch.load(os.path.join(JEPA_MODEL_DIR_V21, "decoder.pt"), map_location=device))
    encoder.eval(); goal_predictor.eval(); decoder.eval()
    norm_stats = NormStats.load(os.path.join(JEPA_MODEL_DIR_V21, "norm_stats.json"))
    return encoder, goal_predictor, decoder, norm_stats


def run_jepa21_rollout(frames, patient, device):
    encoder, goal_predictor, decoder, norm_stats = load_jepa21(device)
    covariate_row = {
        "age": patient.age, "weight_kg": patient.weight_kg, "height_cm": patient.height_cm,
        "baseline_hr": patient.baseline_hr, "baseline_sbp": patient.baseline_sbp,
        "baseline_dbp": patient.baseline_dbp, "baseline_spo2": patient.baseline_spo2,
        "renal_function": patient.renal_function, "hepatic_function": patient.hepatic_function,
        "potassium_mEqL": patient.potassium_mEqL, "calcium_mgdL": patient.calcium_mgdL,
        "comorbidity": patient.comorbidity,
    }
    covariates = build_patient_covariate_vector(covariate_row)

    rows = []
    with torch.no_grad():
        z = None
        z_anchor = None
        baseline_true = None
        for frame in frames:
            p_r = resample_trajectory(frame["t"], frame["p"])
            v_r = resample_trajectory(frame["t"], frame["v"])
            edv_true, esv_true = float(v_r.max()), float(v_r.min())
            true_vals = {"ef": ejection_fraction(edv_true, esv_true),
                         "co": cardiac_output(edv_true, esv_true, frame["current_hr"]),
                         "hr": frame["current_hr"], "edv": edv_true, "esv": esv_true}

            if z is None:
                state = build_state_vector(p_r, v_r, covariates, current_hr=frame["current_hr"])
                state_norm = norm_stats.normalize_state(state).astype(np.float32)
                e0 = encoder(torch.from_numpy(state_norm).unsqueeze(0).to(device))
                z = torch.zeros_like(e0)
                z_anchor = torch.zeros_like(e0)
                baseline_true = dict(true_vals)
                pred_vals = dict(true_vals)
            else:
                action_raw = np.array([[frame["conc_mg_L"]]], dtype=np.float32)
                action_norm = norm_stats.normalize_action(action_raw).astype(np.float32)
                action_t = torch.from_numpy(action_norm).to(device)
                z, _ = goal_predictor(z, z_anchor, action_t)
                decoded = decoder(z).cpu().numpy()[0]
                pred_vals = {
                    field: (baseline_true[field] + float(decoded[i]) * norm_stats.scalar_target_std[field])
                    for i, field in enumerate(SCALAR_TARGET_FIELDS)
                }

            row = {"frame_idx": frame["frame_idx"], "elapsed_min": frame["elapsed_min"],
                   "conc_mg_L": frame["conc_mg_L"]}
            for field in SCALAR_TARGET_FIELDS:
                row[f"{field}_true"] = true_vals[field]
                row[f"{field}_pred"] = pred_vals[field]
            rows.append(row)
    return rows


def main():
    patients = load_patients(os.path.join(BASE_DIR, "configs", "patients.yaml"))
    drugs = load_drugs(os.path.join(BASE_DIR, "configs", "drugs.yaml"))
    patient = patients["hasta_a"]
    drug = drugs["beta_bloker"]

    print(f"Hasta: {patient.name} ({patient.weight_kg}kg, {patient.age}y, "
          f"bazal nabiz={patient.baseline_hr}, bazal SBP={patient.baseline_sbp})")
    print(f"Ilac: {drug.display_name}")

    # 1) PK/PD Monte Carlo (300 deneme)
    mc_result = run_monte_carlo(patient, drug, n_realizations=300, hours=6.0)
    mc_summary = summarize(mc_result)
    min_sbp_per_run = mc_result.sbp_runs.min(axis=1)
    mc_summary["mean_min_sbp"] = float(min_sbp_per_run.mean())
    mc_summary["p5_min_sbp"] = float(np.percentile(min_sbp_per_run, 5))
    mc_summary["p95_min_sbp"] = float(np.percentile(min_sbp_per_run, 95))
    print("Monte Carlo ozet:", mc_summary)

    # 2) PK/PD referans iz (gurultusuz tek trajectory)
    ref = run_reference_trace(patient, drug, hours=6.0, n_timepoints=200)
    ref_out = {
        "t_h": ref["t"].tolist(),
        "conc_mg_L": ref["conc"].tolist(),
        "hr": ref["hr"].tolist(),
        "sbp": ref["sbp"].tolist(),
    }

    # 3) CircAdapt gercek (atim-atim) trajectory -- JEPA 2.1 fizigi
    traj = run_transient_trajectory(
        patient, drug, window_min=JEPA21_WINDOW_MIN,
        frame_interval_min=JEPA21_FRAME_INTERVAL_MIN,
        apply_bsa_q0_fix=True, disable_pfc_during_drug=True,
        effect_lag_tau_s=JEPA21_EFFECT_LAG_TAU_S,
    )
    print(f"CircAdapt trajectory: {len(traj.frames)} kare, kesildi mi={traj.truncated}")

    # 4) JEPA 2.1 rollout (CircAdapt gercegine karsi otoregresif tahmin)
    device = get_device()
    jepa_rows = run_jepa21_rollout(traj.frames, patient, device)

    out = {
        "patient": {"name": patient.name, "weight_kg": patient.weight_kg, "age": patient.age,
                    "baseline_hr": patient.baseline_hr, "baseline_sbp": patient.baseline_sbp,
                    "baseline_dbp": patient.baseline_dbp},
        "drug": {"display_name": drug.display_name, "dose_mg": drug.dose_mg,
                 "dose_mg_per_kg": drug.dose_mg_per_kg},
        "monte_carlo_summary": mc_summary,
        "pkpd_reference_trace": ref_out,
        "circadapt_jepa_rollout": jepa_rows,
        "circadapt_truncated": traj.truncated,
    }

    out_dir = os.path.join(BASE_DIR, "data", "tmp")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "esmolol_comparison.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Kaydedildi: {out_path}")


if __name__ == "__main__":
    main()
