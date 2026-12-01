"""
FAZ 1.5 -- Deep ensemble eğitimi ve anlaşmazlık eşiği kalibrasyonu
====================================================================

AYNI v3 mimarisini 5 farklı tohumla eğitir ve modeller arası anlaşmazlığın
eşiğini DAĞILIM-İÇİ test verisinden kalibre eder.

Eşik uydurulmaz: dağılım-içi vakalarda gözlenen anlaşmazlığın %95
yüzdeliği alınır (yani dağılım-içi vakaların %5'i yanlış alarm verir).

Çıktılar:
  models/dynamics_jepa3_ensemble_seed{0..4}/   -- checkpoint'ler
  models/ensemble_calibration.json             -- eşik + kalibrasyon verisi

Kullanım:
    python scripts/faz15_train_ensemble.py
    python scripts/faz15_train_ensemble.py --skip-training   # yalnız kalibrasyon
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

import numpy as np
import torch

from worldmodel.learned_dynamics.model import (
    Encoder, GoalConditionedPredictor, DecoderHead, get_device,
)
from worldmodel.learned_dynamics.state_repr import SCALAR_TARGET_FIELDS, build_state_vector
from worldmodel.learned_dynamics.train_jepa3_goal_joint import train as train_v3
from worldmodel.learned_dynamics.rollout_evaluate import _load_test_trajectories
from worldmodel.learned_dynamics.dataset import load_norm_stats_or_raise
from worldmodel.evaluation.ensemble import (
    ensemble_statistics, calibrate_disagreement_threshold,
    DEFAULT_CALIBRATION_PERCENTILE, RECOMMENDED_ENSEMBLE_SIZE,
)

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR = os.path.join(BASE_DIR, "data", "transient_dataset_large")
SEEDS = list(range(RECOMMENDED_ENSEMBLE_SIZE))
MAX_STEPS = 16


def ensemble_dir(seed: int) -> str:
    return os.path.join(BASE_DIR, "models", f"dynamics_jepa3_ensemble_seed{seed}")


def load_member(out_dir, device):
    with open(os.path.join(out_dir, "model_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    enc = Encoder(state_dim=cfg["state_dim"], hidden_dim=cfg["hidden_dim"],
                   embedding_dim=cfg["embedding_dim"]).to(device)
    gp = GoalConditionedPredictor(embedding_dim=cfg["embedding_dim"],
                                   hidden_dim=cfg["hidden_dim"],
                                   fixed_alpha=cfg["fixed_alpha"]).to(device)
    dec = DecoderHead(embedding_dim=cfg["embedding_dim"], hidden_dim=cfg["hidden_dim"]).to(device)
    enc.load_state_dict(torch.load(os.path.join(out_dir, "encoder.pt"), map_location=device))
    gp.load_state_dict(torch.load(os.path.join(out_dir, "goal_predictor.pt"), map_location=device))
    dec.load_state_dict(torch.load(os.path.join(out_dir, "decoder.pt"), map_location=device))
    enc.eval(); gp.eval(); dec.eval()
    ns = load_norm_stats_or_raise(DATA_DIR, model_dir=out_dir)
    return {"enc": enc, "gp": gp, "dec": dec, "ns": ns}


def rollout_disagreements(members, device, max_steps=MAX_STEPS):
    """
    Test kümesindeki her trajectory'nin her adımında ensemble anlaşmazlığı.

    Ölçek normalizasyonu için hedef alanların EĞİTİM istatistikleri
    kullanılıyor (`norm_stats.scalar_target_std`) -- anlaşmazlık böylece
    birimden bağımsız ve trajectory'ler arası karşılaştırılabilir olur.
    """
    trajs = _load_test_trajectories(os.path.join(DATA_DIR, "dataset.npz"))
    ns0 = members[0]["ns"]
    normalizers = {f: float(ns0.scalar_target_std[f]) for f in SCALAR_TARGET_FIELDS}

    per_step, per_traj = [], []
    with torch.no_grad():
        for frames in trajs:
            s0 = build_state_vector(frames[0]["traj_p"], frames[0]["traj_v"],
                                     frames[0]["patient_covariates"],
                                     current_hr=frames[0]["current_hr"])
            embs, bases = [], []
            for m in members:
                v = torch.from_numpy(
                    m["ns"].normalize_state(s0).astype(np.float32)).unsqueeze(0).to(device)
                e = m["enc"](v)
                embs.append(e)
                bases.append(e)

            traj_scores = []
            for step in range(1, min(max_steps, len(frames) - 1) + 1):
                preds = []
                for i, m in enumerate(members):
                    a = m["ns"].normalize_action(
                        np.array([[frames[step]["conc_mg_L"]]], dtype=np.float32)).astype(np.float32)
                    embs[i], _ = m["gp"](embs[i], bases[i], torch.from_numpy(a).to(device))
                    dn = m["dec"](embs[i]).cpu().numpy()[0]
                    preds.append({f: float(m["ns"].denormalize_scalar(f, dn[j]))
                                   for j, f in enumerate(SCALAR_TARGET_FIELDS)})
                score = ensemble_statistics(preds, normalizers=normalizers).disagreement
                per_step.append(score)
                traj_scores.append(score)
            per_traj.append(float(np.mean(traj_scores)))
    return np.array(per_step), np.array(per_traj)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-training", action="store_true",
                         help="Checkpoint'ler zaten varsa yalnızca kalibrasyon yap.")
    args = parser.parse_args()

    device = get_device()

    if not args.skip_training:
        for seed in SEEDS:
            out = ensemble_dir(seed)
            if os.path.exists(os.path.join(out, "model_config.json")):
                print(f"  atlandi (zaten var): tohum={seed}", flush=True)
                continue
            print(f"  eğitiliyor: ensemble tohum={seed} ...", flush=True)
            train_v3(DATA_DIR, out, seed=seed)

    members = []
    for seed in SEEDS:
        out = ensemble_dir(seed)
        if not os.path.exists(os.path.join(out, "model_config.json")):
            print(f"  UYARI: tohum={seed} checkpoint'i yok, ensemble'dan çıkarıldı")
            continue
        members.append(load_member(out, device))

    if len(members) < 2:
        sys.exit("ensemble için yeterli model yok")

    print(f"\nEnsemble üyesi: {len(members)} model")
    per_step, per_traj = rollout_disagreements(members, device)

    esik_step = calibrate_disagreement_threshold(per_step, DEFAULT_CALIBRATION_PERCENTILE)
    esik_traj = calibrate_disagreement_threshold(per_traj, DEFAULT_CALIBRATION_PERCENTILE)

    print(f"\n{'=' * 72}")
    print("DAĞILIM-İÇİ ANLAŞMAZLIK DAĞILIMI (test kümesi)")
    print("=" * 72)
    print(f"  adım bazında  : n={per_step.size}  ortalama={per_step.mean():.4f}  "
          f"medyan={np.median(per_step):.4f}  maks={per_step.max():.4f}")
    print(f"  trajectory    : n={per_traj.size}  ortalama={per_traj.mean():.4f}  "
          f"medyan={np.median(per_traj):.4f}  maks={per_traj.max():.4f}")
    print(f"\n  EŞİK (%{DEFAULT_CALIBRATION_PERCENTILE:.0f} yüzdelik):")
    print(f"    adım bazında : {esik_step:.4f}")
    print(f"    trajectory   : {esik_traj:.4f}")

    out_path = os.path.join(BASE_DIR, "models", "ensemble_calibration.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "n_members": len(members),
            "seeds": SEEDS[:len(members)],
            "percentile": DEFAULT_CALIBRATION_PERCENTILE,
            "threshold_step": esik_step,
            "threshold_trajectory": esik_traj,
            "in_distribution_step_mean": float(per_step.mean()),
            "in_distribution_traj_mean": float(per_traj.mean()),
            "data_dir": os.path.basename(DATA_DIR),
        }, f, indent=2)
    print(f"\nKalibrasyon kaydedildi: {os.path.relpath(out_path, BASE_DIR)}")


if __name__ == "__main__":
    main()
