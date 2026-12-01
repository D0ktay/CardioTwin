"""
FAZ 1.4 -- Alpha (karışım oranı) taraması
============================================

`GoalConditionedPredictor`'ın karışım oranı:

    embedding_{t+1} = (1 - alpha) * embedding_t + alpha * goal_embedding_t

`alpha = 0.7` bugüne kadar SABİT kullanıldı ama bu değerin nasıl seçildiği
belgelenmemişti. Bu deney 0.3 / 0.5 / 0.7 değerlerini 3 tohumla karşılaştırır.

NEDEN ERKEN/GEÇ PENCERE AYRI RAPORLANIYOR: daha önce alpha hakkında iki
çelişkili gözlem yapıldı. "α=0.7 gecikme yaratıyor" teorisi kuruldu, sonra
ölçümle ÇÜRÜTÜLDÜ: alpha DÜŞÜRÜLÜNCE erken pencere İYİLEŞTİ (α=0.3'te ilk
adımlarda EF R² 0.984-0.991, α=0.7'de 0.956-0.981) -- yani teorinin tam
tersi yön. Ama o ölçüm yalnızca havuzlanmış R²'ye bakıyordu ve erken/geç
dengesini gizliyordu.

Bu yüzden burada üç metrik ayrı raporlanıyor:
  * erken pencere: ilk 4 kare (ilaç konsantrasyonunun en hızlı değiştiği an)
  * geç pencere:   son 4 kare (etkinin söndüğü, uzun-ufuk kararlılığı)
  * havuzlanmış:   tüm 16 kare

KARAR, FAZ 1.1'in istatistiksel çerçevesiyle verilir.

Kullanım:
    python scripts/faz14_alpha_sweep_experiment.py
"""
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
from worldmodel.evaluation.paired_stats import compare_paired_errors, meets_adoption_threshold

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
# Veri dizini ORTAM DEGISKENIYLE degistirilebilir -- gece kosumu (FAZ 2)
# ayni deneyi YENI fizikli veriyle tekrarlamak icin bunu kullaniyor.
DATA_DIR = os.environ.get(
    "VIVAX_EXPERIMENT_DATA_DIR",
    os.path.join(BASE_DIR, "data", "transient_dataset_large"))
SEEDS = [0, 1, 2]
ALPHAS = [0.3, 0.5, 0.7]        # 0.7 = mevcut varsayılan (referans, listede SON)
EARLY_WINDOW = 4                 # ilk 4 kare
LATE_WINDOW = 4                  # son 4 kare
MAX_STEPS = 16

# Çıktı adlarına veri kümesi eki -- gece koşumu aynı deneyi YENİ veriyle
# tekrarlıyor; ek olmasa eski sonuçların ÜZERİNE yazar ve eski/yeni
# karşılaştırması kaybolurdu.
_DATA_TAG = "" if DATA_DIR.endswith("transient_dataset_large") else "_" + os.path.basename(DATA_DIR)


def per_trajectory_windowed_mae(out_dir, max_steps=MAX_STEPS):
    """
    Trajectory başına, ÜÇ pencerede ayrı MAE döndürür:
    {"erken": {alan: [traj başına]}, "gec": {...}, "havuz": {...}}
    """
    device = get_device()
    norm = load_norm_stats_or_raise(DATA_DIR, model_dir=out_dir)
    with open(os.path.join(out_dir, "model_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    enc = Encoder(state_dim=cfg["state_dim"], hidden_dim=cfg["hidden_dim"],
                   embedding_dim=cfg["embedding_dim"]).to(device)
    gp = GoalConditionedPredictor(embedding_dim=cfg["embedding_dim"], hidden_dim=cfg["hidden_dim"],
                                   fixed_alpha=cfg["fixed_alpha"]).to(device)
    dec = DecoderHead(embedding_dim=cfg["embedding_dim"], hidden_dim=cfg["hidden_dim"]).to(device)
    enc.load_state_dict(torch.load(os.path.join(out_dir, "encoder.pt"), map_location=device))
    gp.load_state_dict(torch.load(os.path.join(out_dir, "goal_predictor.pt"), map_location=device))
    dec.load_state_dict(torch.load(os.path.join(out_dir, "decoder.pt"), map_location=device))
    enc.eval(); gp.eval(); dec.eval()

    trajs = _load_test_trajectories(os.path.join(DATA_DIR, "dataset.npz"))
    out = {w: {f: [] for f in SCALAR_TARGET_FIELDS} for w in ("erken", "gec", "havuz")}

    with torch.no_grad():
        for frames in trajs:
            s0 = build_state_vector(frames[0]["traj_p"], frames[0]["traj_v"],
                                     frames[0]["patient_covariates"],
                                     current_hr=frames[0]["current_hr"])
            e = enc(torch.from_numpy(norm.normalize_state(s0).astype(np.float32)
                                     ).unsqueeze(0).to(device))
            e_base = e
            n_steps = min(max_steps, len(frames) - 1)
            per_step = {f: [] for f in SCALAR_TARGET_FIELDS}
            for step in range(1, n_steps + 1):
                a = norm.normalize_action(
                    np.array([[frames[step]["conc_mg_L"]]], dtype=np.float32)).astype(np.float32)
                e, _ = gp(e, e_base, torch.from_numpy(a).to(device))
                dn = dec(e).cpu().numpy()[0]
                for i, f in enumerate(SCALAR_TARGET_FIELDS):
                    per_step[f].append(abs(frames[step]["scalars"][f] -
                                            float(norm.denormalize_scalar(f, dn[i]))))
            for f in SCALAR_TARGET_FIELDS:
                arr = np.array(per_step[f])
                out["erken"][f].append(float(arr[:EARLY_WINDOW].mean()))
                out["gec"][f].append(float(arr[-LATE_WINDOW:].mean()))
                out["havuz"][f].append(float(arr.mean()))
    return out


def main():
    results = {}
    for alpha in ALPHAS:
        results[alpha] = {}
        for seed in SEEDS:
            out_dir = os.path.join(BASE_DIR, "models", f"faz14_alpha{alpha}_seed{seed}{_DATA_TAG}")
            print(f"  eğitiliyor: alpha={alpha} tohum={seed} ...", flush=True)
            train_v3(DATA_DIR, out_dir, alpha=alpha, seed=seed)
            results[alpha][seed] = per_trajectory_windowed_mae(out_dir)

    # --- pencere bazlı ortalama tablo ---
    for window, baslik in [("erken", f"ERKEN PENCERE (ilk {EARLY_WINDOW} kare)"),
                            ("gec", f"GEÇ PENCERE (son {LATE_WINDOW} kare)"),
                            ("havuz", "HAVUZLANMIŞ (16 kare)")]:
        print(f"\n{'=' * 78}")
        print(f"{baslik} -- ortalama MAE (3 tohum)")
        print("=" * 78)
        print(f"{'alan':<7}" + "".join(f"alpha={a:<11}" for a in ALPHAS))
        for f in SCALAR_TARGET_FIELDS:
            row = f"{f:<7}"
            for a in ALPHAS:
                m = np.mean([np.mean(results[a][s][window][f]) for s in SEEDS])
                row += f"{m:<17.4f}"
            print(row)

    # --- KARAR: referans alpha=0.7 ---
    reference = 0.7
    for cand in [a for a in ALPHAS if a != reference]:
        print(f"\n\n{'=' * 92}")
        print(f"İSTATİSTİKSEL KARAR -- alpha={reference} (A, mevcut) vs "
              f"alpha={cand} (B, aday), 3 tohum")
        print("=" * 92)
        for window in ("erken", "gec", "havuz"):
            print(f"  [{window}]")
            for f in SCALAR_TARGET_FIELDS:
                comps = [compare_paired_errors(results[reference][s][window][f],
                                                results[cand][s][window][f], seed=s)
                         for s in SEEDS]
                karar, gerekce = meets_adoption_threshold(comps)
                ort = np.mean([c.mean_diff for c in comps])
                print(f"    {f:<5} fark={ort:+.4f}  "
                      f"{'BENİMSE' if karar else 'BENİMSEME'} -- {gerekce}")

    with open(os.path.join(BASE_DIR, "logs", f"faz14_alpha_sweep{_DATA_TAG}.json"), "w",
               encoding="utf-8") as fh:
        json.dump({str(a): {str(s): results[a][s] for s in SEEDS} for a in ALPHAS},
                   fh, indent=2)
    print("\nJSON: logs/faz14_alpha_sweep.json")


if __name__ == "__main__":
    main()
