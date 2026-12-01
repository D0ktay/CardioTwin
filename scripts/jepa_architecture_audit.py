"""
JEPA MİMARİ DENETİMİ (2026-08-25)
====================================

Literatürdeki JEPA / nöral vekil-model (surrogate) pratiğine karşı, bu
projedeki uygulamanın SOMUT ölçümlerle denetlenmesi. Her kontrol bir
"iddia" değil, çalıştırılabilir bir ölçüm -- kusur varsa sayıyla görünür.

Kontroller:

  A. BİLGİSEL ÇÖKME (informational collapse). VICReg'in ÜÇ terimi var
     (değişmezlik, varyans, KOVARYANS); bu projede yalnızca varyans terimi
     var (`train_jepa.py::variance_regularization`). Kovaryans terimi,
     literatürde "bilgisel çökmeyi önlemek için kritik" olarak
     tanımlanıyor: boyutlar birbirinin kopyası hâline gelirse varyans
     yüksek kalır ama gerçek bilgi boyutu düşer. Ölçüm: embedding
     boyutları arası mutlak korelasyon ortalaması ve "etkin rank"
     (effective rank).

  B. EMBEDDING KAYMASI (drift). Literatürde ıraksamanın tipik sebebi,
     gizli temsilin decoder'ın alışık olduğu aralığın DIŞINA kayması.
     Ölçüm: eğitim ilerledikçe embedding normunun büyümesi.

  C. ROLLOUT DAĞILIM KAYMASI (exposure bias). Model eğitimde HEP gerçek
     durumdan başlıyor, çıkarımda kendi tahminini besliyor. Ölçüm:
     otoregresif rollout sırasında embedding'in, eğitimde görülen
     embedding dağılımından ne kadar uzaklaştığı (z-skor).

  D. TAHMİN EDİCİ SİMETRİSİ. Literatür, predictor'ın "hafif ve asimetrik"
     olmasını, kimlik (identity) eşlemesine kaçmasını engellemek için
     öneriyor. Ölçüm: predictor'ın ürettiği deltanın büyüklüğü -- sıfıra
     çok yakınsa model fiilen "hiçbir şey değişmiyor" diyor.

Kullanım:
    python scripts/jepa_architecture_audit.py
    python scripts/jepa_architecture_audit.py --model-dir models/... --data ...
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
from torch.utils.data import DataLoader

from worldmodel.learned_dynamics.transient_dataset import TransientDynamicsDataset
from worldmodel.learned_dynamics.model import (
    Encoder, Predictor, GoalConditionedPredictor, DecoderHead, get_device, predict_next_embedding,
)
from worldmodel.learned_dynamics.state_repr import SCALAR_TARGET_FIELDS, build_state_vector
from worldmodel.learned_dynamics.dataset import load_norm_stats_or_raise
from worldmodel.learned_dynamics.rollout_evaluate import _load_test_trajectories

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")


def effective_rank(matrix: np.ndarray) -> float:
    """Etkin rank (Roy & Vetterli): tekil değerlerin olasılık dağılımının
    entropisinin üsteli. N boyutlu bir embedding'de değer N'e yakınsa
    boyutlar bağımsız, 1'e yakınsa hepsi aynı bilgiyi taşıyor."""
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(centered, compute_uv=False)
    sv = sv[sv > 1e-12]
    if sv.size == 0:
        return 0.0
    p = sv / sv.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def load_model(model_dir, device):
    with open(os.path.join(model_dir, "model_config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    enc = Encoder(state_dim=cfg["state_dim"], hidden_dim=cfg["hidden_dim"],
                   embedding_dim=cfg["embedding_dim"]).to(device)
    enc.load_state_dict(torch.load(os.path.join(model_dir, "encoder.pt"), map_location=device))
    dec = DecoderHead(embedding_dim=cfg["embedding_dim"], hidden_dim=cfg["hidden_dim"]).to(device)
    dec.load_state_dict(torch.load(os.path.join(model_dir, "decoder.pt"), map_location=device))
    goal_path = os.path.join(model_dir, "goal_predictor.pt")
    if os.path.exists(goal_path):
        pred = GoalConditionedPredictor(embedding_dim=cfg["embedding_dim"], hidden_dim=cfg["hidden_dim"],
                                         fixed_alpha=cfg.get("fixed_alpha")).to(device)
        pred.load_state_dict(torch.load(goal_path, map_location=device))
        kind = "goal"
    else:
        pred = Predictor(embedding_dim=cfg["embedding_dim"], hidden_dim=cfg["hidden_dim"]).to(device)
        pred.load_state_dict(torch.load(os.path.join(model_dir, "predictor.pt"), map_location=device))
        kind = "delta"
    enc.eval(); pred.eval(); dec.eval()
    return enc, pred, dec, cfg, kind


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=str,
                         default=os.path.join(BASE_DIR, "models", "dynamics_jepa3_goal_joint_seed0"))
    parser.add_argument("--data", type=str,
                         default=os.path.join(BASE_DIR, "data", "transient_dataset_large"))
    args = parser.parse_args()

    device = get_device()
    enc, pred, dec, cfg, kind = load_model(args.model_dir, device)
    norm_stats = load_norm_stats_or_raise(args.data, model_dir=args.model_dir)
    npz = os.path.join(args.data, "dataset.npz")

    print(f"Model: {os.path.basename(args.model_dir)}  (predictor tipi: {kind}, "
          f"embedding boyutu: {cfg['embedding_dim']})")
    print(f"Veri:  {os.path.basename(args.data)}\n")

    train_ds = TransientDynamicsDataset(npz, split="train", norm_stats=norm_stats)
    loader = DataLoader(train_ds, batch_size=256, shuffle=False)

    embs, deltas = [], []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= 12:
                break
            state = batch["state"].to(device)
            action = batch["action"].to(device)
            baseline = batch["baseline_state"].to(device)
            e = enc(state)
            embs.append(e.cpu().numpy())
            if kind == "goal":
                nxt, _ = pred(e, enc(baseline), action)
            else:
                nxt = predict_next_embedding(pred, e, action)
            deltas.append((nxt - e).cpu().numpy())
    E = np.concatenate(embs, axis=0)
    D = np.concatenate(deltas, axis=0)

    # ---------- A. bilgisel çökme ----------
    print("=" * 84)
    print("A. BİLGİSEL ÇÖKME (kovaryans terimi eksikliğinin ölçülmesi)")
    print("=" * 84)
    dim = E.shape[1]
    corr = np.corrcoef(E, rowvar=False)
    off = corr[~np.eye(dim, dtype=bool)]
    off = off[np.isfinite(off)]
    er = effective_rank(E)
    per_dim_std = E.std(axis=0)
    print(f"  embedding boyutu             : {dim}")
    print(f"  ETKİN RANK                   : {er:.1f} / {dim}  "
          f"(= gerçekte kullanılan bağımsız boyut sayısı)")
    print(f"  boyutlar arası |korelasyon|  : ortalama {np.abs(off).mean():.3f}, "
          f"maks {np.abs(off).max():.3f}")
    print(f"  |korelasyon| > 0.9 olan çift : {int((np.abs(off) > 0.9).sum() // 2)} "
          f"(fiilen aynı bilgiyi taşıyan boyut çiftleri)")
    print(f"  boyut başına std             : min {per_dim_std.min():.3f}, "
          f"ortalama {per_dim_std.mean():.3f}, maks {per_dim_std.max():.3f}")
    print(f"  std < 1.0 olan boyut         : {int((per_dim_std < 1.0).sum())} / {dim}  "
          f"(varyans cezasının hedefi 1.0)")
    verdict_a = "KUSUR VAR" if er < dim * 0.5 else "kabul edilebilir"
    print(f"\n  -> {verdict_a}: etkin rank, nominal boyutun %{100 * er / dim:.0f}'i.")

    # ---------- B. embedding kayması ----------
    print("\n" + "=" * 84)
    print("B. EMBEDDING BÜYÜKLÜĞÜ (ıraksama riski)")
    print("=" * 84)
    norms = np.linalg.norm(E, axis=1)
    print(f"  ||embedding||  : ortalama {norms.mean():.2f}, "
          f"medyan {np.median(norms):.2f}, maks {norms.max():.2f}")
    print(f"  eleman büyüklüğü ortalaması: {np.abs(E).mean():.3f}")
    print(f"  (L2 cezası {cfg.get('embedding_l2_weight', 'yok')} ile SOFT sınırlanıyor -- "
          f"HARD bir sınır (ör. normalizasyon katmanı) YOK)")

    # ---------- C. rollout dağılım kayması ----------
    print("\n" + "=" * 84)
    print("C. ROLLOUT DAĞILIM KAYMASI (exposure bias)")
    print("=" * 84)
    mu, sd = E.mean(axis=0), E.std(axis=0) + 1e-8
    trajs = _load_test_trajectories(npz)
    per_step_z = {}
    with torch.no_grad():
        for frames in trajs:
            s0 = build_state_vector(frames[0]["traj_p"], frames[0]["traj_v"],
                                     frames[0]["patient_covariates"], current_hr=frames[0]["current_hr"])
            s0n = norm_stats.normalize_state(s0).astype(np.float32)
            e = enc(torch.from_numpy(s0n).unsqueeze(0).to(device))
            e_base = e
            for step in range(1, min(16, len(frames) - 1) + 1):
                a = norm_stats.normalize_action(
                    np.array([[frames[step]["conc_mg_L"]]], dtype=np.float32)).astype(np.float32)
                at = torch.from_numpy(a).to(device)
                e = pred(e, e_base, at)[0] if kind == "goal" else predict_next_embedding(pred, e, at)
                z = np.abs((e.cpu().numpy()[0] - mu) / sd).mean()
                per_step_z.setdefault(step, []).append(z)
    steps = sorted(per_step_z)
    print("  Otoregresif rollout embedding'inin EĞİTİM dağılımına ortalama |z| uzaklığı:")
    for s in [steps[0], steps[len(steps) // 2], steps[-1]]:
        print(f"    adım {s:2d} ({s * 2.5:4.1f} dk): |z| = {np.mean(per_step_z[s]):.3f}")
    drift = np.mean(per_step_z[steps[-1]]) / max(np.mean(per_step_z[steps[0]]), 1e-9)
    print(f"  son adım / ilk adım oranı: {drift:.2f}x")
    verdict_c = "KUSUR VAR" if drift > 1.5 else "kabul edilebilir"
    print(f"\n  -> {verdict_c}: rollout ilerledikçe embedding eğitim dağılımından "
          f"{'UZAKLAŞIYOR' if drift > 1.5 else 'belirgin şekilde uzaklaşmıyor'}.")

    # ---------- D. predictor deltası ----------
    print("\n" + "=" * 84)
    print("D. TAHMİN EDİCİNİN ÜRETTİĞİ DEĞİŞİM")
    print("=" * 84)
    dn = np.linalg.norm(D, axis=1)
    ratio = dn.mean() / max(norms.mean(), 1e-9)
    print(f"  ||delta||       : ortalama {dn.mean():.4f}")
    print(f"  ||delta|| / ||embedding||: {ratio:.4f}")
    verdict_d = ("KUSUR VAR -- fiilen kimlik eşlemesi" if ratio < 0.01
                 else "kabul edilebilir")
    print(f"\n  -> {verdict_d}")

    print("\n" + "=" * 84)
    print("ÖZET")
    print("=" * 84)
    print(f"  A bilgisel çökme      : {verdict_a}")
    print(f"  B embedding büyüklüğü : bilgi (yukarıdaki sayılara bakın)")
    print(f"  C rollout kayması     : {verdict_c}")
    print(f"  D predictor deltası   : {verdict_d}")


if __name__ == "__main__":
    main()
