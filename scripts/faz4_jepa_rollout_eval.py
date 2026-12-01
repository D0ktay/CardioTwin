"""
FAZ 4 — JEPA otoregresif rollout degerlendirmesi (yeni hafizali veride)
========================================================================

`rollout_evaluate.py` serbest-formlu `Predictor`'i (predictor.pt) bekliyor;
JEPA 3.0 goal+joint ise `goal_predictor.pt` kaydediyor, o yuzden dogrudan
kullanilamiyor. Bu script ayni rollout mantigini goal-kosullu mimari icin
uyguluyor.

OLCULENLER (hepsi test split'inde, trajectory basina MAE'lerin ortalamasi):
  * JEPA otoregresif rollout -- frame 0'dan baslar, kendi ciktisini
    besleyerek 240 adim ilerler (ogretmen zorlamasi YOK)
  * persistence -- frame 0'i kopyala (ogrenilecek hareketin olcegi)
  * YUKSELEN / DUSEN kol ayrimi -- hafiza yalnizca konsantrasyonun
    yukselen kolunda is yapiyor (olculdu: karelerin %13.8'i). Doğrudan
    modelin ayni ayrimi ile karsilastirilabilir olsun diye ayri raporlanir.

Kullanim:
    python scripts/faz4_jepa_rollout_eval.py --data data/transient_dataset_v3_lag \
        --model-dirs models/dynamics_jepa3_v3lagcov_a0221_seed0 ...
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

import numpy as np
import torch

from worldmodel.learned_dynamics.dataset import load_norm_stats_or_raise
from worldmodel.learned_dynamics.model import (
    Encoder, DualStreamEncoder, GoalConditionedPredictor, StateAlphaGoalPredictor, RecurrentGoalPredictor,
    DecoderHead, get_device,
)
from worldmodel.learned_dynamics.rollout_evaluate import _load_test_trajectories
from worldmodel.learned_dynamics.state_repr import SCALAR_TARGET_FIELDS, build_state_vector

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")


def _pik_indeksi(fr):
    """Trajectory icinde konsantrasyonun zirve yaptigi kare -- yukselen/dusen ayrimi."""
    c = [f["conc_mg_L"] for f in fr]
    return int(np.argmax(c))


def rollout(model_dir, trajs, norm, max_steps, delta_decode=False):
    device = get_device()
    with open(os.path.join(model_dir, "model_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    # v4 (dual-stream): config'te "dual_stream": true varsa DualStreamEncoder
    # kullan -- eski (Encoder) yükleyicileri BİREBİR korunur (varsayılan yol).
    if cfg.get("dual_stream", False):
        enc = DualStreamEncoder(state_dim=cfg["state_dim"], hidden_dim=cfg["hidden_dim"],
                                embedding_dim=cfg["embedding_dim"],
                                covariate_dim=cfg.get("covariate_dim", 14),
                                patient_hidden_dim=cfg.get("patient_hidden_dim", 32)).to(device)
    else:
        enc = Encoder(state_dim=cfg["state_dim"], hidden_dim=cfg["hidden_dim"],
                      embedding_dim=cfg["embedding_dim"]).to(device)
    # C0/B' modelleri farkli sinifla kaydediliyor -- config'ten sec.
    if cfg.get("recurrent", False):
        gp = RecurrentGoalPredictor(embedding_dim=cfg["embedding_dim"],
                                    hidden_dim=cfg["hidden_dim"],
                                    alpha_init=cfg["fixed_alpha"]).to(device)
    elif cfg.get("state_alpha", False):
        gp = StateAlphaGoalPredictor(embedding_dim=cfg["embedding_dim"],
                                     hidden_dim=cfg["hidden_dim"],
                                     alpha_init=cfg["fixed_alpha"]).to(device)
    else:
        gp = GoalConditionedPredictor(embedding_dim=cfg["embedding_dim"],
                                      hidden_dim=cfg["hidden_dim"],
                                      fixed_alpha=cfg["fixed_alpha"]).to(device)
    dec = DecoderHead(embedding_dim=cfg["embedding_dim"], hidden_dim=cfg["hidden_dim"]).to(device)
    for ad, m in [("encoder", enc), ("goal_predictor", gp), ("decoder", dec)]:
        m.load_state_dict(torch.load(os.path.join(model_dir, ad + ".pt"), map_location=device))
        m.eval()

    tum = {f: [] for f in SCALAR_TARGET_FIELDS}
    yuk = {f: [] for f in SCALAR_TARGET_FIELDS}
    dus = {f: [] for f in SCALAR_TARGET_FIELDS}
    with torch.no_grad():
        for fr in trajs:
            pk = _pik_indeksi(fr)
            s0 = build_state_vector(fr[0]["traj_p"], fr[0]["traj_v"],
                                    fr[0]["patient_covariates"], current_hr=fr[0]["current_hr"])
            e = enc(torch.from_numpy(norm.normalize_state(s0).astype(np.float32)).unsqueeze(0).to(device))
            e_base = e
            if cfg.get("delta_embedding", False):
                # D-JEPA: calisma temsili z = enc(s_t) - enc(s_0), yani
                # z_0 SIFIR ve capa da sifir.
                e = torch.zeros_like(e)
                e_base = e
            # DELTA COZME: mutlak deger yerine BASELINE'A GORE DEGISIM.
            # Olculdu (30 Agustos): encoder+decoder dinamigi neredeyse
            # kusursuz koruyor (gercek/cozulen degisim korelasyonu
            # 0.91-0.98) ama hasta-basina SABIT bir kayma tasiyor; mutlak
            # cozmede bu kayma sinyali bogar. Fark alinca kayma dusuyor.
            with torch.no_grad():
                taban_cozum = dec(e_base).cpu().numpy()[0] if delta_decode else None
            taban_gercek = ([fr[0]["scalars"][f] for f in SCALAR_TARGET_FIELDS]
                            if delta_decode else None)
            # B': gizli durum 240 adim BOYUNCA tasinir.
            gizli = gp.initial_hidden(1, device) if cfg.get("recurrent", False) else None
            h = {f: [] for f in SCALAR_TARGET_FIELDS}
            hy = {f: [] for f in SCALAR_TARGET_FIELDS}
            hd = {f: [] for f in SCALAR_TARGET_FIELDS}
            for st in range(1, min(max_steps, len(fr) - 1) + 1):
                a = norm.normalize_action(np.array([[fr[st]["conc_mg_L"]]], dtype=np.float32)).astype(np.float32)
                a_t = torch.from_numpy(a).to(device)
                if cfg.get("recurrent", False):
                    e, _, gizli = gp(e, e_base, a_t, gizli)
                else:
                    e, _ = gp(e, e_base, a_t)
                cikti = dec(e).cpu().numpy()[0]
                for i, f in enumerate(SCALAR_TARGET_FIELDS):
                    if cfg.get("delta_decoder", False):
                        # Decoder ZATEN delta uretiyor. Normalize delta'nin
                        # ters donusumu yalnizca *sd (mu EKLENMEZ).
                        tahmin = (fr[0]["scalars"][f]
                                  + float(cikti[i]) * norm.scalar_target_std[f])
                    elif delta_decode:
                        tahmin = (taban_gercek[i]
                                  + float(norm.denormalize_scalar(f, cikti[i]))
                                  - float(norm.denormalize_scalar(f, taban_cozum[i])))
                    else:
                        tahmin = float(norm.denormalize_scalar(f, cikti[i]))
                    hata = abs(fr[st]["scalars"][f] - tahmin)
                    h[f].append(hata)
                    (hy if st <= pk else hd)[f].append(hata)
            for f in SCALAR_TARGET_FIELDS:
                tum[f].append(float(np.mean(h[f])))
                if hy[f]:
                    yuk[f].append(float(np.mean(hy[f])))
                if hd[f]:
                    dus[f].append(float(np.mean(hd[f])))
    return tum, yuk, dus


def persistence(trajs, max_steps):
    out = {f: [] for f in SCALAR_TARGET_FIELDS}
    for fr in trajs:
        h = {f: [] for f in SCALAR_TARGET_FIELDS}
        for st in range(1, min(max_steps, len(fr) - 1) + 1):
            for f in SCALAR_TARGET_FIELDS:
                h[f].append(abs(fr[st]["scalars"][f] - fr[0]["scalars"][f]))
        for f in SCALAR_TARGET_FIELDS:
            out[f].append(float(np.mean(h[f])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=str, default=os.path.join(BASE_DIR, "data", "transient_dataset_v3_lag"))
    ap.add_argument("--model-dirs", type=str, nargs="+", required=True)
    ap.add_argument("--max-steps", type=int, default=240)
    ap.add_argument("--delta-decode", action="store_true",
                    help="mutlak deger yerine baseline'a gore degisim coz")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    print(f"Veri: {os.path.basename(args.data)}")
    trajs = _load_test_trajectories(os.path.join(args.data, "dataset.npz"))
    print(f"  test trajectory: {len(trajs)}, kare/trajectory: {len(trajs[0])}")

    pers = persistence(trajs, args.max_steps)
    norm = load_norm_stats_or_raise(args.data, model_dir=args.model_dirs[0])

    tohumlar = {f: [] for f in SCALAR_TARGET_FIELDS}
    yuk_t = {f: [] for f in SCALAR_TARGET_FIELDS}
    dus_t = {f: [] for f in SCALAR_TARGET_FIELDS}
    for md in args.model_dirs:
        tum, yuk, dus = rollout(md, trajs, norm, args.max_steps, args.delta_decode)
        for f in SCALAR_TARGET_FIELDS:
            tohumlar[f].append(float(np.mean(tum[f])))
            yuk_t[f].append(float(np.mean(yuk[f])))
            dus_t[f].append(float(np.mean(dus[f])))
        print(f"  {os.path.basename(md)} bitti")

    print("\n" + "=" * 84)
    print(f"JEPA OTOREGRESIF ROLLOUT — {len(args.model_dirs)} tohum, {args.max_steps} adim"
          + ("  [DELTA COZME]" if args.delta_decode else "  [mutlak cozme]"))
    print("=" * 84)
    print(f"{'alan':<10}{'persistence':>13}{'JEPA':>18}{'sinyalin %':>13}{'durum':>16}")
    print("-" * 84)
    for f in SCALAR_TARGET_FIELDS:
        p = float(np.mean(pers[f]))
        a = np.array(tohumlar[f])
        oran = 100.0 * a.mean() / p if p > 0 else float("nan")
        print(f"{f:<10}{p:>13.4f}{a.mean():>11.4f}±{a.std():<6.4f}{oran:>12.0f}%"
              f"{('persistence ustu' if a.mean() < p else 'PERSISTENCE ALTI'):>16}")

    print("\nYUKSELEN / DUSEN KOL (hafiza yalnizca yukselen kolda is yapiyor)")
    print(f"{'alan':<10}{'yukselen':>12}{'dusen':>12}{'oran':>10}")
    for f in SCALAR_TARGET_FIELDS:
        y, d = float(np.mean(yuk_t[f])), float(np.mean(dus_t[f]))
        print(f"{f:<10}{y:>12.5f}{d:>12.5f}{y/max(d,1e-12):>9.1f}x")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"data": args.data, "model_dirs": args.model_dirs,
                       "persistence": {f: float(np.mean(pers[f])) for f in SCALAR_TARGET_FIELDS},
                       "jepa": tohumlar, "yukselen": yuk_t, "dusen": dus_t}, fh,
                      indent=2, ensure_ascii=False)
        print(f"\nkaydedildi: {args.out}")


if __name__ == "__main__":
    main()
