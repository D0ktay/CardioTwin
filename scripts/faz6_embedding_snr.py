"""
FAZ 6 — GOMULU-UZAYI SINYAL/GURULTU ORANI (yeni teshis olcutu)
================================================================

NEDEN GEREKLI: bu projede tahminci (predictor) hep DECODER UZERINDEN
degerlendirildi. Decoder ise sapmayi MASKELIYOR -- olculdu (30 Agustos
2026): rollout gomulusu gercek gomuluden %2-5 sapiyor ama decoder o
yonlere duyarsiz oldugu icin skaler hatalar buyumuyor. Sonuc: tahmincinin
gercek kalitesi hicbir zaman dogrudan olculmedi.

Bu script tahminciyi DOGRUDAN, gomulu uzayinda olcer:

    sinyal   = |emb_gercek_t - emb_gercek_0|   (ilacin urettigi hareket)
    gurultu  = |emb_tahmin_t - emb_gercek_t|   (tahmincinin adim hatasi)
    SNR      = sinyal / gurultu

OLCULEN DEGER (dynamics_jepa3_v2newphys_seed0, test split):
    hastalar arasi yayilim            9.748
    trajectory ici gercek degisim     0.2379
    rollout sapmasi                   0.2192
    SNR                               1.09     <- tahminci sinyali ancak
                                                  kendi hatasi kadar tasiyor

Yorum: ilaca bagli hareket, gomulunun dinamik araliginin yalnizca ~%2.4'u.
Tahmincinin hatasi o hareketin ~%92'si. Bu, ham veride olculen orana da
uyuyor (trajectory ici hareket / hastalar arasi std: CO 0.101, EF 0.033,
EDV 0.015).

BUNUN PRATIK SONUCU: doğrudan modeli gecmek icin tahmincinin gomulu-uzayi
hatasi sinyalin ALTINA inmeli (SNR >> 1). Skaler MAE'ye bakarak bunu
gormek mumkun degil, cunku decoder maskeliyor.

DIKKAT -- DOGRUSAL SONDA TUZAGI: gercek gomululerde egitilen dogrusal bir
sonda ((emb_t - emb_0) -> delta hedef) test setinde decoder'dan COK daha
iyi (EF %17 vs %40) ama ROLLOUT gomululerinde cokuyor (%95). Sebep tam
olarak bu SNR: sonda FARKI kullaniyor ve sapma farkin buyuk kismi kadar.
Decoder MUTLAK gomuluye baktigi icin ayni sapma orada yalnizca %4.9 ve
ihmal edilebilir. Yani decoder "yetersiz" degil, SAGLAM.

Kullanim:
    python scripts/faz6_embedding_snr.py \
        --data data/transient_dataset_v2_newphys \
        --model-dirs models/dynamics_jepa3_v2newphys_seed0 ...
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

from worldmodel.learned_dynamics.model import (
    Encoder, GoalConditionedPredictor, StateAlphaGoalPredictor,
    RecurrentGoalPredictor, get_device,
)
from worldmodel.learned_dynamics.dataset import load_norm_stats_or_raise
from worldmodel.learned_dynamics.rollout_evaluate import _load_test_trajectories
from worldmodel.learned_dynamics.state_repr import build_state_vector

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")


def _tahminci(cfg, device):
    if cfg.get("recurrent", False):
        return RecurrentGoalPredictor(embedding_dim=cfg["embedding_dim"],
                                      hidden_dim=cfg["hidden_dim"],
                                      alpha_init=cfg["fixed_alpha"]).to(device)
    if cfg.get("state_alpha", False):
        return StateAlphaGoalPredictor(embedding_dim=cfg["embedding_dim"],
                                       hidden_dim=cfg["hidden_dim"],
                                       alpha_init=cfg["fixed_alpha"]).to(device)
    return GoalConditionedPredictor(embedding_dim=cfg["embedding_dim"],
                                    hidden_dim=cfg["hidden_dim"],
                                    fixed_alpha=cfg["fixed_alpha"]).to(device)


def olc(model_dir, trajs, norm, max_steps):
    device = get_device()
    with open(os.path.join(model_dir, "model_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    enc = Encoder(state_dim=cfg["state_dim"], hidden_dim=cfg["hidden_dim"],
                  embedding_dim=cfg["embedding_dim"]).to(device)
    gp = _tahminci(cfg, device)
    enc.load_state_dict(torch.load(os.path.join(model_dir, "encoder.pt"), map_location=device))
    gp.load_state_dict(torch.load(os.path.join(model_dir, "goal_predictor.pt"), map_location=device))
    enc.eval(); gp.eval()
    yinelemeli = cfg.get("recurrent", False)

    sinyal, gurultu, tabanlar = [], [], []
    adim_gurultu = {}
    with torch.no_grad():
        for fr in trajs:
            durumlar = np.array([
                norm.normalize_state(build_state_vector(
                    f["traj_p"], f["traj_v"], f["patient_covariates"],
                    current_hr=f["current_hr"])).astype(np.float32)
                for f in fr])
            gercek = enc(torch.from_numpy(durumlar).to(device))
            tabanlar.append(gercek[0].cpu().numpy())
            if cfg.get("delta_embedding", False):
                # D-JEPA'da calisma temsili FARK; sinyal/gurultu tanimi
                # AYNI kaliyor (|emb_t - emb_0| zaten farkin kendisi), bu
                # yuzden iki mimari dogrudan karsilastirilabilir.
                gercek = gercek - gercek[0:1]
            e = gercek[0:1]
            e_base = e
            gizli = gp.initial_hidden(1, device) if yinelemeli else None
            for j in range(1, min(max_steps, len(fr) - 1) + 1):
                a = norm.normalize_action(
                    np.array([[fr[j]["conc_mg_L"]]], dtype=np.float32)).astype(np.float32)
                a_t = torch.from_numpy(a).to(device)
                if yinelemeli:
                    e, _, gizli = gp(e, e_base, a_t, gizli)
                else:
                    e, _ = gp(e, e_base, a_t)
                s = float((gercek[j:j + 1] - gercek[0:1]).norm())
                g = float((e - gercek[j:j + 1]).norm())
                sinyal.append(s); gurultu.append(g)
                adim_gurultu.setdefault(j, []).append(g)
    T = np.array(tabanlar)
    return {
        "hastalar_arasi": float(np.linalg.norm(T.std(0))),
        "sinyal": float(np.mean(sinyal)),
        "gurultu": float(np.mean(gurultu)),
        "snr": float(np.mean(sinyal) / max(np.mean(gurultu), 1e-12)),
        "adim_gurultu": {k: float(np.mean(v)) for k, v in sorted(adim_gurultu.items())},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=str,
                    default=os.path.join(BASE_DIR, "data", "transient_dataset_v2_newphys"))
    ap.add_argument("--model-dirs", type=str, nargs="+", required=True)
    ap.add_argument("--max-steps", type=int, default=240)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    print(f"Veri: {os.path.basename(args.data)}")
    trajs = _load_test_trajectories(os.path.join(args.data, "dataset.npz"))
    norm = load_norm_stats_or_raise(args.data, model_dir=args.model_dirs[0])

    print(f"\n{'model':<34}{'hastalar_arasi':>16}{'sinyal':>10}{'gurultu':>10}{'SNR':>8}")
    print("-" * 80)
    hepsi = {}
    for md in args.model_dirs:
        r = olc(md, trajs, norm, args.max_steps)
        hepsi[os.path.basename(md)] = r
        print(f"{os.path.basename(md):<34}{r['hastalar_arasi']:>16.3f}"
              f"{r['sinyal']:>10.4f}{r['gurultu']:>10.4f}{r['snr']:>8.2f}")

    print("\nSNR = trajectory ici gercek gomulu degisimi / rollout sapmasi.")
    print("SNR <= 1: tahminci, tasimasi gereken sinyal kadar hata yapiyor.")
    print("Dogrudan modeli gecmek icin SNR'nin 1'in belirgin uzerine cikmasi gerekir.")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"data": args.data, "sonuc": hepsi}, f, indent=2, ensure_ascii=False)
        print(f"\nkaydedildi: {args.out}")


if __name__ == "__main__":
    main()
