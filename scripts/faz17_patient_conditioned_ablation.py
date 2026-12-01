"""
Faz 17 -- HASTA-KOŞULLU v5.1: 2x2 ablasyon, GERÇEK rejimde
==============================================================

SORU: `model_v5.py`'deki iki çarpımsal hasta-koşullandırma yolu, JEPA v4'ün
(jepa21) KENDİ eğitim rejiminde gerçek kazanç veriyor mu?

2x2 (encoder x tahminci):

           |  GoalConditionedPredictor   |  PatientGoalPredictor (YENİ)
  ---------+-----------------------------+------------------------------
  Encoder  |  A = v4/jepa21 tarifi        |  B = hasta-kazançlı hedef
  FiLM…    |  C = FiLM encoder            |  D = ikisi birlikte

TÜM DÖRDÜ BURADA, AYNI DÖNGÜDE, AYNI TOHUMLARLA eğitilir -- temel çizgi
DIŞARIDAN alınmaz. (`faz12` temel çizgiyi sabit sayı olarak almıştı; aynı
kodda yeniden eğitmek veri yükleme/normalizasyon/rollout farklarından gelen
gizli confound'ları tamamen kaldırır.)

REJİM (JEPA_SYSTEM_REPORT §18.21-18.23, v4/jepa21 ile birebir):
  veri=transient_dataset_v3_lag, fark-gömülü (D-JEPA), delta-decoder,
  alpha=0.221, lr=1e-5, kovaryans ağırlığı=0.04, 240 adım rollout.

ÖNGÖRÜ (faz16'da ÖLÇÜLDÜ, deneyden ÖNCE yazıldı -- yanlışlanabilir olsun
diye): doz kontrol edildikten sonra hasta kovaryatları yanıt kazancının
EDV'de +0.192, ESV'de +0.138 R2'sini açıklıyor; CO'da +0.032, EF'de +0.016,
nabızda -0.002. Dolayısıyla B/D, EDV ve ESV'de KAZANMALI, nabızda NÖTR
kalmalı. Nabızda kayıp çıkarsa mekanizma açıklamamız YANLIŞ demektir.

SIZINTI: rollout SADECE frame 0'ın durumunu (ilaç ÖNCESİ, gözlenebilir
taban) ve `conc_mg_L`'yi (PK modelinden gelen aksiyon, CircAdapt çıktısı
DEĞİL) kullanır. t>0'daki hiçbir CircAdapt çıktısı girdiye girmez;
`fr[st]["scalars"]` yalnızca HATA hesabında (hedef olarak) kullanılır.
Bkz. `scripts/faz18_leakage_audit.py`.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from torch.utils.data import DataLoader

from worldmodel.learned_dynamics.transient_dataset import TransientDynamicsDataset
from worldmodel.learned_dynamics.model import (
    Encoder, GoalConditionedPredictor, DecoderHead, update_target_encoder,
    DEFAULT_EMBEDDING_DIM, DEFAULT_HIDDEN_DIM,
)
from worldmodel.learned_dynamics.model_v5 import FiLMDualStreamEncoder, PatientGoalPredictor
from worldmodel.learned_dynamics.train_jepa import (
    variance_regularization, VARIANCE_LOSS_WEIGHT, covariance_regularization,
)
from worldmodel.learned_dynamics.train_decoder import scalars_to_tensor
from worldmodel.learned_dynamics.state_repr import (
    TRANSIENT_STATE_DIM, PATIENT_COVARIATE_DIM, SCALAR_TARGET_FIELDS, build_state_vector,
)
from worldmodel.learned_dynamics.rollout_evaluate import _load_test_trajectories

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COVARIATE_OFFSET = 200
ALPHA = 0.221
LR = 1e-5
COV_WEIGHT = 0.04

# encoder_film, predictor_patient, patient_alpha
VARYANTLAR = {
    "A_temel":            (False, False, False),
    "B_hasta_kazanci":    (False, True,  False),
    "C_film_encoder":     (True,  False, False),
    "D_ikisi_birlikte":   (True,  True,  False),
}


def _kur(film, hasta, p_alpha, state_dim, device):
    enc_cls = (lambda: FiLMDualStreamEncoder(state_dim=state_dim, hidden_dim=DEFAULT_HIDDEN_DIM,
                                             embedding_dim=DEFAULT_EMBEDDING_DIM)) if film else \
              (lambda: Encoder(state_dim=state_dim, hidden_dim=DEFAULT_HIDDEN_DIM,
                               embedding_dim=DEFAULT_EMBEDDING_DIM))
    encoder = enc_cls().to(device)
    target_encoder = enc_cls().to(device)
    target_encoder.load_state_dict(encoder.state_dict())
    for p in target_encoder.parameters():
        p.requires_grad_(False)
    if hasta:
        gp = PatientGoalPredictor(embedding_dim=DEFAULT_EMBEDDING_DIM, hidden_dim=DEFAULT_HIDDEN_DIM,
                                  fixed_alpha=ALPHA, patient_alpha=p_alpha).to(device)
    else:
        gp = GoalConditionedPredictor(embedding_dim=DEFAULT_EMBEDDING_DIM,
                                      hidden_dim=DEFAULT_HIDDEN_DIM, fixed_alpha=ALPHA).to(device)
    dec = DecoderHead(embedding_dim=DEFAULT_EMBEDDING_DIM, hidden_dim=DEFAULT_HIDDEN_DIM).to(device)
    return encoder, target_encoder, gp, dec


def _ileri(gp, hasta, z, z_base, a, cov):
    return gp(z, z_base, a, cov) if hasta else gp(z, z_base, a)


def egit_ve_degerlendir(varyant, seed, data_dir, out_dir, epochs, max_steps, log,
                        gain_lr_mult=1.0):
    film, hasta, p_alpha = VARYANTLAR[varyant]
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cpu")
    npz = os.path.join(data_dir, "dataset.npz")

    train_ds = TransientDynamicsDataset(npz, split="train")
    val_ds = TransientDynamicsDataset(npz, split="val", norm_stats=train_ds.norm_stats)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    norm = train_ds.norm_stats
    os.makedirs(out_dir, exist_ok=True)
    norm.save(os.path.join(out_dir, "norm_stats.json"))

    encoder, target_encoder, gp, dec = _kur(film, hasta, p_alpha, TRANSIENT_STATE_DIM, device)
    # KAZANC YOLUNA AYRI OGRENME ORANI (faz21 tanisina karsilik).
    # faz21 olctu: kazanc agi kapasitesinin %74'unu kovaryat katkisi SIFIR olan
    # nabza, yalnizca %8'ini katkisi +0.192 olan EDV'ye ayiriyor -- yani kolay
    # (nabiz) yapiyi bulup zor (EDV/ESV) yapiyi aramayi birakiyor. lr=1e-5 ve
    # en iyi epoch=1 oldugu icin bu yollarin toplam hareket butcesi cok kucuk.
    # gain_lr_mult>1, o butceyi SADECE bu yollar icin buyutur; gerisi AYNI kalir,
    # boylece fark kesin olarak bu degisiklige atfedilebilir.
    _kazanc_adlari = ("gain_net", "gamma_net", "alpha_net")
    _kazanc, _digerleri = [], []
    for m in (encoder, gp, dec):
        for ad, prm in m.named_parameters():
            (_kazanc if ad.split(".")[0] in _kazanc_adlari else _digerleri).append(prm)
    if gain_lr_mult != 1.0 and _kazanc:
        opt = torch.optim.Adam([{"params": _digerleri, "lr": LR},
                                {"params": _kazanc, "lr": LR * gain_lr_mult}])
        log(f"      (kazanc yolu lr = {LR * gain_lr_mult:.1e}, {len(_kazanc)} tensor)")
    else:
        opt = torch.optim.Adam(_digerleri + _kazanc, lr=LR)

    best_val, best_epoch, diverged = float("inf"), -1, False
    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        encoder.train(); gp.train(); dec.train()
        toplam, nb = 0.0, 0
        for batch in train_loader:
            state = batch["state"].to(device)
            action = batch["action"].to(device)
            next_state = batch["next_state"].to(device)
            baseline_state = batch["baseline_state"].to(device)
            base_t = scalars_to_tensor(batch["base_scalars"], norm).to(device)
            drug_t = scalars_to_tensor(batch["drug_scalars"], norm).to(device)
            taban_t = scalars_to_tensor(batch["baseline_scalars"], norm).to(device)
            base_t, drug_t = base_t - taban_t, drug_t - taban_t
            cov = state[:, COVARIATE_OFFSET:COVARIATE_OFFSET + PATIENT_COVARIATE_DIM]

            # D-JEPA: fark gömülüsü, iki geçiş de gradyan taşır (ikiz ağ).
            z = encoder(state) - encoder(baseline_state)
            z_base = torch.zeros_like(z)
            pred, _ = _ileri(gp, hasta, z, z_base, action, cov)
            with torch.no_grad():
                hedef = target_encoder(next_state) - target_encoder(baseline_state)

            kayip = (torch.nn.functional.mse_loss(pred, hedef)
                     + VARIANCE_LOSS_WEIGHT * variance_regularization(z)
                     + 0.5 * (torch.nn.functional.mse_loss(dec(z), base_t)
                              + torch.nn.functional.mse_loss(dec(pred), drug_t))
                     + COV_WEIGHT * covariance_regularization(z))
            opt.zero_grad()
            kayip.backward()
            opt.step()
            update_target_encoder(target_encoder, encoder, momentum=0.99)
            toplam += kayip.item(); nb += 1

        ort = toplam / max(nb, 1)
        if not np.isfinite(ort) or ort > 1e6:
            diverged = True
            log(f"      seed {seed} {varyant}: epoch {epoch} IRAKSADI, duruluyor")
            break

        encoder.eval(); gp.eval(); dec.eval()
        vs, vn = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                state = batch["state"].to(device)
                baseline_state = batch["baseline_state"].to(device)
                cov = state[:, COVARIATE_OFFSET:COVARIATE_OFFSET + PATIENT_COVARIATE_DIM]
                z = encoder(state) - encoder(baseline_state)
                pred, _ = _ileri(gp, hasta, z, torch.zeros_like(z), batch["action"].to(device), cov)
                hedef = target_encoder(batch["next_state"].to(device)) - target_encoder(baseline_state)
                vs += torch.nn.functional.mse_loss(pred, hedef).item(); vn += 1
        val = vs / max(vn, 1)
        if val < best_val:
            best_val, best_epoch = val, epoch
            torch.save(encoder.state_dict(), os.path.join(out_dir, "encoder.pt"))
            torch.save(gp.state_dict(), os.path.join(out_dir, "goal_predictor.pt"))
            torch.save(dec.state_dict(), os.path.join(out_dir, "decoder.pt"))
        log(f"      seed {seed} {varyant}: epoch {epoch}/{epochs} "
            f"train={ort:.5f} val={val:.5f} {'*' if best_epoch == epoch else ' '} "
            f"({time.time() - t_ep:.0f} sn)")

    with open(os.path.join(out_dir, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump({"embedding_dim": DEFAULT_EMBEDDING_DIM, "hidden_dim": DEFAULT_HIDDEN_DIM,
                   "state_dim": TRANSIENT_STATE_DIM, "fixed_alpha": ALPHA,
                   "delta_embedding": True, "delta_decoder": True,
                   "film_encoder": film, "patient_goal": hasta, "patient_alpha": p_alpha,
                   "variant": varyant, "seed": seed, "best_val_loss": best_val,
                   "gain_lr_mult": gain_lr_mult,
                   "best_epoch": best_epoch, "diverged_early": diverged}, f, indent=2)

    # --- EN İYİ checkpoint'i diskten YENİDEN yükle (bellekteki son epoch DEĞİL)
    encoder2, _, gp2, dec2 = _kur(film, hasta, p_alpha, TRANSIENT_STATE_DIM, device)
    for ad, m in [("encoder", encoder2), ("goal_predictor", gp2), ("decoder", dec2)]:
        m.load_state_dict(torch.load(os.path.join(out_dir, ad + ".pt"), map_location=device))
        m.eval()

    test_trajs = _load_test_trajectories(npz)
    per_traj = {f: [] for f in SCALAR_TARGET_FIELDS}
    with torch.no_grad():
        for fr in test_trajs:
            s0 = build_state_vector(fr[0]["traj_p"], fr[0]["traj_v"], fr[0]["patient_covariates"],
                                    current_hr=fr[0]["current_hr"])
            s0n = norm.normalize_state(s0).astype(np.float32)
            s0t = torch.from_numpy(s0n).unsqueeze(0)
            z = encoder2(s0t) - encoder2(s0t)          # z_0 = 0 (D-JEPA)
            z_base = torch.zeros_like(z)
            cov = torch.from_numpy(
                s0n[COVARIATE_OFFSET:COVARIATE_OFFSET + PATIENT_COVARIATE_DIM]).unsqueeze(0)
            taban = [fr[0]["scalars"][f] for f in SCALAR_TARGET_FIELDS]
            h = {f: [] for f in SCALAR_TARGET_FIELDS}
            for st in range(1, min(max_steps, len(fr) - 1) + 1):
                a = norm.normalize_action(
                    np.array([[fr[st]["conc_mg_L"]]], dtype=np.float32)).astype(np.float32)
                z, _ = _ileri(gp2, hasta, z, z_base, torch.from_numpy(a), cov)
                cikti = dec2(z).numpy()[0]
                for i, f in enumerate(SCALAR_TARGET_FIELDS):
                    tahmin = taban[i] + float(cikti[i]) * norm.scalar_target_std[f]
                    h[f].append(abs(fr[st]["scalars"][f] - tahmin))
            for f in SCALAR_TARGET_FIELDS:
                per_traj[f].append(float(np.mean(h[f])))
    return {f: np.array(v) for f, v in per_traj.items()}, best_val, best_epoch, diverged


def cliffs_delta(x, y):
    """P(x>y) - P(x<y). Negatif = x daha KÜÇÜK (hata için DAHA İYİ)."""
    x, y = np.asarray(x), np.asarray(y)
    buyuk = (x[:, None] > y[None, :]).sum()
    kucuk = (x[:, None] < y[None, :]).sum()
    return (buyuk - kucuk) / (len(x) * len(y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(BASE_DIR, "data", "transient_dataset_v3_lag"))
    ap.add_argument("--epochs", type=int, default=8,
                    help="§18.23: bu rejimde en iyi epoch tipik olarak 1-6; 8 yeterli.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--max-steps", type=int, default=240)
    ap.add_argument("--variants", nargs="+", default=list(VARYANTLAR))
    ap.add_argument("--gain-lr-mult", type=float, default=1.0,
                    help="gain_net/gamma_net/alpha_net icin lr carpani (faz21 tanisi: "
                         "kazanc yolunun hareket butcesi cok kucuk kaliyor).")
    ap.add_argument("--out-root", default=os.path.join(BASE_DIR, "models", "faz17"))
    ap.add_argument("--results-json", default=os.path.join(BASE_DIR, "logs", "faz17_sonuc.json"))
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.results_json), exist_ok=True)
    log_yolu = args.results_json.replace(".json", ".log")

    def log(msg):
        print(msg, flush=True)
        with open(log_yolu, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    log(f"\n{'=' * 92}\nFAZ 17 -- hasta-koşullu 2x2 ablasyon | veri={os.path.basename(args.data)} "
        f"| epochs={args.epochs} | tohum={args.seeds}\n{'=' * 92}")

    sonuc = {}
    for varyant in args.variants:
        sonuc[varyant] = {}
        for seed in args.seeds:
            t0 = time.time()
            out_dir = os.path.join(args.out_root, f"{varyant}_seed{seed}")
            mae, bv, be, dv = egit_ve_degerlendir(varyant, seed, args.data, out_dir,
                                                  args.epochs, args.max_steps, log,
                                                  gain_lr_mult=args.gain_lr_mult)
            sonuc[varyant][seed] = {f: mae[f].tolist() for f in mae}
            log(f"  {varyant} seed{seed}: val={bv:.5f} (epoch {be}) iraksadi={dv} "
                f"| MAE " + " ".join(f"{f}={mae[f].mean():.4f}" for f in SCALAR_TARGET_FIELDS)
                + f" | {(time.time() - t0) / 60:.1f} dk")
            with open(args.results_json, "w", encoding="utf-8") as f:
                json.dump(sonuc, f)

    # ---------------- karşılaştırma ----------------
    from scipy.stats import wilcoxon
    temel = "A_temel"
    if temel not in sonuc:
        return
    log(f"\n{'=' * 92}\nKIYAS -- {temel}'e göre (negatif fark = DAHA İYİ)\n{'=' * 92}")
    for varyant in args.variants:
        if varyant == temel:
            continue
        log(f"\n--- {varyant} ---")
        log(f"  {'alan':6s} {'A (MAE)':>10s} {'yeni (MAE)':>11s} {'değişim':>9s} "
            f"{'p':>9s} {'ort δ':>8s} {'yön':>5s} {'en zayıf δ':>11s}  KARAR")
        for f in SCALAR_TARGET_FIELDS:
            a_all = np.concatenate([np.array(sonuc[temel][s][f]) for s in args.seeds])
            b_all = np.concatenate([np.array(sonuc[varyant][s][f]) for s in args.seeds])
            deltalar, yonler = [], 0
            for s in args.seeds:
                a_s = np.array(sonuc[temel][s][f]); b_s = np.array(sonuc[varyant][s][f])
                deltalar.append(cliffs_delta(b_s, a_s))
                yonler += int(b_s.mean() < a_s.mean())
            try:
                p = wilcoxon(a_all, b_all).pvalue
            except ValueError:
                p = float("nan")
            ort_d = float(np.mean(deltalar))
            zayif = min(deltalar, key=abs)
            # projenin benimseme eşiği: p<0.05 VE her tohumda |δ|>=0.33 VE yön 3/3
            benimse = (p < 0.05 and abs(zayif) >= 0.33 and yonler == len(args.seeds)
                       and ort_d < 0)
            log(f"  {f:6s} {a_all.mean():10.4f} {b_all.mean():11.4f} "
                f"{(b_all.mean() - a_all.mean()) / a_all.mean() * 100:+8.1f}% "
                f"{p:9.2e} {ort_d:+8.3f} {yonler}/{len(args.seeds):d} {zayif:+11.3f}  "
                f"{'BENIMSE' if benimse else ('iyilesme' if ort_d < 0 and yonler == len(args.seeds) else '-')}")

    log("\nÖNGÖRÜ KONTROLÜ (faz16): EDV/ESV'de kazanç, nabızda nötr bekleniyordu.")


if __name__ == "__main__":
    main()
