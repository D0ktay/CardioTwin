"""
Faz 19 -- AKSİYON ÖLÇEKLEMESİ: doğrusal z-skor mu, logaritmik mi?
====================================================================

BULUNAN KUSUR (8 Eylül, ölçüldü -- v1..v5'in HEPSİNİ etkiliyor):

`sample_dose_grid()` dozları BİLİNÇLİ OLARAK log-uniform çekiyor. Gerekçesi
kodda yazılı (`generate_dynamics_dataset.py`): aralık 3 kat büyüklük
kapsıyor, doğrusal örnekleme düşük-doz rejimini boş bırakırdı ve model o
rejimi hiç görmezdi.

Ama ağa verilen aksiyon `NormStats.normalize_action()` ile DOĞRUSAL
z-skorlanıyor. Ölçüldü (transient_dataset_v3_lag, 375.960 kare):

    conc_mg_L çarpıklığı (skew) = 3.05
    z-skor sonrası: örneklerin %68'i  z ∈ [-0.544, -0.187]  aralığında
                    (yani 0.36 z-birimlik bir dilime SIKIŞMIŞ)
                    kuyruk ise +6.71'e kadar uzanıyor

Yani log-uniform doz örneklemesiyle ÖZENLE yayılan düşük-doz rejimi, ağ
girdisinde yeniden tek bir dilime sıkıştırılıyor -- örnekleme kararının
amacı girdi katmanında geri alınıyor. Ağın ilk katmanı bu dilimde neredeyse
sabit bir girdi görüyor, gradyan sinyali orada çok küçük kalıyor.

DÜZELTME (bu script'te sınanan): aksiyonu ağa vermeden ÖNCE logaritmik
sıkıştır, SONRA z-skorla:
    a' = z_train( log(conc + eps) )
Bu, doz örneklemesinin log kararıyla TUTARLI hale getirir ve farmakolojide
standarttır (etki, konsantrasyonun logaritmasıyla yaklaşık doğrusaldır --
bkz. `pd.emax_effect` sigmoidinin log-konsantrasyonda doğrusallaşması).

`NormStats`/`TransientDynamicsDataset` DEĞİŞTİRİLMEZ -- dönüşüm burada,
yalnızca bu deneyde uygulanır (canlı modellerin hiçbiri etkilenmez).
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
from worldmodel.learned_dynamics.model_v5 import PatientGoalPredictor
from worldmodel.learned_dynamics.train_jepa import (
    variance_regularization, VARIANCE_LOSS_WEIGHT, covariance_regularization,
)
from worldmodel.learned_dynamics.train_decoder import scalars_to_tensor
from worldmodel.learned_dynamics.state_repr import (
    TRANSIENT_STATE_DIM, PATIENT_COVARIATE_DIM, SCALAR_TARGET_FIELDS, build_state_vector,
)
from worldmodel.learned_dynamics.rollout_evaluate import _load_test_trajectories
from faz17_patient_conditioned_ablation import cliffs_delta

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COV_OFFSET, ALPHA, LR, COV_W, EPS = 200, 0.221, 1e-5, 0.04, 1e-6


class LogAksiyon:
    """Ham conc_mg_L -> log -> z-skor. İstatistikler YALNIZCA train'den."""

    def __init__(self, ham_train_conc):
        l = np.log(np.asarray(ham_train_conc, dtype=np.float64) + EPS)
        self.mu, self.sd = float(l.mean()), float(max(l.std(), 1e-9))

    def __call__(self, ham):
        return ((np.log(np.asarray(ham, dtype=np.float64) + EPS) - self.mu) / self.sd).astype(np.float32)


def _ham_aksiyon(ds, norm):
    """Dataset normalize aksiyonu tutuyor; ham conc'u geri çöz."""
    return (np.asarray(ds.action_norm, dtype=np.float64) * np.asarray(norm.action_std)
            + np.asarray(norm.action_mean))


def egit(log_aksiyon, hasta_kazanci, seed, data_dir, out_dir, epochs, max_steps, log):
    torch.manual_seed(seed); np.random.seed(seed)
    npz = os.path.join(data_dir, "dataset.npz")
    tr = TransientDynamicsDataset(npz, split="train")
    va = TransientDynamicsDataset(npz, split="val", norm_stats=tr.norm_stats)
    norm = tr.norm_stats
    os.makedirs(out_dir, exist_ok=True)
    norm.save(os.path.join(out_dir, "norm_stats.json"))

    don = LogAksiyon(_ham_aksiyon(tr, norm)) if log_aksiyon else None

    def a_of(batch_action):
        """batch'in normalize aksiyonunu ham'a çevirip yeniden ölçekle."""
        if don is None:
            return batch_action
        ham = (batch_action.numpy().astype(np.float64) * np.asarray(norm.action_std)
               + np.asarray(norm.action_mean))
        return torch.from_numpy(don(ham))

    trl = DataLoader(tr, batch_size=64, shuffle=True)
    val = DataLoader(va, batch_size=64, shuffle=False)

    enc = Encoder(state_dim=TRANSIENT_STATE_DIM, hidden_dim=DEFAULT_HIDDEN_DIM,
                  embedding_dim=DEFAULT_EMBEDDING_DIM)
    tgt = Encoder(state_dim=TRANSIENT_STATE_DIM, hidden_dim=DEFAULT_HIDDEN_DIM,
                  embedding_dim=DEFAULT_EMBEDDING_DIM)
    tgt.load_state_dict(enc.state_dict())
    for p in tgt.parameters():
        p.requires_grad_(False)
    gp = (PatientGoalPredictor(embedding_dim=DEFAULT_EMBEDDING_DIM, hidden_dim=DEFAULT_HIDDEN_DIM,
                               fixed_alpha=ALPHA) if hasta_kazanci else
          GoalConditionedPredictor(embedding_dim=DEFAULT_EMBEDDING_DIM,
                                   hidden_dim=DEFAULT_HIDDEN_DIM, fixed_alpha=ALPHA))
    dec = DecoderHead(embedding_dim=DEFAULT_EMBEDDING_DIM, hidden_dim=DEFAULT_HIDDEN_DIM)
    opt = torch.optim.Adam(list(enc.parameters()) + list(gp.parameters()) + list(dec.parameters()), lr=LR)
    ileri = (lambda z, zb, a, c: gp(z, zb, a, c)) if hasta_kazanci else (lambda z, zb, a, c: gp(z, zb, a))

    en_iyi, en_ep = float("inf"), -1
    for ep in range(1, epochs + 1):
        t0 = time.time()
        enc.train(); gp.train(); dec.train()
        for b in trl:
            s, ns, bs = b["state"], b["next_state"], b["baseline_state"]
            a = a_of(b["action"])
            tb = scalars_to_tensor(b["baseline_scalars"], norm)
            base_t = scalars_to_tensor(b["base_scalars"], norm) - tb
            drug_t = scalars_to_tensor(b["drug_scalars"], norm) - tb
            cov = s[:, COV_OFFSET:COV_OFFSET + PATIENT_COVARIATE_DIM]
            z = enc(s) - enc(bs)
            pred, _ = ileri(z, torch.zeros_like(z), a, cov)
            with torch.no_grad():
                hedef = tgt(ns) - tgt(bs)
            kayip = (torch.nn.functional.mse_loss(pred, hedef)
                     + VARIANCE_LOSS_WEIGHT * variance_regularization(z)
                     + 0.5 * (torch.nn.functional.mse_loss(dec(z), base_t)
                              + torch.nn.functional.mse_loss(dec(pred), drug_t))
                     + COV_W * covariance_regularization(z))
            opt.zero_grad(); kayip.backward(); opt.step()
            update_target_encoder(tgt, enc, momentum=0.99)

        enc.eval(); gp.eval(); dec.eval()
        vs, vn = 0.0, 0
        with torch.no_grad():
            for b in val:
                s, ns, bs = b["state"], b["next_state"], b["baseline_state"]
                z = enc(s) - enc(bs)
                pred, _ = ileri(z, torch.zeros_like(z), a_of(b["action"]),
                                s[:, COV_OFFSET:COV_OFFSET + PATIENT_COVARIATE_DIM])
                vs += torch.nn.functional.mse_loss(pred, tgt(ns) - tgt(bs)).item(); vn += 1
        v = vs / max(vn, 1)
        if v < en_iyi:
            en_iyi, en_ep = v, ep
            for ad, m in [("encoder", enc), ("goal_predictor", gp), ("decoder", dec)]:
                torch.save(m.state_dict(), os.path.join(out_dir, ad + ".pt"))
        log(f"      log_aksiyon={log_aksiyon} hasta={hasta_kazanci} seed{seed} "
            f"epoch {ep}/{epochs} val={v:.5f} {'*' if en_ep == ep else ''} ({time.time() - t0:.0f} sn)")

    # --- en iyi checkpoint ile rollout
    enc2 = Encoder(state_dim=TRANSIENT_STATE_DIM, hidden_dim=DEFAULT_HIDDEN_DIM,
                   embedding_dim=DEFAULT_EMBEDDING_DIM)
    gp2 = (PatientGoalPredictor(embedding_dim=DEFAULT_EMBEDDING_DIM, hidden_dim=DEFAULT_HIDDEN_DIM,
                                fixed_alpha=ALPHA) if hasta_kazanci else
           GoalConditionedPredictor(embedding_dim=DEFAULT_EMBEDDING_DIM,
                                    hidden_dim=DEFAULT_HIDDEN_DIM, fixed_alpha=ALPHA))
    dec2 = DecoderHead(embedding_dim=DEFAULT_EMBEDDING_DIM, hidden_dim=DEFAULT_HIDDEN_DIM)
    for ad, m in [("encoder", enc2), ("goal_predictor", gp2), ("decoder", dec2)]:
        m.load_state_dict(torch.load(os.path.join(out_dir, ad + ".pt"), map_location="cpu")); m.eval()
    ileri2 = (lambda z, zb, a, c: gp2(z, zb, a, c)) if hasta_kazanci else (lambda z, zb, a, c: gp2(z, zb, a))

    per = {f: [] for f in SCALAR_TARGET_FIELDS}
    with torch.no_grad():
        for fr in _load_test_trajectories(npz):
            s0 = build_state_vector(fr[0]["traj_p"], fr[0]["traj_v"],
                                    fr[0]["patient_covariates"], current_hr=fr[0]["current_hr"])
            s0n = norm.normalize_state(s0).astype(np.float32)
            s0t = torch.from_numpy(s0n).unsqueeze(0)
            z = enc2(s0t) - enc2(s0t)
            zb = torch.zeros_like(z)
            cov = torch.from_numpy(s0n[COV_OFFSET:COV_OFFSET + PATIENT_COVARIATE_DIM]).unsqueeze(0)
            taban = [fr[0]["scalars"][f] for f in SCALAR_TARGET_FIELDS]
            h = {f: [] for f in SCALAR_TARGET_FIELDS}
            for st in range(1, min(max_steps, len(fr) - 1) + 1):
                ham = np.array([[fr[st]["conc_mg_L"]]], dtype=np.float64)
                a = (torch.from_numpy(don(ham)) if don is not None else
                     torch.from_numpy(norm.normalize_action(ham).astype(np.float32)))
                z, _ = ileri2(z, zb, a, cov)
                o = dec2(z).numpy()[0]
                for i, f in enumerate(SCALAR_TARGET_FIELDS):
                    h[f].append(abs(fr[st]["scalars"][f]
                                    - (taban[i] + float(o[i]) * norm.scalar_target_std[f])))
            for f in SCALAR_TARGET_FIELDS:
                per[f].append(float(np.mean(h[f])))
    return {f: np.array(v) for f, v in per.items()}, en_iyi, en_ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(BASE_DIR, "data", "transient_dataset_v3_lag"))
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--max-steps", type=int, default=240)
    ap.add_argument("--patient-gain", action="store_true",
                    help="Hasta-kazançlı tahminciyle birlikte sına (faz17-D ile birleşik etki).")
    ap.add_argument("--out-root", default=os.path.join(BASE_DIR, "models", "faz19"))
    ap.add_argument("--results-json", default=os.path.join(BASE_DIR, "logs", "faz19_sonuc.json"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.results_json), exist_ok=True)
    lp = args.results_json.replace(".json", ".log")

    def log(m):
        print(m, flush=True)
        with open(lp, "a", encoding="utf-8") as f:
            f.write(m + "\n")

    log(f"\n{'=' * 92}\nFAZ 19 -- aksiyon ölçeklemesi (doğrusal z-skor vs log+z-skor) | "
        f"veri={os.path.basename(args.data)} epochs={args.epochs} hasta_kazanci={args.patient_gain}\n{'=' * 92}")

    sonuc = {}
    for log_a in [False, True]:
        ad = "log_aksiyon" if log_a else "dogrusal_aksiyon"
        sonuc[ad] = {}
        for seed in args.seeds:
            mae, bv, be = egit(log_a, args.patient_gain, seed, args.data,
                               os.path.join(args.out_root, f"{ad}_seed{seed}"),
                               args.epochs, args.max_steps, log)
            sonuc[ad][seed] = {f: mae[f].tolist() for f in mae}
            log(f"  {ad} seed{seed}: val={bv:.5f} (epoch {be}) | "
                + " ".join(f"{f}={mae[f].mean():.4f}" for f in SCALAR_TARGET_FIELDS))
            with open(args.results_json, "w", encoding="utf-8") as f:
                json.dump(sonuc, f)

    from scipy.stats import wilcoxon
    log(f"\n{'=' * 92}\nKIYAS -- log aksiyon, doğrusal aksiyona göre (negatif = DAHA İYİ)\n{'=' * 92}")
    log(f"  {'alan':6s} {'doğrusal':>10s} {'log':>10s} {'değişim':>9s} {'p':>10s} {'ort δ':>8s} {'yön':>5s}")
    for f in SCALAR_TARGET_FIELDS:
        a = np.concatenate([np.array(sonuc["dogrusal_aksiyon"][s][f]) for s in args.seeds])
        b = np.concatenate([np.array(sonuc["log_aksiyon"][s][f]) for s in args.seeds])
        ds = [cliffs_delta(np.array(sonuc["log_aksiyon"][s][f]),
                           np.array(sonuc["dogrusal_aksiyon"][s][f])) for s in args.seeds]
        yon = sum(np.array(sonuc["log_aksiyon"][s][f]).mean()
                  < np.array(sonuc["dogrusal_aksiyon"][s][f]).mean() for s in args.seeds)
        try:
            p = wilcoxon(a, b).pvalue
        except ValueError:
            p = float("nan")
        log(f"  {f:6s} {a.mean():10.4f} {b.mean():10.4f} "
            f"{(b.mean() - a.mean()) / a.mean() * 100:+8.1f}% {p:10.2e} "
            f"{np.mean(ds):+8.3f} {yon}/{len(args.seeds)}")


if __name__ == "__main__":
    main()
