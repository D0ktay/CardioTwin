"""
Faz 21 -- "Model hasta farklılaşmasını ÜRETİYOR mu, ve DOĞRU YERE mi koyuyor?"
================================================================================

MAE tek başına yetmiyor: bir varyant kazanamadığında bunun sebebi
(a) mekanizmanın hiç çalışmaması mı, yoksa (b) çalışıp yanlış yere
harcanması mı olduğunu ayırt edemiyoruz. Bu script o ayrımı yapıyor.

ÖLÇÜM. TÜM test hastalarına **AYNI doz eğrisi** verilir ve tahmin edilen
değişimin hastalar arası yayılımı (std) ölçülür.
  * 0 çıkarsa: model hasta bilgisini hiç kullanmıyor.
  * >0 çıkarsa: kullanıyor -- ne kadarını, hangi alanda?
"GEREKEN" sütunu, veride gerçekten var olan hastalar arası yayılımdır
(doz-eşleşmiş komşu gruplar içinde, yani doz etkisi ayıklanmış).

ÖLÇÜLEN (v3_lag, 60 test trajectory, faz17 seed0):

    alan    A_temel    D_ikisi    GEREKEN   D/GEREKEN   kovaryat değeri (faz16)
    ef      0.00000    0.01313    0.03514      37.4%    +0.016
    co      0.00000    0.00254    0.01243      20.4%    +0.032
    hr      0.00000    0.04142    0.05585      74.2%    -0.002  <-- DEĞERSİZ
    edv     0.00000    0.00876    0.10905       8.0%    +0.192  <-- EN DEĞERLİ
    esv     0.00000    0.01546    0.10109      15.3%    +0.138  <-- İKİNCİ

ÜÇ SONUÇ:

1. `A_temel` (mevcut JEPA v4 tarifi) **tam olarak 0.00000** üretiyor --
   faz18 #6'nın bağımsız üçüncü teyidi: model yapısal olarak hasta-kör.

2. `D_ikisi_birlikte` gerçek farklılaşma üretiyor, yani **mekanizma
   ÇALIŞIYOR** (ayrıca `gain_net`/`gamma_net` ağırlıkları sıfırdan
   ayrılmış: |w|ort 1.5e-2 / 2.2e-2).

3. **AMA YANLIŞ YERE KOYUYOR.** Kapasitesinin %74'ünü nabza harcıyor --
   faz16'nın kovaryat katkısını **-0.002 (yani sıfır)** ölçtüğü alana.
   En değerli alan olan EDV'ye (+0.192) yalnızca %8'ini ayırıyor.
   Bu, D'nin nabızda neden %49 kötüleştiğini ve EDV'de neden
   kazanamadığını doğrudan açıklıyor.

NEDEN böyle dağıtıyor (hipotez): kayıp fonksiyonu beş decoder çıktısını da
EŞİT ağırlıklıyor ve nabız, kovaryatlardan tahmin edilmesi EN KOLAY alan
(`baseline_hr` doğrudan bir kovaryat, `current_hr` zaten durum vektöründe).
En güçlü gradyan sinyali orada olduğu için kazanç ağı oraya yerleşiyor --
oysa nabzın ilaca YANITI zaten yalnız dozla iyi tahmin ediliyor, dolayısıyla
oraya hasta kazancı eklemek net gürültü.

ÖNERİLEN ÇÖZÜMLER (denenmedi):
  (a) kazancı alanların DEĞERİNE göre ağırlıklandır (faz16 R² katkısı);
  (b) kazancı yalnızca decoder'ın EDV/ESV'ye eşlediği gömülü yönlerinde
      serbest bırak;
  (c) `gain_net` için ayrı ve daha yüksek lr + daha çok epoch -- kolay
      (nabız) yapıyı bulduktan sonra zor (EDV/ESV) yapıyı da bulabilsin.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np
import torch

from worldmodel.learned_dynamics.model import Encoder, GoalConditionedPredictor, DecoderHead
from worldmodel.learned_dynamics.model_v5 import FiLMDualStreamEncoder, PatientGoalPredictor
from worldmodel.learned_dynamics.state_repr import (
    NormStats, TRANSIENT_STATE_DIM, PATIENT_COVARIATE_DIM, SCALAR_TARGET_FIELDS,
    build_state_vector,
)
from worldmodel.learned_dynamics.rollout_evaluate import _load_test_trajectories

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COV = 200
ALAN_ADI = {"ef": "ef", "co": "co", "hr": "current_hr", "edv": "edv", "esv": "esv"}
# faz16: kovaryatların doza EK katkısı (R2). Karar için referans.
KOVARYAT_DEGERI = {"ef": +0.016, "co": +0.032, "hr": -0.002, "edv": +0.192, "esv": +0.138}


def yukle(model_dir):
    cfg = json.load(open(os.path.join(model_dir, "model_config.json"), encoding="utf-8"))
    film, hasta = cfg.get("film_encoder", False), cfg.get("patient_goal", False)
    enc = (FiLMDualStreamEncoder(state_dim=cfg["state_dim"]) if film
           else Encoder(state_dim=cfg["state_dim"]))
    gp = (PatientGoalPredictor(fixed_alpha=cfg["fixed_alpha"],
                               patient_alpha=cfg.get("patient_alpha", False)) if hasta
          else GoalConditionedPredictor(fixed_alpha=cfg["fixed_alpha"]))
    dec = DecoderHead()
    for ad, m in (("encoder", enc), ("goal_predictor", gp), ("decoder", dec)):
        m.load_state_dict(torch.load(os.path.join(model_dir, ad + ".pt"), map_location="cpu"))
        m.eval()
    return enc, gp, dec, NormStats.load(os.path.join(model_dir, "norm_stats.json")), hasta


def yayilim(model_dir, trajs, steps):
    enc, gp, dec, norm, hasta = yukle(model_dir)
    ortak = [f["conc_mg_L"] for f in trajs[0]]      # HERKESE AYNI doz eğrisi
    out = []
    with torch.no_grad():
        for fr in trajs:
            s0 = build_state_vector(fr[0]["traj_p"], fr[0]["traj_v"],
                                    fr[0]["patient_covariates"], current_hr=fr[0]["current_hr"])
            s0n = norm.normalize_state(s0).astype(np.float32)
            s0t = torch.from_numpy(s0n).unsqueeze(0)
            z = enc(s0t) - enc(s0t)
            zb = torch.zeros_like(z)
            cov = torch.from_numpy(s0n[COV:COV + PATIENT_COVARIATE_DIM]).unsqueeze(0)
            seri = []
            for t in range(1, min(steps, len(ortak) - 1) + 1):
                a = norm.normalize_action(np.array([[ortak[t]]], dtype=np.float32)).astype(np.float32)
                at = torch.from_numpy(a)
                z, _ = (gp(z, zb, at, cov) if hasta else gp(z, zb, at))
                o = dec(z).numpy()[0]
                seri.append([float(o[i]) * norm.scalar_target_std[f]
                             for i, f in enumerate(SCALAR_TARGET_FIELDS)])
            out.append(np.array(seri))
    return np.stack(out).std(axis=0).mean(axis=0)


def gereken_yayilim(npz, grup=8):
    """Veride GERÇEKTEN var olan hastalar arası yayılım -- doz-eşleşmiş
    komşu gruplar içinde ölçülür ki doz etkisi karışmasın."""
    d = np.load(npz, allow_pickle=False)
    s = np.lexsort((d["frame_idx"], d["trajectory_id"]))
    tid, sp = d["trajectory_id"][s], d["split"].astype(str)[s]
    uid, bas = np.unique(tid, return_index=True)
    nk = int(np.bincount(tid).max())
    tem = sp[bas] == "test"
    doz = d["dose_mg_per_kg"][s][bas][tem]
    o = np.argsort(doz)
    sonuc = {}
    for f in SCALAR_TARGET_FIELDS:
        Y = d[ALAN_ADI[f]][s].reshape(len(uid), nk).astype(float)
        R = (Y - Y[:, [0]])[:, 1:][tem][o]
        sonuc[f] = float(np.mean([np.std(R[k:k + grup], axis=0).mean()
                                  for k in range(0, len(o) - grup, grup)]))
    return sonuc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(BASE_DIR, "data", "transient_dataset_v3_lag"))
    ap.add_argument("--model-dirs", nargs="+", required=True)
    ap.add_argument("--n-traj", type=int, default=60)
    ap.add_argument("--steps", type=int, default=240)
    args = ap.parse_args()

    npz = os.path.join(args.data, "dataset.npz")
    trajs = _load_test_trajectories(npz)[:args.n_traj]
    ger = gereken_yayilim(npz)

    print(f"AYNI doz eğrisi -> tahmin edilen DEĞİŞİMİN hastalar arası yayılımı (std)")
    print(f"veri={os.path.basename(args.data)} | {len(trajs)} test trajectory | {args.steps} adım\n")

    olculen = {}
    for d in args.model_dirs:
        olculen[os.path.basename(d)] = yayilim(d, trajs, args.steps)

    adlar = list(olculen)
    print("=" * (20 + 12 * len(adlar) + 24))
    print(f"{'alan':6s} " + " ".join(f"{a[:11]:>11s}" for a in adlar) +
          f" {'GEREKEN':>10s}  {'kovaryat değeri':>16s}")
    print("=" * (20 + 12 * len(adlar) + 24))
    for i, f in enumerate(SCALAR_TARGET_FIELDS):
        print(f"{f:6s} " + " ".join(f"{olculen[a][i]:11.5f}" for a in adlar) +
              f" {ger[f]:10.5f}  {KOVARYAT_DEGERI[f]:+16.3f}")
    print("=" * (20 + 12 * len(adlar) + 24))

    print(f"\n{'alan':6s} " + " ".join(f"{a[:11] + ' %':>13s}" for a in adlar) +
          "   <- gerekenin yüzde kaçı")
    for i, f in enumerate(SCALAR_TARGET_FIELDS):
        print(f"{f:6s} " + " ".join(f"{100 * olculen[a][i] / ger[f]:12.1f}%" for a in adlar))

    print("\nOKUMA: yayılımı 0 olan model hasta bilgisini HİÇ kullanmıyor.")
    print("Yayılım >0 ama 'kovaryat değeri' düşük alanlarda yoğunlaşmışsa, mekanizma")
    print("ÇALIŞIYOR ama YANLIŞ YERE harcanıyor -- kayıp fonksiyonu ona nerede")
    print("değerli olduğunu söylemiyor demektir.")


if __name__ == "__main__":
    main()
