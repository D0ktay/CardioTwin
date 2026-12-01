"""
Faz 16e -- ÇARPIMSAL vs TOPLAMSAL hasta-koşullandırma: kahin (oracle) kıyası
==============================================================================

BU, v5.1 TASARIM KARARININ ANA DAYANAĞI.

faz16c, hasta kovaryatlarını her zaman adımına **toplamsal** bir terim olarak
ekleyen bir kahin kurmuştu ve MAE'de KÖTÜLEŞME buldu (+%2..+%20). Ama o
parametrelendirme, `faz12`'de gerçek ağla denenip felaket olan (nabızda
-%226) biçimin ta kendisidir. Yani kahin, YANLIŞ fonksiyonel biçimi
sınıyordu.

Burada üç kahin yan yana (hepsi yalnızca t=0'da bilinebilenleri kullanıyor,
train'de fit, val'de lambda seçimi, test'te değerlendirme):

  A) r_t ~ poly3(log doz)
     "yalnızca aksiyona bakan HERHANGİ bir modelin" tavanı. Mevcut JEPA
     (v1..v5) bu sınıfın içinde -- faz18 #5/#6'da kanıtlandı.

  B) r_t ~ poly3(log doz) + kovaryatlar              [TOPLAMSAL]
     faz12'nin biçimi. Kovaryatlar hastaya bağlı bir KAYMA ekliyor.

  C) r_t ~ ĝ(kovaryatlar) · Â_t                      [ÇARPIMSAL]
     v5.1'in biçimi (`PatientGoalPredictor`, `FiLMDualStreamEncoder`):
     popülasyon yanıtı Â (A kahininin tahmini) hastaya özgü bir KAZANÇLA
     ölçekleniyor. Hasta başına TEK serbest sayı -- B'deki 14 katsayı x 240
     adımdan çok daha düşük varyanslı.

ÖLÇÜLEN SONUÇ (transient_dataset_v3_lag, 156 test trajectory):

    alan    A (yalnız doz)   B (toplamsal)   C (çarpımsal)   C vs A
    ef             0.0417          0.0436          0.0343    -17.8%
    co             0.0136          0.0164          0.0091    -32.9%
    edv            0.1085          0.1194          0.0583    -46.3%
    esv            0.1083          0.1110          0.0574    -47.0%
    hr             0.0386          0.0389          0.1160   +200.5%

İKİ SONUÇ:
  1. Biçim her şey. Toplamsal HER alanda kötüleştiriyor; çarpımsal beş
     alanın DÖRDÜNDE %18-47 iyileştiriyor. `faz12`'nin başarısızlığı
     "hasta bilgisi işe yaramıyor" değil, "yanlış biçimde verildi" imiş.
  2. NABIZ İSTİSNA ve bu ÖNGÖRÜLMÜŞTÜ: faz16, kovaryatların nabız
     kazancına katkısını -0.002 R2 (yani sıfır) ölçmüştü. Sinyalin
     olmadığı bir alana hasta-kazancı dayatmak yalnızca gürültü ekliyor.
     v5.1'in `gain_net`'i SIFIR ilklendirildiği için (γ≡1) bu alanları
     "dokunmadan bırakma" başlangıç durumundadır ve kazancı yalnızca
     yardımcı olduğu yönlerde açması beklenir.

UYARI: bunlar KAHİN (üst sınır) -- gerçek ağın ne kadarını yakaladığı
`faz17_patient_conditioned_ablation.py` ile ölçülüyor.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from worldmodel.learned_dynamics.state_repr import (
    CONTINUOUS_PATIENT_FIELDS, COMORBIDITY_CATEGORIES, SCALAR_TARGET_FIELDS,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALAN_ADI = {"ef": "ef", "co": "co", "hr": "current_hr", "edv": "edv", "esv": "esv"}
LAM = [1e-2, 1e-1, 1, 10, 100, 1e3, 1e4, 1e5]


def rc(X, Y, l):
    Xb = np.hstack([np.ones((len(X), 1)), X])
    P = np.eye(X.shape[1] + 1) * l
    P[0, 0] = 0.0
    return np.linalg.solve(Xb.T @ Xb + P, Xb.T @ Y)


def ap(W, X):
    return np.hstack([np.ones((len(X), 1)), X]) @ W


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default=os.path.join(BASE_DIR, "data", "transient_dataset_v3_lag"))
    args = a.parse_args()

    d = np.load(os.path.join(args.data, "dataset.npz"), allow_pickle=False)
    s = np.lexsort((d["frame_idx"], d["trajectory_id"]))
    tid, sp = d["trajectory_id"][s], d["split"].astype(str)[s]
    uid, bas = np.unique(tid, return_index=True)
    nk = int(np.bincount(tid).max())
    kol = lambda k: d[k][s]
    trm, vam, tem = sp[bas] == "train", sp[bas] == "val", sp[bas] == "test"

    def st(M):
        M = np.atleast_2d(np.asarray(M, float))
        M = M if M.shape[0] == len(uid) else M.T
        mu, sd = M[trm].mean(0), M[trm].std(0)
        return (M - mu) / np.where(sd < 1e-9, 1, sd)

    u = st(np.log(kol("dose_mg_per_kg")[bas]).reshape(-1, 1))
    dz = st(np.hstack([u ** k for k in (1, 2, 3)]))
    kv = np.stack([kol(f)[bas] for f in CONTINUOUS_PATIENT_FIELDS], 1).astype(float)
    km = kol("comorbidity")[bas].astype(str)
    kv = st(np.hstack([kv, np.stack([(km == c).astype(float) for c in COMORBIDITY_CATEGORIES], 1)]))

    print(f"veri: {os.path.basename(args.data)} | test trajectory: {tem.sum()}\n")
    print("=" * 88)
    print(f"{'alan':6s} {'A: yalnız doz':>14s} {'B: +kov TOPLAMSAL':>18s} "
          f"{'C: +kov ÇARPIMSAL':>18s} {'B vs A':>9s} {'C vs A':>9s}")
    print("=" * 88)

    for alan in SCALAR_TARGET_FIELDS:
        Y = kol(ALAN_ADI[alan]).reshape(len(uid), nk).astype(float)
        R = (Y - Y[:, [0]])[:, 1:]

        def fit(X):
            en, enl = 1e18, LAM[0]
            for l in LAM:
                W = rc(X[trm], R[trm], l)
                v = np.abs(R[vam] - ap(W, X[vam])).mean()
                if v < en:
                    en, enl = v, l
            return rc(X[trm], R[trm], enl)

        WA = fit(dz)
        XB = np.hstack([dz, kv])
        WB = fit(XB)
        maeA = np.abs(R[tem] - ap(WA, dz[tem])).mean()
        maeB = np.abs(R[tem] - ap(WB, XB[tem])).mean()

        # --- C: çarpımsal. Â = A'nın tahmini; hasta başına tek kazanç g.
        Ahat = ap(WA, dz)
        den = (Ahat * Ahat).sum(1)
        g = np.where(den > 1e-12, (R * Ahat).sum(1) / np.maximum(den, 1e-12), 1.0)
        en, enl = 1e18, LAM[0]
        for l in LAM:
            w = rc(kv[trm], g[trm], l)
            v = np.abs(R[vam] - ap(w, kv[vam])[:, None] * Ahat[vam]).mean()
            if v < en:
                en, enl = v, l
        w = rc(kv[trm], g[trm], enl)
        maeC = np.abs(R[tem] - ap(w, kv[tem])[:, None] * Ahat[tem]).mean()

        print(f"{alan:6s} {maeA:14.4f} {maeB:18.4f} {maeC:18.4f} "
              f"{100 * (maeB - maeA) / maeA:+8.1f}% {100 * (maeC - maeA) / maeA:+8.1f}%")
    print("=" * 88)
    print("\n(negatif = İYİLEŞME. Beklenti: çarpımsal EF/CO/EDV/ESV'de kazanır,")
    print(" NABIZDA KAYBEDER -- çünkü faz16 nabızda hasta katkısını 0 ölçtü.)")


if __name__ == "__main__":
    main()
