"""
Faz 16b -- "Hasta bağlamı olarak NE vermeli: 14 kovaryat mı, ilaç ÖNCESİ
kalp durumunun kendisi mi?"
========================================================================

Faz 16 ölçtü: doz kontrol edildikten sonra 14 hasta kovaryatı, ilaç yanıt
kazancının EDV'de +0.192, ESV'de +0.138 R2'sini açıklıyor.

BURADAKİ SORU: kovaryatlar zaten dolaylı göstergeler (yaş, kilo, bazal
nabız...). Modelin elinde t=0'da BUNDAN ÇOK DAHA ZENGİN bir şey var:
ilaç ÖNCESİ basınç-hacim (P-V) eğrisinin KENDİSİ -- kasılma gücü, dolum,
ard-yük gibi ilaç yanıtını GERÇEKTEN belirleyen mekanik özellikleri
taşıyan 200 boyutluk ölçüm. Ve bu, t=0 gözlemi olduğu için kullanımı
MEŞRU (sızıntı değil, bkz. faz18).

Karşılaştırılan bağlam kümeleri (hepsi doz kontrol edilerek):
    0) yalnızca log(doz)                    -- mevcut modelin gördüğü
    1) + 14 kovaryat                        -- faz16 / v5.1
    2) + taban skalerleri (EF,CO,HR,EDV,ESV @ t=0)
    3) + taban P-V eğrisi (PCA ile 16 bileşen)
    4) hepsi

SIZINTI: tüm bağlamlar YALNIZCA t=0'dan (ilaç öncesi). Regresyonlar
train hastalarında fit, test hastalarında değerlendiriliyor.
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


def ridge_fit(X, y, lam):
    Xb = np.hstack([np.ones((len(X), 1)), X])
    P = np.eye(X.shape[1] + 1) * lam
    P[0, 0] = 0.0
    return np.linalg.solve(Xb.T @ Xb + P, Xb.T @ y)


def ridge_pred(w, X):
    return np.hstack([np.ones((len(X), 1)), X]) @ w


def r2(y, yhat):
    return 1.0 - ((y - yhat) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(BASE_DIR, "data", "transient_dataset_v3_lag"))
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--n-pca", type=int, default=16)
    args = ap.parse_args()

    d = np.load(os.path.join(args.data, "dataset.npz"), allow_pickle=False)
    sira = np.lexsort((d["frame_idx"], d["trajectory_id"]))
    tid = d["trajectory_id"][sira]
    split = d["split"].astype(str)[sira]
    uid, bas = np.unique(tid, return_index=True)
    n_kare = int(np.bincount(tid).max())

    kol = lambda k: d[k][sira]
    trm = split[bas] == "train"
    tem = split[bas] == "test"
    print(f"veri: {os.path.basename(args.data)} | {len(uid)} trajectory x {n_kare} kare | "
          f"train {trm.sum()} / test {tem.sum()}\n", flush=True)

    def std_train(M):
        M = np.atleast_2d(M).astype(np.float64)
        if M.shape[0] != len(uid):
            M = M.T
        mu, sd = M[trm].mean(0), M[trm].std(0)
        return (M - mu) / np.where(sd < 1e-9, 1.0, sd)

    # --- bağlam blokları (HEPSİ t=0'dan)
    logdoz = std_train(np.log(kol("dose_mg_per_kg")[bas]).reshape(-1, 1))

    kov = np.stack([kol(f)[bas] for f in CONTINUOUS_PATIENT_FIELDS], axis=1).astype(np.float64)
    kom = kol("comorbidity")[bas].astype(str)
    kov = np.hstack([kov, np.stack([(kom == c).astype(float) for c in COMORBIDITY_CATEGORIES], 1)])
    kov = std_train(kov)

    taban_skaler = std_train(np.stack([kol(ALAN_ADI[f])[bas] for f in SCALAR_TARGET_FIELDS], axis=1))

    # taban P-V eğrisi -> PCA (bileşenler SADECE train'den)
    pv = np.hstack([kol("traj_p")[bas], kol("traj_v")[bas]]).astype(np.float64)
    mu_pv = pv[trm].mean(0)
    U, S, Vt = np.linalg.svd(pv[trm] - mu_pv, full_matrices=False)
    pv_pca = std_train((pv - mu_pv) @ Vt[:args.n_pca].T)
    aciklanan = (S[:args.n_pca] ** 2).sum() / (S ** 2).sum()
    print(f"taban P-V eğrisi PCA: {args.n_pca} bileşen, varyansın %{100 * aciklanan:.2f}'sini açıklıyor\n")

    baglam = {
        "0) yalnız doz":            logdoz,
        "1) + kovaryat (14)":       np.hstack([logdoz, kov]),
        "2) + taban skaler (5)":    np.hstack([logdoz, taban_skaler]),
        f"3) + taban P-V ({args.n_pca} PC)": np.hstack([logdoz, pv_pca]),
        "4) hepsi":                 np.hstack([logdoz, kov, taban_skaler, pv_pca]),
    }

    print("=" * 96)
    print(f"{'alan':6s} " + " ".join(f"{k:>18s}" for k in baglam))
    print("=" * 96)
    sonuclar = {}
    for alan in SCALAR_TARGET_FIELDS:
        Y = kol(ALAN_ADI[alan]).reshape(len(uid), n_kare).astype(np.float64)
        R = Y - Y[:, [0]]
        olcek = np.linalg.norm(R[trm], axis=1, keepdims=True)
        f = (R[trm] / np.where(olcek < 1e-12, 1.0, olcek)).mean(0)
        f = f / max(np.linalg.norm(f), 1e-12)
        g = R @ f
        satir = []
        for ad, X in baglam.items():
            w = ridge_fit(X[trm], g[trm], args.lam)
            satir.append(r2(g[tem], ridge_pred(w, X[tem])))
        sonuclar[alan] = satir
        print(f"{alan:6s} " + " ".join(f"{v:18.4f}" for v in satir))
    print("=" * 96)

    print("\nDOZA EK KATKI (bağlam R2 - yalnız-doz R2):")
    print("=" * 96)
    adlar = list(baglam)
    print(f"{'alan':6s} " + " ".join(f"{k:>18s}" for k in adlar[1:]))
    for alan in SCALAR_TARGET_FIELDS:
        s = sonuclar[alan]
        print(f"{alan:6s} " + " ".join(f"{s[i] - s[0]:+18.4f}" for i in range(1, len(s))))
    print("=" * 96)

    print("\nYORUM")
    en = {}
    for alan in SCALAR_TARGET_FIELDS:
        s = sonuclar[alan]
        i = int(np.argmax(s[1:])) + 1
        en[alan] = (adlar[i], s[i] - s[0])
    for alan, (ad, k) in en.items():
        print(f"  {alan:5s}: en iyi bağlam = {ad:22s} (+{k:.4f} R2)")
    kov_top = sum(sonuclar[a][1] - sonuclar[a][0] for a in SCALAR_TARGET_FIELDS)
    pv_top = sum(sonuclar[a][3] - sonuclar[a][0] for a in SCALAR_TARGET_FIELDS)
    hep_top = sum(sonuclar[a][4] - sonuclar[a][0] for a in SCALAR_TARGET_FIELDS)
    print(f"\n  toplam katkı: kovaryat={kov_top:.3f}  taban P-V={pv_top:.3f}  hepsi={hep_top:.3f}")
    print("  -> Bağlam olarak hangisinin verilmesi gerektiği bu satırdan okunur.")


if __name__ == "__main__":
    main()
