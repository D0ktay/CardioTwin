"""
Faz 16d -- "Hasta-koşullandırmanın MAE cezası, VERİ BÜYÜDÜKÇE kapanıyor mu?"
================================================================================

ÇÖZÜLMESİ GEREKEN ÇELİŞKİ (8 Eylül, ikisi de aynı bölünmede ölçüldü):

  * faz16:  kovaryatlar yanıt kazancını doza EK OLARAK açıklıyor
            (EDV +0.192 R2, ESV +0.138 R2) -> sinyal VAR.
  * faz16c: aynı kovaryatlar, zaman-adımı bazında rollout hatasını
            **MAE'de KÖTÜLEŞTİRİYOR** (+%2..+%20) ama **RMSE'de %12-16
            İYİLEŞTİRİYOR**; medyan trajectory hatası ise belirgin
            kötüleşiyor (EDV 0.042 -> 0.079).

YORUM: kovaryat katsayıları, uç/atipik hastaların büyük hatalarını
düzeltecek kadar bilgi taşıyor (RMSE düşüyor) ama TİPİK hastada faydadan
çok gürültü ekleyecek kadar belirsiz kestiriliyor (MAE ve medyan artıyor).
Bu bir SİNYAL yokluğu değil, bir ÖRNEK SAYISI (varyans) sorunudur --
1248 eğitim trajectory'sinde 14 kovaryatın katsayıları yeterince kesin
kestirilemiyor.

BU AYRIM KRİTİK, çünkü iki farklı eyleme götürüyor:
  (a) örnek-sayısı sorunuysa -> DAHA ÇOK VERİ çözer (üretiliyor: 3300 hedef,
      hasta başına 2 yerine 3 doz)
  (b) sinyal-yokluğu sorunuysa -> hasta-koşullandırma MAE'de hiç kazandırmaz
      ve v5.1 yanlış yoldur.

TEST: eğitim kümesini büyüterek A (yalnız doz) ve B (doz+kovaryat)
kahinlerinin test MAE'sini ölç. Aradaki fark n büyüdükçe KAPANIYORSA (a),
DÜZ kalıyorsa (b).

Öğrenme eğrisi HASTA düzeyinde alt-örnekleniyor (trajectory değil) --
aksi hâlde aynı hastanın iki dozu farklı alt-kümelere düşüp örnek
sayısını yapay olarak şişirirdi.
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
    a.add_argument("--fraksiyonlar", type=float, nargs="+",
                   default=[0.1, 0.2, 0.35, 0.5, 0.7, 1.0])
    a.add_argument("--tekrar", type=int, default=5, help="her fraksiyonda kaç rastgele alt-küme")
    args = a.parse_args()

    d = np.load(os.path.join(args.data, "dataset.npz"), allow_pickle=False)
    s = np.lexsort((d["frame_idx"], d["trajectory_id"]))
    tid, sp = d["trajectory_id"][s], d["split"].astype(str)[s]
    uid, bas = np.unique(tid, return_index=True)
    nk = int(np.bincount(tid).max())
    kol = lambda k: d[k][s]
    pid = kol("patient_id")[bas]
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
    XA, XB = dz, np.hstack([dz, kv])

    train_hastalar = np.unique(pid[trm])
    print(f"veri: {os.path.basename(args.data)} | train hasta: {len(train_hastalar)} "
          f"({trm.sum()} trajectory) | test {tem.sum()} | tekrar={args.tekrar}\n", flush=True)

    for alan in SCALAR_TARGET_FIELDS:
        Y = kol(ALAN_ADI[alan]).reshape(len(uid), nk).astype(float)
        R = (Y - Y[:, [0]])[:, 1:]
        print(f"--- {alan.upper()} ---")
        print(f"  {'train hasta':>12s} {'MAE A':>9s} {'MAE B':>9s} {'B-A':>9s} "
              f"{'RMSE A':>9s} {'RMSE B':>9s} {'B-A':>9s}")
        for fr in args.fraksiyonlar:
            n_h = max(20, int(len(train_hastalar) * fr))
            mA, mB, rA, rB = [], [], [], []
            for t in range(args.tekrar):
                rng = np.random.default_rng(1000 * t + n_h)
                sec = set(rng.choice(train_hastalar, size=n_h, replace=False).tolist())
                alt = trm & np.array([p in sec for p in pid])
                for X, lm, lr in ((XA, mA, rA), (XB, mB, rB)):
                    en, enl = 1e18, LAM[0]
                    for l in LAM:
                        W = rc(X[alt], R[alt], l)
                        v = np.abs(R[vam] - ap(W, X[vam])).mean()
                        if v < en:
                            en, enl = v, l
                    W = rc(X[alt], R[alt], enl)
                    E = R[tem] - ap(W, X[tem])
                    lm.append(np.abs(E).mean())
                    lr.append(float(np.sqrt((E ** 2).mean())))
            fa, fb = np.mean(mA), np.mean(mB)
            ga, gb = np.mean(rA), np.mean(rB)
            print(f"  {n_h:12d} {fa:9.4f} {fb:9.4f} {100 * (fb - fa) / fa:+8.1f}% "
                  f"{ga:9.4f} {gb:9.4f} {100 * (gb - ga) / ga:+8.1f}%")
        print(flush=True)

    print("=" * 92)
    print("OKUMA: 'B-A' (MAE) sütunu n büyüdükçe SIFIRA yaklaşıyorsa, hasta-koşullandırmanın")
    print("MAE cezası bir ÖRNEK SAYISI sorunudur ve üretilmekte olan büyük veri onu kapatır.")
    print("DÜZ kalıyorsa, kovaryatlar MAE'de hiç kazandırmaz ve v5.1 yeniden düşünülmelidir.")
    print("=" * 92)


if __name__ == "__main__":
    main()
