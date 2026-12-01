"""
Faz 16 -- "Hasta kovaryatları, ilaç yanıtının ne kadarını AÇIKLAR?"
=====================================================================

KARAR SORUSU: v5'i (çift akışlı encoder) hasta-koşullu hâle getirmek
DEĞER üretir mi? Bu, eğitim yapmadan, VERİDEN doğrudan ölçülebilir.

MANTIK. Mevcut mimaride tahminci
    z_{t+1} = (1-α)·z_t + α·goal_net(a_t)
ve `goal_net` YALNIZCA aksiyonu (plazma konsantrasyonu) görüyor. Yani
model, "bu konsantrasyonda sistem nereye yerleşir" sorusunu TÜM HASTALAR
İÇİN AYNI cevaplamak zorunda. Eğer gerçek yanıt hastadan hastaya
sistematik olarak değişiyorsa ve bu değişim kovaryatlardan (yaş, kilo,
bazal nabız, böbrek/karaciğer fonksiyonu...) TAHMİN EDİLEBİLİYORSA,
mimaride kapatılabilir bir açık var demektir.

YÖNTEM (hiç sinir ağı eğitmeden):
  1. Her trajectory için yanıt eğrisi  r_t = y_t - y_0  (taban farkı).
  2. Popülasyon genelinde ORTAK bir şekil f_t (normalize ortalama yanıt).
  3. Trajectory-başına tek bir KAZANÇ skaleri  g = <r, f> / <f, f>
     -- "bu trajectory ortak şeklin kaç katı tepki verdi".
  4. g'yi ÖNCE sadece log(doz)dan, SONRA log(doz)+kovaryatlardan ridge
     regresyonla tahmin et (train'de fit, test'te değerlendir).
     ARADAKİ FARK = kovaryatların doza EK OLARAK açıkladığı pay.
     Bu, `goal_net(a)`'nın YAPISAL OLARAK erişemediği sinyalin ta kendisi.

Bu bir ÜST SINIR değil, KARAR ÖLÇÜSÜ: fark ~0 ise hasta-koşullandırma
boşuna; büyükse mimari değişikliği hak ediyor.

NOT (sızıntı): tüm regresyonlar train hastalarında fit edilir, test
hastalarında değerlendirilir; hasta-düzeyi bölünme (`determine_split`)
sayesinde aynı hasta iki tarafta olamaz. Kovaryatlar t=0 öncesi statik
bilgi -- CircAdapt'in ilaç-sonrası çıktısı DEĞİL.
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


def ridge_fit(X, y, lam=1.0):
    """Kapalı-form ridge (bias sütunu cezalandırılmaz)."""
    n, d = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    P = np.eye(d + 1) * lam
    P[0, 0] = 0.0
    return np.linalg.solve(Xb.T @ Xb + P, Xb.T @ y)


def ridge_pred(w, X):
    return np.hstack([np.ones((len(X), 1)), X]) @ w


def r2(y, yhat):
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(BASE_DIR, "data", "transient_dataset_v3_lag"))
    ap.add_argument("--lam", type=float, default=1.0)
    args = ap.parse_args()

    d = np.load(os.path.join(args.data, "dataset.npz"), allow_pickle=False)
    tid = d["trajectory_id"]
    fidx = d["frame_idx"]
    split = d["split"].astype(str)

    sira = np.lexsort((fidx, tid))
    tid, fidx, split = tid[sira], fidx[sira], split[sira]
    kolon = {k: d[k][sira] for k in
             set(list(ALAN_ADI.values()) + CONTINUOUS_PATIENT_FIELDS +
                 ["conc_mg_L", "dose_mg_per_kg", "comorbidity"])}

    uid, bas = np.unique(tid, return_index=True)
    n_kare = int(np.bincount(tid).max())
    print(f"veri: {args.data}")
    print(f"  {len(uid)} trajectory x {n_kare} kare, "
          f"train/val/test trajectory: "
          f"{sum(split[bas] == 'train')}/{sum(split[bas] == 'val')}/{sum(split[bas] == 'test')}\n",
          flush=True)

    # --- trajectory-başına matrisler
    def traj_matris(ad):
        return kolon[ad].reshape(len(uid), n_kare)

    dozlar = kolon["dose_mg_per_kg"][bas]
    tr_split = split[bas]

    # kovaryatlar (statik -> ilk kareden)
    kov = np.stack([kolon[f][bas] for f in CONTINUOUS_PATIENT_FIELDS], axis=1).astype(np.float64)
    kom = kolon["comorbidity"][bas].astype(str)
    onehot = np.zeros((len(uid), len(COMORBIDITY_CATEGORIES)))
    for j, c in enumerate(COMORBIDITY_CATEGORIES):
        onehot[:, j] = (kom == c)
    kov = np.hstack([kov, onehot])
    kov_adlari = CONTINUOUS_PATIENT_FIELDS + [f"comorb:{c}" for c in COMORBIDITY_CATEGORIES]

    trm = tr_split == "train"
    tem = tr_split == "test"
    # kovaryat standardizasyonu SADECE train'den (sızıntı yok)
    mu, sd = kov[trm].mean(0), kov[trm].std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    kovn = (kov - mu) / sd
    logdoz = np.log(dozlar).reshape(-1, 1).astype(np.float64)
    logdoz_n = (logdoz - logdoz[trm].mean()) / logdoz[trm].std()

    print("=" * 88)
    print(f"{'alan':6s} {'yanıt std':>11s} {'R2(sadece doz)':>15s} {'R2(doz+kovaryat)':>17s} "
          f"{'KOVARYAT KATKISI':>18s}")
    print("=" * 88)

    ozet = {}
    for alan in SCALAR_TARGET_FIELDS:
        Y = traj_matris(ALAN_ADI[alan]).astype(np.float64)
        R = Y - Y[:, [0]]                       # taban farkı: r_t = y_t - y_0

        # ortak şekil f: train trajectory'lerinin normalize ortalaması
        Rtr = R[trm]
        olcek = np.linalg.norm(Rtr, axis=1, keepdims=True)
        olcek = np.where(olcek < 1e-12, 1.0, olcek)
        f = (Rtr / olcek).mean(axis=0)
        f = f / max(np.linalg.norm(f), 1e-12)

        g = R @ f                               # trajectory-başına kazanç skaleri
        # ortak şeklin yanıtın ne kadarını yakaladığı (sağlık kontrolü)
        aciklanan = 1.0 - ((R - np.outer(g, f)) ** 2).sum() / max((R ** 2).sum(), 1e-12)

        w_d = ridge_fit(logdoz_n[trm], g[trm], args.lam)
        r2_d = r2(g[tem], ridge_pred(w_d, logdoz_n[tem]))

        X_dk = np.hstack([logdoz_n, kovn])
        w_dk = ridge_fit(X_dk[trm], g[trm], args.lam)
        r2_dk = r2(g[tem], ridge_pred(w_dk, X_dk[tem]))

        ozet[alan] = (r2_d, r2_dk, aciklanan)
        print(f"{alan:6s} {g.std():11.4f} {r2_d:15.4f} {r2_dk:17.4f} "
              f"{r2_dk - r2_d:+18.4f}")

    print("=" * 88)
    print("\nortak şeklin yanıt varyansını açıklama oranı (sağlık kontrolü, ~1 iyi):")
    for alan, (_, _, a) in ozet.items():
        print(f"  {alan:6s} {a:.3f}")

    print("\n" + "=" * 88)
    print("EN GÜÇLÜ KOVARYATLAR (doz kontrol edildikten sonra, |standart katsayı|)")
    print("=" * 88)
    for alan in SCALAR_TARGET_FIELDS:
        Y = traj_matris(ALAN_ADI[alan]).astype(np.float64)
        R = Y - Y[:, [0]]
        Rtr = R[trm]
        olcek = np.linalg.norm(Rtr, axis=1, keepdims=True)
        olcek = np.where(olcek < 1e-12, 1.0, olcek)
        f = (Rtr / olcek).mean(axis=0)
        f = f / max(np.linalg.norm(f), 1e-12)
        g = R @ f
        X_dk = np.hstack([logdoz_n, kovn])
        w = ridge_fit(X_dk[trm], g[trm], args.lam)[1:]
        adlar = ["log(doz)"] + kov_adlari
        idx = np.argsort(-np.abs(w))[:5]
        print(f"  {alan:5s}: " + ", ".join(f"{adlar[i]}={w[i]:+.3f}" for i in idx))

    print("\n" + "=" * 88)
    print("YORUM")
    print("=" * 88)
    art = {a: ozet[a][1] - ozet[a][0] for a in ozet}
    en_iyi = max(art, key=art.get)
    print(f"  Kovaryatların doza EK katkısı en yüksek alan: {en_iyi} (+{art[en_iyi]:.4f} R2).")
    print("  Bu pay, `goal_net(a_t)`'nin YAPISAL OLARAK göremediği sinyaldir --")
    print("  tahminciye hasta bağlamı verilmedikçe erişilemez.")


if __name__ == "__main__":
    main()
