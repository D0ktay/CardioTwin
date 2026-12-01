"""
Faz 16c -- "Hasta-koşullandırma ne kadar kazandırır?" sorusunun MAE cinsinden
cevabı (modelin raporlanan hatasıyla AYNI birimde).
==============================================================================

İLK DENEME GEÇERSİZDİ -- kaydı burada duruyor çünkü hata öğreticidir.
Faz 16'nın "ortak şekil x trajectory-başına tek kazanç skaleri" ayrışımını
tavan olarak kullanmıştım. Sonuç saçmaydı: sözde "tavan" nabızda 0.4180
çıktı, gerçek JEPA v4 ise 0.0607 -- yani model "tavanının" 7 KAT ALTINDA.
Sebep: tek-şekil-x-skaler, JEPA'dan **daha zayıf** bir model sınıfı.
JEPA'nın `goal_net(a_t)` her adımda aksiyonun DOĞRUSAL OLMAYAN bir
fonksiyonu; doza göre yanıtın ŞEKLİ de değişebiliyor (Emax doygunluğu),
tek sabit şekil bunu yapamıyor. Daha zayıf bir sınıf, daha güçlü bir
sınıfa tavan olamaz.
(Bu, JEPA_SYSTEM_REPORT §18.6'daki metodolojik hatanın aynısı: iki farklı
paydayı karşılaştırmak.)

GEÇERLİ YÖNTEM (bu dosyanın yaptığı). Mevcut mimarinin gerçek sınırı şudur
(faz18 #5/#6'da kanıtlandı): rollout, aksiyon dizisinin fonksiyonudur ve
aksiyon dizisi tek bir skalerle -- `dose_mg_per_kg` -- belirlenir. O hâlde
"yalnızca aksiyona bakan HERHANGİ bir modelin" en iyisi

    E[ r_t | doz ]

ve bunu HER ZAMAN ADIMI İÇİN AYRI, esnek bir tabanla (log dozun 3. derece
polinomu) kestiriyoruz -- yani şekil serbest, doza göre değişebiliyor.
Hasta-koşullu sınıfın tavanı ise E[ r_t | doz, kovaryatlar ].

  KAHİN-A  r_t ~ poly3(log doz)                 -> MEVCUT sınıfın tavanı
  KAHİN-B  r_t ~ poly3(log doz) + kovaryatlar   -> HASTA-KOŞULLU tavan

Her ikisi de train hastalarında fit, test hastalarında değerlendirilir;
her zaman adımı için ayrı regresyon (240 adım x 5 alan). İkisinin FARKI,
mimari değişikliğinin açtığı yerdir.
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

# JEPA_SYSTEM_REPORT §18.21 / faz4 (v3_lag, 240 adım, 3 tohum) -- yalnızca
# ölçek karşılaştırması için basılıyor, hesaba GİRMİYOR.
JEPA_V4_MAE = {"ef": 0.0460, "co": 0.0143, "hr": 0.0607, "edv": 0.1167, "esv": 0.1166}


def ridge_coef(X, Y, lam):
    """Çok-çıktılı ridge: X (n,d), Y (n,T) -> W (d+1,T). Bias cezalandırılmaz."""
    Xb = np.hstack([np.ones((len(X), 1)), X])
    P = np.eye(X.shape[1] + 1) * lam
    P[0, 0] = 0.0
    return np.linalg.solve(Xb.T @ Xb + P, Xb.T @ Y)


def ridge_apply(W, X):
    return np.hstack([np.ones((len(X), 1)), X]) @ W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(BASE_DIR, "data", "transient_dataset_v3_lag"))
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--derece", type=int, default=3, help="log doz polinom derecesi")
    ap.add_argument("--lam-grid", type=float, nargs="+",
                    default=[1e-2, 1e-1, 1, 10, 100, 1e3, 1e4, 1e5])
    args = ap.parse_args()

    global LAMBDALAR
    LAMBDALAR = args.lam_grid
    d = np.load(os.path.join(args.data, "dataset.npz"), allow_pickle=False)
    sira = np.lexsort((d["frame_idx"], d["trajectory_id"]))
    tid = d["trajectory_id"][sira]
    split = d["split"].astype(str)[sira]
    uid, bas = np.unique(tid, return_index=True)
    n_kare = int(np.bincount(tid).max())
    kol = lambda k: d[k][sira]
    trm, tem = split[bas] == "train", split[bas] == "test"

    def std_train(M):
        M = np.atleast_2d(np.asarray(M, dtype=np.float64))
        if M.shape[0] != len(uid):
            M = M.T
        mu, sd = M[trm].mean(0), M[trm].std(0)
        return (M - mu) / np.where(sd < 1e-9, 1.0, sd)

    u = std_train(np.log(kol("dose_mg_per_kg")[bas]).reshape(-1, 1))
    doz_taban = std_train(np.hstack([u ** k for k in range(1, args.derece + 1)]))

    kov = np.stack([kol(f)[bas] for f in CONTINUOUS_PATIENT_FIELDS], axis=1).astype(np.float64)
    kom = kol("comorbidity")[bas].astype(str)
    kov = std_train(np.hstack([kov, np.stack([(kom == c).astype(float)
                                              for c in COMORBIDITY_CATEGORIES], 1)]))

    X_A = doz_taban
    X_B = np.hstack([doz_taban, kov])
    vam = split[bas] == "val"

    def en_iyi_lam(X, R):
        """lambda'yi VAL split'inde sec (test'te DEGIL). Iki kahin farkli
        sayida ozellige sahip; tek bir sabit lambda ile kiyaslamak BUYUK
        modele haksizlik eder -- bu, ilk kosumda gercekten yasandi."""
        en, en_l = float("inf"), None
        for l in LAMBDALAR:
            W = ridge_coef(X[trm], R[trm], l)
            v = np.abs(R[vam] - ridge_apply(W, X[vam])).mean()
            if v < en:
                en, en_l = v, l
        return en_l

    # JEPA_V4_MAE, v3_lag test kümesinde ÖLÇÜLDÜ. Başka bir veri kümesinde
    # koşulduğunda "v4, tavanın %kaçı" sütunu FARKLI iki test kümesini
    # karşılaştırır ve ANLAMSIZDIR -- v4 o veride ne eğitildi ne değerlendirildi.
    _v3lag = "v3_lag" in os.path.basename(args.data)
    print(f"veri: {os.path.basename(args.data)} | test trajectory: {tem.sum()} | "
          f"doz tabanı: log dozun {args.derece}. derece polinomu")
    if not _v3lag:
        print("\n  !! UYARI: JEPA v4 sayıları v3_lag test kümesinde ölçüldü. Bu veri")
        print("     v3_lag DEĞİL, dolayısıyla 'v4, tavanın %kaçı' sütunu GEÇERSİZ")
        print("     (v4 bu veride ne eğitildi ne değerlendirildi). Yalnızca")
        print("     KAHİN-A / KAHİN-B karşılaştırması geçerlidir.")
    print("\n" + "=" * 104)
    print(f"{'alan':6s} {'persistence':>12s} {'KAHİN-A':>12s} {'KAHİN-B':>12s} "
          f"{'A→B kazanç':>12s} {'JEPA v4':>10s} {'v4, A tavanının':>17s}")
    print(f"{'':6s} {'(taban kopya)':>12s} {'(yalnız doz)':>12s} {'(+hasta)':>12s} "
          f"{'':>12s} {'(gerçek)':>10s} {'%kaçı':>17s}")
    print("=" * 104)

    ozet = {}
    for alan in SCALAR_TARGET_FIELDS:
        Y = kol(ALAN_ADI[alan]).reshape(len(uid), n_kare).astype(np.float64)
        R = (Y - Y[:, [0]])[:, 1:]                 # r_t, t=1..240 (rollout gibi)

        lA, lB = en_iyi_lam(X_A, R), en_iyi_lam(X_B, R)
        WA = ridge_coef(X_A[trm], R[trm], lA)
        WB = ridge_coef(X_B[trm], R[trm], lB)
        maeA = np.abs(R[tem] - ridge_apply(WA, X_A[tem])).mean(1).mean()
        maeB = np.abs(R[tem] - ridge_apply(WB, X_B[tem])).mean(1).mean()
        pers = np.abs(R[tem]).mean(1).mean()

        ozet[alan] = (pers, maeA, maeB)
        v4 = JEPA_V4_MAE[alan]
        print(f"{alan:6s} {pers:12.4f} {maeA:12.4f} {maeB:12.4f} "
              f"{(maeB - maeA) / maeA * 100:+11.1f}% {v4:10.4f} {100 * v4 / maeA:16.1f}%"
              f"   (lam A={lA:g} B={lB:g})")
    print("=" * 104)

    print("\nOKUMA KILAVUZU")
    print("  * KAHİN-A: yalnızca aksiyona bakan HERHANGİ bir modelin erişebileceği en iyi")
    print("    sonuç. Mevcut JEPA (v1..v5, hepsi) bu sınıfın içinde -- bkz. faz18 #5/#6.")
    print("  * 'v4, A tavanının %kaçı' sütunu: %100'e yakınsa model sınıfının sınırına")
    print("    dayanmış demektir ve daha fazla eğitim/veri değil MİMARİ değişikliği gerekir.")
    print("  * 'A→B kazanç': hasta-koşullandırmanın açtığı yer (negatif = iyileşme).")
    for alan, (p, a, b) in ozet.items():
        if _v3lag:
            durum = ("SINIRA DAYANMIŞ" if JEPA_V4_MAE[alan] / a > 0.85 else
                     "sınırın altında -- önce eğitim/veri")
            print(f"    {alan:5s}: v4 = tavanın %{100 * JEPA_V4_MAE[alan] / a:.0f}'i -> {durum}; "
                  f"hasta-koşullu tavan {(b - a) / a * 100:+.1f}%")
        else:
            print(f"    {alan:5s}: hasta-koşullu tavan {(b - a) / a * 100:+.1f}% "
                  f"(v4 kıyası bu veride geçersiz)")


if __name__ == "__main__":
    main()
