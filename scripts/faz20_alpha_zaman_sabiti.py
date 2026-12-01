"""
Faz 20 -- "α skaler yerine VEKTÖR olsa (boyut başına zaman sabiti) kazandırır mı?"
====================================================================================

FİKİR: tahminci özyinelemesi `z_{t+1} = (1−α)·z_t + α·goal(a_t)` TÜM gömülü
boyutlarına AYNI α'yı dayatıyor. Gerçek fizyolojide birden fazla zaman sabiti
vardır (kalp hızı hızlı, hacim yeniden dağılımı yavaş yanıt verir). Boyut
başına ayrı α, farklı latent faktörlerin farklı hızda hareket etmesine izin
verirdi.

TEST (eğitim yapmadan): tahminci özyinelemesinin KENDİSİ veriye uyduruluyor.
Her alan için, aksiyon eğrisi α ile üstel düzleştirilip yanıt eğrisine
regresyonla bağlanıyor; α ızgara üzerinde taranıp val MAE'yi en küçükleyen
seçiliyor. Alanlar FARKLI α istiyorsa vektör α kazanç verir; AYNI α'da
buluşuyorlarsa skaler yeterlidir.

SONUÇ (transient_dataset_v3_lag):

    alan   en iyi α   τ (sn)    α=0.221'e göre kayıp
    ef        0.221     40.0    +0.0%
    co        0.221     40.0    +0.0%
    hr        0.221     40.0    +0.0%
    edv       0.200     44.8    +0.0%   (val MAE 0.10635 vs 0.10636 -- fark 1e-5)
    esv       0.221     40.0    +0.0%

Paylaşılan tek α=0.221 kullanmanın EN BÜYÜK maliyeti: **%0.00**.

KARAR ÖLÇÜTÜ argmin DEĞİL, MALİYET olmalı. EDV'de amaç fonksiyonu çok düz
ve argmin komşu ızgara noktasına (0.200) kayıyor; buna bakıp "alanlar farklı
α istiyor" demek YANLIŞ olurdu -- iki α arasındaki val MAE farkı 1e-5, yani
sıfır. Doğru soru "paylaşılan α ne kadar kaybettiriyor" ve cevap: hiç.

Arama dejenere DEĞİL -- nabızda val MAE ızgara boyunca 15 KAT değişiyor
(α=0.02'de 0.344, α=0.221'de 0.0225) ve minimum keskin.

SEBEP: `transient_integration.py`, etki gecikmesini TEK bir skaler duruma
(`effect_lagged`) TEK bir τ ile uyguluyor; HR/SBP hedefleri ve dolayısıyla
tüm alanlar o tek durumdan türüyor. Yani veride FİZİKSEL OLARAK tek bir
zaman sabiti var. Vektör α'nın öğrenecek bir şeyi yok.

=> FİKİR ÇÜRÜTÜLDÜ (bu veri üreteci için).

BONUS DOĞRULAMA: modelin ürettiği α=0.221, veriyi üreten τ=40 sn'yi
BİREBİR geri veriyor. Yani α seçimi doğru; bu, JEPA_SYSTEM_REPORT §18.5'teki
"kare aralığı değişirse α yeniden hesaplanmalı" kuralının bağımsız teyidi.

UYARI -- KAPSAM: bu, SENTETİK üretecin bir özelliğidir, gerçek fizyolojinin
değil. Gerçek kalpte birden çok zaman sabiti vardır. Üreteç çok-bölmeli hale
gelirse ya da gerçek hasta verisine geçilirse bu fikir YENİDEN GEÇERLİ olur.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np

from worldmodel.learned_dynamics.state_repr import SCALAR_TARGET_FIELDS

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALAN_ADI = {"ef": "ef", "co": "co", "hr": "current_hr", "edv": "edv", "esv": "esv"}
ALPHALAR = [0.02, 0.05, 0.1, 0.15, 0.2, 0.221, 0.25, 0.3, 0.4, 0.55, 0.7, 0.9]


def smooth(X, al):
    """Tahminci özyinelemesinin ta kendisi: z_t = (1−α)·z_{t−1} + α·x_t."""
    out = np.zeros_like(X)
    acc = np.zeros(len(X))
    for t in range(X.shape[1]):
        acc = (1 - al) * acc + al * X[:, t]
        out[:, t] = acc
    return out


def rc(X, y, l):
    Xb = np.hstack([np.ones((len(X), 1)), X])
    P = np.eye(X.shape[1] + 1) * l
    P[0, 0] = 0.0
    return np.linalg.solve(Xb.T @ Xb + P, Xb.T @ y)


def ap(W, X):
    return np.hstack([np.ones((len(X), 1)), X]) @ W


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default=os.path.join(BASE_DIR, "data", "transient_dataset_v3_lag"))
    a.add_argument("--dt", type=float, default=10.0, help="kare aralığı, saniye")
    a.add_argument("--ayrinti", action="store_true", help="α ızgarasının tamamını bas")
    args = a.parse_args()

    d = np.load(os.path.join(args.data, "dataset.npz"), allow_pickle=False)
    s = np.lexsort((d["frame_idx"], d["trajectory_id"]))
    tid, sp = d["trajectory_id"][s], d["split"].astype(str)[s]
    uid, bas = np.unique(tid, return_index=True)
    nk = int(np.bincount(tid).max())
    kol = lambda k: d[k][s]
    trm, vam = sp[bas] == "train", sp[bas] == "val"
    A = kol("conc_mg_L").reshape(len(uid), nk).astype(float)
    idx = np.repeat(np.arange(len(uid)), nk - 1)

    print(f"veri: {os.path.basename(args.data)} | dt={args.dt} sn")
    print(f"üretimdeki α=0.221 -> τ = {-args.dt / np.log(1 - 0.221):.1f} sn\n")
    print("=" * 76)
    print(f"{'alan':6s} {'en iyi α':>10s} {'τ (sn)':>9s} {'val MAE':>10s} "
          f"{'α=0.221 MAE':>13s} {'kayıp':>9s}")
    print("=" * 76)

    secilen, kayiplar = {}, {}
    for alan in SCALAR_TARGET_FIELDS:
        Y = kol(ALAN_ADI[alan]).reshape(len(uid), nk).astype(float)
        y = (Y - Y[:, [0]])[:, 1:].ravel()
        en, en_al, at0 = 1e18, None, None
        egri = []
        for al in ALPHALAR:
            F = np.stack([smooth(A ** k, al)[:, 1:] for k in (1, 2, 3)], axis=2)
            P = np.concatenate([F[:, :, k].ravel()[:, None] for k in range(3)], axis=1)
            W = rc(P[trm[idx]], y[trm[idx]], 1.0)
            v = np.abs(y[vam[idx]] - ap(W, P[vam[idx]])).mean()
            egri.append((al, v))
            if v < en:
                en, en_al = v, al
            if abs(al - 0.221) < 1e-9:
                at0 = v
        secilen[alan] = en_al
        kayiplar[alan] = 100 * (at0 - en) / en
        print(f"{alan:6s} {en_al:10.3f} {-args.dt / np.log(1 - en_al):9.1f} {en:10.5f} "
              f"{at0:13.5f} {100 * (at0 - en) / en:+8.1f}%")
        if args.ayrinti:
            for al, v in egri:
                print(f"         α={al:5.3f} (τ={-args.dt / np.log(1 - al):6.1f} sn) "
                      f"val MAE={v:.5f}{'  <-- üretim' if abs(al - 0.221) < 1e-9 else ''}")
    print("=" * 76)

    lo, hi = min(secilen.values()), max(secilen.values())
    print(f"\nalanların seçtiği α aralığı: {lo:.3f} - {hi:.3f}")

    # KARAR ÖLÇÜTÜ argmin DEĞİL, MALİYET. Amaç fonksiyonu bazı alanlarda ÇOK
    # DÜZ (EDV: α=0.200 ile 0.221 arasında val MAE farkı 1e-5 -- yani ~sıfır).
    # Böyle bir durumda argmin gürültüyle oynar ve "alanlar farklı α istiyor"
    # gibi YANLIŞ bir sonuca götürür. Doğru soru: PAYLAŞILAN tek bir α
    # kullanmak, alan başına en iyisine göre NE KADAR kaybettiriyor?
    en_kotu = max(kayiplar.values())
    en_kotu_alan = max(kayiplar, key=kayiplar.get)
    print(f"paylaşılan α=0.221 kullanmanın en büyük maliyeti: "
          f"{en_kotu:+.2f}% ({en_kotu_alan})")
    if en_kotu < 1.0:
        print("\nPAYLAŞILAN α HİÇBİR ALANDA KAYBETTİRMİYOR (<%1) -> skaler α yeterli,")
        print("VEKTÖR α'nın öğrenecek bir şeyi yok.")
        print("Sebep: üreteç etki gecikmesini TEK bir skaler duruma TEK bir τ ile uyguluyor.")
        print("KAPSAM UYARISI: bu sentetik üretecin özelliği; gerçek fizyolojide birden")
        print("çok zaman sabiti vardır ve üreteç değişirse fikir yeniden geçerli olur.")
    else:
        print(f"\nPaylaşılan α, {en_kotu_alan} alanında %{en_kotu:.1f} kaybettiriyor")
        print("-> vektör α (boyut başına zaman sabiti) kazanç verebilir, denenmeli.")


if __name__ == "__main__":
    main()
