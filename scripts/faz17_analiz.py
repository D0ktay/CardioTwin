"""
Faz 17 çözümleyici -- kısmi sonuçları ANINDA okur.
=====================================================

`faz17_patient_conditioned_ablation.py` karşılaştırmayı yalnızca DÖRT
varyantın tamamı bitince yapıyor (~7 saat). Ama asıl kontrast (A temel vs
D ikisi birlikte) ilk ~3.5 saatte hazır oluyor. Bu script `logs/faz17_sonuc.json`'u
olduğu gibi okuyup elde ne varsa karşılaştırır.

İKİ ŞEY YAPAR:

1. İSTATİSTİK -- projenin benimseme eşiği (Wilcoxon p<0.05 VE HER tohumda
   |Cliff's δ|>=0.33 VE tüm tohumlarda aynı yön).

2. **KAZANÇ YOLU GERÇEKTEN EĞİTİLDİ Mİ** (zorunlu tanı). `gain_net` ve
   `gamma_net` sıfır ilklendirilmiş (γ≡1). lr=1e-5 ve en iyi epoch tipik
   olarak 1 olduğu için, yeni yollar HİÇ HAREKET ETMEDEN eğitim bitmiş
   olabilir. O durumda B/D varyantları A'yla neredeyse aynı çıkar ve bu
   *"fikir işe yaramadı"* DEĞİL *"fikir denenmedi"* demektir. Bu ayrımı
   yapmadan sonuç yorumlanamaz.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALANLAR = ["ef", "co", "hr", "edv", "esv"]
KARAR_ALANLARI = ["ef", "co", "edv", "esv"]   # nabız hariç: tohum varyansı 180x


def cliffs_delta(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return ((x[:, None] > y[None, :]).sum() - (x[:, None] < y[None, :]).sum()) / (len(x) * len(y))


def kazanc_yolu_tanisi(out_root, varyant, seedler):
    """Sıfır-ilklendirilmiş yollar gerçekten hareket etti mi?"""
    satirlar = []
    for s in seedler:
        d = os.path.join(out_root, f"{varyant}_seed{s}")
        for dosya, anahtarlar in (("goal_predictor.pt", ["gain_net", "alpha_net"]),
                                  ("encoder.pt", ["gamma_net", "beta_net"])):
            yol = os.path.join(d, dosya)
            if not os.path.exists(yol):
                continue
            sd = torch.load(yol, map_location="cpu")
            for ad in anahtarlar:
                # sıfır ilklendirilen SON katman
                son = [k for k in sd if k.startswith(ad + ".") and k.endswith(".weight")]
                if not son:
                    continue
                k = sorted(son)[-1]
                satirlar.append((s, k, float(sd[k].abs().mean()), float(sd[k].abs().max())))
    return satirlar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-json", default=os.path.join(BASE_DIR, "logs", "faz17_sonuc.json"))
    ap.add_argument("--out-root", default=os.path.join(BASE_DIR, "models", "faz17"))
    ap.add_argument("--temel", default="A_temel")
    args = ap.parse_args()

    with open(args.results_json, encoding="utf-8") as f:
        r = json.load(f)
    print(f"varyantlar: {', '.join(f'{k} ({len(v)} tohum)' for k, v in r.items())}\n")

    if args.temel not in r:
        print(f"temel çizgi ({args.temel}) henüz yok."); return

    for varyant in r:
        if varyant == args.temel:
            continue
        ortak = sorted(set(r[args.temel]) & set(r[varyant]), key=int)
        if not ortak:
            continue
        print("=" * 104)
        print(f"{varyant}  vs  {args.temel}   ({len(ortak)} ortak tohum: {ortak})")
        print("=" * 104)
        print(f"  {'alan':5s} {'A (MAE)':>9s} {'yeni':>9s} {'değişim':>9s} {'p':>10s} "
              f"{'ort δ':>8s} {'yön':>5s} {'en zayıf δ':>11s}  karar")
        from scipy.stats import wilcoxon
        kararlar = {}
        for f in ALANLAR:
            a_all = np.concatenate([np.array(r[args.temel][s][f]) for s in ortak])
            b_all = np.concatenate([np.array(r[varyant][s][f]) for s in ortak])
            ds, yon = [], 0
            for s in ortak:
                a_s, b_s = np.array(r[args.temel][s][f]), np.array(r[varyant][s][f])
                ds.append(cliffs_delta(b_s, a_s))
                yon += int(b_s.mean() < a_s.mean())
            try:
                p = wilcoxon(a_all, b_all).pvalue
            except ValueError:
                p = float("nan")
            zayif = min(ds, key=abs)
            benimse = (p < 0.05 and abs(zayif) >= 0.33 and yon == len(ortak) and np.mean(ds) < 0)
            kararlar[f] = benimse
            etiket = ("BENIMSE" if benimse else
                      ("iyileşme (eşik altı)" if np.mean(ds) < 0 and yon == len(ortak) else
                       ("KÖTÜLEŞME" if np.mean(ds) > 0 and yon == 0 else "-")))
            print(f"  {f:5s} {a_all.mean():9.4f} {b_all.mean():9.4f} "
                  f"{(b_all.mean() - a_all.mean()) / a_all.mean() * 100:+8.1f}% {p:10.2e} "
                  f"{np.mean(ds):+8.3f} {yon}/{len(ortak)} {zayif:+11.3f}  {etiket}")
        print(f"\n  Karar alanları (nabız hariç -- tohum varyansı 180x): "
              f"{sum(kararlar[f] for f in KARAR_ALANLARI)}/{len(KARAR_ALANLARI)} benimseme eşiğini geçti")

        # --- zorunlu tanı
        print(f"\n  --- KAZANÇ YOLU EĞİTİLDİ Mİ? (sıfırdan uzaklaştı mı) ---")
        satirlar = kazanc_yolu_tanisi(args.out_root, varyant, ortak)
        if not satirlar:
            print("    (bu varyantta sıfır-ilklendirilmiş yol yok -- temel mimari)")
        else:
            for s, k, ort, mx in satirlar:
                if k.startswith("beta_net"):
                    # β YAPISAL OLARAK sıfırda kalmak ZORUNDA: fark-gömülü
                    # temsilde enc(s_t)-enc(s_0) içinde β(c)-β(c)=0 olduğu için
                    # bu ağa HİÇ gradyan akmaz. Bu bir eğitim başarısızlığı
                    # DEĞİL, mimarinin matematiğinin doğrulanmasıdır
                    # (bkz. tests/test_model_v5.py::test_film_beta_farkta_sadelesir).
                    # Pratik sonuç: β bu rejimde ÖLÜ PARAMETRE, kaldırılabilir.
                    durum = ("beklenen: farkta sadeleşiyor, gradyan almıyor (ölü parametre)"
                             if ort <= 1e-12 else "BEKLENMEDİK: β sıfırdan ayrılmış?!")
                else:
                    durum = "HAREKET ETTİ" if ort > 1e-4 else "*** SIFIRDA KALDI -- FİKİR DENENMEDİ ***"
                print(f"    seed{s} {k:28s} |w|ort={ort:.3e} |w|max={mx:.3e}  {durum}")
            etkin = [x for x in satirlar if not x[1].startswith("beta_net")]
            if etkin and all(x[2] <= 1e-4 for x in etkin):
                print("\n    >>> UYARI: yollar eğitilmemiş. Sonuç 'fikir işe yaramadı' DEĞİL,")
                print("        'fikir denenmedi' demektir. Çözüm: gain_net/gamma_net için")
                print("        ayrı ve daha yüksek lr'li parametre grubu, ya da küçük rastgele")
                print("        ilklendirme.")
        print()


if __name__ == "__main__":
    main()
