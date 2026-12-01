"""
Faz 24 -- `B_hasta_kazanci` neden v3_lag'de kazanıp v5'te kaybetti?
====================================================================

OLGU: aynı mimari, aynı hiperparametre, aynı fizik; yalnızca veri seti
farklı (v3_lag: 780 hasta / 156 test trajectory, v5: 1100 hasta / 285 test
trajectory, ilk 780 hasta ORTAK).

  v3_lag: EF -11.1% (3/3 iyi), CO -5.3%, ESV -3.4%   -> kazanıyor
  v5:     EF +29.2%, nabız +170.6%, EDV +3.6%        -> kaybediyor

"Popülasyon değişti" en kolay açıklama ama TEK açıklama değil. Bu betik
üç rakip açıklamayı ayırt eder -- hepsi mevcut sonuç JSON'larından, YENİ
EĞİTİM GEREKTİRMEDEN:

  H1 -- EĞİTİM KARARSIZLIĞI: fark, tohumlar arası oynaklıktan geliyor
        (tek kötü tohum ortalamayı taşıyor). Sınama: tohum-içi dağılım,
        medyan-tohum kıyası, tohumu dışarıda bırakma (leave-one-seed-out).
  H2 -- UÇ TRAJECTORY'LER: fark, birkaç felaket trajectory'den geliyor,
        tipik hasta etkilenmiyor. Sınama: eşleştirilmiş (paired) trajectory
        farkının medyanı vs ortalaması, toplam farkın en kötü %5'ten gelen
        payı.
  H3 -- GERÇEK POPÜLASYON KAYMASI: fark bütün trajectory dağılımına yayılmış,
        tipik hasta da kötüleşiyor. Sınama: iyileşen trajectory oranı;
        H2/H1 elenirse geriye bu kalır.

Ayrım ÖNEMLİ: H1 ise çözüm daha çok tohum / daha kararlı optimizasyon;
H2 ise çözüm dayanıklılık (robustness); H3 ise fikir gerçekten yanlış.
"""
import argparse
import json
import os
import sys

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELDS = ["ef", "co", "hr", "edv", "esv"]


def yukle(yol):
    with open(yol, encoding="utf-8") as f:
        return json.load(f)


def seed_ortalamalari(sonuc, varyant, alan):
    return {s: float(np.mean(sonuc[varyant][s][alan])) for s in sorted(sonuc[varyant])}


def analiz(sonuc, etiket, a_ad, b_ad, log):
    log(f"\n{'=' * 90}\n{etiket}\n{'=' * 90}")
    if a_ad not in sonuc or b_ad not in sonuc:
        log(f"  ATLANDI -- {a_ad} veya {b_ad} bu dosyada yok ({list(sonuc)})")
        return

    ortak = sorted(set(sonuc[a_ad]) & set(sonuc[b_ad]))
    log(f"  ortak tohumlar: {ortak}")

    log(f"\n  H1 -- EĞİTİM KARARSIZLIĞI (tohumlar arası)")
    log(f"  {'alan':<6} {'A tohumlar':<26} {'B tohumlar':<26} {'A cv':>7} {'B cv':>7}")
    for f in FIELDS:
        a = seed_ortalamalari(sonuc, a_ad, f)
        b = seed_ortalamalari(sonuc, b_ad, f)
        av = [a[s] for s in ortak]
        bv = [b[s] for s in ortak]
        # cv = değişim katsayısı (std/ort) -- ölçekten bağımsız oynaklık
        acv = float(np.std(av) / np.mean(av)) if np.mean(av) else float("nan")
        bcv = float(np.std(bv) / np.mean(bv)) if np.mean(bv) else float("nan")
        log(f"  {f:<6} {str([round(x, 4) for x in av]):<26} "
            f"{str([round(x, 4) for x in bv]):<26} {acv:>7.3f} {bcv:>7.3f}")

    log(f"\n  H1b -- MEDYAN TOHUM ve TOHUM DIŞARIDA BIRAKMA (leave-one-seed-out)")
    log(f"  {'alan':<6} {'ort değişim':>12} {'medyan tohum':>14} {'en iyi LOO':>12} {'en kötü LOO':>13}")
    for f in FIELDS:
        av = [seed_ortalamalari(sonuc, a_ad, f)[s] for s in ortak]
        bv = [seed_ortalamalari(sonuc, b_ad, f)[s] for s in ortak]
        ort_deg = 100 * (np.mean(bv) - np.mean(av)) / np.mean(av)
        med_deg = 100 * (np.median(bv) - np.median(av)) / np.median(av)
        loo = []
        for i in range(len(ortak)):
            a2 = [av[j] for j in range(len(av)) if j != i]
            b2 = [bv[j] for j in range(len(bv)) if j != i]
            loo.append(100 * (np.mean(b2) - np.mean(a2)) / np.mean(a2))
        log(f"  {f:<6} {ort_deg:>+11.1f}% {med_deg:>+13.1f}% "
            f"{min(loo):>+11.1f}% {max(loo):>+12.1f}%")

    log(f"\n  H2/H3 -- EŞLEŞTİRİLMİŞ TRAJECTORY ANALİZİ (tohumlar birleştirilmiş)")
    log(f"  {'alan':<6} {'ort fark':>10} {'medyan fark':>12} {'iyileşen%':>10} "
        f"{'en kotu %5 payi':>19}")
    for f in FIELDS:
        farklar = []
        for s in ortak:
            a = np.asarray(sonuc[a_ad][s][f])
            b = np.asarray(sonuc[b_ad][s][f])
            if len(a) != len(b):
                log(f"  {f:<6} UYUMSUZ uzunluk ({len(a)} vs {len(b)}) -- atlandı")
                farklar = None
                break
            farklar.append(b - a)          # pozitif = B daha kötü
        if farklar is None:
            continue
        d = np.concatenate(farklar)
        iyilesen = 100.0 * float(np.mean(d < 0))
        # toplam kötüleşmenin ne kadarı en kötü %5'ten geliyor?
        k = max(1, int(0.05 * len(d)))
        en_kotu = np.sort(d)[-k:]
        pay = 100.0 * float(en_kotu.sum() / d.sum()) if abs(d.sum()) > 1e-12 else float("nan")
        log(f"  {f:<6} {float(np.mean(d)):>+10.4f} {float(np.median(d)):>+12.4f} "
            f"{iyilesen:>9.1f}% {pay:>18.1f}%")

    log("\n  OKUMA KILAVUZU:")
    log("    * medyan tohum ~0 ama ortalama büyük  -> H1 (tek tohum taşıyor)")
    log("    * LOO aralığı işaret değiştiriyor     -> H1 (sonuç 3 tohumla kararsız)")
    log("    * medyan fark ~0 ama ortalama büyük   -> H2 (uç trajectory'ler)")
    log("    * en kötü %5'in payı > %50            -> H2 (kuyruk taşıyor)")
    log("    * iyileşen% < 50 ve medyan fark > 0   -> H3 (tipik hasta da kötüleşiyor)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3lag", default=os.path.join(BASE_DIR, "logs", "faz17_sonuc.json"))
    ap.add_argument("--v5", default=os.path.join(BASE_DIR, "logs", "faz17_v5_sonuc.json"))
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "logs", "faz24_teshis.log"))
    args = ap.parse_args()

    def log(msg):
        print(msg, flush=True)
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    log(f"\n{'#' * 90}\nFAZ 24 -- B_hasta_kazanci işaret değiştirmesi teşhisi\n{'#' * 90}")
    for yol, etiket in [(args.v3lag, "VERİ: v3_lag (780 hasta) -- B BURADA KAZANMIŞTI"),
                        (args.v5, "VERİ: v5 (1100 hasta) -- B BURADA KAYBETTİ")]:
        if not os.path.exists(yol):
            log(f"\nEKSİK: {yol}")
            continue
        analiz(yukle(yol), etiket, "A_temel", "B_hasta_kazanci", log)


if __name__ == "__main__":
    main()
