"""
Faz 32 -- Topluluk kazancının mekanizması: yanlılık mı, varyans mı?
====================================================================

OLGU (`faz26`): topluluk kazancı alanlara göre 40 kat değişiyor --
nabızda −%24.4, EDV'de −%5.6, CO'da −%0.7. Neden?

HİPOTEZ: bir modelin hatası iki parçadan oluşur:

  hata = YANLILIK (bias, tüm tohumlarda ORTAK)  +  GÜRÜLTÜ (tohuma özgü)

Ortalama almak GÜRÜLTÜYÜ siler (n üye ile varyans 1/n'e iner) ama
YANLILIĞA dokunamaz -- çünkü yanlılık zaten hepsinde aynı. Dolayısıyla:

  topluluk kazancı ≈ hatanın GÜRÜLTÜ payı ile orantılı olmalı.

Bu, projenin kendi bulgularıyla da tutarlı bir öngörü üretir: §2.5 nabzın
%99.9'unun dozla açıklandığını ölçtü -- yani nabızda öğrenilecek yapı
neredeyse tamamen yakalanmış, geriye kalan hata çoğunlukla optimizasyon
gürültüsü olmalı => topluluk çok kazandırır. EDV/ESV'de ise §2.5/§2.4
YAPISAL bir tavan ölçtü (delta hastadan bağımsız) -- bu tavan her tohumda
AYNI şekilde vurur, yani yanlılıktır => topluluk az kazandırır.

ÖLÇÜM: her alan ve her trajectory için, modellerin İŞARETLİ ortalama hatası
e_i alınır (faz26 bunları `isaretli_per_traj` olarak kaydediyor):

  yanlılık² = ort_traj( (ort_i e_i)² )        <- topluluktan SONRA da kalan
  varyans   = ort_traj( ort_i (e_i - ē)² )    <- topluluğun sildiği

  gürültü payı = varyans / (yanlılık² + varyans)
  öngörülen MSE azalması = gürültü payı · (1 - 1/n)

Bu öngörü ölçülen kazançla karşılaştırılır. Tutarsa mekanizma kanıtlanmış
olur; tutmazsa açıklama yanlış demektir.

DİKKAT: öngörü MSE üzerinden, ölçüm MAE üzerinden. İkisi birebir aynı
ölçek değil (MAE ~ sqrt(MSE) mertebesinde davranır), o yüzden MSE
öngörüsünün karekökü de raporlanıyor -- kıyas SIRALAMA düzeyinde
yorumlanmalı, ondalık düzeyde değil.
"""
import argparse
import json
import os

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELDS = ["ef", "co", "hr", "edv", "esv"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", nargs="+", required=True, help="faz26 sonuç JSON'ları")
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "logs", "faz32_yanlilik_varyans.log"))
    args = ap.parse_args()

    def log(msg):
        print(msg, flush=True)
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    log(f"\n{'#' * 100}\nFAZ 32 -- topluluk kazancı: yanlılık mı varyans mı\n{'#' * 100}")

    for yol in args.json:
        if not os.path.exists(yol):
            log(f"\nEKSİK: {yol}")
            continue
        with open(yol, encoding="utf-8") as f:
            d = json.load(f)
        if "isaretli_per_traj" not in d:
            log(f"\n{os.path.basename(yol)}: `isaretli_per_traj` yok "
                f"(faz26 güncellemesinden ÖNCE üretilmiş) -- atlanıyor.")
            continue

        isaretli = d["isaretli_per_traj"]
        n = len(isaretli)
        log(f"\n{'=' * 100}\n{os.path.basename(yol)}  [{d.get('etiket', '?')}]  n={n} model\n{'=' * 100}")
        log(f"  {'alan':<6} {'|yanlılık|':>11} {'std(gürültü)':>13} {'gürültü payı':>13} "
            f"{'öngörü (MSE)':>13} {'öngörü (√MSE)':>14} {'ÖLÇÜLEN (MAE)':>14}")

        for f in FIELDS:
            E = np.array([isaretli[i][f] for i in range(n)], dtype=float)   # (n, n_traj)
            e_ort = E.mean(axis=0)                                          # trajectory başına
            yanlilik2 = float(np.mean(e_ort ** 2))
            varyans = float(np.mean(np.mean((E - e_ort) ** 2, axis=0)))
            pay = varyans / (yanlilik2 + varyans) if (yanlilik2 + varyans) > 0 else float("nan")
            # MSE_topluluk / MSE_tek = (yanlilik2 + varyans/n) / (yanlilik2 + varyans)
            oran = (yanlilik2 + varyans / n) / (yanlilik2 + varyans) if (yanlilik2 + varyans) > 0 else float("nan")
            ongoru_mse = 100.0 * (oran - 1)
            ongoru_kok = 100.0 * (np.sqrt(oran) - 1)
            olculen = d["ozet"][f]["kazanc_yuzde"]
            log(f"  {f:<6} {np.sqrt(yanlilik2):>11.4f} {np.sqrt(varyans):>13.4f} "
                f"{pay:>12.1%} {ongoru_mse:>12.1f}% {ongoru_kok:>13.1f}% {olculen:>13.1f}%")

        # sıralama tutarlılığı: öngörü ve ölçüm aynı sırayı veriyor mu?
        ong, olc = [], []
        for f in FIELDS:
            E = np.array([isaretli[i][f] for i in range(n)], dtype=float)
            e_ort = E.mean(axis=0)
            y2 = float(np.mean(e_ort ** 2))
            v = float(np.mean(np.mean((E - e_ort) ** 2, axis=0)))
            ong.append(v / (y2 + v) if (y2 + v) > 0 else np.nan)
            olc.append(-d["ozet"][f]["kazanc_yuzde"])
        ong, olc = np.array(ong), np.array(olc)
        rx, ry = np.argsort(np.argsort(ong)), np.argsort(np.argsort(olc))
        rx, ry = rx - rx.mean(), ry - ry.mean()
        payda = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
        rs = float((rx * ry).sum() / payda) if payda else float("nan")
        log(f"\n  gürültü payı ile ölçülen kazanç arasında sıra korelasyonu: {rs:+.2f}")
        log(f"  (+1.00 = mekanizma TAM doğrulandı; 0 civarı = açıklama yanlış)")
        log(f"  alan sırası (gürültü payına göre): "
            f"{[FIELDS[i] for i in np.argsort(-ong)]}")
        log(f"  alan sırası (ölçülen kazanca göre): "
            f"{[FIELDS[i] for i in np.argsort(-olc)]}")


if __name__ == "__main__":
    main()
