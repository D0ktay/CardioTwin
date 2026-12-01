"""
Faz 27 -- Topluluk neden kazanıyor, ve "en iyi tohumu" seçebilir miyiz?
========================================================================

`faz26` ölçtü: 3 tohumun tahminlerini ortalamak 5/5 alanda kazandırıyor
(nabız −%20.8, EDV −%7.0, EF −%3.6, ESV −%2.1, CO −%0.5). İki soru kaldı:

SORU 1 -- NEDEN? `faz26`'nın öngörüsü "kazanç, tohumların MAE oynaklığıyla
(cv) orantılıdır" idi ve YARISI ÇÜRÜDÜ: EDV'de cv yalnızca 0.014 iken kazanç
%7. Demek ki doğru gösterge toplam MAE'nin oynaklığı değil. Doğru gösterge
şu olmalı: modellerin HATALARI birbiriyle ne kadar İLİŞKİSİZ. İki model aynı
ortalama hataya sahip olup TAMAMEN farklı yerlerde yanılabilir -- o zaman
ortalama almak çok kazandırır. Bu betik hata korelasyonunu ölçüp kazançla
karşılaştırır.

  Beklenti: düşük korelasyon -> yüksek topluluk kazancı.
  (Kaba tahmin: n modelin ortalama korelasyonu r ise, hata varyansı
   yaklaşık (r + (1-r)/n) katına iner.)

SORU 2 -- "EN İYİ TOHUMU SEÇSEK DAHA İYİ OLMAZ MI?" `faz26`, en iyi tohuma
KIYASLA topluluğun nabızda +%14.9 daha kötü olduğunu gösterdi. Ama bu kıyas
ancak en iyi tohumu ÖNCEDEN SEÇEBİLİYORSAK anlamlı. Elimizdeki tek seçim
ölçütü doğrulama kaybı (val_loss). Bu betik doğrudan sınar: val_loss
tohumları rollout başarısına göre DOĞRU SIRALIYOR MU?

Bu, projenin bilinen açık sorunuyla (DEVIR_RAPORU §4.1: "val_loss rollout
doğruluğuyla ters koreleli") aynı sorunun tohum-seçimi hâli. Sıralamıyorsa,
"en iyi tohumu seç" stratejisi UYGULANAMAZ ve topluluk tek gerçekçi seçenek
olarak kalır.

Hiçbir şey eğitmez -- faz26 JSON'larını ve model_config.json'ları okur.
"""
import argparse
import glob
import json
import os

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELDS = ["ef", "co", "hr", "edv", "esv"]


def spearman(x, y):
    """Sıra korelasyonu -- scipy'siz (proje bağımlılığı artırmamak için)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    rx, ry = rx - rx.mean(), ry - ry.mean()
    payda = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / payda) if payda else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topluluk-json", nargs="+", required=True)
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "logs", "faz27_topluluk_neden.log"))
    args = ap.parse_args()

    def log(msg):
        print(msg, flush=True)
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    log(f"\n{'#' * 96}\nFAZ 27 -- topluluk neden kazanıyor + tohum seçilebilir mi\n{'#' * 96}")

    for yol in args.topluluk_json:
        if not os.path.exists(yol):
            log(f"\nEKSİK: {yol}")
            continue
        with open(yol, encoding="utf-8") as f:
            d = json.load(f)
        log(f"\n{'=' * 96}\n{os.path.basename(yol)}  [{d.get('etiket', '?')}]\n{'=' * 96}")

        tekil = d["tekil_per_traj"]          # [model][alan] -> trajectory listesi
        n = len(tekil)

        log(f"\n  SORU 1 -- hata korelasyonu vs topluluk kazancı")
        log(f"  {'alan':<6} {'ort. ikili korelasyon':>22} {'öngörülen kazanç':>18} "
            f"{'ÖLÇÜLEN kazanç':>16}")
        for f in FIELDS:
            hatalar = [np.asarray(tekil[i][f], float) for i in range(n)]
            korlar = []
            for i in range(n):
                for j in range(i + 1, n):
                    a, b = hatalar[i], hatalar[j]
                    if a.std() > 0 and b.std() > 0:
                        korlar.append(float(np.corrcoef(a, b)[0, 1]))
            r = float(np.mean(korlar)) if korlar else float("nan")
            # varyans azaltma kabası: sqrt(r + (1-r)/n) -- MAE ~ std ile ölçekli
            ongoru = 100.0 * (np.sqrt(r + (1 - r) / n) - 1) if np.isfinite(r) else float("nan")
            olculen = d["ozet"][f]["kazanc_yuzde"]
            log(f"  {f:<6} {r:>22.3f} {ongoru:>17.1f}% {olculen:>15.1f}%")

        log(f"\n  SORU 2 -- val_loss tohumları DOĞRU sıralıyor mu?")
        vals, maeler = [], {f: [] for f in FIELDS}
        for md in d["model_dirs"]:
            cfg_yolu = os.path.join(BASE_DIR, md, "model_config.json") \
                if not os.path.isabs(md) else os.path.join(md, "model_config.json")
            if not os.path.exists(cfg_yolu):
                cfg_yolu = os.path.join(md, "model_config.json")
            if not os.path.exists(cfg_yolu):
                log(f"    config bulunamadı: {md}")
                vals = None
                break
            with open(cfg_yolu, encoding="utf-8") as fh:
                vals.append(json.load(fh).get("best_val_loss"))
        if vals and all(v is not None for v in vals):
            for i in range(n):
                for f in FIELDS:
                    maeler[f].append(float(np.mean(tekil[i][f])))
            log(f"    val_loss (tohum sırasıyla): {[round(v, 5) for v in vals]}")
            log(f"    {'alan':<6} {'MAE (tohum sırasıyla)':<30} {'spearman(val, MAE)':>20}  yorum")
            for f in FIELDS:
                rs = spearman(vals, maeler[f])
                if not np.isfinite(rs):
                    yorum = "hesaplanamadı"
                elif rs > 0.5:
                    yorum = "val_loss İŞE YARIYOR"
                elif rs < -0.5:
                    yorum = "TERS -- düşük val_loss DAHA KÖTÜ rollout"
                else:
                    yorum = "ilişkisiz -- seçim ölçütü olarak KULLANILAMAZ"
                log(f"    {f:<6} {str([round(x, 4) for x in maeler[f]]):<30} {rs:>20.2f}  {yorum}")
            # en iyi val_loss'lu tohum, en iyi rollout'lu tohum mu?
            en_iyi_val = int(np.argmin(vals))
            log(f"\n    val_loss'a göre seçilen tohum: #{en_iyi_val}")
            for f in FIELDS:
                gercek_en_iyi = int(np.argmin(maeler[f]))
                kayip = 100.0 * (maeler[f][en_iyi_val] - maeler[f][gercek_en_iyi]) \
                    / maeler[f][gercek_en_iyi]
                isaret = "DOĞRU seçim" if en_iyi_val == gercek_en_iyi else \
                    f"YANLIŞ (gerçek en iyi #{gercek_en_iyi}, seçim {kayip:+.1f}% daha kötü)"
                log(f"      {f:<6} {isaret}")

    log("\n  SONUÇ OKUMA:")
    log("    * korelasyon düşük + kazanç yüksek -> topluluk 'bağımsız hatalar'")
    log("      mekanizmasıyla çalışıyor (beklenen ve sağlam).")
    log("    * val_loss sıralaması ilişkisiz/ters -> 'en iyi tohumu seç'")
    log("      stratejisi UYGULANAMAZ; topluluk tek gerçekçi seçenek.")


if __name__ == "__main__":
    main()
