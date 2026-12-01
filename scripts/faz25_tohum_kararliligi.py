"""
Faz 25 -- Projenin GEÇMİŞ bulguları kaç tanesi 3-tohum eseri?
==============================================================

NEDEN: `faz24` (9 Eylül) rahatsız edici bir şey ölçtü. `B_hasta_kazanci`'nin
v3_lag'deki en büyük kazancı -- nabızda −%33.5 -- aslında TEK BİR TOHUMDAN
geliyordu: medyan tohum +%8.0 (yani kötüleşme) ve tohum-dışarıda-bırakma
(leave-one-seed-out, LOO) aralığı −%46.9 ile −%5.9 arası. O sayı rapora
"kazanç" olarak girmişti.

Bu tek bir hata değil, bir ÖLÇÜM KÜLTÜRÜ sorusu: bu projede sonuçlar
neredeyse hep 3 tohumun ORTALAMASI olarak raporlanıyor. Ortalama, tek bir
aykırı tohuma karşı korumasızdır. Soru şu: geçmişte kaydedilen "X, persistence'ın
%Y'si" iddialarının kaçı bir tohum çıkarılınca ayakta kalıyor?

YÖNTEM: `faz4_jepa_rollout_eval.py`'nin ürettiği şemaya sahip TÜM log
dosyalarını tara (`{persistence: {alan: float}, jepa: {alan: [tohum...]}}`)
ve her alan için sor:

  1. Tohumlar arası oynaklık (cv = std/ort) ne kadar?
  2. "persistence'ı geçti" hükmü HER tohumda ayrı ayrı doğru mu?
  3. LOO alt kümelerinin hepsinde aynı hükme varılıyor mu?

KIRILGAN (fragile) etiketi: hüküm tohum seçimine göre DEĞİŞİYOR demektir --
o satır tek başına bir kanıt olarak kullanılamaz.

Bu betik HİÇBİR ŞEY EĞİTMEZ, yalnızca mevcut JSON'ları okur.
"""
import argparse
import glob
import json
import os

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELDS = ["ef", "co", "hr", "edv", "esv"]


def uygun_mu(d):
    return (isinstance(d, dict) and isinstance(d.get("persistence"), dict)
            and isinstance(d.get("jepa"), dict)
            and any(isinstance(d["jepa"].get(f), list) and len(d["jepa"][f]) >= 2
                    for f in FIELDS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default=os.path.join(BASE_DIR, "logs"))
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "logs", "faz25_kararlilik.log"))
    args = ap.parse_args()

    def log(msg):
        print(msg, flush=True)
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    log(f"\n{'#' * 100}\nFAZ 25 -- geçmiş çok-tohumlu sonuçların kararlılık denetimi\n{'#' * 100}")

    dosyalar = sorted(glob.glob(os.path.join(args.logs, "*.json")))
    toplam_satir, kirilgan_satir = 0, 0
    kirilgan_liste = []

    for yol in dosyalar:
        try:
            with open(yol, encoding="utf-8") as f:
                d = json.load(f)
        except Exception:
            continue
        if not uygun_mu(d):
            continue

        n_tohum = max(len(d["jepa"][f]) for f in FIELDS if isinstance(d["jepa"].get(f), list))
        log(f"\n{'=' * 100}")
        log(f"{os.path.basename(yol)}   [veri={d.get('data', '?')}, {n_tohum} tohum]")
        log(f"  {'alan':<6} {'pers.':>9} {'JEPA ort':>10} {'%pers':>7} {'cv':>6} "
            f"{'tohum tek tek %':<26} {'LOO %pers aralık':>20}  HÜKÜM")

        for f in FIELDS:
            v = d["jepa"].get(f)
            if not isinstance(v, list) or len(v) < 2:
                continue
            p = d["persistence"].get(f)
            if not p:
                continue
            v = np.asarray(v, dtype=float)
            toplam_satir += 1
            ort = float(v.mean())
            cv = float(v.std() / ort) if ort else float("nan")
            yuzdeler = 100.0 * v / p
            loo = [100.0 * float(np.delete(v, i).mean()) / p for i in range(len(v))]

            # hüküm: persistence'ı geçiyor mu (yüzde < 100)?
            hepsi_gecti = bool((yuzdeler < 100).all())
            hicbiri_gecmedi = bool((yuzdeler >= 100).all())
            loo_hepsi_gecti = all(x < 100 for x in loo)
            loo_hicbiri = all(x >= 100 for x in loo)
            kararli = (hepsi_gecti and loo_hepsi_gecti) or (hicbiri_gecmedi and loo_hicbiri)
            hukum = "kararlı" if kararli else "*** KIRILGAN ***"
            if not kararli:
                kirilgan_satir += 1
                kirilgan_liste.append(f"{os.path.basename(yol)}:{f}")

            log(f"  {f:<6} {p:>9.4f} {ort:>10.4f} {100.0 * ort / p:>6.0f}% {cv:>6.2f} "
                f"{str([round(x) for x in yuzdeler]):<26} "
                f"{min(loo):>8.0f}% - {max(loo):>6.0f}%  {hukum}")

    log(f"\n{'#' * 100}")
    log(f"ÖZET: {toplam_satir} (dosya, alan) satırı denetlendi, "
        f"{kirilgan_satir} tanesi KIRILGAN "
        f"({100.0 * kirilgan_satir / toplam_satir:.0f}%)" if toplam_satir else "ÖZET: veri yok")
    if kirilgan_liste:
        log("\nKIRILGAN satırlar (hüküm tohum seçimine göre değişiyor):")
        for k in kirilgan_liste:
            log(f"  * {k}")
    log("\nNOT: 'kırılgan', sonucun YANLIŞ olduğu anlamına gelmez -- 'bu tohum")
    log("sayısıyla KARAR VERİLEMEZ' anlamına gelir. Bu satırların hiçbiri tek")
    log("başına bir mimari kararına dayanak yapılmamalı.")


if __name__ == "__main__":
    main()
