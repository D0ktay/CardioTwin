"""
Faz 31 -- Karma (farklı mimari) topluluk ve birleştirme kuralı
===============================================================

`faz26`/`faz29` aynı mimarinin farklı tohumlarını birleştirdi. İki soru kaldı:

SORU 1 -- KARMA TOPLULUK: farklı MİMARİLERİ karıştırmak, aynı mimarinin
fazladan bir tohumunu eklemekten daha mı iyi? Gerekçe: topluluk kazancı
hataların İLİŞKİSİZLİĞİNDEN gelir; farklı mimariler farklı yanlılıklar
(bias) taşıdığı için hataları daha ilişkisiz OLMALI. Ama bir mimari belirgin
kötüyse (B_hasta_kazanci nabızda 3/3 tohumda kötü) karışım onu da içeri
taşır. Net etki ölçülmeden bilinemez.

SORU 2 -- BİRLEŞTİRME KURALI: ortalama mı, medyan mı? Ortalama tek bir
bozuk üyeden etkilenir (faz24: B'nin seed1'i EF'te 2 kat kötüydü); medyan
etkilenmez. Ama medyan, üyeler hepsi iyiyken ortalamadan daha az bilgi
kullanır. Hangisi bu projede kazanıyor?

Yalnızca DEĞERLENDİRME yapar, hiçbir şey eğitmez. Üretim okuması kullanılır
(tahmin = taban + dec(z_t)·sd), yani sonuçlar doğrudan canlıya taşınabilir.
"""
import argparse
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from worldmodel.learned_dynamics.state_repr import SCALAR_TARGET_FIELDS
from worldmodel.learned_dynamics.rollout_evaluate import _load_test_trajectories

import importlib.util
_spec = importlib.util.spec_from_file_location(
    "faz26", os.path.join(os.path.dirname(os.path.abspath(__file__)), "faz26_tohum_toplulugu.py"))
faz26 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(faz26)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(BASE_DIR, "data", "transient_dataset_v5"))
    ap.add_argument("--grup", action="append", required=True,
                    help="ad=dizin1,dizin2,... biçiminde; birden çok kez verilebilir")
    ap.add_argument("--max-steps", type=int, default=240)
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "logs", "faz31_karma.log"))
    ap.add_argument("--results-json", default=os.path.join(BASE_DIR, "logs", "faz31_sonuc.json"))
    args = ap.parse_args()

    def log(msg):
        print(msg, flush=True)
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    gruplar = {}
    for g in args.grup:
        ad, dizinler = g.split("=", 1)
        gruplar[ad] = dizinler.split(",")

    device = torch.device("cpu")
    log(f"\n{'#' * 96}\nFAZ 31 -- karma topluluk + birleştirme kuralı | "
        f"veri={os.path.basename(args.data)}\n{'#' * 96}")
    for ad, dz in gruplar.items():
        log(f"  grup '{ad}': {len(dz)} model")

    # tüm benzersiz modelleri BİR KEZ yükle ve BİR KEZ rollout yap
    tum_dizinler = []
    for dz in gruplar.values():
        for d in dz:
            if d not in tum_dizinler:
                tum_dizinler.append(d)
    log(f"  toplam benzersiz model: {len(tum_dizinler)}")
    modeller = {d: faz26._model_yukle(d, args.data, device) for d in tum_dizinler}

    trajs = _load_test_trajectories(os.path.join(args.data, "dataset.npz"))
    log(f"  test trajectory: {len(trajs)} -- tahminler hesaplanıyor...")

    tahmin = {d: [] for d in tum_dizinler}
    gercek = []
    with torch.no_grad():
        for fr in trajs:
            seriler = {d: faz26._tahmin_serisi(modeller[d], fr, args.max_steps, device,
                                               taban_cikar=False) for d in tum_dizinler}
            L = min(len(s) for s in seriler.values())
            for d in tum_dizinler:
                tahmin[d].append(seriler[d][:L])
            gercek.append(np.array([[fr[st]["scalars"][f] for f in SCALAR_TARGET_FIELDS]
                                    for st in range(1, L + 1)], dtype=float))
    log("  tamam.\n")

    def mae(uyeler, kural="ortalama"):
        out = {f: [] for f in SCALAR_TARGET_FIELDS}
        for ti in range(len(gercek)):
            P = np.stack([tahmin[d][ti] for d in uyeler])       # (n, L, 5)
            birlesik = np.median(P, axis=0) if kural == "medyan" else P.mean(axis=0)
            for j, f in enumerate(SCALAR_TARGET_FIELDS):
                out[f].append(float(np.mean(np.abs(gercek[ti][:, j] - birlesik[:, j]))))
        return {f: float(np.mean(v)) for f, v in out.items()}

    sonuc = {}

    log(f"{'=' * 96}\n1. GRUPLAR: tekil ortalama vs topluluk (ortalama) vs topluluk (medyan)\n{'=' * 96}")
    log(f"  {'grup':<28} {'kural':<10} " + " ".join(f"{f:>9}" for f in SCALAR_TARGET_FIELDS))
    for ad, dz in gruplar.items():
        tekil = {f: float(np.mean([mae([d])[f] for d in dz])) for f in SCALAR_TARGET_FIELDS}
        ort = mae(dz, "ortalama")
        med = mae(dz, "medyan") if len(dz) >= 3 else None
        sonuc[ad] = {"tekil_ort": tekil, "topluluk_ortalama": ort, "topluluk_medyan": med,
                     "n": len(dz)}
        log(f"  {ad:<28} {'tekil ort':<10} " + " ".join(f"{tekil[f]:>9.4f}" for f in SCALAR_TARGET_FIELDS))
        log(f"  {'':<28} {'ORTALAMA':<10} " + " ".join(f"{ort[f]:>9.4f}" for f in SCALAR_TARGET_FIELDS)
            + "   " + " ".join(f"{100 * (ort[f] - tekil[f]) / tekil[f]:>+6.1f}%"
                               for f in SCALAR_TARGET_FIELDS))
        if med:
            log(f"  {'':<28} {'MEDYAN':<10} " + " ".join(f"{med[f]:>9.4f}" for f in SCALAR_TARGET_FIELDS)
                + "   " + " ".join(f"{100 * (med[f] - tekil[f]) / tekil[f]:>+6.1f}%"
                                   for f in SCALAR_TARGET_FIELDS))
        log("")

    log(f"{'=' * 96}\n2. ORTALAMA mı MEDYAN mı -- alan alan kazanan\n{'=' * 96}")
    for ad in sonuc:
        if not sonuc[ad]["topluluk_medyan"]:
            continue
        o, m = sonuc[ad]["topluluk_ortalama"], sonuc[ad]["topluluk_medyan"]
        kazananlar = [f"{f}:{'medyan' if m[f] < o[f] else 'ortalama'}" for f in SCALAR_TARGET_FIELDS]
        log(f"  {ad:<28} " + "  ".join(kazananlar))

    with open(args.results_json, "w", encoding="utf-8") as f:
        json.dump({"data": args.data, "gruplar": gruplar, "sonuc": sonuc}, f, indent=2)
    log(f"\n  kaydedildi: {args.results_json}")


if __name__ == "__main__":
    main()
