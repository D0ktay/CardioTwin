"""
Faz 33 -- Topluluk kazancına RAKİP AÇIKLAMA: sadece küçültme mi?
==================================================================

GEÇERLİLİK TEHDİDİ: modelin tahmini `taban + delta` biçiminde. Farklı
tohumların delta'ları birbirini tam tutmuyorsa, ORTALAMALARI tek bir
tohumun delta'sından KÜÇÜK olur (vektörler hizalı değilse ortalamanın
boyu küçülür). Model yanıtı sistematik olarak FAZLA tahmin ediyorsa, bu
küçülme tek başına hatayı düşürür -- ve o zaman "topluluk işe yarıyor"
demek yanıltıcı olur: asıl işe yarayan `delta *= λ` gibi tek satırlık bir
küçültme olurdu, üç model eğitmeye gerek kalmazdı.

SINAV: rakip açıklamaya EN İYİ ŞANSINI ver. Tek modelin delta'sını
λ ∈ [0.5, 1.2] aralığında tara ve TEST kümesinde EN İYİ λ'yı seç
(bu kasıtlı olarak kayırmacı bir kıyas -- gerçekte λ'yı test kümesinde
seçemezdik). Sonra sor:

  * En iyi λ ile küçültülmüş TEK model, topluluğu yakalıyor mu?
      YAKALIYORSA -> topluluk kazancı büyük ölçüde küçültme etkisidir,
                     iddia ZAYIFLAR.
      YAKALAMIYORSA -> kazanç gerçekten varyans azaltmadandır, iddia
                     GÜÇLENİR (üstelik kayırmacı kıyasa rağmen).

  * Topluluğun kendi ortalama delta büyüklüğü, tek modellerinkinden
    ne kadar küçük? (küçülme etkisinin BÜYÜKLÜĞÜNÜ doğrudan ölçer)

Ayrıca λ=1 dışındaki en iyi λ'nın 1'e ne kadar yakın olduğu, modelin
sistematik olarak fazla/az tahmin edip etmediğini de söyler.
"""
import argparse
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
    ap.add_argument("--data", default=os.path.join(BASE_DIR, "data", "transient_dataset_v3_lag"))
    ap.add_argument("--model-dirs", nargs="+", required=True)
    ap.add_argument("--max-steps", type=int, default=240)
    ap.add_argument("--etiket", default="küçültme kontrolü")
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "logs", "faz33_kucultme.log"))
    ap.add_argument("--results-json", default=os.path.join(BASE_DIR, "logs", "faz33_sonuc.json"))
    args = ap.parse_args()

    def log(msg):
        print(msg, flush=True)
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    device = torch.device("cpu")
    n = len(args.model_dirs)
    log(f"\n{'#' * 100}\nFAZ 33 -- küçültme (shrinkage) kontrolü | {args.etiket} | "
        f"veri={os.path.basename(args.data)} | {n} model\n{'#' * 100}")

    modeller = [faz26._model_yukle(d, args.data, device) for d in args.model_dirs]
    trajs = _load_test_trajectories(os.path.join(args.data, "dataset.npz"))
    log(f"  test trajectory: {len(trajs)} -- tahminler hesaplanıyor...")

    # DELTA'ları topla: tahmin = taban + delta  =>  delta = tahmin - taban
    deltalar, gercek_delta = [], []
    with torch.no_grad():
        for fr in trajs:
            seriler = [faz26._tahmin_serisi(m, fr, args.max_steps, device, taban_cikar=False)
                       for m in modeller]
            L = min(len(s) for s in seriler)
            taban = np.array([fr[0]["scalars"][f] for f in SCALAR_TARGET_FIELDS], dtype=float)
            deltalar.append(np.stack([s[:L] - taban for s in seriler]))     # (n, L, 5)
            gercek_delta.append(
                np.array([[fr[st]["scalars"][f] for f in SCALAR_TARGET_FIELDS]
                          for st in range(1, L + 1)], dtype=float) - taban)
    log("  tamam.\n")

    def mae_delta(getir):
        out = {f: [] for f in SCALAR_TARGET_FIELDS}
        for ti in range(len(gercek_delta)):
            D = getir(ti)
            for j, f in enumerate(SCALAR_TARGET_FIELDS):
                out[f].append(float(np.mean(np.abs(gercek_delta[ti][:, j] - D[:, j]))))
        return {f: float(np.mean(v)) for f, v in out.items()}

    tekil = [mae_delta(lambda ti, i=i: deltalar[ti][i]) for i in range(n)]
    tekil_ort = {f: float(np.mean([t[f] for t in tekil])) for f in SCALAR_TARGET_FIELDS}
    top = mae_delta(lambda ti: deltalar[ti].mean(axis=0))

    # --- rakip açıklama: tek modeli küçült, TEST'te en iyi λ (kayırmacı)
    lambdalar = np.round(np.arange(0.50, 1.201, 0.02), 3)
    en_iyi = {f: {"lam": None, "mae": float("inf")} for f in SCALAR_TARGET_FIELDS}
    for lam in lambdalar:
        # her tohum için ayrı ayrı, sonra tohumlar arasında ortala (adil)
        m_lam = {f: [] for f in SCALAR_TARGET_FIELDS}
        for i in range(n):
            r = mae_delta(lambda ti, i=i, lam=lam: deltalar[ti][i] * lam)
            for f in SCALAR_TARGET_FIELDS:
                m_lam[f].append(r[f])
        for f in SCALAR_TARGET_FIELDS:
            v = float(np.mean(m_lam[f]))
            if v < en_iyi[f]["mae"]:
                en_iyi[f] = {"lam": float(lam), "mae": v}

    log(f"{'=' * 100}\nSONUÇ (hepsi DELTA uzayında MAE -- taban sabit olduğu için sıralama aynı)\n{'=' * 100}")
    log(f"  {'alan':<6} {'tek model ort':>14} {'TOPLULUK':>10} {'topluluk kazancı':>18} "
        f"{'en iyi λ':>9} {'λ ile tek model':>16} {'λ kazancı':>11}  HÜKÜM")
    sonuc = {}
    for f in SCALAR_TARGET_FIELDS:
        t_kaz = 100.0 * (top[f] - tekil_ort[f]) / tekil_ort[f]
        l_kaz = 100.0 * (en_iyi[f]["mae"] - tekil_ort[f]) / tekil_ort[f]
        # topluluk, en iyi λ'dan daha mı iyi?
        if top[f] < en_iyi[f]["mae"]:
            hukum = "topluluk KAZANIYOR (küçültme açıklaması yetersiz)"
        elif l_kaz <= t_kaz + 0.5:
            hukum = "küçültme AÇIKLIYOR -- iddia zayıf"
        else:
            hukum = "kısmen açıklıyor"
        sonuc[f] = {"tekil_ort": tekil_ort[f], "topluluk": top[f], "topluluk_kazanc": t_kaz,
                    "en_iyi_lambda": en_iyi[f]["lam"], "lambda_mae": en_iyi[f]["mae"],
                    "lambda_kazanc": l_kaz, "hukum": hukum}
        log(f"  {f:<6} {tekil_ort[f]:>14.4f} {top[f]:>10.4f} {t_kaz:>17.1f}% "
            f"{en_iyi[f]['lam']:>9.2f} {en_iyi[f]['mae']:>16.4f} {l_kaz:>10.1f}%  {hukum}")

    # --- küçülme etkisinin BÜYÜKLÜĞÜ: topluluk delta'sı ne kadar küçüldü?
    log(f"\n  KÜÇÜLME BÜYÜKLÜĞÜ (topluluk delta'sının boyu / tek model delta'sının boyu):")
    log(f"  {'alan':<6} {'oran':>8}  (1.00 = hiç küçülme yok)")
    for j, f in enumerate(SCALAR_TARGET_FIELDS):
        tek_boy = np.mean([np.mean(np.abs(deltalar[ti][i][:, j]))
                           for ti in range(len(deltalar)) for i in range(n)])
        top_boy = np.mean([np.mean(np.abs(deltalar[ti].mean(axis=0)[:, j]))
                           for ti in range(len(deltalar))])
        log(f"  {f:<6} {top_boy / tek_boy if tek_boy else float('nan'):>8.3f}")

    with open(args.results_json, "w", encoding="utf-8") as f:
        json.dump({"data": args.data, "etiket": args.etiket,
                   "model_dirs": args.model_dirs, "sonuc": sonuc}, f, indent=2)
    log(f"\n  kaydedildi: {args.results_json}")


if __name__ == "__main__":
    main()
