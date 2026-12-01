"""
Faz 29 -- Topluluğun KESİN sınavı: projenin kendi benimseme eşiğiyle
=====================================================================

`faz26` ölçtü: 3 tohumun tahminlerini ortalamak iki bağımsız veri setinde de
5/5 alanda kazandırıyor (üretim okumasıyla v3_lag: EF −%4.5, nabız −%4.0,
EDV −%3.9, ESV −%1.8, CO −%0.4).

AMA bu tek bir topluluktu. Bu projenin benimseme eşiği "3 tohumun 3'ünde de
aynı yön" istiyor -- ve bir topluluğun "tohumu" yoktur. Bu, iddiayı eşiğin
DIŞINDA bırakıyordu.

ÇÖZÜM: 9 bağımsız tohumla 3 AYRIK (disjoint) topluluk kur -- {0,1,2},
{3,4,5}, {6,7,8}. Bunlar birbirinin tohumu sayılır; hiçbir model iki
toplulukta birden yer almaz, yani üçü gerçekten bağımsız tekrardır.
Sonra topluluğu bir YÖNTEM olarak sına:

  * 3 ayrık topluluğun her biri, kendi üyelerinin ortalamasını geçiyor mu?
  * Yön tutarlılığı 3/3 mü?
  * Cliff's δ (trajectory düzeyinde ikili üstünlük) ne kadar?

AYRICA -- ÖLÇEK EĞRİSİ: 1..9 üyelik topluluklar (her boyut için rastgele alt
kümeler üzerinden ortalama) çizilir. Bu, "kaç tohum eğitmeliyim" sorusunun
pratik cevabıdır: kazanç nerede doyuma ulaşıyor?

ÜRETİM OKUMASI kullanılır (tahmin = taban + dec(z_t)·sd, dec(0) çıkarılmaz)
-- yani canlı jepa21 ile AYNI formül, sonuç doğrudan üretime taşınabilir.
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

_f26 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "faz26_tohum_toplulugu.py")
import importlib.util
_spec = importlib.util.spec_from_file_location("faz26", _f26)
faz26 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(faz26)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cliffs_delta(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return ((x[:, None] > y[None, :]).sum() - (x[:, None] < y[None, :]).sum()) / (len(x) * len(y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(BASE_DIR, "data", "transient_dataset_v5"))
    ap.add_argument("--model-dirs", nargs="+", required=True, help="9 bağımsız tohum")
    ap.add_argument("--max-steps", type=int, default=240)
    ap.add_argument("--n-altkume", type=int, default=12,
                    help="ölçek eğrisinde her boyut için denenecek rastgele alt küme sayısı")
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "logs", "faz29_kesin_sinav.log"))
    ap.add_argument("--results-json", default=os.path.join(BASE_DIR, "logs", "faz29_sonuc.json"))
    args = ap.parse_args()

    def log(msg):
        print(msg, flush=True)
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    device = torch.device("cpu")
    n = len(args.model_dirs)
    log(f"\n{'#' * 96}\nFAZ 29 -- topluluğun kesin sınavı | veri={os.path.basename(args.data)} "
        f"| {n} tohum\n{'#' * 96}")

    modeller = [faz26._model_yukle(d, args.data, device) for d in args.model_dirs]
    trajs = _load_test_trajectories(os.path.join(args.data, "dataset.npz"))
    log(f"  test trajectory: {len(trajs)}, model: {n}")

    # --- TÜM modellerin TÜM trajectory'lerdeki tahminlerini BİR KEZ hesapla.
    # Sonrasındaki her topluluk kombinasyonu bunlardan türetilir (yeniden
    # rollout YOK) -- 9 model x 285 trajectory tek geçişte.
    log("  tahminler hesaplanıyor (tek geçiş)...")
    tahminler, gercekler = [], []
    with torch.no_grad():
        for fr in trajs:
            seriler = [faz26._tahmin_serisi(m, fr, args.max_steps, device, taban_cikar=False)
                       for m in modeller]
            L = min(len(s) for s in seriler)
            tahminler.append(np.stack([s[:L] for s in seriler]))       # (n, L, 5)
            gercekler.append(np.array([[fr[st]["scalars"][f] for f in SCALAR_TARGET_FIELDS]
                                       for st in range(1, L + 1)], dtype=float))
    log("  tamam.")

    def mae_of(uyeler):
        """Verilen üye kümesinin topluluk MAE'si -- trajectory başına dizi."""
        out = {f: [] for f in SCALAR_TARGET_FIELDS}
        for P, G in zip(tahminler, gercekler):
            ort = P[list(uyeler)].mean(axis=0)
            for j, f in enumerate(SCALAR_TARGET_FIELDS):
                out[f].append(float(np.mean(np.abs(G[:, j] - ort[:, j]))))
        return {f: np.asarray(v) for f, v in out.items()}

    tekil = [mae_of([i]) for i in range(n)]

    # ---------- 1. AYRIK TOPLULUKLAR: benimseme eşiği sınavı ----------
    gruplar = [tuple(range(i, i + 3)) for i in range(0, n - n % 3, 3)]
    log(f"\n{'=' * 96}\n1. AYRIK TOPLULUKLAR -- benimseme eşiği sınavı\n{'=' * 96}")
    log(f"  gruplar: {gruplar}")
    if len(gruplar) < 2:
        log("  UYARI: en az 6 tohum gerekli (2 ayrık grup). Atlanıyor.")
    else:
        top_maeler = [mae_of(g) for g in gruplar]
        log(f"\n  {'alan':<6} {'üyelerin ort. MAE (grup grup)':<34} "
            f"{'TOPLULUK MAE (grup grup)':<32} {'ort değişim':>12} {'yön':>6} {'Cliff δ':>9}")
        ozet = {}
        for f in SCALAR_TARGET_FIELDS:
            uye_ort, top_ort = [], []
            for gi, g in enumerate(gruplar):
                uye_ort.append(float(np.mean([tekil[i][f].mean() for i in g])))
                top_ort.append(float(top_maeler[gi][f].mean()))
            degisim = 100.0 * (np.mean(top_ort) - np.mean(uye_ort)) / np.mean(uye_ort)
            yon = sum(1 for i in range(len(gruplar)) if top_ort[i] < uye_ort[i])
            # trajectory düzeyinde: topluluk hataları vs üye hataları (birleşik)
            t_all = np.concatenate([top_maeler[gi][f] for gi in range(len(gruplar))])
            u_all = np.concatenate([tekil[i][f] for g in gruplar for i in g])
            d = cliffs_delta(t_all, u_all)
            ozet[f] = {"uye_ort": uye_ort, "topluluk": top_ort, "degisim": degisim,
                       "yon": f"{yon}/{len(gruplar)}", "cliffs_delta": float(d)}
            log(f"  {f:<6} {str([round(x, 4) for x in uye_ort]):<34} "
                f"{str([round(x, 4) for x in top_ort]):<32} {degisim:>+11.1f}% "
                f"{yon}/{len(gruplar):<4} {d:>+9.3f}")

        log("\n  BENİMSEME HÜKMÜ (projenin ölçütü: yön tam tutarlı + anlamlı etki):")
        for f in SCALAR_TARGET_FIELDS:
            o = ozet[f]
            tam = o["yon"] == f"{len(gruplar)}/{len(gruplar)}"
            hukum = ("GEÇTİ" if (tam and o["degisim"] < -1.0) else
                     "sınırda" if tam else "geçmedi")
            log(f"    {f:<6} değişim {o['degisim']:>+6.1f}%  yön {o['yon']}  δ {o['cliffs_delta']:>+6.3f}  -> {hukum}")

    # ---------- 2. ÖLÇEK EĞRİSİ ----------
    log(f"\n{'=' * 96}\n2. ÖLÇEK EĞRİSİ -- kaç tohum yeter?\n{'=' * 96}")
    rng = np.random.default_rng(0)
    egri = {}
    log(f"  {'üye':>4} " + " ".join(f"{f:>9}" for f in SCALAR_TARGET_FIELDS)
        + "     (tek tohuma göre % değişim)")
    tek_taban = {f: float(np.mean([tekil[i][f].mean() for i in range(n)]))
                 for f in SCALAR_TARGET_FIELDS}
    for k in range(1, n + 1):
        kombinasyonlar = list(itertools.combinations(range(n), k))
        if len(kombinasyonlar) > args.n_altkume:
            sec = rng.choice(len(kombinasyonlar), args.n_altkume, replace=False)
            kombinasyonlar = [kombinasyonlar[i] for i in sec]
        satir = {}
        for f in SCALAR_TARGET_FIELDS:
            satir[f] = []
        for komb in kombinasyonlar:
            m = mae_of(komb)
            for f in SCALAR_TARGET_FIELDS:
                satir[f].append(float(m[f].mean()))
        egri[k] = {f: float(np.mean(satir[f])) for f in SCALAR_TARGET_FIELDS}
        egri[k]["_en_iyi"] = {f: float(np.min(satir[f])) for f in SCALAR_TARGET_FIELDS}
        egri[k]["_en_kotu"] = {f: float(np.max(satir[f])) for f in SCALAR_TARGET_FIELDS}
        log(f"  {k:>4} " + " ".join(
            f"{100.0 * (egri[k][f] - tek_taban[f]) / tek_taban[f]:>+8.1f}%"
            for f in SCALAR_TARGET_FIELDS))

    log("\n  Eğri düzleştiği yer = ek tohum eğitmenin faydasının bittiği yer.")

    # ---------- 3. ÜYE SEÇİMİ ÖNEMLİ Mİ? (kahin tavanı) ----------
    log(f"\n{'=' * 96}\n3. ÜYE SEÇİMİ ÖNEMLİ Mİ -- rastgele alt küme vs EN İYİ alt küme\n{'=' * 96}")
    log("  'en iyi', alt kümeyi TEST kümesinde seçmek demektir -- gerçekte yapılamaz.")
    log("  Bu yüzden bir TAVAN'dır: rastgeleye çok yakınsa üye seçimiyle uğraşmaya değmez.")
    log(f"  {'üye':>4} {'alan':<6} {'rastgele ort':>13} {'EN İYİ alt küme':>16} "
        f"{'EN KÖTÜ alt küme':>17} {'seçimin değeri':>15}")
    for k in [k for k in (3, 5) if k in egri and k < n]:
        for f in SCALAR_TARGET_FIELDS:
            ort_v, iyi_v = egri[k][f], egri[k]["_en_iyi"][f]
            kotu_v = egri[k]["_en_kotu"][f]
            log(f"  {k:>4} {f:<6} {ort_v:>13.4f} {iyi_v:>16.4f} {kotu_v:>17.4f} "
                f"{100.0 * (iyi_v - ort_v) / ort_v:>+14.1f}%")

    with open(args.results_json, "w", encoding="utf-8") as f:
        json.dump({"data": args.data, "model_dirs": args.model_dirs,
                   "ayrik_gruplar": [list(g) for g in gruplar],
                   "olcek_egrisi": egri, "tek_tohum_taban": tek_taban}, f, indent=2)
    log(f"\n  kaydedildi: {args.results_json}")


if __name__ == "__main__":
    main()
