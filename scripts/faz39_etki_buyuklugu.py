"""
Faz 39 -- Model, ilaç GERÇEKTEN bir şey yaptığında da iyi mi?
==============================================================

`faz36`'nın mutlak-ölçek kontrolü rahatsız edici bir şey gösterdi: gerçek
hasta senaryolarında ilacın 40 dakikadaki toplam etkisi yalnızca ~2.3
atım/dk ve ~0.45 EF puanı. Böyle küçük bir sinyalde "persistence'ın %9'u"
gibi oranlar çarpıcı görünür ama mutlak farklar klinik ölçüm gürültüsünün
altında kalır.

Bunun yapısal nedeni var: esmolol'ün `ec50 = 0.737 mg/L`, eğitim
konsantrasyon aralığı ise [0.0325, 0.3251] -- yani EN YÜKSEK eğitim dozu
bile EC50'nin %44'ü, etki Emax'ın ancak ~%31'i. **Model güçlü ilaç etkisini
HİÇ GÖRMEDİ.**

SORU: test kümesi içinde etki büyüklüğü trajectory'den trajectory'ye
değişiyor. Model, etki BÜYÜDÜKÇE daha mı iyi yoksa daha mı kötü oluyor?
Ve topluluk kazancı etki büyüklüğüyle nasıl değişiyor?

  * Model hatası, etkiyle ORANTILI büyüyorsa -> göreli başarı sabit,
    "persistence'ın %X'i" ölçütü ölçekten bağımsız, sonuçlar büyük dozlara
    da genellenebilir (iyimser).
  * Model hatası, etkiden DAHA HIZLI büyüyorsa -> model yalnızca küçük
    etkilerde iyi, büyük etkilerde bozuluyor; mevcut ölçümler klinik
    olarak anlamlı rejime GENELLENEMEZ (kötümser, ve raporlanması şart).

YÖNTEM: her test trajectory'si için
    etki büyüklüğü = persistence hatası (= "hiç değişme"nin hatası,
                     yani ilacın pencere boyunca yaptığı ortalama değişim)
    model hatası   = ilgili modelin/topluluğun MAE'si
ve trajectory'ler etki büyüklüğüne göre dilimlere ayrılıp her dilimde
"model hatası / etki büyüklüğü" oranı incelenir.

Hiçbir şey eğitmez.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from worldmodel.learned_dynamics.state_repr import SCALAR_TARGET_FIELDS
from worldmodel.learned_dynamics.rollout_evaluate import _load_test_trajectories

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(BASE_DIR, "data", "transient_dataset_v3_lag"))
    ap.add_argument("--topluluk-json", required=True,
                    help="faz26 sonucu (tekil_per_traj + topluluk_per_traj içerir)")
    ap.add_argument("--max-steps", type=int, default=240)
    ap.add_argument("--n-dilim", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "logs", "faz39_etki.log"))
    args = ap.parse_args()

    def log(msg):
        print(msg, flush=True)
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    with open(args.topluluk_json, encoding="utf-8") as f:
        d = json.load(f)
    tekil, top = d["tekil_per_traj"], d["topluluk_per_traj"]
    n_model = len(tekil)

    log(f"\n{'#' * 100}\nFAZ 39 -- etki büyüklüğü vs model başarısı | "
        f"{os.path.basename(args.topluluk_json)}\n{'#' * 100}")

    # persistence hatası ve pik konsantrasyon -- trajectory başına
    trajs = _load_test_trajectories(os.path.join(args.data, "dataset.npz"))
    pers = {f: [] for f in SCALAR_TARGET_FIELDS}
    pik = []
    for fr in trajs:
        L = min(args.max_steps, len(fr) - 1)
        taban = {f: fr[0]["scalars"][f] for f in SCALAR_TARGET_FIELDS}
        for f in SCALAR_TARGET_FIELDS:
            pers[f].append(float(np.mean([abs(fr[st]["scalars"][f] - taban[f])
                                          for st in range(1, L + 1)])))
        pik.append(float(max(fr[st]["conc_mg_L"] for st in range(1, L + 1))))
    pik = np.asarray(pik)
    n_traj = len(trajs)
    log(f"  test trajectory: {n_traj} | pik konsantrasyon aralığı: "
        f"{pik.min():.4f} - {pik.max():.4f} mg/L (esmolol ec50 = 0.737)")
    log(f"  en yüksek dozda bile EC50'nin %{100 * pik.max() / 0.737:.0f}'i -- "
        f"Emax eğrisinin doğrusal bölgesi")

    for f in SCALAR_TARGET_FIELDS:
        if len(pers[f]) != len(tekil[0][f]):
            log(f"\n  {f}: trajectory sayısı uyuşmuyor "
                f"({len(pers[f])} vs {len(tekil[0][f])}) -- atlandı")
            return

    log(f"\n{'=' * 100}\n1. ETKİ BÜYÜKLÜĞÜ DİLİMLERİ ({args.n_dilim} dilim, "
        f"her alan kendi etkisine göre sıralanır)\n{'=' * 100}")
    for f in SCALAR_TARGET_FIELDS:
        p = np.asarray(pers[f])
        tk = np.mean([np.asarray(tekil[i][f]) for i in range(n_model)], axis=0)
        tp = np.asarray(top[f])
        sira = np.argsort(p)
        dilimler = np.array_split(sira, args.n_dilim)
        log(f"\n  --- {f.upper()} ---")
        log(f"  {'dilim':<8} {'etki (pers.)':>13} {'tek model':>11} {'oran %':>8} "
            f"{'TOPLULUK':>10} {'oran %':>8} {'topluluk kazancı':>18}")
        for i, idx in enumerate(dilimler):
            e, a, b = p[idx].mean(), tk[idx].mean(), tp[idx].mean()
            log(f"  {i + 1}/{args.n_dilim:<6} {e:>13.4f} {a:>11.4f} {100 * a / e:>7.0f}% "
                f"{b:>10.4f} {100 * b / e:>7.0f}% {100 * (b - a) / a:>17.1f}%")

    log(f"\n{'=' * 100}\n2. KORELASYONLAR\n{'=' * 100}")
    log(f"  {'alan':<6} {'r(etki, model hatası)':>22} {'r(etki, oran)':>15} "
        f"{'r(etki, topluluk kazancı)':>26}")
    for f in SCALAR_TARGET_FIELDS:
        p = np.asarray(pers[f])
        tk = np.mean([np.asarray(tekil[i][f]) for i in range(n_model)], axis=0)
        tp = np.asarray(top[f])
        oran = tk / np.maximum(p, 1e-12)
        kazanc = (tp - tk) / np.maximum(tk, 1e-12)
        def r(x, y):
            if np.std(x) == 0 or np.std(y) == 0:
                return float("nan")
            return float(np.corrcoef(x, y)[0, 1])
        log(f"  {f:<6} {r(p, tk):>22.3f} {r(p, oran):>15.3f} {r(p, kazanc):>26.3f}")

    log("\n  OKUMA:")
    log("    r(etki, model hatası) ~ +1  -> hata etkiyle orantılı büyüyor (beklenen)")
    log("    r(etki, ORAN) > 0           -> model BÜYÜK etkilerde GÖRECELİ OLARAK DA")
    log("                                   kötüleşiyor; küçük-etki ölçümleri")
    log("                                   klinik rejime GENELLENEMEZ")
    log("    r(etki, oran) <= 0          -> göreli başarı ölçekten bağımsız (iyimser)")


if __name__ == "__main__":
    main()
