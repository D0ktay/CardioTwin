"""
v5 üretim yolunun, `transient_dataset_v3_lag`'i BİREBİR yeniden ürettiğini
kanıtlar -- "0 hata payı" kontrolü.

NEDEN: `scripts/generate_v5_dataset.py` yeni bir dosya; hasta/doz örnekleme
protokolünü ve fizik bayraklarını `generate_transient_dataset.py` +
`pilot_regen_new_physics.py` ikilisinden yeniden kurdu. Eğer bu yeniden
kurulumda EN UFAK bir sapma varsa (rng sırası, bayrak, pencere, kare aralığı),
üretilecek 7 saatlik veri v3_lag ile KIYASLANAMAZ olurdu ve bu, ancak
eğitimden sonra fark edilirdi.

BU SCRIPT: v3_lag'in kendi parametreleriyle (780 hasta x 2 doz, seed 0)
görev listesini kurar, ilk N trajectory'yi YENİDEN simüle eder ve diskteki
v3_lag ile kare kare karşılaştırır. Fark ~0 çıkmalı.

Kullanım (Docker/Linux):
    python scripts/verify_v5_matches_v3lag.py --n-check 3
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np

from generate_v5_dataset import build_tasks, _worker, V3LAG_WINDOW_MIN, V3LAG_FRAME_INTERVAL_MIN

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V3LAG = os.path.join(BASE_DIR, "data", "transient_dataset_v3_lag", "dataset.npz")

# v3_lag'in üretim parametreleri (JEPA_SYSTEM_REPORT §18.3: "aynı 780 hasta,
# aynı dozlar, aynı ilaç; değişen yalnızca kare aralığı ve etki gecikmesi").
V3LAG_N_PATIENTS = 780
V3LAG_N_DOSES = 2
V3LAG_SEED = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-check", type=int, default=3, help="Kaç trajectory yeniden simüle edilsin")
    args = ap.parse_args()

    print("v3_lag yükleniyor...", flush=True)
    d = np.load(V3LAG, allow_pickle=False)
    tid = d["trajectory_id"]

    tasks = build_tasks(V3LAG_N_PATIENTS, V3LAG_N_DOSES, V3LAG_SEED,
                        V3LAG_WINDOW_MIN, V3LAG_FRAME_INTERVAL_MIN)
    print(f"görev listesi: {len(tasks)} trajectory (v3_lag: {len(np.unique(tid))})\n", flush=True)

    tum_gecti = True
    for t in tasks[:args.n_check]:
        traj_id = t[0]
        maske = tid == traj_id
        if not maske.any():
            print(f"trajectory {traj_id}: v3_lag'de YOK -- atlanıyor")
            continue

        # --- (a) HASTA KOVARYATLARI ve DOZ aynı mı? (rng protokolü kontrolü)
        hasta = t[4]
        i0 = int(np.argmax(maske))
        kovaryat_kontrol = [
            ("age", hasta.age, d["age"][i0]),
            ("weight_kg", hasta.weight_kg, d["weight_kg"][i0]),
            ("height_cm", hasta.height_cm, d["height_cm"][i0]),
            ("baseline_hr", hasta.baseline_hr, d["baseline_hr"][i0]),
            ("baseline_sbp", hasta.baseline_sbp, d["baseline_sbp"][i0]),
            ("potassium_mEqL", hasta.potassium_mEqL, d["potassium_mEqL"][i0]),
            ("renal_function", hasta.renal_function, d["renal_function"][i0]),
            ("dose_mg_per_kg", t[3], d["dose_mg_per_kg"][i0]),
        ]
        print(f"--- trajectory {traj_id} (hasta {t[1]}, split={t[2]}) ---")
        for ad, yeni, eski in kovaryat_kontrol:
            fark = abs(float(yeni) - float(eski))
            ok = fark < 1e-4
            tum_gecti &= ok
            print(f"  {'OK ' if ok else 'HATA'} {ad:16s} yeni={float(yeni):12.6f} "
                  f"v3_lag={float(eski):12.6f}  |fark|={fark:.2e}")

        # --- (b) FİZİK aynı mı? Trajectory'yi YENİDEN simüle et.
        print("  ... CircAdapt yeniden simüle ediliyor", flush=True)
        _, records, truncated = _worker(t)
        n_yeni, n_eski = len(records), int(maske.sum())
        ok = n_yeni == n_eski
        tum_gecti &= ok
        print(f"  {'OK ' if ok else 'HATA'} kare sayısı       yeni={n_yeni} v3_lag={n_eski}")

        if ok:
            for alan in ["ef", "co", "edv", "esv", "current_hr", "conc_mg_L"]:
                yeni = np.array([r[alan] for r in records], dtype=np.float64)
                eski = d[alan][maske].astype(np.float64)
                mutlak = np.abs(yeni - eski).max()
                bagil = mutlak / max(np.abs(eski).max(), 1e-9)
                # v3_lag float32 kaydedilmiş -> ~1e-7 bağıl fark BEKLENEN.
                gecti = bagil < 1e-5
                tum_gecti &= gecti
                print(f"  {'OK ' if gecti else 'HATA'} {alan:16s} max|fark|={mutlak:.3e} "
                      f"bağıl={bagil:.3e}")
            for alan in ["traj_p", "traj_v"]:
                yeni = np.stack([r[alan] for r in records]).astype(np.float64)
                eski = d[alan][maske].astype(np.float64)
                mutlak = np.abs(yeni - eski).max()
                bagil = mutlak / max(np.abs(eski).max(), 1e-9)
                gecti = bagil < 1e-5
                tum_gecti &= gecti
                print(f"  {'OK ' if gecti else 'HATA'} {alan:16s} max|fark|={mutlak:.3e} "
                      f"bağıl={bagil:.3e}")
        print(flush=True)

    print("=" * 70)
    print("SONUÇ:", "TÜM KONTROLLER GEÇTİ -- v5 üretim yolu v3_lag ile BİREBİR aynı."
          if tum_gecti else "*** SAPMA VAR -- üretime BAŞLAMA, önce sebebi bul. ***")
    print("=" * 70)
    return 0 if tum_gecti else 1


if __name__ == "__main__":
    sys.exit(main())
