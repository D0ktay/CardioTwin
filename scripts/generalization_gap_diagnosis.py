"""
GENELLEME BOŞLUĞU TEŞHİSİ (2026-08-25)
==========================================

SORU: `rollout_evaluate.py`'nin sentetik test kümesinde kazanan model
(JEPA 2.0), `configs/patients.yaml`'daki 6 GERÇEK/isimlendirilmiş hastanın
5'inde nabızda NEDEN kaybediyor?

BU SCRIPT, iki dağılımı SAYISAL olarak karşılaştırır:
  1. Gerçek hastalar, eğitim popülasyonunun kovaryat (hasta özelliği)
     uzayında NEREDE duruyor -- z-skor cinsinden uzaklık (kaç standart
     sapma), ve hangi kovaryatlarda uç değerde.
  2. HEDEF eğrilerin ŞEKLİ farklı mı -- özellikle nabzın "önce düş, sonra
     toparla" dönüşünü (nadir/zor bir dinamik) gerçek hastalar sentetik
     popülasyondan daha sık mı gösteriyor.

Bulgular, hangi tarafın düzeltilmesi gerektiğini söyler: eğer gerçek
hastalar kovaryat uzayında UZAKSA -> sentetik örnekleyici gerçekçi hasta
profillerini kapsamıyor (veri sorunu). Eğer YAKINSA ama eğri şekli
farklıysa -> mimari/dinamik sorunu.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np

from worldmodel.patient import load_patients

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
DATA_PATH = os.path.join(BASE_DIR, "data", "transient_dataset_large", "dataset.npz")

COVARIATES = ["age", "weight_kg", "height_cm", "baseline_hr", "baseline_sbp",
               "baseline_dbp", "baseline_spo2", "renal_function", "hepatic_function",
               "potassium_mEqL", "calcium_mgdL"]


def main():
    data = np.load(DATA_PATH, allow_pickle=True)
    # Her trajectory'nin ilk karesi = o hastanın profili (kare bazında tekrar eder)
    tid = data["trajectory_id"]
    _, first_idx = np.unique(tid, return_index=True)

    train_cov = {c: data[c][first_idx].astype(float) for c in COVARIATES}
    stats = {c: (v.mean(), v.std() if v.std() > 1e-9 else 1.0) for c, v in train_cov.items()}

    print("=" * 96)
    print("1) EĞİTİM POPÜLASYONU (sentetik hasta örnekleyicisi) -- kovaryat dağılımı")
    print("=" * 96)
    print(f"{'kovaryat':<20}{'ortalama':<12}{'std':<12}{'min':<12}{'maks':<12}")
    for c in COVARIATES:
        v = train_cov[c]
        print(f"{c:<20}{v.mean():<12.3f}{v.std():<12.3f}{v.min():<12.3f}{v.max():<12.3f}")

    comorb = data["comorbidity"][first_idx]
    print(f"\nkomorbidite dağılımı: " +
          ", ".join(f"{c}={int((comorb == c).sum())}" for c in np.unique(comorb)))

    patients = load_patients(os.path.join(BASE_DIR, "configs", "patients.yaml"))

    print("\n" + "=" * 96)
    print("2) GERÇEK HASTALAR -- eğitim dağılımına z-skor uzaklığı "
          "(|z|>2 = eğitimde nadir, |z|>3 = fiilen görülmemiş)")
    print("=" * 96)
    print(f"{'hasta':<26}" + "".join(f"{c[:9]:<11}" for c in COVARIATES) + f"{'maks|z|':<10}{'ort|z|'}")

    per_patient_z = {}
    for pname, p in patients.items():
        zs = []
        for c in COVARIATES:
            mean, std = stats[c]
            zs.append((getattr(p, c) - mean) / std)
        per_patient_z[pname] = np.array(zs)
        print(f"{pname:<26}" + "".join(f"{z:<11.2f}" for z in zs) +
              f"{np.abs(zs).max():<10.2f}{np.abs(zs).mean():.2f}")

    print("\nYORUM:")
    all_max = {k: np.abs(v).max() for k, v in per_patient_z.items()}
    n_extreme = sum(1 for v in all_max.values() if v > 2)
    print(f"  |z|>2 (eğitimde nadir) olan en az bir kovaryatı olan hasta: "
          f"{n_extreme}/{len(all_max)}")
    for c_i, c in enumerate(COVARIATES):
        col = np.array([per_patient_z[p][c_i] for p in per_patient_z])
        if np.abs(col).max() > 2:
            worst = max(per_patient_z, key=lambda p: abs(per_patient_z[p][c_i]))
            print(f"  '{c}': en uç hasta {worst} (z={per_patient_z[worst][c_i]:+.2f}) "
                  f"-- eğitim aralığı [{train_cov[c].min():.1f}, {train_cov[c].max():.1f}], "
                  f"hastanınki {getattr(patients[worst], c)}")

    print("\n" + "=" * 96)
    print("3) NABIZ EĞRİSİNİN ŞEKLİ -- 'önce düş, sonra toparla' dönüşü ne kadar yaygın")
    print("=" * 96)
    hr = data["current_hr"].astype(float)
    frame_idx = data["frame_idx"].astype(int)
    order = np.lexsort((frame_idx, tid))
    tid_s, hr_s = tid[order], hr[order]
    bounds = np.where(np.diff(tid_s) != 0)[0] + 1
    groups = np.split(np.arange(len(tid_s)), bounds)

    n_rebound, rebound_mags, n_total = 0, [], 0
    for g in groups:
        series = hr_s[g]
        if len(series) < 5:
            continue
        n_total += 1
        trough_i = int(np.argmin(series))
        # "toparlanma" = en düşük noktadan sonra anlamlı bir geri yükseliş
        if 0 < trough_i < len(series) - 1:
            rebound = series[-1] - series[trough_i]
            drop = series[0] - series[trough_i]
            if rebound > 0.15 * max(drop, 1e-9) and rebound > 0.5:
                n_rebound += 1
                rebound_mags.append(rebound)

    print(f"  Eğitim popülasyonu: {n_rebound}/{n_total} trajectory "
          f"({100 * n_rebound / max(n_total, 1):.1f}%) 'düş-sonra-toparla' dönüşü gösteriyor")
    if rebound_mags:
        print(f"  Toparlanma büyüklüğü: ortalama {np.mean(rebound_mags):.2f} bpm, "
              f"medyan {np.median(rebound_mags):.2f}, maks {np.max(rebound_mags):.2f}")
    print("\n  (Hasta A'nın gerçek eğrisi: 78.0 -> 73.5 (dip, dk 5) -> 77.5 (dk 40) "
          "= 4.0 bpm toparlanma -- yukarıdaki dağılımla karşılaştırın.)")


if __name__ == "__main__":
    main()
