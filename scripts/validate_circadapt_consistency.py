"""
VERİ GEÇERLİLİĞİ DOĞRULAMASI (FAZ 0.1 + 0.2 + 0.3)
=====================================================

Bir `dataset.npz`'i modele verilmeden ÖNCE üç açıdan denetler:

  0.1 İÇ TUTARLILIK -- kayıtlı EF/CO, aynı satırın EDV/ESV/HR'sinden
      hesaplanan değerlerle uyuşuyor mu? (%1 relatif tolerans)

  0.2 VARYANS ALARMI -- her hedef alanın hastalar arası değişkenliği
      öğrenilebilir seviyede mi? Bu kontrol, projede gerçekten yaşanmış
      bir hatayı (kardiyak debinin 780 hastanın tamamında std=0.004 ile
      fiilen sabit olması) yeniden yakalamak için var.

  0.3 FİZYOLOJİK ARALIK -- her kare klinik olarak mümkün aralıkta mı?
      Aralık dışı kayıtlar SİLİNMEZ; `out_of_range_report.csv`'ye yazılır.

Kullanım:
    python scripts/validate_circadapt_consistency.py
    python scripts/validate_circadapt_consistency.py --data data/transient_dataset_pilot_newphys
    python scripts/validate_circadapt_consistency.py --all
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from worldmodel.data_validation import (
    validate_dataset_arrays, out_of_range_mask, PHYSIOLOGICAL_RANGES,
)

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
NEEDED = ["ef", "co", "edv", "esv", "current_hr", "trajectory_id", "patient_id",
          "frame_idx", "dose_mg_per_kg", "split"]


def load_arrays(npz_path: str) -> dict:
    data = np.load(npz_path, allow_pickle=True)
    arrays = {}
    for key in NEEDED:
        if key in data.files:
            arrays[key] = data[key]
    return arrays


def write_out_of_range_report(arrays: dict, out_path: str) -> int:
    """Aralık dışı KARELERİ, ait oldukları hasta/doz bilgisiyle CSV'ye yazar."""
    hr = arrays.get("current_hr")
    per_field_masks = {}
    for field in ["ef", "co", "edv", "esv"]:
        if field in arrays:
            per_field_masks[field] = out_of_range_mask(arrays[field], field)
    if hr is not None:
        per_field_masks["hr"] = out_of_range_mask(hr, "hr")

    if not per_field_masks:
        return 0

    any_bad = np.zeros(len(next(iter(per_field_masks.values()))), dtype=bool)
    for m in per_field_masks.values():
        any_bad |= m
    bad_idx = np.where(any_bad)[0]

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["trajectory_id", "patient_id", "frame_idx", "dose_mg_per_kg",
                     "split", "ihlal_eden_alanlar", "ef", "co", "hr", "edv", "esv"])
        for i in bad_idx:
            violated = [fld for fld, m in per_field_masks.items() if m[i]]
            w.writerow([
                int(arrays["trajectory_id"][i]) if "trajectory_id" in arrays else "",
                int(arrays["patient_id"][i]) if "patient_id" in arrays else "",
                int(arrays["frame_idx"][i]) if "frame_idx" in arrays else "",
                f"{float(arrays['dose_mg_per_kg'][i]):.4f}" if "dose_mg_per_kg" in arrays else "",
                str(arrays["split"][i]) if "split" in arrays else "",
                "|".join(violated),
                f"{float(arrays['ef'][i]):.3f}" if "ef" in arrays else "",
                f"{float(arrays['co'][i]):.4f}" if "co" in arrays else "",
                f"{float(hr[i]):.2f}" if hr is not None else "",
                f"{float(arrays['edv'][i]):.2f}" if "edv" in arrays else "",
                f"{float(arrays['esv'][i]):.2f}" if "esv" in arrays else "",
            ])

    # kaç AYRI trajectory etkilendi
    n_traj = 0
    if "trajectory_id" in arrays and len(bad_idx):
        n_traj = len(np.unique(arrays["trajectory_id"][bad_idx]))
    return n_traj


def validate_one(data_dir: str, write_report: bool = True) -> bool:
    npz_path = os.path.join(data_dir, "dataset.npz")
    if not os.path.exists(npz_path):
        print(f"  ATLANDI -- bulunamadı: {npz_path}")
        return True

    arrays = load_arrays(npz_path)
    n_rows = len(arrays.get("ef", []))
    n_traj = len(np.unique(arrays["trajectory_id"])) if "trajectory_id" in arrays else 0
    print(f"\n{'=' * 84}")
    print(f"{os.path.basename(data_dir)}  --  {n_rows} kare, {n_traj} trajectory")
    print("=" * 84)

    results = validate_dataset_arrays(arrays, verbose=True)

    if write_report:
        report_path = os.path.join(BASE_DIR, "logs",
                                    f"out_of_range_{os.path.basename(data_dir)}.csv")
        n_bad_traj = write_out_of_range_report(arrays, report_path)
        if n_bad_traj:
            print(f"\n  Aralık dışı kare içeren trajectory sayısı: {n_bad_traj}/{n_traj} "
                  f"(%{100 * n_bad_traj / max(n_traj, 1):.1f})")
            print(f"  Ayrıntı: {os.path.relpath(report_path, BASE_DIR)}")
        else:
            print("\n  Aralık dışı kare YOK.")

    failed = [r for r in results if not r.passed]
    if failed:
        print(f"\n  >>> {len(failed)} UYARI var (yukarıda 'UYARI' işaretli satırlar).")
    else:
        print("\n  >>> Tüm kontroller geçti.")
    return not failed


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=str, default=None,
                         help="Tek bir veri dizini. Verilmezse --all davranışı.")
    parser.add_argument("--all", action="store_true",
                         help="Bilinen tüm veri dizinlerini denetle.")
    parser.add_argument("--no-report", action="store_true",
                         help="out_of_range CSV'si yazma.")
    args = parser.parse_args()

    print("Fizyolojik referans aralıkları:")
    for field, (lo, hi, unit, desc) in PHYSIOLOGICAL_RANGES.items():
        print(f"  {field:<5} {lo:>7.1f} .. {hi:>7.1f} {unit:<6} -- {desc}")

    if args.data:
        targets = [args.data if os.path.isabs(args.data) else os.path.join(BASE_DIR, args.data)]
    else:
        targets = [os.path.join(BASE_DIR, "data", d) for d in
                    ["transient_dataset_large", "transient_dataset_pilot_newphys"]]

    all_ok = True
    for t in targets:
        all_ok &= validate_one(t, write_report=not args.no_report)

    print(f"\n{'=' * 84}")
    print("SONUÇ:", "tüm veri kümeleri temiz" if all_ok else
          "en az bir veri kümesinde UYARI var (yukarıya bakın)")
    print("=" * 84)
    # Uyarı varlığı hata DEĞİL -- veri üretimini bloke etmesin diye 0 dönüyoruz.
    return 0


if __name__ == "__main__":
    sys.exit(main())
