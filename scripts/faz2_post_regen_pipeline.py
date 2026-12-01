"""
FAZ 2 -- Regenerasyon sonrası boru hattı
===========================================

Yeni fizikli veri üretildikten SONRA çalıştırılır. Sırayla:

  1. FAZ 0 doğrulamalarını yeni veride koştur (iç tutarlılık, varyans
     alarmı, fizyolojik aralık) ve sonucu arşivle.
  2. Yeni verinin eski veriden gerçekten farklı olduğunu KANITLA
     (CO değişkenliği, doz çeşitliliği, split boyutları).
  3. v3 modelini yeni veriyle 3 tohumda eğit.
  4. FAZ 1.3 (gamma) ve 1.4 (alpha) kararlarını YENİ, BÜYÜK test
     kümesiyle tekrarla -- eski kararlar 26 trajectory ile verilmişti ve
     FAZ 1.3'te istatistiksel güç yetersizdi.

ÖNEMLİ SIRA: fizik bayrakları (`APPLY_BSA_Q0_FIX`,
`DISABLE_PFC_DURING_DRUG`) VARSAYILAN-AÇIK yapılmadan önce modeller yeni
veriyle eğitilmeli. Aksi hâlde uygulama YENİ fizikli bir "gerçek" eğriyi
ESKİ fizikle eğitilmiş modelle karşılaştırır -- bu tuzağa bir kez düşüldü
(model bozulmuş gibi göründü, bozulmamıştı).

Kullanım:
    python scripts/faz2_post_regen_pipeline.py --step validate
    python scripts/faz2_post_regen_pipeline.py --step compare
    python scripts/faz2_post_regen_pipeline.py --step train
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OLD_DATA = os.path.join(BASE_DIR, "data", "transient_dataset_large")
NEW_DATA = os.path.join(BASE_DIR, "data", "transient_dataset_v2_newphys")
SEEDS = [0, 1, 2]


def step_validate():
    """FAZ 0 doğrulamalarını yeni veride koştur."""
    print("=" * 84)
    print("ADIM 1 -- FAZ 0 DOĞRULAMALARI (yeni veri)")
    print("=" * 84)
    subprocess.call([sys.executable,
                      os.path.join(BASE_DIR, "scripts", "validate_circadapt_consistency.py"),
                      "--data", NEW_DATA])


def step_compare():
    """Yeni verinin eski veriden GERÇEKTEN farklı olduğunu kanıtla."""
    print("\n" + "=" * 84)
    print("ADIM 2 -- ESKİ vs YENİ VERİ KARŞILAŞTIRMASI")
    print("=" * 84)

    def oku(path):
        d = np.load(os.path.join(path, "dataset.npz"), allow_pickle=True)
        tid = d["trajectory_id"]
        _, first = np.unique(tid, return_index=True)
        co = d["co"].astype(float)
        return {
            "n_traj": len(np.unique(tid)),
            "n_row": len(tid),
            "co_between_std": float(co[first].std()),
            "co_between_mean": float(co[first].mean()),
            "co_min": float(co.min()), "co_max": float(co.max()),
            "co_weight_corr": float(np.corrcoef(d["weight_kg"][first].astype(float),
                                                 co[first])[0, 1]),
            "n_distinct_dose": len(np.unique(np.round(d["dose_mg_per_kg"][first], 6))),
            "split": {s: int((d["split"] == s).sum()) for s in np.unique(d["split"])},
            "within_pct": float(np.mean([
                100.0 * (co[tid == t].max() - co[tid == t].min()) / co[tid == t][0]
                for t in np.unique(tid)[:200]])),
        }

    eski, yeni = oku(OLD_DATA), oku(NEW_DATA)
    print(f"{'ölçüm':<34}{'ESKİ':<22}{'YENİ':<22}{'değişim'}")
    print("-" * 84)
    satirlar = [
        ("trajectory sayısı", "n_traj", "{:.0f}"),
        ("satır sayısı", "n_row", "{:.0f}"),
        ("FARKLI doz sayısı", "n_distinct_dose", "{:.0f}"),
        ("CO hastalar arası std", "co_between_std", "{:.4f}"),
        ("CO ortalama", "co_between_mean", "{:.4f}"),
        ("CO min", "co_min", "{:.3f}"),
        ("CO maks", "co_max", "{:.3f}"),
        ("CO-kilo korelasyonu", "co_weight_corr", "{:+.3f}"),
        ("CO zaman içi değişim %", "within_pct", "{:.2f}"),
    ]
    for ad, anahtar, bicim in satirlar:
        e, y = eski[anahtar], yeni[anahtar]
        oran = (f"{y / e:.1f}x" if e and abs(e) > 1e-12 and (y / e) > 1.5
                else ("-" if abs(y - e) < 1e-9 else "degisti"))
        print(f"{ad:<34}{bicim.format(e):<22}{bicim.format(y):<22}{oran}")

    print(f"\n{'split':<34}{str(eski['split']):<22}{str(yeni['split'])}")
    with open(os.path.join(BASE_DIR, "logs", "faz2_data_comparison.json"), "w",
               encoding="utf-8") as f:
        json.dump({"eski": eski, "yeni": yeni}, f, indent=2)
    print("\nJSON: logs/faz2_data_comparison.json")


def step_train():
    """v3'ü yeni veriyle 3 tohumda eğit."""
    from worldmodel.learned_dynamics.train_jepa3_goal_joint import train as train_v3
    print("\n" + "=" * 84)
    print("ADIM 3 -- v3 YENİ VERİYLE EĞİTİLİYOR (3 tohum)")
    print("=" * 84)
    for seed in SEEDS:
        out = os.path.join(BASE_DIR, "models", f"dynamics_jepa3_v2newphys_seed{seed}")
        print(f"  tohum={seed} ...", flush=True)
        train_v3(NEW_DATA, out, seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--step", choices=["validate", "compare", "train", "all"],
                         default="all")
    args = parser.parse_args()

    if not os.path.exists(os.path.join(NEW_DATA, "dataset.npz")):
        sys.exit(f"Yeni veri yok: {NEW_DATA}\nÖnce regenerasyonun bitmesini bekleyin.")

    if args.step in ("validate", "all"):
        step_validate()
    if args.step in ("compare", "all"):
        step_compare()
    if args.step in ("train", "all"):
        step_train()


if __name__ == "__main__":
    main()
