"""
PİLOT DEĞERLENDİRMESİ -- YENİ FİZİK (2026-08-25)
====================================================

`scripts/pilot_regen_new_physics.py`'nin ürettiği YENİ FİZİKLİ veriyi,
6.9 saatlik TAM regen kararı verilmeden ÖNCE iki soruya cevap verecek
şekilde değerlendirir:

  SORU 1 (veri): Kardiyak debi (CO -- kalbin dakikada pompaladığı toplam
  kan) artık GERÇEKTEN öğrenilebilir bir sinyal taşıyor mu? Eski veriyle
  yan yana: hastalar-arası standart sapma, zaman-içi değişim, ve CO'nun
  hasta özellikleriyle (kilo/BSA) korelasyonu.

  SORU 2 (model): JEPA 3.0 bu veriyle eğitildiğinde CO'yu ÖĞRENEBİLİYOR mu?
  Pilot küçük olduğu için (300 trajectory; ölçüldü ki 260 kötü, 1560 iyi)
  MUTLAK doğruluk tam regen'i temsil etmez -- ama CO'nun R²'si eski verideki
  ~0 seviyesinden anlamlı şekilde YUKARI çıkıyorsa, tam regen'in işe
  yarayacağına dair güçlü kanıt olur.

Kullanım:
    python scripts/pilot_evaluate_new_physics.py
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
OLD_DATA = os.path.join(BASE_DIR, "data", "transient_dataset_large", "dataset.npz")


def describe_co(npz_path: str, label: str) -> dict:
    d = np.load(npz_path, allow_pickle=True)
    co = d["co"].astype(float)
    tid = d["trajectory_id"]
    uniq = np.unique(tid)

    # Trajectory başına: başlangıç CO'su ve zaman-içi değişim yüzdesi
    starts, within_pct, weights = [], [], []
    for t in uniq:
        m = tid == t
        c = co[m]
        starts.append(c[0])
        within_pct.append(100.0 * (c.max() - c.min()) / c[0])
        weights.append(float(d["weight_kg"][m][0]))
    starts = np.array(starts); within_pct = np.array(within_pct); weights = np.array(weights)

    corr = float(np.corrcoef(weights, starts)[0, 1]) if starts.std() > 1e-12 else float("nan")
    out = {
        "label": label, "n_traj": len(uniq),
        "between_std": float(starts.std()), "between_mean": float(starts.mean()),
        "between_min": float(starts.min()), "between_max": float(starts.max()),
        "within_pct_mean": float(within_pct.mean()), "within_pct_max": float(within_pct.max()),
        "corr_weight_co": corr,
    }
    print(f"\n--- {label} ({out['n_traj']} trajectory) ---")
    print(f"  HASTALAR ARASI CO: ortalama={out['between_mean']:.4f} "
          f"std={out['between_std']:.4f} aralık=[{out['between_min']:.4f}, {out['between_max']:.4f}]")
    print(f"  ZAMAN İÇİ CO değişimi: ortalama %{out['within_pct_mean']:.2f}, "
          f"maks %{out['within_pct_max']:.2f}")
    print(f"  CO ile kilo korelasyonu: {out['corr_weight_co']:+.3f} "
          f"(0'a yakın = CO hasta büyüklüğünden bağımsız, yani fizyolojik değil)")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-data", type=str,
                         default=os.path.join(BASE_DIR, "data", "transient_dataset_pilot_newphys"))
    parser.add_argument("--train", action="store_true",
                         help="Veri karşılaştırmasından sonra JEPA 3.0'ı pilot veriyle eğit ve değerlendir.")
    parser.add_argument("--epochs", type=int, default=200)
    args = parser.parse_args()

    pilot_npz = os.path.join(args.pilot_data, "dataset.npz")
    if not os.path.exists(pilot_npz):
        sys.exit(f"Pilot veri bulunamadı: {pilot_npz} -- önce pilot_regen_new_physics.py çalıştırın.")

    print("=" * 92)
    print("SORU 1 -- VERİ: CO artık öğrenilebilir bir sinyal taşıyor mu?")
    print("=" * 92)
    old = describe_co(OLD_DATA, "ESKİ FİZİK (canlı eğitim verisi, 1560 trajectory)")
    new = describe_co(pilot_npz, "YENİ FİZİK (pilot: BSA/q0 + ilaç penceresinde PFC kapalı)")

    print("\n" + "=" * 92)
    print("KARŞILAŞTIRMA")
    print("=" * 92)
    ratio_between = new["between_std"] / old["between_std"] if old["between_std"] > 0 else float("inf")
    ratio_within = new["within_pct_mean"] / old["within_pct_mean"] if old["within_pct_mean"] > 0 else float("inf")
    print(f"  Hastalar arası CO std:  {old['between_std']:.4f} -> {new['between_std']:.4f}  "
          f"({ratio_between:.1f}x)")
    print(f"  Zaman içi CO değişimi:  %{old['within_pct_mean']:.2f} -> %{new['within_pct_mean']:.2f}  "
          f"({ratio_within:.1f}x)")
    print(f"  CO-kilo korelasyonu:    {old['corr_weight_co']:+.3f} -> {new['corr_weight_co']:+.3f}")

    verdict_ok = ratio_between > 5 and ratio_within > 2
    print(f"\n  KARAR (veri tarafı): {'GEÇTİ' if verdict_ok else 'GEÇMEDİ'} -- "
          f"{'CO artık hem hastalar arası hem zaman içinde gerçek değişkenlik taşıyor.' if verdict_ok else 'beklenen değişkenlik artışı OLUŞMADI, tam regen ERTELENMELİ.'}")

    if not args.train:
        print("\n(Model tarafı için: --train ile tekrar çalıştırın.)")
        return

    print("\n" + "=" * 92)
    print("SORU 2 -- MODEL: JEPA 3.0 bu veriden CO'yu öğrenebiliyor mu?")
    print("=" * 92)
    from worldmodel.learned_dynamics.train_jepa3_goal_joint import train as train_v3
    out_dir = os.path.join(BASE_DIR, "models", "dynamics_jepa3_pilot_newphys_seed0")
    train_v3(args.pilot_data, out_dir, epochs=args.epochs, seed=0)

    # Rollout: pilot verinin KENDİ test split'i üzerinde
    sys.path.insert(0, os.path.dirname(__file__))
    from jepa3_goal_joint_experiment import jepa3_rollout_evaluate
    import jepa3_goal_joint_experiment as j3
    j3.DATA_DIR = args.pilot_data  # rollout'u pilot veriye yönlendir
    pooled, mae = jepa3_rollout_evaluate(out_dir, max_steps=16, verbose=True)

    print("\n" + "=" * 92)
    print("CO SONUCU -- eski veriyle eğitilen modelle karşılaştırma")
    print("=" * 92)
    print(f"  Eski veri (canlı v3): CO R² ~0.12  (gerçek varyans ~sıfır olduğu için anlamsız)")
    print(f"  Pilot (yeni fizik):   CO R² {pooled['co']:.3f}   MAE {mae['co']:.4f}")
    if pooled["co"] > 0.5:
        print("\n  KARAR: CO artık GERÇEKTEN öğreniliyor -- tam regen (6.9 saat) ÖNERİLİR.")
    elif pooled["co"] > 0.2:
        print("\n  KARAR: kısmi öğrenme var. Pilot küçük (300 trajectory) olduğu için "
              "tam regen'de (1560) daha iyi olması BEKLENİR, ama garanti değil.")
    else:
        print("\n  KARAR: CO hâlâ öğrenilemiyor -- tam regen'e girmeden ÖNCE "
              "başka bir kök neden aranmalı.")


if __name__ == "__main__":
    main()
