"""
PİLOT MODELİN GERÇEK HASTALARDA DOĞRULANMASI (2026-08-25)
==============================================================

`scripts/pilot_evaluate_new_physics.py --train` ile YENİ FİZİKLİ pilot veri
üzerinde eğitilen JEPA 3.0 modelini, `configs/patients.yaml`'daki gerçek
hastalarda test eder -- AYNI yeni fizikle üretilen CircAdapt referansına
karşı (bayraklar ortam değişkeniyle AÇIK).

NEDEN AYRI BİR SCRIPT: `real_patient_benchmark.py` bayraklar KAPALIYKEN
(eski fizik) çalışır ve canlı modelleri karşılaştırır. Burada hem referans
hem model YENİ fizikte -- ikisi tutarlı. Bayrağı açıp eski modeli
karşılaştırmak anlamsız olurdu (bir kez yapıldı, model bozulmuş gibi
göründü; bozulmamıştı, karşılaştırma tutarsızdı).

Bu script kendini ortam değişkenleri AÇIK bir alt-process'te yeniden
çalıştırır -- ana kabuğu/uygulamayı etkilemez.
"""
import os
import subprocess
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_DIR = os.path.join(BASE_DIR, "models", "dynamics_jepa3_pilot_newphys_seed0")


def _run_child():
    sys.path.insert(0, BASE_DIR)
    sys.path.insert(0, os.path.join(BASE_DIR, "src"))
    sys.path.insert(0, os.path.join(BASE_DIR, "scripts"))

    import integrate_drug_with_circadapt as idwc
    import transient_integration as ti
    assert idwc.APPLY_BSA_Q0_FIX and ti.DISABLE_PFC_DURING_DRUG, "bayraklar açık değil"

    import numpy as np
    import torch
    from circadapt.error import CircAdaptException
    from worldmodel.patient import load_patients, load_drugs
    from transient_integration import run_transient_trajectory, SUPPORTED_DRUG_CLASSES
    from worldmodel.learned_dynamics.state_repr import (
        build_patient_covariate_vector, SCALAR_TARGET_FIELDS,
    )
    from worldmodel.learned_dynamics.model import get_device
    from real_patient_benchmark import load_single, evaluate_trajectory, TRAIN_ACTION_PEAK_MIN, TRAIN_ACTION_PEAK_MAX

    device = get_device()
    variant = load_single(MODEL_DIR, "goal", device)

    patients = load_patients(os.path.join(BASE_DIR, "configs", "patients.yaml"))
    drugs = {k: d for k, d in load_drugs(os.path.join(BASE_DIR, "configs", "drugs.yaml")).items()
             if d.drug_class in SUPPORTED_DRUG_CLASSES}

    print("YENİ FİZİKLİ pilot model, YENİ FİZİKLİ gerçek-hasta referansına karşı")
    print("(her ikisi de BSA/q0 + ilaç penceresinde PFC kapalı)\n")
    print(f"{'hasta/ilaç':<38}{'pik konz.':<12}" + "".join(f"{f:<11}" for f in SCALAR_TARGET_FIELDS))
    print("-" * (50 + 11 * len(SCALAR_TARGET_FIELDS)))

    rows_in, rows_out = [], []
    for pname, patient in patients.items():
        for dname, drug in drugs.items():
            try:
                traj = run_transient_trajectory(patient, drug, window_min=40.0, frame_interval_min=2.5)
            except CircAdaptException:
                print(f"{pname}/{dname:<20} CircAdapt kararsız -- atlandı")
                continue
            if len(traj.frames) < 2:
                continue
            row = {f: getattr(patient, f) for f in [
                "age", "weight_kg", "height_cm", "baseline_hr", "baseline_sbp", "baseline_dbp",
                "baseline_spo2", "renal_function", "hepatic_function", "potassium_mEqL", "calcium_mgdL"]}
            row["comorbidity"] = patient.comorbidity
            cov = build_patient_covariate_vector(row)
            mae = evaluate_trajectory(variant, traj.frames, cov, device)
            peak = max(f["conc_mg_L"] for f in traj.frames)
            in_dist = TRAIN_ACTION_PEAK_MIN <= peak <= TRAIN_ACTION_PEAK_MAX
            marker = "" if in_dist else "  [dağılım dışı]"
            print(f"{pname + '/' + dname:<38}{peak:<12.4f}" +
                  "".join(f"{mae[f]:<11.4f}" for f in SCALAR_TARGET_FIELDS) + marker)
            (rows_in if in_dist else rows_out).append(mae)

    for label, rows in [("DAĞILIM İÇİ", rows_in), ("DAĞILIM DIŞI", rows_out)]:
        if not rows:
            continue
        print(f"\n{label} ortalama MAE ({len(rows)} kombinasyon):")
        print(f"{'':<38}{'':<12}" + "".join(f"{f:<11}" for f in SCALAR_TARGET_FIELDS))
        print(f"{'':<50}" + "".join(f"{np.mean([r[f] for r in rows]):<11.4f}" for f in SCALAR_TARGET_FIELDS))


def main():
    if os.environ.get("VIVAX_PILOT_CHILD") == "1":
        _run_child()
        return
    if not os.path.exists(os.path.join(MODEL_DIR, "model_config.json")):
        sys.exit(f"Pilot model yok: {MODEL_DIR}\n"
                 "Önce: python scripts/pilot_evaluate_new_physics.py --train")
    env = dict(os.environ)
    env["VIVAX_APPLY_BSA_Q0_FIX"] = "1"
    env["VIVAX_DISABLE_PFC_DURING_DRUG"] = "1"
    env["VIVAX_PILOT_CHILD"] = "1"
    sys.exit(subprocess.call([sys.executable, os.path.abspath(__file__)], env=env))


if __name__ == "__main__":
    main()
