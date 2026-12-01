"""
FAZ 1.5 KABUL KRİTERİ DOĞRULAMASI
====================================

Soru: ensemble anlaşmazlığı, digoksin gibi DAĞILIM-DIŞI vakalarda
gerçekten yükseliyor mu, dağılım-içi vakalarda düşük kalıyor mu?

Kalibrasyon eşiği `scripts/faz15_train_ensemble.py` tarafından
DAĞILIM-İÇİ test verisinden hesaplandı (%95 yüzdelik). Bu script o eşiği
GERÇEK hasta/ilaç kombinasyonlarında sınar.

Beklenen: beta-bloker ve dobutamin (dağılım içi) eşiğin altında;
digoksin (eğitim minimumunun 33 katı altında bir konsantrasyonda)
eşiğin üstünde.

Kullanım:
    python scripts/faz15_verify_ood_signal.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

import numpy as np
import torch
from circadapt.error import CircAdaptException

from worldmodel.patient import load_patients, load_drugs
from transient_integration import run_transient_trajectory, SUPPORTED_DRUG_CLASSES
from worldmodel.learned_dynamics.state_repr import (
    build_patient_covariate_vector, build_state_vector, SCALAR_TARGET_FIELDS,
)
from worldmodel.learned_dynamics.model import get_device
from worldmodel.evaluation.ensemble import (
    ensemble_statistics, disagreement_level,
)
from generate_dynamics_dataset import resample_trajectory
from faz15_train_ensemble import load_member, ensemble_dir

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
# Eğitim verisindeki aksiyon aralığı (bkz. real_patient_benchmark.py)
TRAIN_CONC_MIN, TRAIN_CONC_MAX = 0.0325, 0.3251


def main():
    calib_path = os.path.join(BASE_DIR, "models", "ensemble_calibration.json")
    if not os.path.exists(calib_path):
        sys.exit("Kalibrasyon yok -- önce scripts/faz15_train_ensemble.py çalıştırın.")
    with open(calib_path, encoding="utf-8") as f:
        calib = json.load(f)
    esik = float(calib["threshold_trajectory"])

    device = get_device()
    members = [load_member(ensemble_dir(s), device) for s in calib["seeds"]]
    ns0 = members[0]["ns"]
    normalizers = {f: float(ns0.scalar_target_std[f]) for f in SCALAR_TARGET_FIELDS}

    patients = load_patients(os.path.join(BASE_DIR, "configs", "patients.yaml"))
    drugs = {k: d for k, d in load_drugs(os.path.join(BASE_DIR, "configs", "drugs.yaml")).items()
             if d.drug_class in SUPPORTED_DRUG_CLASSES}

    print(f"Ensemble: {len(members)} model | kalibre eşik: {esik:.4f} "
          f"(dağılım-içi %{calib['percentile']:.0f} yüzdelik)\n")
    print(f"{'hasta/ilaç':<38}{'pik konz.':<12}{'anlaşmazlık':<14}{'eşiğe oran':<13}"
          f"{'seviye':<13}{'dağılım'}")
    print("-" * 100)

    ic, dis = [], []
    for pname, patient in patients.items():
        row = {f: getattr(patient, f) for f in [
            "age", "weight_kg", "height_cm", "baseline_hr", "baseline_sbp", "baseline_dbp",
            "baseline_spo2", "renal_function", "hepatic_function", "potassium_mEqL", "calcium_mgdL"]}
        row["comorbidity"] = patient.comorbidity
        cov = build_patient_covariate_vector(row)

        for dname, drug in drugs.items():
            try:
                traj = run_transient_trajectory(patient, drug, window_min=40.0,
                                                 frame_interval_min=2.5)
            except CircAdaptException:
                continue
            if len(traj.frames) < 2:
                continue

            scores = []
            with torch.no_grad():
                embs, bases = [], []
                for i, frame in enumerate(traj.frames):
                    p_r = resample_trajectory(frame["t"], frame["p"])
                    v_r = resample_trajectory(frame["t"], frame["v"])
                    if i == 0:
                        state = build_state_vector(p_r, v_r, cov, current_hr=frame["current_hr"])
                        for m in members:
                            v = torch.from_numpy(m["ns"].normalize_state(state).astype(np.float32)
                                                  ).unsqueeze(0).to(device)
                            e = m["enc"](v); embs.append(e); bases.append(e)
                        continue
                    preds = []
                    araw = np.array([[frame["conc_mg_L"]]], dtype=np.float32)
                    for j, m in enumerate(members):
                        a = m["ns"].normalize_action(araw).astype(np.float32)
                        embs[j], _ = m["gp"](embs[j], bases[j], torch.from_numpy(a).to(device))
                        dn = m["dec"](embs[j]).cpu().numpy()[0]
                        preds.append({f: float(m["ns"].denormalize_scalar(f, dn[k]))
                                       for k, f in enumerate(SCALAR_TARGET_FIELDS)})
                    scores.append(ensemble_statistics(preds, normalizers=normalizers).disagreement)

            skor = float(np.mean(scores))
            peak = max(fr["conc_mg_L"] for fr in traj.frames)
            in_dist = TRAIN_CONC_MIN <= peak <= TRAIN_CONC_MAX
            (ic if in_dist else dis).append(skor)
            print(f"{pname + '/' + dname:<38}{peak:<12.4f}{skor:<14.4f}"
                  f"{skor / esik:<13.2f}{disagreement_level(skor, esik):<13}"
                  f"{'içi' if in_dist else 'DIŞI'}")

    print("\n" + "=" * 100)
    print("KABUL KRİTERİ DEĞERLENDİRMESİ")
    print("=" * 100)
    if ic:
        print(f"  Dağılım İÇİ  : n={len(ic):<3} ortalama={np.mean(ic):.4f}  "
              f"eşiği aşan: {sum(1 for s in ic if s > esik)}/{len(ic)}")
    if dis:
        print(f"  Dağılım DIŞI : n={len(dis):<3} ortalama={np.mean(dis):.4f}  "
              f"eşiği aşan: {sum(1 for s in dis if s > esik)}/{len(dis)}")
    if ic and dis:
        oran = np.mean(dis) / max(np.mean(ic), 1e-12)
        yakalama = sum(1 for s in dis if s > esik) / len(dis)
        yanlis_alarm = sum(1 for s in ic if s > esik) / len(ic)
        print(f"\n  DIŞI/İÇİ anlaşmazlık oranı : {oran:.2f}x")
        print(f"  OOD yakalama oranı         : %{100 * yakalama:.0f}")
        print(f"  Yanlış alarm oranı         : %{100 * yanlis_alarm:.0f}")
        gecti = oran > 1.5 and yakalama >= 0.5
        print(f"\n  KABUL KRİTERİ: {'GEÇTİ' if gecti else 'GEÇMEDİ'} -- "
              f"{'dağılım dışı vakalarda anlaşmazlık belirgin şekilde yükseliyor.' if gecti else 'ensemble anlaşmazlığı OOD sinyali olarak YETERSİZ.'}")


if __name__ == "__main__":
    main()
