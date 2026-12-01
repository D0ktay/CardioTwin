"""
Faz 49 -- JEPA v6'nin GERÇEK hız ölçümü, AYNI MAKİNEDE.

NEDEN: raporlardaki "98.7x" ve "841x" rakamları TEK modelin ölçümüydü;
`streamlit_app.run_jepa_v6_rollout` ise ALTI üye (3 A + 3 M) koşturuyor.
Ayrıca CircAdapt macOS'ta çalışmadığı için model süresi Mac'te, CircAdapt
süresi başka makinede ölçülmüştü -- iki farklı paydayı karşılaştırmak bu
projenin tekrar tekrar uyardığı hata. Bu betik ÜÇÜNÜ DE aynı makinede
(Docker/Linux) ölçer.

Ölçülenler:
  1. CircAdapt taban (run_baseline, tek çağrı)      -- dağıtımda gereken tek
                                                       CircAdapt çağrısı
  2. CircAdapt tam trajectory (241 kare)            -- vekil modelin yerini
                                                       aldığı iş
  3. v6 açılımı (6 üye x 241 adım)                  -- modelin kendi maliyeti
  4. tek model açılımı (referans/kıyas için)

Kullanım (Docker):
  docker run --rm -v "$PWD":/app -w /app klinik-pkpd-worldmodel:v4-local \
      python scripts/faz49_v6_hiz_olcumu.py
"""
import dataclasses
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np
import torch

from generate_dynamics_dataset import sample_synthetic_patient
from transient_integration import run_transient_trajectory
from integrate_drug_with_circadapt import run_baseline
from worldmodel.patient import load_verified_drugs
from worldmodel.learned_dynamics.model import (
    Encoder, GoalConditionedPredictor, DecoderHead,
)
from worldmodel.learned_dynamics.model_v5 import SharedTrunkCovariateDecoderHead
from worldmodel.learned_dynamics.state_repr import (
    NormStats, PATIENT_COVARIATE_DIM, SCALAR_TARGET_FIELDS,
    build_state_vector, build_patient_covariate_vector,
)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COV_OFF = 200

# JEPA v4/v6 fiziği (streamlit_app'teki JEPA21_* sabitleriyle AYNI)
WINDOW_MIN, FRAME_INTERVAL_MIN, TAU_S = 40.0, 1.0 / 6.0, 40.0
TEKRAR = 3


def yukle(model_dir, kovaryatli):
    with open(os.path.join(model_dir, "model_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    enc = Encoder(state_dim=cfg["state_dim"], hidden_dim=cfg["hidden_dim"],
                  embedding_dim=cfg["embedding_dim"])
    gp = GoalConditionedPredictor(embedding_dim=cfg["embedding_dim"],
                                  hidden_dim=cfg["hidden_dim"], fixed_alpha=cfg["fixed_alpha"])
    dec = (SharedTrunkCovariateDecoderHead(embedding_dim=cfg["embedding_dim"],
                                           hidden_dim=cfg["hidden_dim"])
           if kovaryatli else
           DecoderHead(embedding_dim=cfg["embedding_dim"], hidden_dim=cfg["hidden_dim"]))
    for ad, m in (("encoder", enc), ("goal_predictor", gp), ("decoder", dec)):
        m.load_state_dict(torch.load(os.path.join(model_dir, ad + ".pt"), map_location="cpu"))
        m.eval()
    return enc, gp, dec, NormStats.load(os.path.join(model_dir, "norm_stats.json"))


def rollout(uyeler, kovaryatlar, taban, konzlar, hr0):
    """streamlit_app.run_jepa_v6_rollout ile AYNI matematik: her üye kendi
    encoder'ı ve kendi z durumuyla bağımsız yuvarlanıyor, ortalama FİZİKSEL
    birimde alınıyor."""
    durum = []
    for (enc, gp, dec, norm), kovaryatli in uyeler:
        # P-V eğrileri çıkarımda kullanılmıyor (z_0 = 0), sıfır veriliyor --
        # bu, faz49b'de bit düzeyinde doğrulandı.
        s0 = build_state_vector(np.zeros(100, dtype=np.float32),
                                np.zeros(100, dtype=np.float32),
                                kovaryatlar, current_hr=hr0)
        s0n = norm.normalize_state(s0).astype(np.float32)
        e0 = enc(torch.from_numpy(s0n).unsqueeze(0))
        kov = (torch.from_numpy(s0n[COV_OFF:COV_OFF + PATIENT_COVARIATE_DIM]).unsqueeze(0)
               if kovaryatli else None)
        durum.append([gp, dec, norm, torch.zeros_like(e0), torch.zeros_like(e0), kov, kovaryatli])
    for c in konzlar:
        for st in durum:
            gp, dec, norm, z, anc, kov, kovaryatli = st
            a = norm.normalize_action(np.array([[c]], dtype=np.float32)).astype(np.float32)
            z, _ = gp(z, anc, torch.from_numpy(a))
            st[3] = z
            _ = dec(z, kov) if kovaryatli else dec(z)


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    patient = sample_synthetic_patient(rng, 0)
    verified = load_verified_drugs(os.path.join(BASE, "configs", "drugs_verified.yaml"))
    esm = verified["esmolol"]["drug"]
    drug = dataclasses.replace(esm, dose_mg_per_kg=0.5,
                               dose_mg=0.5 * patient.weight_kg)

    print("=" * 74)
    print(f"AYNI MAKİNEDE ÖLÇÜM | {TEKRAR} tekrar, 1 torch thread")
    print(f"fizik: bsa_q0=True, pfc_off=True, tau={TAU_S}s, "
          f"{WINDOW_MIN} dk / {FRAME_INTERVAL_MIN*60:.0f} sn kare")
    print("=" * 74, flush=True)

    # --- 1) CircAdapt TABAN (tek çağrı)
    run_baseline(patient, apply_bsa_q0_fix=True)          # ısınma
    t = time.perf_counter()
    for _ in range(TEKRAR):
        run_baseline(patient, apply_bsa_q0_fix=True)
    circ_taban = (time.perf_counter() - t) / TEKRAR
    print(f"1) CircAdapt taban (1 çağrı)   : {circ_taban:8.4f} sn", flush=True)

    # --- 2) CircAdapt TAM trajectory
    t = time.perf_counter()
    res = run_transient_trajectory(patient, drug, window_min=WINDOW_MIN,
                                   frame_interval_min=FRAME_INTERVAL_MIN,
                                   apply_bsa_q0_fix=True, disable_pfc_during_drug=True,
                                   effect_lag_tau_s=TAU_S)
    circ_tam = time.perf_counter() - t
    n_kare = len(res.frames)
    print(f"2) CircAdapt tam ({n_kare} kare)  : {circ_tam:8.4f} sn", flush=True)

    # --- model girdileri (yalnızca taban skalerler + kovaryat + konsantrasyon)
    kov = build_patient_covariate_vector({
        "age": patient.age, "weight_kg": patient.weight_kg, "height_cm": patient.height_cm,
        "baseline_hr": patient.baseline_hr, "baseline_sbp": patient.baseline_sbp,
        "baseline_dbp": patient.baseline_dbp, "baseline_spo2": patient.baseline_spo2,
        "renal_function": patient.renal_function, "hepatic_function": patient.hepatic_function,
        "potassium_mEqL": patient.potassium_mEqL, "calcium_mgdL": patient.calcium_mgdL,
        "comorbidity": patient.comorbidity})
    konzlar = [f["conc_mg_L"] for f in res.frames[1:]]
    hr0 = res.frames[0]["current_hr"]
    taban = {f: 0.0 for f in SCALAR_TARGET_FIELDS}

    A = [(yukle(os.path.join(BASE, "models", "faz23_v5", f"A_temel_seed{i}"), False), False)
         for i in range(3)]
    M = [(yukle(os.path.join(BASE, "models", "faz23_v5", f"M_paylasilan_govde_seed{i}"), True), True)
         for i in range(3)]
    v6_uyeler = A + M

    with torch.no_grad():
        rollout(v6_uyeler, kov, taban, konzlar, hr0)      # ısınma
        t = time.perf_counter()
        for _ in range(TEKRAR):
            rollout(v6_uyeler, kov, taban, konzlar, hr0)
        v6 = (time.perf_counter() - t) / TEKRAR

        rollout([A[0]], kov, taban, konzlar, hr0)
        t = time.perf_counter()
        for _ in range(TEKRAR):
            rollout([A[0]], kov, taban, konzlar, hr0)
        tek = (time.perf_counter() - t) / TEKRAR

    print(f"3) v6 açılımı (6 üye)          : {v6:8.4f} sn   ({v6/tek:.1f}x tek model)")
    print(f"4) tek model açılımı           : {tek:8.4f} sn")
    print("=" * 74)
    print("HIZLANMA (CircAdapt tam trajectory'ye göre):")
    print(f"  v6, taban CircAdapt'ten  : {circ_tam/(circ_taban+v6):7.1f}x"
          f"   (toplam {circ_taban+v6:.3f} sn)  <- şu anki uygulama")
    print(f"  v6, taban ÖLÇÜLMÜŞ       : {circ_tam/v6:7.1f}x"
          f"   (toplam {v6:.3f} sn)  <- klinikte eko/monitör")
    print(f"  tek model, taban ölçülmüş: {circ_tam/tek:7.1f}x")
    print("=" * 74)


if __name__ == "__main__":
    main()
