"""
GERÇEK-HASTA BENCHMARK'I (2026-08-25) -- KALICI ölçüm aracı
================================================================

NEDEN VAR: `rollout_evaluate.py`'nin ölçtüğü test kümesi, eğitim verisini
üreten AYNI sentetik hasta örnekleyicisinden geliyor (`generate_dynamics_dataset.py
:: sample_synthetic_patient`, weight/height/hr'yi tekdüze/uniform çekiyor).
Yani o metrik "model kendi dağılımında ne kadar iyi" sorusunu ölçüyor.

2026-08-25'te ÖLÇÜLDÜ ki bu YANILTICI: JEPA 2.0 (uçtan-uca/joint) sentetik
test kümesinde nabızda 3/3 seed'de eski modeli geçerken, `configs/patients.yaml`'daki
6 GERÇEK/isimlendirilmiş hastanın 5'inde nabızda KAYBEDİYOR. Yani sentetik
test kümesindeki kazanç, uygulamanın gerçekten kullandığı hastalara
transfer olmuyor.

BU SCRIPT: `configs/patients.yaml`'daki TÜM hastaları × desteklenen TÜM
ilaçları, kayıtlı TÜM model varyantlarında koşturup alan-bazlı MAE
(ortalama mutlak hata) tablosu ve "hangi model kaç hastada kazandı"
özetini basar. Model seçimi/canlıya alma kararları artık BU ölçüme
dayanmalı, tek başına rollout_evaluate.py'ye değil.

Kullanım:
    python scripts/real_patient_benchmark.py
    python scripts/real_patient_benchmark.py --json-out logs/benchmark.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

# Windows konsolu varsayilan olarak cp1254 kullaniyor ve Turkce/Yunan
# karakterlerde cokuyor -- bu projede daha once yasandi (bkz.
# logs/SUMMARY_1560.md Bolum 5, "Windows konsol encoding cokmesi").
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

import numpy as np
import torch
from circadapt.error import CircAdaptException

from worldmodel.patient import load_patients, load_drugs
from transient_integration import run_transient_trajectory, SUPPORTED_DRUG_CLASSES
from worldmodel.learned_dynamics.model import (
    Encoder, Predictor, GoalConditionedPredictor, DecoderHead, predict_next_embedding, get_device,
)
from worldmodel.learned_dynamics.state_repr import (
    build_patient_covariate_vector, build_state_vector, NormStats, SCALAR_TARGET_FIELDS,
)
from worldmodel.clinical_metrics import ejection_fraction, cardiac_output
from worldmodel.evaluation.paired_stats import (
    compare_paired_errors, format_comparison_table, meets_adoption_threshold,
)
from generate_dynamics_dataset import resample_trajectory

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
WINDOW_MIN = 40.0
FRAME_INTERVAL_MIN = 2.5

# Eğitim verisindeki aksiyon (plazma konsantrasyonu) aralığı -- ölçüldü:
# `data/transient_dataset_large`'da trajectory pik konsantrasyonları
# [0.0325, 0.3251] mg/L arasında. Gerçek hastalarda digoksinin pik
# konsantrasyonu 0.0010 mg/L, yani eğitim MİNİMUMUNUN 32 KATI ALTINDA --
# o kombinasyonlar modelin HİÇ görmediği bir aksiyon seviyesinde
# EKSTRAPOLASYON ölçüyor, model kalitesi değil. Bu yüzden özet tablo
# "dağılım içi" ve "dağılım dışı" olarak AYRI raporlanıyor; ikisi
# karıştırılırsa yanlış model seçimine yol açıyor (bir kez yol açtı:
# birleşik tabloda nabızda v1 kazanıyor görünüyordu, ayrıştırınca
# dağılım-içinde v3'ün kazandığı ortaya çıktı).
TRAIN_ACTION_PEAK_MIN = 0.0325
TRAIN_ACTION_PEAK_MAX = 0.3251

# Değerlendirilecek model varyantları.
#   kind="delta" -> model.py::Predictor (sınırsız toplamsal delta)
#   kind="goal"  -> model.py::GoalConditionedPredictor (hedef-duruma göreli)
#   kind="hybrid"-> alan-bazlı karışım (streamlit_app.py::JEPA_FIELD_SOURCE)
MODEL_VARIANTS = [
    ("v1_hibrit", "hybrid", {
        "goal": "models/dynamics_jepa_goal_a0.7_l2_1e-3_seed0",
        "delta": "models/dynamics_jepa_transient_1560run_1560data_seed0",
        "field_source": {"ef": "delta", "co": "delta", "hr": "goal", "edv": "goal", "esv": "goal"},
    }),
    ("v2_joint", "delta", {"dir": "models/dynamics_jepa2_joint_seed0"}),
    ("v3_goal_joint", "goal", {"dir": "models/dynamics_jepa3_goal_joint_seed0"}),
    # v4 = v3 + VICReg kovaryans terimi (agirlik 0.04). Sentetik test kumesinde
    # v3'u EF'de %35, nabizda %34, LVEDV'de %15 geciyor VE v3'un iraksama
    # sorununu ortadan kaldiriyor -- bkz. scripts/jepa4_covariance_experiment.py
    ("v4_cov", "goal", {"dir": "models/dynamics_jepa4_cov0.04_seed0"}),
]

# YENI FIZIKLI veriyle egitilmis modeller -- `--newphys` ile acilir.
# ONEMLI: bunlar YALNIZCA yeni fizik bayraklari ACIKKEN anlamli. Eski
# fizikli modellerle ayni tabloda karsilastirilamazlar; bir kez yapildi ve
# eski modeller yeni-fizik referansina karsi olculunce (yanlislikla) cok
# kotu gorundu -- model kalitesi degil, tutarsiz karsilastirmaydi.
NEWPHYS_VARIANTS = [
    ("v3_newphys_s0", "goal", {"dir": "models/dynamics_jepa3_v2newphys_seed0"}),
    ("v3_newphys_s1", "goal", {"dir": "models/dynamics_jepa3_v2newphys_seed1"}),
    ("v3_newphys_s2", "goal", {"dir": "models/dynamics_jepa3_v2newphys_seed2"}),
]

# Tohum (seed) duyarlılığı kontrolü için ek varyantlar -- `--seeds` ile açılır.
# Tek tohumlu bir kazanç, tohum gürültüsünden mi geldiğini AYIRAMAZ.
SEED_VARIANTS = [
    ("v3_seed1", "goal", {"dir": "models/dynamics_jepa3_clip_seed1"}),
    ("v3_seed2", "goal", {"dir": "models/dynamics_jepa3_clip_seed2"}),
]


def load_single(dirpath, kind, device):
    dirpath = os.path.join(BASE_DIR, dirpath) if not os.path.isabs(dirpath) else dirpath
    with open(os.path.join(dirpath, "model_config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    enc = Encoder(state_dim=cfg["state_dim"], hidden_dim=cfg["hidden_dim"],
                   embedding_dim=cfg["embedding_dim"]).to(device)
    dec = DecoderHead(embedding_dim=cfg["embedding_dim"], hidden_dim=cfg["hidden_dim"]).to(device)
    enc.load_state_dict(torch.load(os.path.join(dirpath, "encoder.pt"), map_location=device))
    dec.load_state_dict(torch.load(os.path.join(dirpath, "decoder.pt"), map_location=device))
    if kind == "goal":
        pred = GoalConditionedPredictor(embedding_dim=cfg["embedding_dim"], hidden_dim=cfg["hidden_dim"],
                                         fixed_alpha=cfg.get("fixed_alpha")).to(device)
        pred.load_state_dict(torch.load(os.path.join(dirpath, "goal_predictor.pt"), map_location=device))
    else:
        pred = Predictor(embedding_dim=cfg["embedding_dim"], hidden_dim=cfg["hidden_dim"]).to(device)
        pred.load_state_dict(torch.load(os.path.join(dirpath, "predictor.pt"), map_location=device))
    enc.eval(); pred.eval(); dec.eval()
    ns = NormStats.load(os.path.join(dirpath, "norm_stats.json"))
    return {"enc": enc, "pred": pred, "dec": dec, "ns": ns, "kind": kind}


def load_variant(spec, kind, device):
    if kind == "hybrid":
        return {"kind": "hybrid",
                "goal": load_single(spec["goal"], "goal", device),
                "delta": load_single(spec["delta"], "delta", device),
                "field_source": spec["field_source"]}
    return load_single(spec["dir"], kind, device)


def _step_model(m, embedding, embedding_baseline, action_raw, device):
    """Tek modelde bir adım ilerleyip decode edilmiş skalerleri döndürür."""
    action_norm = m["ns"].normalize_action(action_raw).astype(np.float32)
    action_t = torch.from_numpy(action_norm).to(device)
    if m["kind"] == "goal":
        embedding, _ = m["pred"](embedding, embedding_baseline, action_t)
    else:
        embedding = predict_next_embedding(m["pred"], embedding, action_t)
    decoded = m["dec"](embedding).cpu().numpy()[0]
    vals = {f: float(m["ns"].denormalize_scalar(f, decoded[i])) for i, f in enumerate(SCALAR_TARGET_FIELDS)}
    return embedding, vals


def _encode0(m, state, device):
    state_norm = m["ns"].normalize_state(state).astype(np.float32)
    return m["enc"](torch.from_numpy(state_norm).unsqueeze(0).to(device))


def evaluate_trajectory(variant, frames, covariates, device):
    """Bir trajectory'de otoregresif rollout -> alan-bazlı MAE."""
    subs = [variant["goal"], variant["delta"]] if variant["kind"] == "hybrid" else [variant]
    emb = [None] * len(subs)
    emb_base = [None] * len(subs)
    abs_err = {f: [] for f in SCALAR_TARGET_FIELDS}

    with torch.no_grad():
        for frame in frames:
            p_r = resample_trajectory(frame["t"], frame["p"])
            v_r = resample_trajectory(frame["t"], frame["v"])
            edv_t, esv_t = float(v_r.max()), float(v_r.min())
            true_vals = {"ef": ejection_fraction(edv_t, esv_t), "hr": frame["current_hr"],
                         "co": cardiac_output(edv_t, esv_t, frame["current_hr"]),
                         "edv": edv_t, "esv": esv_t}

            if emb[0] is None:
                state = build_state_vector(p_r, v_r, covariates, current_hr=frame["current_hr"])
                for i, m in enumerate(subs):
                    emb[i] = _encode0(m, state, device)
                    emb_base[i] = emb[i]
                continue  # frame 0 tahmin edilmez (gerçek başlangıç), hataya dahil değil

            action_raw = np.array([[frame["conc_mg_L"]]], dtype=np.float32)
            per_sub_vals = []
            for i, m in enumerate(subs):
                emb[i], vals = _step_model(m, emb[i], emb_base[i], action_raw, device)
                per_sub_vals.append(vals)

            if variant["kind"] == "hybrid":
                fs = variant["field_source"]
                pred_vals = {f: per_sub_vals[0 if fs[f] == "goal" else 1][f] for f in SCALAR_TARGET_FIELDS}
            else:
                pred_vals = per_sub_vals[0]

            for f in SCALAR_TARGET_FIELDS:
                abs_err[f].append(abs(true_vals[f] - pred_vals[f]))

    return {f: float(np.mean(v)) for f, v in abs_err.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", type=str, default=None)
    parser.add_argument("--newphys", action="store_true",
                         help="YENI fizikli veriyle egitilmis modelleri kullan "
                              "(yalnizca fizik bayraklari ACIKKEN anlamli).")
    parser.add_argument("--seeds", action="store_true",
                         help="v3'ün ek tohumlarını da değerlendir (tohum duyarlılığı kontrolü).")
    args = parser.parse_args()

    device = get_device()
    patients = load_patients(os.path.join(BASE_DIR, "configs", "patients.yaml"))
    drugs = load_drugs(os.path.join(BASE_DIR, "configs", "drugs.yaml"))
    supported = {k: d for k, d in drugs.items() if d.drug_class in SUPPORTED_DRUG_CLASSES}
    print(f"Hasta: {len(patients)} | desteklenen ilaç: {list(supported)}")

    variants = {}
    model_list = (NEWPHYS_VARIANTS if args.newphys else MODEL_VARIANTS)
    model_list = model_list + (SEED_VARIANTS if args.seeds else [])
    for name, kind, spec in model_list:
        try:
            variants[name] = load_variant(spec, kind, device)
            print(f"  yüklendi: {name} ({kind})")
        except FileNotFoundError as e:
            print(f"  ATLANDI (checkpoint yok): {name} -- {e}")

    results = {}   # results[(patient, drug)][variant][field] = mae
    for pname, patient in patients.items():
        for dname, drug in supported.items():
            try:
                traj = run_transient_trajectory(patient, drug, window_min=WINDOW_MIN,
                                                 frame_interval_min=FRAME_INTERVAL_MIN)
            except CircAdaptException:
                print(f"  {pname}/{dname}: CircAdapt kararsız -- atlandı")
                continue
            if len(traj.frames) < 2:
                continue

            row = {f: getattr(patient, f) for f in [
                "age", "weight_kg", "height_cm", "baseline_hr", "baseline_sbp", "baseline_dbp",
                "baseline_spo2", "renal_function", "hepatic_function", "potassium_mEqL", "calcium_mgdL"]}
            row["comorbidity"] = patient.comorbidity
            covariates = build_patient_covariate_vector(row)

            key = f"{pname}/{dname}"
            peak_conc = max(f["conc_mg_L"] for f in traj.frames)
            in_dist = TRAIN_ACTION_PEAK_MIN <= peak_conc <= TRAIN_ACTION_PEAK_MAX
            results[key] = {"_peak_conc": peak_conc, "_in_distribution": in_dist}
            for vname, variant in variants.items():
                results[key][vname] = evaluate_trajectory(variant, traj.frames, covariates, device)
            print(f"  ölçüldü: {key}  (pik konsantrasyon={peak_conc:.4f}"
                  f"{'' if in_dist else ' -- DAĞILIM DIŞI'})")

    vnames = list(variants)
    print(f"\n\n{'=' * 100}\nALAN-BAZLI MAE (düşük = iyi) -- her satır bir hasta/ilaç kombinasyonu\n{'=' * 100}")
    for field in SCALAR_TARGET_FIELDS:
        print(f"\n--- {field.upper()} ---")
        print(f"{'hasta/ilaç':<38}" + "".join(f"{v:<18}" for v in vnames) + "kazanan")
        for key, per_variant in results.items():
            maes = {v: per_variant[v][field] for v in vnames}
            winner = min(maes, key=maes.get)
            marker = "" if per_variant["_in_distribution"] else "  [dağılım dışı]"
            print(f"{key:<38}" + "".join(f"{maes[v]:<18.4f}" for v in vnames) + winner + marker)

    # ÖNEMLİ: dağılım içi / dışı AYRI raporlanıyor -- gerekçe için bkz.
    # TRAIN_ACTION_PEAK_MIN yorumu. Model seçimi DAĞILIM İÇİ tabloya bakmalı.
    subsets = [
        ("DAĞILIM İÇİ (model seçimi BUNA bakmalı)", [k for k, r in results.items() if r["_in_distribution"]]),
        ("DAĞILIM DIŞI (ekstrapolasyon -- model kalitesi ölçmez)",
         [k for k, r in results.items() if not r["_in_distribution"]]),
    ]
    for label, keys in subsets:
        if not keys:
            continue
        print(f"\n\n{'=' * 100}\n{label} -- {len(keys)} kombinasyon\n{'=' * 100}")
        print(f"{'alan':<8}" + "".join(f"{v:<18}" for v in vnames) + "en iyi ort.")
        for field in SCALAR_TARGET_FIELDS:
            means = {v: float(np.mean([results[k][v][field] for k in keys])) for v in vnames}
            best = min(means, key=means.get)
            print(f"{field:<8}" + "".join(f"{means[v]:<18.4f}" for v in vnames) + best)
        print(f"\n{'alan':<8}" + "".join(f"{v:<18}" for v in vnames) + "(kaç kombinasyonda kazandı)")
        for field in SCALAR_TARGET_FIELDS:
            wins = {v: 0 for v in vnames}
            for k in keys:
                maes = {v: results[k][v][field] for v in vnames}
                wins[min(maes, key=maes.get)] += 1
            print(f"{field:<8}" + "".join(f"{wins[v]:<18}" for v in vnames))

    # ------------------------------------------------------------------
    # ISTATISTIKSEL KARSILASTIRMA (FAZ 1.1)
    # ------------------------------------------------------------------
    # Ortalama MAE farki, o farkin GURULTUDEN ayirt edilebilir olup
    # olmadigini SOYLEMEZ. Bu proje daha once tek tohumda olculen MAE
    # farkina bakip "v4 kazandi" dedi ve uc tohumla tekrarlandiginda kazanc
    # tamamen dagildi (JEPA_SYSTEM_REPORT §10.6). Asagidaki dortlu olcum
    # (Wilcoxon + permutasyon + Cliff's delta + BCa) o hatayi engellemek
    # icin var.
    in_dist_keys = [k for k, r in results.items() if r["_in_distribution"]]
    if len(vnames) >= 2 and len(in_dist_keys) >= 3:
        reference = vnames[0]
        for candidate in vnames[1:]:
            print(f"\n\n{'=' * 105}")
            print(f"ISTATISTIKSEL KARSILASTIRMA -- {reference} (A, referans) vs "
                  f"{candidate} (B, aday), dagilim ici {len(in_dist_keys)} kombinasyon")
            print("=" * 105)
            per_field = {}
            for field in SCALAR_TARGET_FIELDS:
                errors_a = [results[k][reference][field] for k in in_dist_keys]
                errors_b = [results[k][candidate][field] for k in in_dist_keys]
                per_field[field] = compare_paired_errors(errors_a, errors_b, seed=0)
            print(format_comparison_table(per_field, reference, candidate))
            print("\n  (fark = B - A; NEGATIF deger adayin DAHA IYI oldugu anlamina gelir)")

            # Tek kosumluk benimseme karari -- tohum sayisi 1 oldugu icin
            # esik ZATEN reddedecek; amac bunu ACIKCA gostermek.
            for field, comp in per_field.items():
                karar, gerekce = meets_adoption_threshold([comp])
                if comp.b_is_better:
                    print(f"  {field:<5}: {'BENIMSE' if karar else 'BENIMSEME'} -- {gerekce}")

    if args.json_out:
        out_path = args.json_out if os.path.isabs(args.json_out) else os.path.join(BASE_DIR, args.json_out)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nJSON kaydedildi: {out_path}")


if __name__ == "__main__":
    main()
