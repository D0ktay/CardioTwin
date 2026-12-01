"""
Faz 36 -- Topluluk kazancı GERÇEK hastalarda da duruyor mu?
=============================================================

NEDEN ŞART: `DEVIR_RAPORU` §2.6 ve `real_patient_benchmark.py`'nin
docstring'i açıkça uyarıyor -- sentetik test kümesi YANILTICI olabilir
(2026-08-25'te ölçüldü: JEPA v2 sentetik kümede nabızda 3/3 tohumda
kazanırken `configs/patients.yaml`'daki 6 gerçek hastanın 5'inde
KAYBEDİYORDU). Topluluk kazancı (`faz26`-`faz35`) şu ana kadar YALNIZCA
sentetik kümede ölçüldü. Canlıya alma önerisi yapılacaksa bu sınav şart.

MEVCUT `real_patient_benchmark.py` BU İŞ İÇİN KULLANILAMAZ -- İKİ AYRI
NEDENLE (ikisi de bu betikte düzeltildi):

  1. FİZİK UYUŞMAZLIĞI. O betik `run_transient_trajectory`'yi fizik
     bayrakları OLMADAN ve `frame_interval_min=2.5` (150 sn) ile çağırıyor,
     yani ESKİ fizik. Bu v1/v2/v3 için doğru ama jepa21 / v3lag_delta
     ailesi YENİ fizikle (BSA-q0 düzeltmesi + PFC kapalı + 40 sn etki
     gecikmesi) ve 10 sn kareyle eğitildi. Karışık koşum, modeli bir
     fizikle üretilmiş eğriye karşı ölçer -- CLAUDE.md'nin açıkça
     uyardığı hata.
  2. OKUMA UYUŞMAZLIĞI. O betiğin `_step_model`'i MUTLAK decode yapıyor
     (`denormalize_scalar`). D-JEPA modelleri fark-gömülü çalışır
     (z_0 = 0) ve okuması `taban + dec(z_t)·sd` olmak zorundadır.
     Mutlak decode bu modeller için anlamsız sayı üretir.

Bu betik her ikisini de düzeltip şunu ölçer: 6 gerçek hasta × desteklenen
ilaçlar üzerinde (a) her modelin tek başına MAE'si, (b) topluluğun MAE'si
(ortalama ve medyan).

ÇALIŞTIRMA: CircAdapt macOS'ta çalışmıyor -- Docker/Linux gerekir:
    docker run --rm -v "$PWD":/app -w /app klinik-pkpd-worldmodel:v4-local \\
        python scripts/faz36_gercek_hasta_topluluk.py
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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
    Encoder, GoalConditionedPredictor, DecoderHead, DEFAULT_EMBEDDING_DIM, DEFAULT_HIDDEN_DIM,
)
from worldmodel.learned_dynamics.model_v5 import (
    CovariateDecoderHead, ConcatCovariateDecoderHead, MaskedConcatDecoderHead,
    SharedTrunkCovariateDecoderHead,
)
from worldmodel.learned_dynamics.state_repr import (
    build_patient_covariate_vector, build_state_vector, NormStats, SCALAR_TARGET_FIELDS,
    PATIENT_COVARIATE_DIM,
)
from worldmodel.clinical_metrics import ejection_fraction, cardiac_output
from generate_dynamics_dataset import resample_trajectory

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# jepa21 / v3lag_delta ailesinin EĞİTİLDİĞİ fizik -- data/transient_dataset_v5/
# generation_config.json ile BİREBİR aynı (o da v3_lag'i birebir yeniden
# ürettiği `verify_v5_matches_v3lag.py` ile kanıtlanmıştı).
COVARIATE_OFFSET = 200
WINDOW_MIN = 40.0
FRAME_INTERVAL_MIN = 1.0 / 6.0        # 10 saniye -> 241 kare
FIZIK = dict(apply_bsa_q0_fix=True, disable_pfc_during_drug=True, effect_lag_tau_s=40.0)

KOVARYAT_ALANLARI = ["age", "weight_kg", "height_cm", "baseline_hr", "baseline_sbp",
                     "baseline_dbp", "baseline_spo2", "renal_function", "hepatic_function",
                     "potassium_mEqL", "calcium_mgdL"]


def model_yukle(model_dir, device):
    with open(os.path.join(model_dir, "model_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    if not cfg.get("delta_embedding", False) or not cfg.get("delta_decoder", False):
        raise ValueError(f"{model_dir}: bu betik YALNIZCA fark-gömülü + delta-decoder "
                         f"modelleri için (delta_embedding={cfg.get('delta_embedding')}, "
                         f"delta_decoder={cfg.get('delta_decoder')})")
    e_dim = cfg.get("embedding_dim", DEFAULT_EMBEDDING_DIM)
    h_dim = cfg.get("hidden_dim", DEFAULT_HIDDEN_DIM)
    enc = Encoder(state_dim=cfg["state_dim"], hidden_dim=h_dim, embedding_dim=e_dim).to(device)
    gp = GoalConditionedPredictor(embedding_dim=e_dim, hidden_dim=h_dim,
                                  fixed_alpha=cfg["fixed_alpha"]).to(device)
    # Kovaryat alan decoder'lar (faz23 varyantlari) da desteklenir -- config
    # 'covariate_decoder' alanina gore secilir. PATIENT_COVARIATE_DIM ve
    # aktif alan kumesi, egitimdeki VARSAYILANLARLA ayni olmak zorunda;
    # faz23 bunlari varsayilan biraktigi icin burada da varsayilan kullaniliyor.
    _dec_ad = cfg.get("covariate_decoder")
    if _dec_ad == "CovariateDecoderHead":
        dec = CovariateDecoderHead(embedding_dim=e_dim, hidden_dim=h_dim,
                                   covariate_dim=PATIENT_COVARIATE_DIM).to(device)
    elif _dec_ad == "ConcatCovariateDecoderHead":
        dec = ConcatCovariateDecoderHead(embedding_dim=e_dim, hidden_dim=h_dim,
                                         covariate_dim=PATIENT_COVARIATE_DIM).to(device)
    elif _dec_ad == "MaskedConcatDecoderHead":
        dec = MaskedConcatDecoderHead(embedding_dim=e_dim, hidden_dim=h_dim,
                                      covariate_dim=PATIENT_COVARIATE_DIM).to(device)
    elif _dec_ad == "SharedTrunkCovariateDecoderHead":
        dec = SharedTrunkCovariateDecoderHead(embedding_dim=e_dim, hidden_dim=h_dim,
                                              covariate_dim=PATIENT_COVARIATE_DIM).to(device)
    else:
        dec = DecoderHead(embedding_dim=e_dim, hidden_dim=h_dim).to(device)
    for ad, m in [("encoder", enc), ("goal_predictor", gp), ("decoder", dec)]:
        m.load_state_dict(torch.load(os.path.join(model_dir, ad + ".pt"), map_location=device))
        m.eval()
    ns = NormStats.load(os.path.join(model_dir, "norm_stats.json"))
    kov_alan = cfg.get("decoder_kovaryat_aliyor", _dec_ad is not None)
    return {"enc": enc, "gp": gp, "dec": dec, "ns": ns, "dir": model_dir,
            "kov_alan": bool(kov_alan)}


def tahmin_serisi(m, frames, covariates, device):
    """D-JEPA rollout -> (n_adim, 5) FİZİKSEL BİRİMDE tahmin dizisi.
    Okuma: taban + dec(z_t)·sd  (üretimdeki formülün AYNISI)."""
    ns = m["ns"]
    std = np.array([ns.scalar_target_std[f] for f in SCALAR_TARGET_FIELDS], dtype=float)
    f0 = frames[0]
    p0 = resample_trajectory(f0["t"], f0["p"])
    v0 = resample_trajectory(f0["t"], f0["v"])
    edv0, esv0 = float(v0.max()), float(v0.min())
    taban = np.array([ejection_fraction(edv0, esv0),
                      cardiac_output(edv0, esv0, f0["current_hr"]),
                      f0["current_hr"], edv0, esv0], dtype=float)

    s0 = build_state_vector(p0, v0, covariates, current_hr=f0["current_hr"])
    s0n = ns.normalize_state(s0).astype(np.float32)
    s0t = torch.from_numpy(s0n).unsqueeze(0).to(device)
    # Kovaryat dilimi NORMALIZE edilmis state'ten okunur -- egitimde de
    # (faz23) tam olarak boyle yapiliyor, ham kovaryat vektorunden DEGIL.
    cov = torch.from_numpy(
        s0n[COVARIATE_OFFSET:COVARIATE_OFFSET + PATIENT_COVARIATE_DIM]).unsqueeze(0).to(device)
    with torch.no_grad():
        z = m["enc"](s0t) - m["enc"](s0t)          # z_0 = 0
        z_base = torch.zeros_like(z)
        coz = (lambda zz: m["dec"](zz, cov)) if m["kov_alan"] else (lambda zz: m["dec"](zz))
        out = []
        for fr in frames[1:]:
            a = ns.normalize_action(
                np.array([[fr["conc_mg_L"]]], dtype=np.float32)).astype(np.float32)
            z, _ = m["gp"](z, z_base, torch.from_numpy(a).to(device))
            out.append(taban + coz(z).cpu().numpy()[0] * std)
    return np.asarray(out), taban


def gercek_seri(frames):
    out = []
    for fr in frames[1:]:
        p = resample_trajectory(fr["t"], fr["p"])
        v = resample_trajectory(fr["t"], fr["v"])
        edv, esv = float(v.max()), float(v.min())
        out.append([ejection_fraction(edv, esv), cardiac_output(edv, esv, fr["current_hr"]),
                    fr["current_hr"], edv, esv])
    return np.asarray(out, dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dirs", nargs="+", default=[
        os.path.join(BASE_DIR, "models", "jepa21"),
        os.path.join(BASE_DIR, "models", "dynamics_jepa3_v3lag_delta_seed0"),
        os.path.join(BASE_DIR, "models", "dynamics_jepa3_v3lag_delta_seed1"),
        os.path.join(BASE_DIR, "models", "dynamics_jepa3_v3lag_delta_seed2"),
    ])
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "logs", "faz36_gercek_hasta.log"))
    ap.add_argument("--results-json", default=os.path.join(BASE_DIR, "logs", "faz36_sonuc.json"))
    args = ap.parse_args()

    def log(msg):
        print(msg, flush=True)
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    device = torch.device("cpu")
    log(f"\n{'#' * 100}\nFAZ 36 -- GERÇEK hastalarda topluluk sınavı\n{'#' * 100}")
    log(f"  fizik: frame_interval={FRAME_INTERVAL_MIN * 60:.0f} sn, {FIZIK}")

    modeller = [model_yukle(d, device) for d in args.model_dirs]
    for m in modeller:
        log(f"  yüklendi: {os.path.basename(m['dir'])}")

    patients = load_patients(os.path.join(BASE_DIR, "configs", "patients.yaml"))
    drugs = load_drugs(os.path.join(BASE_DIR, "configs", "drugs.yaml"))
    supported = {k: d for k, d in drugs.items() if d.drug_class in SUPPORTED_DRUG_CLASSES}
    log(f"  hasta: {len(patients)} | ilaç: {list(supported)}")

    n = len(modeller)
    sonuc = {}
    for pname, patient in patients.items():
        for dname, drug in supported.items():
            try:
                traj = run_transient_trajectory(patient, drug, window_min=WINDOW_MIN,
                                                frame_interval_min=FRAME_INTERVAL_MIN, **FIZIK)
            except CircAdaptException:
                log(f"  {pname}/{dname}: CircAdapt kararsız -- atlandı")
                continue
            if len(traj.frames) < 2:
                continue

            row = {f: getattr(patient, f) for f in KOVARYAT_ALANLARI}
            row["comorbidity"] = patient.comorbidity
            covariates = build_patient_covariate_vector(row)

            G = gercek_seri(traj.frames)
            seriler = [tahmin_serisi(m, traj.frames, covariates, device)[0] for m in modeller]
            L = min([len(G)] + [len(s) for s in seriler])
            G = G[:L]
            seriler = [s[:L] for s in seriler]
            P = np.stack(seriler)

            key = f"{pname}/{dname}"
            kayit = {"_pik_konsantrasyon": float(max(f["conc_mg_L"] for f in traj.frames)),
                     "_n_kare": int(L)}
            for i, m in enumerate(modeller):
                kayit[os.path.basename(m["dir"])] = {
                    f: float(np.mean(np.abs(G[:, j] - P[i][:, j])))
                    for j, f in enumerate(SCALAR_TARGET_FIELDS)}
            kayit["TOPLULUK_ortalama"] = {
                f: float(np.mean(np.abs(G[:, j] - P.mean(axis=0)[:, j])))
                for j, f in enumerate(SCALAR_TARGET_FIELDS)}
            kayit["TOPLULUK_medyan"] = {
                f: float(np.mean(np.abs(G[:, j] - np.median(P, axis=0)[:, j])))
                for j, f in enumerate(SCALAR_TARGET_FIELDS)}
            # persistence (naif "hiç değişme") tabanı
            _, taban = tahmin_serisi(modeller[0], traj.frames, covariates, device)
            kayit["persistence"] = {f: float(np.mean(np.abs(G[:, j] - taban[j])))
                                    for j, f in enumerate(SCALAR_TARGET_FIELDS)}
            sonuc[key] = kayit
            log(f"  ölçüldü: {key}  ({L} kare, pik={kayit['_pik_konsantrasyon']:.4f})")

    if not sonuc:
        log("\n  HİÇ senaryo ölçülemedi -- CircAdapt çalışmıyor olabilir.")
        return

    adlar = [os.path.basename(m["dir"]) for m in modeller] + \
            ["TOPLULUK_ortalama", "TOPLULUK_medyan", "persistence"]
    log(f"\n{'=' * 100}\nTÜM SENARYOLARIN ORTALAMASI ({len(sonuc)} hasta/ilaç)\n{'=' * 100}")
    log(f"  {'model':<38} " + " ".join(f"{f:>9}" for f in SCALAR_TARGET_FIELDS))
    ort = {}
    for ad in adlar:
        ort[ad] = {f: float(np.mean([sonuc[k][ad][f] for k in sonuc])) for f in SCALAR_TARGET_FIELDS}
        log(f"  {ad:<38} " + " ".join(f"{ort[ad][f]:>9.4f}" for f in SCALAR_TARGET_FIELDS))

    canli = os.path.basename(modeller[0]["dir"])
    tekil_ort = {f: float(np.mean([ort[os.path.basename(m['dir'])][f] for m in modeller]))
                 for f in SCALAR_TARGET_FIELDS}
    log(f"\n  {'kıyas':<38} " + " ".join(f"{f:>9}" for f in SCALAR_TARGET_FIELDS))
    for ad, taban_d in [("TOPLULUK_ortalama vs CANLI", ort[canli]),
                        ("TOPLULUK_ortalama vs tekil ort", tekil_ort),
                        ("TOPLULUK_medyan vs CANLI", ort[canli])]:
        ust = ort["TOPLULUK_medyan"] if "medyan" in ad else ort["TOPLULUK_ortalama"]
        log(f"  {ad:<38} " + " ".join(
            f"{100 * (ust[f] - taban_d[f]) / taban_d[f]:>+8.1f}%" for f in SCALAR_TARGET_FIELDS))

    log(f"\n  SENARYO SENARYO -- topluluk(ortalama) canlı modeli kaç senaryoda geçti?")
    log(f"  {'alan':<6} {'topluluk kazandı':>18} / {'toplam':<8}")
    for f in SCALAR_TARGET_FIELDS:
        kazandi = sum(1 for k in sonuc if sonuc[k]["TOPLULUK_ortalama"][f] < sonuc[k][canli][f])
        log(f"  {f:<6} {kazandi:>18} / {len(sonuc):<8}")

    with open(args.results_json, "w", encoding="utf-8") as f:
        json.dump({"fizik": FIZIK, "frame_interval_min": FRAME_INTERVAL_MIN,
                   "model_dirs": args.model_dirs, "senaryolar": sonuc, "ortalamalar": ort}, f, indent=2)
    log(f"\n  kaydedildi: {args.results_json}")


if __name__ == "__main__":
    main()
