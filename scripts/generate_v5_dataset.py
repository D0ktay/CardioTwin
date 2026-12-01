"""
v5 VERİ ÜRETİMİ -- `transient_dataset_v5` (2026-09-08)
=========================================================

AMAÇ: v5 (çift akışlı / dual-stream encoder) mimarisinin ÖLÇÜLMÜŞ darboğazını
besleyecek, `transient_dataset_v3_lag`'ten DAHA BÜYÜK ve hasta-başına DAHA
ÇOK DOZ içeren bir veri kümesi.

NEDEN YENİ VERİ (ölçülmüş gerekçeler, tahmin değil):

  1. JEPA_SYSTEM_REPORT §18.23: D-JEPA'nın ALTI tohumunda da EN İYİ EPOCH
     **1** (30 epoch'tan). Model bir epoch'ta doyuyor ve sonrası sadece
     bozulma. Bu, kapasite değil **veri açlığı** işaretidir.
  2. §2.5 / DEVIR_RAPORU §2.5: delta'nın (ilaca bağlı değişimin) hastaya
     bağlı payı ESV'de %56.6, EDV'de %48.1. Yani "bu hasta ne kadar tepki
     verir" öğrenilmesi gereken BÜYÜK bir sinyal. Bunu öğrenmek için
     HASTA BAŞINA BİRDEN FAZLA DOZ gerekir -- hasta-özgü doz-yanıt
     eğrisinin eğimi ancak aynı hastanın farklı dozlarındaki tepkisi
     karşılaştırılarak tanımlanabilir (identifiability). v3_lag'de hasta
     başına yalnızca **2** doz var; bu bir doğruyu belirlemeye yeter ama
     eğrilik/doygunluk (Emax/EC50 tipi) için yetersiz.
  3. Test kümesi büyür: modulo-10 kuralıyla hastaların %10'u test.
     v3_lag'de 78 hasta / 156 trajectory. Bu proje benimseme eşiği olarak
     tohum-başına |Cliff's δ|>=0.33 istiyor ve §18.21'de eşik tam da
     istatistiksel güç yüzünden takıldı.

FİZİK: `transient_dataset_v3_lag` ile BİREBİR AYNI --
  apply_bsa_q0_fix=True, disable_pfc_during_drug=True, effect_lag_tau_s=40.0,
  window_min=40.0, frame_interval_min=1/6 dk (10 saniye) -> 241 kare.
Bayraklar ORTAM DEĞİŞKENİYLE DEĞİL, `run_transient_trajectory()`'ye AÇIKÇA
PARAMETRE olarak geçiyor (bkz. CLAUDE.md > "Fizik artık global bayrak değil,
çağrı parametresi"). Bu, `pilot_regen_new_physics.py`'nin ortam-değişkeni
yolundaki miras/tutarlılık riskini tamamen ortadan kaldırır ve eski
veri/modelleri etkilemesi YAPISAL OLARAK imkansızdır.

BELLEK (v3_lag'de sorun değildi, burada olurdu): `generate_transient_dataset.py`
TÜM kayıtları Python dict listesi olarak bellekte tutuyor. 241 kare x 2700
trajectory = 650.700 kayıt; dict + ayrı numpy nesnesi başına ~3 KB ek yük ile
~4 GB. Docker VM'inde 8.3 GB var. Bu script kayıtları **PARÇA PARÇA (shard)**
diske yazıp bellekten atar -- tepe bellek parça boyutuyla sınırlı kalır,
birleştirme ise sıkışık float32 dizileriyle yapılır (~600 MB).

DEVAM ETME: üretim kesilirse aynı komut KALDIĞI YERDEN devam eder --
tamamlanmış parçalar diskte durur, yalnızca eksik trajectory'ler koşulur.

Kullanım (Docker/Linux -- CircAdapt macOS'ta çalışmaz, bkz. MACOS_SETUP.md):
    python scripts/generate_v5_dataset.py --n-patients 900 --n-doses 3 \
        --n-workers 12 --out-dir data/transient_dataset_v5
"""

import argparse
import dataclasses
import json
import multiprocessing
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np
import pandas as pd

from generate_dynamics_dataset import sample_synthetic_patient, sample_dose_grid
from generate_transient_dataset import determine_split, _frames_to_records
from transient_integration import run_transient_trajectory
from worldmodel.patient import load_verified_drugs

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --- v3_lag ile BİREBİR AYNI fizik/örnekleme (bkz. JEPA_SYSTEM_REPORT §18.3)
V3LAG_WINDOW_MIN = 40.0
V3LAG_FRAME_INTERVAL_MIN = 1.0 / 6.0     # 10 saniye -> 240 adım + 1 taban = 241 kare
V3LAG_EFFECT_LAG_TAU_S = 40.0
V3LAG_APPLY_BSA_Q0_FIX = True
V3LAG_DISABLE_PFC_DURING_DRUG = True

SCALAR_INT_FIELDS = ["trajectory_id", "frame_idx", "patient_id"]
SCALAR_FLOAT_FIELDS = [
    "dose_mg_per_kg", "elapsed_min", "conc_mg_L", "current_hr",
    "age", "weight_kg", "height_cm", "baseline_hr", "baseline_sbp", "baseline_dbp",
    "baseline_spo2", "renal_function", "hepatic_function", "potassium_mEqL", "calcium_mgdL",
    "ef", "co", "edv", "esv",
]


def _worker(task):
    """Worker process -- SADECE pahalı CircAdapt simülasyonu. Rastgelelik
    İÇERMEZ (hasta/doz örneklemesi ana process'te bitmiş olarak gelir), bu
    yüzden paralel/sırasız çalışması aynı seed'in aynı veriyi üretme
    garantisini bozmaz. Fizik bayrakları task'in İÇİNDE taşınıyor --
    ortam değişkeni mirasına GÜVENİLMİYOR."""
    (trajectory_id, patient_id, split, dose_mg_per_kg, patient, drug,
     window_min, frame_interval_min, bsa_fix, pfc_off, tau_s) = task
    result = run_transient_trajectory(
        patient, drug, window_min=window_min, frame_interval_min=frame_interval_min,
        apply_bsa_q0_fix=bsa_fix, disable_pfc_during_drug=pfc_off, effect_lag_tau_s=tau_s,
    )
    records = _frames_to_records(result.frames, result.truncated, trajectory_id,
                                 patient_id, split, dose_mg_per_kg, patient)
    return trajectory_id, records, result.truncated


def _records_to_arrays(records):
    arrays = {f: np.array([r[f] for r in records], dtype=np.int64) for f in SCALAR_INT_FIELDS}
    arrays.update({f: np.array([r[f] for r in records], dtype=np.float32) for f in SCALAR_FLOAT_FIELDS})
    arrays["split"] = np.array([r["split"] for r in records])
    arrays["truncated"] = np.array([r["truncated"] for r in records], dtype=bool)
    arrays["comorbidity"] = np.array([r["comorbidity"] if r["comorbidity"] is not None else "none"
                                      for r in records])
    arrays["traj_p"] = np.stack([r["traj_p"] for r in records]).astype(np.float32)
    arrays["traj_v"] = np.stack([r["traj_v"] for r in records]).astype(np.float32)
    return arrays


def build_tasks(n_patients, n_doses, seed, window_min, frame_interval_min):
    """TÜM hasta/doz örneklemesi ANA process'te, SIRAYLA -- ucuz (yalnızca
    rng çekişi, CircAdapt çağrılmaz). `generate_transient_dataset.py` ile
    AYNI rng protokolü: hastalar `seed`, dozlar `seed + 1_000_000`."""
    rng = np.random.default_rng(seed)
    dose_rng = np.random.default_rng(seed + 1_000_000)
    verified = load_verified_drugs(os.path.join(BASE_DIR, "configs", "drugs_verified.yaml"))
    esmolol_base = verified["esmolol"]["drug"]

    tasks = []
    trajectory_id = 0
    for i in range(n_patients):
        patient = sample_synthetic_patient(rng, i)
        split = determine_split(i)
        doses = sample_dose_grid(n_doses, rng=dose_rng)
        for dose_mg_per_kg in doses:
            drug = dataclasses.replace(
                esmolol_base, dose_mg_per_kg=float(dose_mg_per_kg),
                dose_mg=float(dose_mg_per_kg) * patient.weight_kg,
            )
            tasks.append((trajectory_id, i, split, float(dose_mg_per_kg), patient, drug,
                          window_min, frame_interval_min,
                          V3LAG_APPLY_BSA_Q0_FIX, V3LAG_DISABLE_PFC_DURING_DRUG,
                          V3LAG_EFFECT_LAG_TAU_S))
            trajectory_id += 1
    return tasks


def _shard_dir(out_dir):
    return os.path.join(out_dir, "_shards")


def _tamamlanan_idler(out_dir):
    """Diskteki parçalardan, ZATEN üretilmiş trajectory_id kümesini okur."""
    sd = _shard_dir(out_dir)
    if not os.path.isdir(sd):
        return set(), []
    yollar = sorted(os.path.join(sd, f) for f in os.listdir(sd) if f.endswith(".npz"))
    idler = set()
    saglam = []
    for y in yollar:
        try:
            with np.load(y, allow_pickle=False) as d:
                idler.update(np.unique(d["trajectory_id"]).tolist())
            saglam.append(y)
        except Exception as exc:      # yarım yazılmış parça -- at, yeniden üretilir
            print(f"  UYARI: bozuk parça atlanıyor ({os.path.basename(y)}: {exc})", flush=True)
            os.remove(y)
    return idler, saglam


def generate(n_patients, n_doses, seed, out_dir, n_workers, window_min, frame_interval_min,
             shard_trajectories, progress_every, time_budget_s=None):
    os.makedirs(_shard_dir(out_dir), exist_ok=True)
    tum_tasks = build_tasks(n_patients, n_doses, seed, window_min, frame_interval_min)
    n_hedef = len(tum_tasks)

    bitmis, _ = _tamamlanan_idler(out_dir)
    if bitmis:
        print(f"  DEVAM: {len(bitmis)} trajectory zaten diskte.", flush=True)
    tasks = [t for t in tum_tasks if t[0] not in bitmis]

    print(f"  hedef {n_hedef} trajectory, kalan {len(tasks)}, {n_workers} worker", flush=True)
    if not tasks:
        return n_hedef, 0

    tampon = []
    n_bitti = len(bitmis)
    n_truncated = 0
    t0 = time.time()
    parca_no = len([f for f in os.listdir(_shard_dir(out_dir)) if f.endswith(".npz")])
    sure_doldu = False

    def parcayi_yaz():
        nonlocal tampon, parca_no
        if not tampon:
            return
        yol = os.path.join(_shard_dir(out_dir), f"shard_{parca_no:05d}.npz")
        np.savez_compressed(yol + ".tmp.npz", **_records_to_arrays(tampon))
        os.replace(yol + ".tmp.npz", yol)      # atomik -- yarım dosya kalmaz
        parca_no += 1
        tampon = []

    with multiprocessing.Pool(processes=n_workers) as pool:
        gelen = pool.imap_unordered(_worker, tasks)
        parcadaki_traj = 0
        for trajectory_id, records, truncated in gelen:
            tampon.extend(records)
            parcadaki_traj += 1
            n_bitti += 1
            if truncated:
                n_truncated += 1
            if parcadaki_traj >= shard_trajectories:
                parcayi_yaz()
                parcadaki_traj = 0
            if n_bitti % progress_every == 0:
                gecen = time.time() - t0
                hiz = (n_bitti - len(bitmis)) / gecen if gecen > 0 else 0
                kalan = (n_hedef - n_bitti) / hiz if hiz > 0 else float("nan")
                print(f"[{time.strftime('%H:%M:%S')}] {n_bitti}/{n_hedef} "
                      f"({100.0 * n_bitti / n_hedef:.1f}%) | "
                      f"{gecen / 60:.1f} dk geçti | tahmini kalan {kalan / 60:.1f} dk | "
                      f"{1.0 / hiz if hiz > 0 else float('nan'):.2f} sn/traj", flush=True)
            if time_budget_s is not None and (time.time() - t0) > time_budget_s:
                print(f"  ZAMAN BÜTÇESİ DOLDU ({time_budget_s / 3600:.2f} sa) -- "
                      f"kalan görevler iptal ediliyor, üretilenler korunuyor.", flush=True)
                sure_doldu = True
                pool.terminate()
                break
        parcayi_yaz()

    if sure_doldu:
        print("  (bütçe kesmesi: veri kümesi TAM DEĞİL ama tutarlı -- "
              "tamamlanmamış trajectory'nin hiçbir karesi yazılmadı.)", flush=True)
    return n_bitti, n_truncated


def merge_shards(out_dir, write_manifest=False):
    """Parçaları TEK bir dataset.npz'ye birleştirir. Satırlar
    (trajectory_id, frame_idx) sırasına göre sıralanır -- paralel/sırasız
    üretimden gelen sıra farkı, dosyayı okuyan hiçbir kodun görmemesi için."""
    _, yollar = _tamamlanan_idler(out_dir)
    if not yollar:
        raise RuntimeError("birleştirilecek parça yok")
    print(f"  {len(yollar)} parça birleştiriliyor...", flush=True)
    birikim = {}
    for y in yollar:
        with np.load(y, allow_pickle=False) as d:
            for k in d.files:
                birikim.setdefault(k, []).append(d[k])
    arrays = {k: np.concatenate(v, axis=0) for k, v in birikim.items()}
    del birikim

    sira = np.lexsort((arrays["frame_idx"], arrays["trajectory_id"]))
    arrays = {k: v[sira] for k, v in arrays.items()}

    np.savez_compressed(os.path.join(out_dir, "dataset.npz"), **arrays)
    print(f"  dataset.npz yazıldı: {len(arrays['trajectory_id'])} satır, "
          f"{len(np.unique(arrays['trajectory_id']))} trajectory", flush=True)

    if write_manifest:
        man = {k: arrays[k] for k in arrays if k not in ("traj_p", "traj_v")}
        pd.DataFrame(man).to_csv(os.path.join(out_dir, "manifest.csv"), index=False)
    return arrays


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-patients", type=int, required=True)
    ap.add_argument("--n-doses", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=12)
    ap.add_argument("--window-min", type=float, default=V3LAG_WINDOW_MIN)
    ap.add_argument("--frame-interval-min", type=float, default=V3LAG_FRAME_INTERVAL_MIN)
    ap.add_argument("--out-dir", type=str,
                    default=os.path.join(BASE_DIR, "data", "transient_dataset_v5"))
    ap.add_argument("--shard-trajectories", type=int, default=150,
                    help="Kaç trajectory'de bir parça diske yazılsın (bellek tavanı).")
    ap.add_argument("--progress-every", type=int, default=25)
    ap.add_argument("--time-budget-h", type=float, default=None,
                    help="Bu süreyi aşınca üretim TEMİZ biçimde durur ve elde "
                         "olan birleştirilir (kısmi ama tutarlı veri).")
    ap.add_argument("--merge-only", action="store_true",
                    help="Üretim yapma, yalnızca mevcut parçaları birleştir.")
    ap.add_argument("--keep-shards", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    n_frames = round(args.window_min / args.frame_interval_min) + 1
    print("=" * 78)
    print("v5 VERİ ÜRETİMİ")
    print(f"  hasta x doz      : {args.n_patients} x {args.n_doses} = "
          f"{args.n_patients * args.n_doses} trajectory")
    print(f"  pencere / aralık : {args.window_min} dk / "
          f"{args.frame_interval_min * 60:.1f} sn  -> {n_frames} kare/trajectory")
    print(f"  fizik            : bsa_q0_fix={V3LAG_APPLY_BSA_Q0_FIX} "
          f"pfc_off={V3LAG_DISABLE_PFC_DURING_DRUG} tau={V3LAG_EFFECT_LAG_TAU_S}s "
          f"(v3_lag ile BİREBİR)")
    print(f"  çıktı            : {args.out_dir}")
    print("=" * 78, flush=True)

    t0 = time.time()
    if not args.merge_only:
        n_bitti, n_trunc = generate(
            args.n_patients, args.n_doses, args.seed, args.out_dir, args.n_workers,
            args.window_min, args.frame_interval_min, args.shard_trajectories,
            args.progress_every,
            time_budget_s=(args.time_budget_h * 3600 if args.time_budget_h else None),
        )
        print(f"\nÜretim bitti: {n_bitti} trajectory, {n_trunc} kesilmiş, "
              f"{(time.time() - t0) / 3600:.2f} saat", flush=True)

    arrays = merge_shards(args.out_dir)

    with open(os.path.join(args.out_dir, "generation_config.json"), "w", encoding="utf-8") as f:
        json.dump({
            "n_patients": args.n_patients, "n_doses": args.n_doses, "seed": args.seed,
            "window_min": args.window_min, "frame_interval_min": args.frame_interval_min,
            "n_frames_per_trajectory": n_frames,
            "apply_bsa_q0_fix": V3LAG_APPLY_BSA_Q0_FIX,
            "disable_pfc_during_drug": V3LAG_DISABLE_PFC_DURING_DRUG,
            "effect_lag_tau_s": V3LAG_EFFECT_LAG_TAU_S,
            "n_trajectories_written": int(len(np.unique(arrays["trajectory_id"]))),
            "n_rows": int(len(arrays["trajectory_id"])),
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "physics_source": "run_transient_trajectory(explicit kwargs) -- v3_lag ile birebir",
        }, f, indent=2, ensure_ascii=False)

    if not args.keep_shards:
        sd = _shard_dir(args.out_dir)
        for f in os.listdir(sd):
            os.remove(os.path.join(sd, f))
        os.rmdir(sd)
        print("  parçalar silindi.", flush=True)

    # --- OTOMATİK DOĞRULAMA (generate_transient_dataset.py ile aynı kontrol)
    try:
        print("\n" + "=" * 78)
        print("OTOMATİK VERİ DOĞRULAMASI")
        print("=" * 78, flush=True)
        from worldmodel.data_validation import validate_dataset_arrays
        res = validate_dataset_arrays({k: arrays[k] for k in ["ef", "co", "edv", "esv", "current_hr"]},
                                      verbose=True)
        kalan = [r for r in res if not r.passed]
        print(f"\n  >>> {'TÜM KONTROLLER GEÇTİ' if not kalan else str(len(kalan)) + ' UYARI'}",
              flush=True)
    except Exception as exc:
        print(f"  (doğrulama çalıştırılamadı: {exc})", flush=True)

    print(f"\nTOPLAM: {(time.time() - t0) / 3600:.2f} saat", flush=True)


if __name__ == "__main__":
    main()
