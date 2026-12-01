"""
FİZİK DEĞİŞİKLİĞİ REGRESYON TESTİ (FAZ 0.4)
==============================================

Fizik bayrakları (`APPLY_BSA_Q0_FIX`, `DISABLE_PFC_DURING_DRUG`)
değiştirildiğinde, bunun simülatör çıktısını NASIL etkilediğini sabit
seed'li küçük bir hasta alt kümesinde yan yana gösterir.

NEDEN GEREKLİ: bu projede bir kez, fizik bayrağı açıkken üretilen "gerçek"
eğri ESKİ fizikle eğitilmiş bir modelle karşılaştırıldı ve model bozulmuş
gibi göründü — bozulmamıştı, karşılaştırma tutarsızdı. Bu script, bayrak
değişikliğinin etkisini ÖNCEDEN görünür kılar.

Ayrıca paralel-worker tuzağını da doğrular: bayraklar ORTAM DEĞİŞKENİNDEN
okunur (Python tarafı atama, worker process'lere ULAŞMAZ). Bu script
bayrakları alt-process'lere ortam değişkeniyle geçirir.

Kullanım:
    python scripts/physics_regression_test.py
    python scripts/physics_regression_test.py --n-patients 10 --csv-out logs/physics_regression.csv
"""
import argparse
import csv
import json
import os
import subprocess
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Sabit seed + sabit hasta sayısı -- koşumlar arası karşılaştırılabilirlik için.
DEFAULT_N_PATIENTS = 10
DEFAULT_SEED = 20260825
WINDOW_MIN = 40.0
FRAME_INTERVAL_MIN = 2.5

# Alt process'te çalışan gerçek ölçüm. Bayraklar ortam değişkeniyle
# ayarlandığı için burada sadece okunuyor.
CHILD_CODE = r"""
import os, sys, json
sys.path.insert(0, {base!r})
sys.path.insert(0, os.path.join({base!r}, "src"))
sys.path.insert(0, os.path.join({base!r}, "scripts"))

import numpy as np
import integrate_drug_with_circadapt as idwc
import transient_integration as ti
from circadapt.error import CircAdaptException
from worldmodel.patient import load_drugs
from worldmodel.clinical_metrics import ejection_fraction, cardiac_output
from generate_dynamics_dataset import sample_synthetic_patient, resample_trajectory
from transient_integration import run_transient_trajectory

n_patients = {n_patients}
seed = {seed}
drugs = load_drugs(os.path.join({base!r}, "configs", "drugs.yaml"))
drug = drugs["beta_bloker"]

rng = np.random.default_rng(seed)
rows = []
for i in range(n_patients):
    patient = sample_synthetic_patient(rng, i)
    try:
        traj = run_transient_trajectory(patient, drug, window_min={window},
                                        frame_interval_min={interval})
    except CircAdaptException:
        rows.append({{"patient": i, "hata": "CircAdapt kararsiz"}})
        continue
    if len(traj.frames) < 2:
        rows.append({{"patient": i, "hata": "yetersiz kare"}})
        continue

    # ilk (ilac oncesi) ve son kare
    vals = []
    for fr in (traj.frames[0], traj.frames[-1]):
        v = resample_trajectory(fr["t"], fr["v"])
        edv, esv = float(v.max()), float(v.min())
        hr = fr["current_hr"]
        vals.append({{"ef": ejection_fraction(edv, esv),
                      "co": cardiac_output(edv, esv, hr),
                      "hr": hr, "edv": edv, "esv": esv}})
    co_series = []
    for fr in traj.frames:
        v = resample_trajectory(fr["t"], fr["v"])
        co_series.append(cardiac_output(float(v.max()), float(v.min()), fr["current_hr"]))
    rows.append({{
        "patient": i,
        "agirlik_kg": float(patient.weight_kg),
        "bsa": float(patient.bsa),
        "ilk": vals[0], "son": vals[1],
        "co_min": float(min(co_series)), "co_maks": float(max(co_series)),
    }})

print("@@JSON@@" + json.dumps({{
    "bsa_fix": idwc.APPLY_BSA_Q0_FIX,
    "pfc_off": ti.DISABLE_PFC_DURING_DRUG,
    "rows": rows,
}}))
"""


def _spawn_variant(bsa_fix: bool, pfc_off: bool, n_patients: int, seed: int):
    """Varyantı alt process olarak BAŞLATIR (beklemez).

    Bayraklar ortam değişkeniyle geçiriliyor -- Python tarafı atama alt
    process'e ULAŞMAZ (bkz. modül docstring'i, paralel-worker tuzağı)."""
    code = CHILD_CODE.format(base=BASE_DIR, n_patients=n_patients, seed=seed,
                              window=WINDOW_MIN, interval=FRAME_INTERVAL_MIN)
    env = dict(os.environ)
    env["VIVAX_APPLY_BSA_Q0_FIX"] = "1" if bsa_fix else "0"
    env["VIVAX_DISABLE_PFC_DURING_DRUG"] = "1" if pfc_off else "0"
    return subprocess.Popen([sys.executable, "-c", code], env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def _collect_variant(proc, bsa_fix: bool, pfc_off: bool) -> dict:
    out, err = proc.communicate()
    if proc.returncode != 0:
        print(out[-2000:])
        print(err[-2000:])
        raise RuntimeError(f"alt process basarisiz (bsa={bsa_fix}, pfc_off={pfc_off})")
    for line in out.splitlines():
        if line.startswith("@@JSON@@"):
            return json.loads(line[len("@@JSON@@"):])
    raise RuntimeError("alt process JSON dondurmedi")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-patients", type=int, default=DEFAULT_N_PATIENTS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--csv-out", type=str,
                         default=os.path.join("logs", "physics_regression.csv"))
    args = parser.parse_args()

    print(f"Fizik regresyon testi -- {args.n_patients} hasta, seed={args.seed}, "
          f"{WINDOW_MIN:.0f} dk pencere\n")

    variants = [
        ("ESKI  (bayraklar kapali)", False, False),
        ("BSA   (yalniz q0/BSA)", True, False),
        ("PFC   (yalniz PFC kapali)", False, True),
        ("YENI  (ikisi birlikte)", True, True),
    ]

    # Dort varyant BIRBIRINDEN BAGIMSIZ -- paralel calistiriliyor (~4x hizli).
    # Her varyant tek process, CircAdapt tek is parcacikli oldugu icin 4
    # cekirdek yeterli.
    print(f"  {len(variants)} varyant paralel baslatiliyor "
          f"(~{args.n_patients * 64 // 60 + 1} dk surebilir) ...", flush=True)
    procs = {label: _spawn_variant(bsa, pfc, args.n_patients, args.seed)
             for label, bsa, pfc in variants}
    results = {}
    for label, bsa, pfc in variants:
        results[label] = _collect_variant(procs[label], bsa, pfc)
        print(f"  bitti: {label}", flush=True)

    base_label = variants[0][0]
    base_rows = {r["patient"]: r for r in results[base_label]["rows"] if "hata" not in r}

    print(f"\n{'=' * 104}")
    print("SON KARE (40 dk) DEGERLERI -- hasta bazinda, varyantlar yan yana")
    print("=" * 104)
    header = f"{'hasta':<7}{'kg':<7}{'BSA':<7}{'alan':<6}"
    header += "".join(f"{lbl.split()[0]:<12}" for lbl, _, _ in variants)
    header += "fark(YENI-ESKI)"
    print(header)
    print("-" * 104)

    for pid in sorted(base_rows):
        for field in ["ef", "co", "hr", "edv", "esv"]:
            row = f"{pid:<7}"
            row += f"{base_rows[pid]['agirlik_kg']:<7.1f}{base_rows[pid]['bsa']:<7.2f}" if field == "ef" else " " * 14
            row += f"{field:<6}"
            vals = []
            for lbl, _, _ in variants:
                r = next((x for x in results[lbl]["rows"] if x["patient"] == pid), None)
                v = r["son"][field] if r and "hata" not in r else float("nan")
                vals.append(v)
                row += f"{v:<12.4f}"
            row += f"{vals[-1] - vals[0]:+.4f}"
            print(row)
        print("-" * 104)

    # --- ozet: CO'nun zaman ici degisimi (asil ilgilendigimiz sey) ---
    print(f"\n{'=' * 104}")
    print("KARDIYAK DEBININ (CO) ZAMAN ICI DEGISIMI -- ilac penceresi boyunca")
    print("=" * 104)
    print(f"{'varyant':<28}{'ort. CO degisimi':<20}{'maks CO degisimi':<20}"
          f"{'hastalar arasi CO std':<24}")
    for lbl, _, _ in variants:
        rows = [r for r in results[lbl]["rows"] if "hata" not in r]
        if not rows:
            continue
        pct = [100.0 * (r["co_maks"] - r["co_min"]) / max(r["ilk"]["co"], 1e-9) for r in rows]
        starts = [r["ilk"]["co"] for r in rows]
        import statistics
        print(f"{lbl:<28}%{statistics.mean(pct):<19.2f}%{max(pct):<19.2f}"
              f"{statistics.pstdev(starts):<24.4f}")

    # --- CSV ---
    csv_path = args.csv_out if os.path.isabs(args.csv_out) else os.path.join(BASE_DIR, args.csv_out)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["hasta", "agirlik_kg", "bsa", "varyant", "bsa_fix", "pfc_off",
                     "alan", "ilk_kare", "son_kare"])
        for lbl, bsa, pfc in variants:
            for r in results[lbl]["rows"]:
                if "hata" in r:
                    continue
                for field in ["ef", "co", "hr", "edv", "esv"]:
                    w.writerow([r["patient"], f"{r['agirlik_kg']:.1f}", f"{r['bsa']:.3f}",
                                 lbl.split()[0], int(bsa), int(pfc), field,
                                 f"{r['ilk'][field]:.4f}", f"{r['son'][field]:.4f}"])
    print(f"\nCSV: {os.path.relpath(csv_path, BASE_DIR)}")

    n_err = sum(1 for lbl, _, _ in variants
                for r in results[lbl]["rows"] if "hata" in r)
    if n_err:
        print(f"UYARI: {n_err} kosumda CircAdapt hatasi/yetersiz kare oldu.")


if __name__ == "__main__":
    main()
