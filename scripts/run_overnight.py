"""
GECE KOŞUMU -- FAZ 2 tam boru hattı (~9 saat, gözetimsiz)
============================================================

Sırayla, her aşamayı loglayarak çalıştırır. Bir aşama başarısız olursa
SONRAKİLER ATLANIR (bağımlılık zinciri) ama script çökmez -- sabah net bir
durum raporu bırakır.

AŞAMALAR:
  1. Veri regenerasyonu (yeni fizik: BSA/q0 + ilaç penceresinde PFC kapalı)
     1560 trajectory, 12 worker, ARA KAYITLI -- kesinti olursa kaldığı
     yerden devam eder.                                        [~4 saat]
  2. FAZ 0 doğrulamaları yeni veride                           [~2 dk]
  3. Eski/yeni veri karşılaştırması                            [~2 dk]
  4. v3 modelini yeni veriyle 3 tohumda eğit                   [~45 dk]
  5. FAZ 1.3 (gamma) deneyini YENİ, BÜYÜK test kümesiyle tekrarla
     -- eski karar 26 trajectory ile verilmişti ve güç yetersizdi [~1.5 saat]
  6. FAZ 1.4 (alpha) deneyini yeni veriyle tekrarla             [~1.5 saat]
  7. Gerçek-hasta benchmark'ı (yeni fizikle)                    [~25 dk]

DOKUNULMAYANLAR: canlı veri (`transient_dataset_large`), canlı modeller,
fizik bayraklarının varsayılan değerleri. Yeni her şey ayrı dizinlere yazılır.

Kullanım:
    python scripts/run_overnight.py
    python scripts/run_overnight.py --skip-regen   # veri zaten varsa
"""
import argparse
import os
import subprocess
import sys
import time

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NEW_DATA = os.path.join(BASE_DIR, "data", "transient_dataset_v2_newphys")
LOG_DIR = os.path.join(BASE_DIR, "logs", "overnight")
PY = sys.executable


def log(msg):
    stamp = time.strftime("%H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    with open(os.path.join(LOG_DIR, "overnight.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_stage(name, cmd, log_name, env=None, timeout_h=6):
    """Bir aşamayı çalıştırır. Dönüş: True/False (başarı)."""
    log(f"BAŞLIYOR: {name}")
    t0 = time.time()
    out_path = os.path.join(LOG_DIR, log_name)
    with open(out_path, "w", encoding="utf-8") as fh:
        try:
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                  env=env, timeout=timeout_h * 3600)
        except subprocess.TimeoutExpired:
            log(f"  ZAMAN AŞIMI ({timeout_h} saat): {name}")
            return False
    dk = (time.time() - t0) / 60.0
    if rc == 0:
        log(f"  TAMAM: {name} ({dk:.1f} dk) -> logs/overnight/{log_name}")
        return True
    log(f"  BAŞARISIZ (çıkış {rc}): {name} ({dk:.1f} dk) -> logs/overnight/{log_name}")
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-regen", action="store_true")
    args = parser.parse_args()

    os.makedirs(LOG_DIR, exist_ok=True)
    t_start = time.time()
    log("=" * 70)
    log("GECE KOŞUMU BAŞLIYOR")
    log("=" * 70)

    durum = {}

    # --- 1) Regenerasyon (yeni fizik, ara kayıtlı) ---
    if args.skip_regen and os.path.exists(os.path.join(NEW_DATA, "dataset.npz")):
        log("ATLANDI: regenerasyon (veri zaten var)")
        durum["1_regen"] = True
    else:
        durum["1_regen"] = run_stage(
            "1. Veri regenerasyonu (1560 trajectory, yeni fizik)",
            [PY, os.path.join(BASE_DIR, "scripts", "pilot_regen_new_physics.py"),
             "--n-patients", "780", "--n-doses", "2", "--window-min", "40.0",
             "--n-workers", "12", "--out-dir", NEW_DATA],
            "1_regen.log", timeout_h=7)

    # --- 2-3) Doğrulama ve karşılaştırma ---
    if durum["1_regen"]:
        durum["2_validate"] = run_stage(
            "2. FAZ 0 doğrulamaları (yeni veri)",
            [PY, os.path.join(BASE_DIR, "scripts", "faz2_post_regen_pipeline.py"),
             "--step", "validate"], "2_validate.log", timeout_h=1)
        durum["3_compare"] = run_stage(
            "3. Eski/yeni veri karşılaştırması",
            [PY, os.path.join(BASE_DIR, "scripts", "faz2_post_regen_pipeline.py"),
             "--step", "compare"], "3_compare.log", timeout_h=1)
    else:
        log("ATLANIYOR: 2-7 (regenerasyon başarısız)")
        durum["2_validate"] = durum["3_compare"] = False

    # --- 4) v3'ü yeni veriyle eğit ---
    if durum.get("3_compare"):
        durum["4_train"] = run_stage(
            "4. v3 yeni veriyle eğitiliyor (3 tohum)",
            [PY, os.path.join(BASE_DIR, "scripts", "faz2_post_regen_pipeline.py"),
             "--step", "train"], "4_train.log", timeout_h=3)
    else:
        durum["4_train"] = False

    # --- 5-6) FAZ 1.3 ve 1.4'ü YENİ veriyle tekrarla ---
    # Deney scriptlerinin DATA_DIR'ı ortam değişkeniyle yönlendiriliyor.
    env = dict(os.environ)
    env["VIVAX_EXPERIMENT_DATA_DIR"] = NEW_DATA

    if durum.get("4_train"):
        durum["5_gamma"] = run_stage(
            "5. FAZ 1.3 gamma deneyi (YENİ veri, büyük test kümesi)",
            [PY, os.path.join(BASE_DIR, "scripts", "faz13_variance_target_experiment.py")],
            "5_gamma.log", env=env, timeout_h=3)
        durum["6_alpha"] = run_stage(
            "6. FAZ 1.4 alpha taraması (YENİ veri)",
            [PY, os.path.join(BASE_DIR, "scripts", "faz14_alpha_sweep_experiment.py")],
            "6_alpha.log", env=env, timeout_h=3)
    else:
        durum["5_gamma"] = durum["6_alpha"] = False

    # --- 7) Gerçek-hasta benchmark'ı (yeni fizikle) ---
    if durum.get("4_train"):
        bench_env = dict(os.environ)
        bench_env["VIVAX_APPLY_BSA_Q0_FIX"] = "1"
        bench_env["VIVAX_DISABLE_PFC_DURING_DRUG"] = "1"
        durum["7_benchmark"] = run_stage(
            "7. Gerçek-hasta benchmark'ı (yeni fizik)",
            [PY, os.path.join(BASE_DIR, "scripts", "real_patient_benchmark.py"),
             "--json-out", "logs/overnight/benchmark_v2.json"],
            "7_benchmark.log", env=bench_env, timeout_h=2)
    else:
        durum["7_benchmark"] = False

    # --- ÖZET ---
    toplam_saat = (time.time() - t_start) / 3600.0
    log("")
    log("=" * 70)
    log(f"GECE KOŞUMU BİTTİ -- toplam {toplam_saat:.1f} saat")
    log("=" * 70)
    for ad, ok in durum.items():
        log(f"  {'TAMAM   ' if ok else 'BAŞARISIZ'}  {ad}")
    log("")
    log("Sonuçlar: logs/overnight/ altında aşama aşama.")
    log("Canlı veri, canlı modeller ve fizik bayrakları DEĞİŞTİRİLMEDİ.")


if __name__ == "__main__":
    main()
