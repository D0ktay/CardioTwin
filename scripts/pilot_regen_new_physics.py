"""
PİLOT VERİ ÜRETİMİ -- YENİ FİZİK (2026-08-25)
================================================

AMAÇ: 6.9 saatlik TAM regen'e (1560 trajectory) girmeden ÖNCE, iki fizyoloji
düzeltmesinin kardiyak debiyi (CO -- kalbin dakikada pompaladığı toplam kan)
gerçekten öğrenilebilir hale getirip getirmediğini KÜÇÜK ölçekte kanıtlar:

  1. `integrate_drug_with_circadapt.APPLY_BSA_Q0_FIX` -- PFC'nin (CircAdapt'in
     basınç-akış düzenleyicisi) hedef debisini hastanın vücut yüzey alanına
     göre ölçekler. HASTALAR ARASI CO çeşitliliğini açar.
  2. `transient_integration.DISABLE_PFC_DURING_DRUG` -- ilaç penceresi boyunca
     PFC'yi devre dışı bırakır. TEK BİR HASTADA zaman-içi CO değişimini açar.

Bu script her iki bayrağı da GEÇİCİ olarak (sadece bu process'te, import
sonrası modül değişkenini set ederek) açıp veriyi AYRI bir dizine üretir --
`data/transient_dataset_large` (canlı/eğitim verisi) ve canlı uygulama
DAVRANIŞI HİÇ ETKİLENMEZ.

ÖLÇÜLEN MALİYET: trajectory başına ~96 sn, 6 paralel process -> etkin ~16 sn.
"""
import argparse
import os
import subprocess
import sys

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")

BOOTSTRAP = """
import sys, os
sys.path.insert(0, {base!r})
sys.path.insert(0, os.path.join({base!r}, "src"))
sys.path.insert(0, os.path.join({base!r}, "scripts"))

# Bayraklar ORTAM DEĞİŞKENİYLE açılıyor (Python-tarafı atamayla DEĞİL) --
# veri üretimi 6 paralel worker'a dağılıyor, Windows'ta worker'lar modülleri
# sıfırdan import ediyor; ortam değişkeni ise child process'lere miras
# kalıyor. Bu tuzağa bir kez düşüldü ve smoke-test'le yakalandı.
import integrate_drug_with_circadapt as idwc
import transient_integration as ti
assert idwc.APPLY_BSA_Q0_FIX, "VIVAX_APPLY_BSA_Q0_FIX ortam değişkeni set edilmemiş"
assert ti.DISABLE_PFC_DURING_DRUG, "VIVAX_DISABLE_PFC_DURING_DRUG ortam değişkeni set edilmemiş"
print("[pilot] APPLY_BSA_Q0_FIX=True DISABLE_PFC_DURING_DRUG=True (env)", flush=True)

import generate_transient_dataset as gtd
sys.argv = ["generate_transient_dataset.py"] + {args!r}
gtd.main()
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-patients", type=int, default=150)
    parser.add_argument("--n-doses", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-workers", type=int, default=6)
    # 40.0 -- `data/transient_dataset_large` (JEPA'nın eğitildiği veri) BU
    # pencereyle üretildi (26520 satır / 1560 trajectory = 17 kare = 40/2.5+1).
    # generate_transient_dataset.py'nin kendi varsayılanı 75.0; pilotun eski
    # veriyle karşılaştırılabilir olması için AÇIKÇA 40.0 geçiyoruz.
    parser.add_argument("--window-min", type=float, default=40.0)
    parser.add_argument("--out-dir", type=str,
                         default=os.path.join(BASE_DIR, "data", "transient_dataset_pilot_newphys"))
    args = parser.parse_args()

    child_args = [
        "--n-patients", str(args.n_patients),
        "--n-doses", str(args.n_doses),
        "--seed", str(args.seed),
        "--n-workers", str(args.n_workers),
        "--window-min", str(args.window_min),
        "--out-dir", os.path.abspath(args.out_dir),
        "--progress-log", os.path.abspath(os.path.join(BASE_DIR, "logs", "pilot_regen_progress.log")),
        "--progress-every", "10",
    ]
    code = BOOTSTRAP.format(base=os.path.abspath(BASE_DIR), args=child_args)
    print(f"Pilot regen: {args.n_patients} hasta x {args.n_doses} doz = "
          f"{args.n_patients * args.n_doses} trajectory, {args.n_workers} worker")
    print(f"Çıktı: {os.path.abspath(args.out_dir)}")

    env = dict(os.environ)
    env["VIVAX_APPLY_BSA_Q0_FIX"] = "1"
    env["VIVAX_DISABLE_PFC_DURING_DRUG"] = "1"
    sys.exit(subprocess.call([sys.executable, "-c", code], env=env))


if __name__ == "__main__":
    main()
