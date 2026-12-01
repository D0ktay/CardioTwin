"""
FAZ 7 — IKI MODEL AILESININ BENIMSEME ESIGIYLE karsilastirilmasi
=================================================================

`faz6_delta_cozme_istatistik.py` AYNI model uzerinde iki OKUMA yontemini
karsilastiriyordu. Bu script iki FARKLI model ailesini (ornegin
sonradan-delta vs D-JEPA) ayni test trajectory'lerinde karsilastirir.

Kural degismiyor:
    p < 0.05  VE  |Cliff's delta| >= 0.33  VE  tum tohumlarda ayni yon

ESLESTIRME: her trajectory icin iki model de AYNI veriyle, AYNI rollout
uzunluguyla degerlendiriliyor. Tohumlar sirayla eslestiriliyor
(referans tohum i <-> aday tohum i) -- ayni tohum sayisi gerekir.

Kullanim:
    python scripts/faz7_model_karsilastirma.py \
        --referans models/c0_fixedAlpha_seed0 ... --referans-delta-decode \
        --aday models/dj_k1_seed0 ...
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

import numpy as np

from worldmodel.evaluation.paired_stats import compare_paired_errors, meets_adoption_threshold
from worldmodel.learned_dynamics.dataset import load_norm_stats_or_raise
from worldmodel.learned_dynamics.rollout_evaluate import _load_test_trajectories
from worldmodel.learned_dynamics.state_repr import SCALAR_TARGET_FIELDS

from faz4_jepa_rollout_eval import rollout, persistence

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=str,
                    default=os.path.join(BASE_DIR, "data", "transient_dataset_v3_lag"))
    ap.add_argument("--referans", type=str, nargs="+", required=True,
                    help="mevcut/referans modelin tohum dizinleri")
    ap.add_argument("--aday", type=str, nargs="+", required=True,
                    help="yeni/aday modelin tohum dizinleri (ayni sayida)")
    ap.add_argument("--referans-delta-decode", action="store_true",
                    help="referans modelde sonradan-delta okumasi kullan")
    ap.add_argument("--aday-delta-decode", action="store_true")
    ap.add_argument("--max-steps", type=int, default=240)
    ap.add_argument("--etiket", type=str, nargs=2, default=["referans", "aday"])
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    if len(args.referans) != len(args.aday):
        raise SystemExit("referans ve aday ayni sayida tohum icermeli "
                         "(eslestirilmis test bunu gerektiriyor)")

    print(f"Veri: {os.path.basename(args.data)} | {len(args.referans)} tohum cifti")
    trajs = _load_test_trajectories(os.path.join(args.data, "dataset.npz"))
    norm = load_norm_stats_or_raise(args.data, model_dir=args.referans[0])
    pers = persistence(trajs, args.max_steps)

    per_seed = {f: [] for f in SCALAR_TARGET_FIELDS}
    ort_r = {f: [] for f in SCALAR_TARGET_FIELDS}
    ort_a = {f: [] for f in SCALAR_TARGET_FIELDS}
    for md_r, md_a in zip(args.referans, args.aday):
        r_tum, _, _ = rollout(md_r, trajs, norm, args.max_steps, args.referans_delta_decode)
        a_tum, _, _ = rollout(md_a, trajs, norm, args.max_steps, args.aday_delta_decode)
        for f in SCALAR_TARGET_FIELDS:
            per_seed[f].append(compare_paired_errors(np.array(r_tum[f]), np.array(a_tum[f])))
            ort_r[f].append(float(np.mean(r_tum[f])))
            ort_a[f].append(float(np.mean(a_tum[f])))
        print(f"  {os.path.basename(md_r)} <-> {os.path.basename(md_a)} bitti")

    r_ad, a_ad = args.etiket
    print("\n" + "=" * 104)
    print(f"{a_ad}  vs  {r_ad}  — eslestirilmis istatistik")
    print("=" * 104)
    print(f"{'alan':<8}{r_ad[:12]:>13}{a_ad[:12]:>13}{'persist':>10}"
          f"{'p':>10}{'Cliff_d':>10}{'ayni_yon':>10}{'KARAR':>18}")
    print("-" * 104)
    sonuc = {}
    for f in SCALAR_TARGET_FIELDS:
        kars = per_seed[f]
        gecti, gerekce = meets_adoption_threshold(kars, require_n_seeds=len(args.referans))
        r = float(np.mean(ort_r[f])); a = float(np.mean(ort_a[f])); p = float(np.mean(pers[f]))
        en_kotu_p = max(max(k.wilcoxon_p, k.permutation_p) for k in kars)
        ort_d = float(np.mean([k.cliffs_delta for k in kars]))
        n_ayni = sum(1 for rr, aa in zip(ort_r[f], ort_a[f]) if aa < rr)
        print(f"{f:<8}{r:>13.4f}{a:>13.4f}{p:>10.4f}"
              f"{en_kotu_p:>10.4f}{ort_d:>10.3f}{n_ayni:>7}/{len(kars)}"
              f"{('BENIMSENIR' if gecti else 'esigi gecmiyor'):>18}")
        sonuc[f] = {r_ad: r, a_ad: a, "persistence": p, "en_kotu_p": en_kotu_p,
                    "ort_cliffs_delta": ort_d, "ayni_yon": n_ayni,
                    "benimsenir": bool(gecti), "gerekce": gerekce}

    print("\nESIK: p<0.05 VE |Cliff's delta|>=0.33 VE tum tohumlarda ayni yon")
    print("Cliff's delta NEGATIF = aday daha az hata yapiyor (iyi).")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"data": args.data, "referans": args.referans, "aday": args.aday,
                       "max_steps": args.max_steps, "sonuc": sonuc}, fh,
                      indent=2, ensure_ascii=False)
        print(f"\nkaydedildi: {args.out}")


if __name__ == "__main__":
    main()
