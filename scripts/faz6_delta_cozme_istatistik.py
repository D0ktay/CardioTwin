"""
FAZ 6 — DELTA COZME iddiasinin BENIMSEME ESIGIYLE sinanmasi
=============================================================

Delta cozme (`tahmin = gercek_baseline + (dec(emb_t) - dec(emb_0))`) simdiye
kadar yalnizca ORTALAMALARLA raporlandi. Projenin kendi kurali bunu yeterli
saymiyor:

    p < 0.05  VE  |Cliff's delta| >= 0.33  VE  3/3 tohumda ayni yon

Bu script, AYNI modeller uzerinde mutlak ve delta cozmeyi trajectory basina
hesaplar ve eslestirilmis testleri uygular (Wilcoxon isaretli sira,
eslestirilmis permutasyon, Cliff's delta, BCa onguven araligi).

Eslestirme dogal: her trajectory icin iki cozme yontemi de AYNI model ve
AYNI rollout ile hesaplaniyor -- tek fark son adimdaki okuma.

Kullanim:
    python scripts/faz6_delta_cozme_istatistik.py \
        --data data/transient_dataset_v2_newphys --max-steps 30 \
        --model-dirs models/dynamics_jepa3_v2newphys_seed0 ...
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
    ap.add_argument("--model-dirs", type=str, nargs="+", required=True)
    ap.add_argument("--max-steps", type=int, default=240)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    print(f"Veri: {os.path.basename(args.data)} | model: {len(args.model_dirs)} tohum")
    trajs = _load_test_trajectories(os.path.join(args.data, "dataset.npz"))
    norm = load_norm_stats_or_raise(args.data, model_dir=args.model_dirs[0])
    pers = persistence(trajs, args.max_steps)

    # her tohum icin trajectory-basina hatalar
    # TOHUM BASINA ayri karsilastirma -- benimseme esigi boyle tanimli.
    per_seed = {f: [] for f in SCALAR_TARGET_FIELDS}
    ort_mutlak = {f: [] for f in SCALAR_TARGET_FIELDS}
    ort_delta = {f: [] for f in SCALAR_TARGET_FIELDS}
    for md in args.model_dirs:
        m_tum, _, _ = rollout(md, trajs, norm, args.max_steps, delta_decode=False)
        d_tum, _, _ = rollout(md, trajs, norm, args.max_steps, delta_decode=True)
        for f in SCALAR_TARGET_FIELDS:
            per_seed[f].append(compare_paired_errors(np.array(m_tum[f]), np.array(d_tum[f])))
            ort_mutlak[f].append(float(np.mean(m_tum[f])))
            ort_delta[f].append(float(np.mean(d_tum[f])))
        print(f"  {os.path.basename(md)} bitti")

    print("\n" + "=" * 100)
    print("DELTA COZME vs MUTLAK COZME — eslestirilmis istatistik")
    print("=" * 100)
    print(f"{'alan':<8}{'mutlak':>10}{'delta':>10}{'persist':>10}"
          f"{'p':>10}{'Cliff_d':>10}{'ayni_yon':>10}{'KARAR':>16}")
    print("-" * 100)
    sonuc = {}
    for f in SCALAR_TARGET_FIELDS:
        kars = per_seed[f]
        gecti, gerekce = meets_adoption_threshold(kars, require_n_seeds=len(args.model_dirs))
        a = float(np.mean(ort_mutlak[f]))
        b = float(np.mean(ort_delta[f]))
        p = float(np.mean(pers[f]))
        en_kotu_p = max(max(k.wilcoxon_p, k.permutation_p) for k in kars)
        ort_d = float(np.mean([k.cliffs_delta for k in kars]))
        n_ayni = sum(1 for k, mm, dd in zip(kars, ort_mutlak[f], ort_delta[f]) if dd < mm)
        print(f"{f:<8}{a:>10.4f}{b:>10.4f}{p:>10.4f}"
              f"{en_kotu_p:>10.4f}{ort_d:>10.3f}"
              f"{n_ayni:>7}/{len(kars)}"
              f"{('BENIMSENIR' if gecti else 'esigi gecmiyor'):>16}")
        sonuc[f] = {"mutlak": a, "delta": b, "persistence": p,
                    "en_kotu_p": en_kotu_p, "ort_cliffs_delta": ort_d,
                    "ayni_yon": n_ayni, "benimsenir": bool(gecti), "gerekce": gerekce}

    print("\nESIK: p<0.05 VE |Cliff's delta|>=0.33 VE 3/3 tohumda ayni yon")
    print("Cliff's delta NEGATIF = delta cozme daha az hata yapiyor (iyi).")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"data": args.data, "model_dirs": args.model_dirs,
                       "max_steps": args.max_steps, "sonuc": sonuc}, fh,
                      indent=2, ensure_ascii=False)
        print(f"\nkaydedildi: {args.out}")


if __name__ == "__main__":
    main()
