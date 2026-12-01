"""
CLI entry point.

Usage:
    python app.py --patient hasta_a --drug beta_bloker --n 300
    python app.py --patient hasta_a --drug beta_bloker digoxin --n 300   # polypharmacy (N drugs)
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from worldmodel.patient import (
    load_patients, load_drugs, load_drug_interactions, load_drug_pk_interactions,
)
from worldmodel.simulation import (
    run_monte_carlo, run_polypharmacy_simulation, run_polypharmacy_simulation_loewe,
    build_interaction_matrix, build_pk_interaction_matrix, summarize,
)
from worldmodel.viz import plot_results


def main():
    parser = argparse.ArgumentParser(description="CardioTwin -- Mini Clinical World Model Simulator")
    parser.add_argument("--patient", default="hasta_a", help="Key in configs/patients.yaml")
    parser.add_argument("--drug", nargs="+", default=["beta_bloker"],
                         help="Key(s) in configs/drugs.yaml -- if more than one is given, polypharmacy (N drugs) mode is run")
    parser.add_argument("--n", type=int, default=300, help="Number of Monte Carlo trials")
    parser.add_argument("--hours", type=float, default=8.0, help="Follow-up duration (hours)")
    parser.add_argument("--interaction-model", choices=["additive", "loewe"], default="additive",
                         help="Polypharmacy (2+ drugs) combination method: 'additive' (default, the existing "
                              "additive model) or 'loewe' (Loewe additivity -- based on dose equivalence, "
                              "see worldmodel/pd.py > loewe_combined_effect). Has no effect with a single drug.")
    args = parser.parse_args()

    base = os.path.dirname(__file__)
    patients = load_patients(os.path.join(base, "configs", "patients.yaml"))
    drugs = load_drugs(os.path.join(base, "configs", "drugs.yaml"))

    patient = patients[args.patient]

    if len(args.drug) == 1:
        # Single drug -- the existing behaviour is preserved exactly (no regression).
        drug = drugs[args.drug[0]]

        print(f"Simulating: {patient.name} + {drug.display_name} ({args.n} trials)")
        result = run_monte_carlo(patient, drug, n_realizations=args.n, hours=args.hours)

        stats = summarize(result)
        print("\n--- Summary ---")
        for k, v in stats.items():
            print(f"{k}: {v:.2f}")

        out_path = os.path.join(base, "outputs", f"{args.patient}_{args.drug[0]}.png")
        plot_results(result, patient, drug, save_path=out_path)
    else:
        # Polypharmacy -- N drugs at the same time. No plot is produced
        # (plot_results expects a single Drug); instead we summarise each drug's
        # result alone and together on the console (see compare_polypharmacy.py).
        drug_list = [drugs[key] for key in args.drug]
        interactions = load_drug_interactions(os.path.join(base, "configs", "drug_interactions.yaml"))
        interaction_matrix = build_interaction_matrix(args.drug, interactions)

        # PK-level (clearance/AUC) drug-drug interaction -- separate from the
        # PD-level interaction_matrix, see pk.py > pk_interaction_adjusted_ke().
        pk_interactions = load_drug_pk_interactions(os.path.join(base, "configs", "drug_pk_interactions.yaml"))
        pk_interaction_matrix = build_pk_interaction_matrix(args.drug, pk_interactions)

        print(f"Simulating: {patient.name} + {' + '.join(d.display_name for d in drug_list)} ({args.n} trials)")

        for key, drug in zip(args.drug, drug_list):
            solo_stats = summarize(run_monte_carlo(patient, drug, n_realizations=args.n, hours=args.hours))
            print(f"  {drug.display_name} alone: mean lowest heart rate={solo_stats['mean_min_hr']:.1f} bpm, "
                  f"risk of bradycardia (abnormally slow heartbeat)={solo_stats['pct_bradycardia_risk']:.1f}%")

        combo_result = run_polypharmacy_simulation(
            patient, drug_list, n_realizations=args.n, hours=args.hours, interaction_matrix=interaction_matrix,
            drug_keys=args.drug, pk_interaction_matrix=pk_interaction_matrix,
        )
        combo_stats = summarize(combo_result)
        print(f"\n--- together (additive model) ---")
        for k, v in combo_stats.items():
            print(f"{k}: {v:.2f}")
        if interaction_matrix:
            print("(known pairwise interaction data -- configs/drug_interactions.yaml -- was taken into account)")
        if pk_interaction_matrix:
            for (perpetrator, victim), auc_ratio in pk_interaction_matrix.items():
                record = next(
                    r for r in pk_interactions
                    if r["perpetrator_drug"] == perpetrator and r["victim_drug"] == victim
                )
                print(
                    f"(PK-level interaction: {drugs[perpetrator].display_name} changes the clearance "
                    f"[the rate at which the drug is eliminated from the body] of {drugs[victim].display_name} "
                    f"by a factor of ~{auc_ratio}x -- source: {record['source']})"
                )

        if args.interaction_model == "loewe":
            # Loewe additivity is only meaningful if the emax of all drugs is in the
            # Same direction (all lower the heart rate or all raise it) --
            # otherwise loewe_combined_effect() raises ValueError.
            try:
                loewe_result = run_polypharmacy_simulation_loewe(
                    patient, drug_list, n_realizations=args.n, hours=args.hours,
                )
                loewe_stats = summarize(loewe_result)
                print(f"\n--- together (Loewe additivity -- based on dose equivalence) ---")
                for k, v in loewe_stats.items():
                    print(f"{k}: {v:.2f}")
                print(
                    "(The two models may differ -- if the drugs' Emax values [ceiling effect] are far "
                    "apart, plain addition can be misleading; see Tallarida's 'curved isobole' caveat.)"
                )
            except ValueError as e:
                print(f"\n--- Loewe additivity could not be calculated: {e} ---")


if __name__ == "__main__":
    main()
