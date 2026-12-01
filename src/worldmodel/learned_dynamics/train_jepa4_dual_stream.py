"""
JEPA v5 (formerly called JEPA 4.0) -- Dual-Stream Encoder
================================================

A thin wrapper that runs the same training loop as
`train_jepa3_goal_joint.py` (goal-state / goal-conditioned predictor +
end-to-end / joint decoder training -- the best measured configuration as
of 2026-08-25) with `model.py::DualStreamEncoder` instead of a single
`Encoder` (see the pattern by which `train_jepa_transient.py` wraps
`train_jepa.py` -- the training loop stays in one place, it is not copied).

`DualStreamEncoder` passes the state vector (see state_repr.py) through
Two separate small MLPs -- the patient covariates (age/weight/baseline
values -- constant along the trajectory, 14 dimensions) and the
trajectory/dynamics part (LV pressure+volume curves + heart rate --
Changing from frame to frame under the effect of the drug, 200-201
dimensions) -- and then merges them; for the rationale see the
`model.py::DualStreamEncoder` docstring.

Whichever compared recipe (v3 old physics, v3+v2newphys, or jepa21/D-JEPA
v3_lag) one wants to match with flags such as
`--data`/`--alpha`/`--delta-embedding`, the compared run must be executed
with the same flags -- so that a single variable (the encoder architecture)
is isolated; this has always been the ablation culture of this project
(see the "clean ablation" design of StateAlphaGoalPredictor against
GoalConditionedPredictor).

Note -- name clash warning: this project previously ran a separate "v4"
experiment (`dynamics_jepa4_cov0.04_seed0` -- v3 + the VICReg covariance
term, see `JEPA_SYSTEM_REPORT.md` §10, `"v4_cov"` in
`scripts/real_patient_benchmark.py`), but that was never added to
Streamlit. To avoid confusion this model is labelled "v4_dual_stream" in
Streamlit and in model_config.json -- it is not the same thing as "v4_cov".
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from worldmodel.learned_dynamics.model import (
    DualStreamEncoder, DEFAULT_EMBEDDING_DIM, DEFAULT_HIDDEN_DIM, DEFAULT_PATIENT_HIDDEN_DIM,
)
from worldmodel.learned_dynamics.state_repr import PATIENT_COVARIATE_DIM
from worldmodel.learned_dynamics.train_jepa3_goal_joint import (
    train, DEFAULT_ALPHA, DEFAULT_EMBEDDING_L2_WEIGHT, DEFAULT_DECODER_LOSS_WEIGHT,
    DEFAULT_PATIENCE, DEFAULT_COVARIANCE_WEIGHT,
)


def main():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=str, default=os.path.join(root, "data", "transient_dataset_large"))
    parser.add_argument("--out-dir", type=str, default=os.path.join(root, "models", "dynamics_jepa4_dual_stream_seed0"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--embedding-dim", type=int, default=DEFAULT_EMBEDDING_DIM)
    parser.add_argument("--hidden-dim", type=int, default=DEFAULT_HIDDEN_DIM)
    parser.add_argument("--patient-hidden-dim", type=int, default=DEFAULT_PATIENT_HIDDEN_DIM,
                        help="hidden layer size of the patient-covariate stream -- deliberately "
                             "smaller than hidden-dim for a 14-dimensional input (default 32)")
    parser.add_argument("--momentum", type=float, default=0.99)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--embedding-l2-weight", type=float, default=DEFAULT_EMBEDDING_L2_WEIGHT)
    parser.add_argument("--decoder-loss-weight", type=float, default=DEFAULT_DECODER_LOSS_WEIGHT)
    parser.add_argument("--covariance-weight", type=float, default=DEFAULT_COVARIANCE_WEIGHT,
                        help="weight of the VICReg covariance term (0.0=off, same default as v3 -- "
                             "deliberately 0.0 so that it is not confused with v4_cov)")
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--delta-embedding", action="store_true",
                        help="for parity with D-JEPA/jepa21: make the working representation "
                             "z=enc(s_t)-enc(s_0) (forces --delta-decoder on). "
                             "see JEPA_SYSTEM_REPORT.md paragraph 18.21")
    parser.add_argument("--delta-decoder", action="store_true",
                        help="train the decoder on the change relative to baseline instead of the absolute value")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    encoder_kwargs = {
        "covariate_dim": PATIENT_COVARIATE_DIM,
        "patient_hidden_dim": args.patient_hidden_dim,
    }
    extra_config = {
        "jepa_version": "4.0-dual-stream",
        "dual_stream": True,
        "covariate_dim": PATIENT_COVARIATE_DIM,
        "patient_hidden_dim": args.patient_hidden_dim,
    }

    train(args.data, args.out_dir, args.epochs, args.batch_size, args.lr, args.embedding_dim,
          args.hidden_dim, args.momentum, args.alpha, args.embedding_l2_weight,
          args.decoder_loss_weight, seed=args.seed, patience=args.patience,
          covariance_weight=args.covariance_weight,
          delta_embedding=args.delta_embedding, delta_decoder=args.delta_decoder,
          encoder_cls=DualStreamEncoder, encoder_kwargs=encoder_kwargs, extra_config=extra_config)


if __name__ == "__main__":
    main()
