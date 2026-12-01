"""
JEPA v3 (formerly called JEPA 3.0) -- Goal-Conditioned + End-to-End (Joint) Training
=========================================================================

This is the best measured configuration as of 2026-08-25. It combines two
Separate gains -- which had always been tried separately before:

  1. GOAL-CONDITIONED predictor (`model.py ::
     GoalConditionedPredictor`): the next embedding is found not by adding a
     free/unbounded delta but by approaching, with a weighted average, a
     "goal" defined relative to the patient's own pre-drug embedding:
         emb_{t+1} = (1-alpha)*emb_t + alpha*(emb_baseline + goal_net(action))
     Measured: this formulation generalizes much better to the REAL/named
     patients (configs/patients.yaml) that are under-represented in the
     training population -- the plain-delta architecture lost on heart rate
     in 5 of the 6 real patients.

  2. END-TO-END (joint) DECODER training (the gain of `train_jepa2_joint.py`):
     the decoder is trained not in a separate phase on top of a frozen
     encoder but at the same time as the encoder and predictor, with a
     single joint loss -- so the scalar accuracy (EF/HR/EDV/ESV) signal
     Flows back into the encoder.

Measured result:
  * Synthetic test set (26 trajectories, rollout_evaluate protocol):
    the first model to beat the persistence baseline (predicting nothing
    and copying t=0) in all 5 of the 5 fields and on all 3 of the 3 seeds.
    No previous variant achieved this.
  * Real-patient benchmark (6 patients x 3 drugs = 18 combinations,
    `scripts/real_patient_benchmark.py`), mean MAE:
        field  v1_hibrit   v2_joint   v3 (this model)
        EF     1.3347      1.4183     1.1192   <- best
        CO     0.0030      0.0036     0.0030   <- joint best
        HR     3.2325      3.9295     3.2550   <- practically equal to v1
        EDV    3.7193      3.0787     2.7942   <- best
        ESV    1.3001      1.0074     0.6410   <- best (2x difference)
    So the regression of v2 in heart rate disappears in this architecture,
    while the scalar-accuracy gain of v2 is kept -- the two gains really
    are orthogonal.

Known limit -- training diverges (accepted, harmless): the loss explodes
around epoch ~9-12 (train_loss > 1e6). Tried and did not work: gradient
clipping (max_norm=1.0 -> the divergence was merely postponed from epoch 9
to 12, same result) and a lower learning rate (lr=1e-4 -> it both diverged
And the results got markedly worse: EF 0.38->0.51). Because the model has
already converged in the first ~8 epochs and the `best_val_loss` checkpoint
is saved before the divergence, early stopping solves this completely in
practice -- the saved checkpoint is sound. The `_diverged` flag is reported
but does not count the run as failed.

About CO: when this module is trained with `data/transient_dataset_large`,
CO stays weak -- this is not a training-recipe problem; it comes from CO
being almost constant across all 780 patients in that data (mean 5.094,
std 0.004). The root cause was found and fixed (see the environment-variable
flags `integrate_drug_with_circadapt.APPLY_BSA_Q0_FIX` and
`transient_integration.DISABLE_PFC_DURING_DRUG`); in data generated with
those flags the between-patient std of CO increases 28-FOLD.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import torch
from torch.utils.data import DataLoader

from worldmodel.learned_dynamics.transient_dataset import TransientDynamicsDataset
from worldmodel.learned_dynamics.model import (
    Encoder, GoalConditionedPredictor, StateAlphaGoalPredictor, RecurrentGoalPredictor,
    DecoderHead, update_target_encoder, get_device,
    DEFAULT_EMBEDDING_DIM, DEFAULT_HIDDEN_DIM,
)
from worldmodel.learned_dynamics.state_repr import TRANSIENT_STATE_DIM
from worldmodel.learned_dynamics.train_jepa import (
    variance_regularization, VARIANCE_LOSS_WEIGHT, covariance_regularization,
)
from worldmodel.learned_dynamics.train_decoder import scalars_to_tensor

DEFAULT_ALPHA = 0.7                  # fixed mixing ratio (a learnable alpha leads to scale degeneracy)
DEFAULT_EMBEDDING_L2_WEIGHT = 1e-3   # Upper bound on the embedding magnitude (the variance penalty imposes only a lower bound)
DEFAULT_DECODER_LOSS_WEIGHT = 0.5    # winner of the 0.3/0.5/1.0/2.0 sweep
DIVERGENCE_THRESHOLD = 1e6

# Early stopping (patience). Measured: after the covariance term was added
# training no longer diverges and completes 200 epochs -- but the best val
# checkpoint is saved very early and the remaining epochs are wasted (14
# minutes per run). It stops if there is no improvement for `patience`
# epochs; the saved checkpoint is the best one anyway.
DEFAULT_PATIENCE = 30

# Covariance term (the third term of VICReg). Default 0.0 = off -- the
# existing behaviour and all golden-snapshot tests are preserved exactly.
# Why it was added as an option (30 August 2026): on the finely sampled
# data (`transient_dataset_v3_lag`, frame interval 150 s -> 10 s) training
# diverges at epoch 2-3 and the best checkpoint stays at epoch 1 -- i.e.
# in practice the model cannot be trained at all. It had been measured
# EARLIER that the covariance term removes the divergence problem on 3/3
# seeds (effective rank 13.3 -> 19.6, number of identical pairs 93 -> 0);
# at that time it was not made the default because it gave no accuracy
# gain. Here the rationale is different: not accuracy but TRAINABILITY.
DEFAULT_COVARIANCE_WEIGHT = 0.0

# C -- MULTI-STEP latent target. Default 1 = off (single step, the existing
# behaviour is preserved exactly).
#
# Rationale (measured, 30 August 2026): a model trained with a single-step
# target stays below persistence in a 240-step autoregressive rollout
# (EF 209%, CO 139%, EDV 395%, ESV 266%). The source of the error is not
# memory but accumulation: the rising/falling limb error ratio is 1.1x
# (2.0x in the direct model), i.e. the model does not use memory at all, it
# just drifts step by step. No pressure of the form "be right K steps later
# too" was applied to the latent anywhere.
#
# Precedent: V-JEPA 2-AC (Assran, Bardes et al., arXiv:2506.09985) uses a
# single-step teacher-forcing loss together with a multi-step rollout loss,
# in a single training, for its action-conditioned world model; the stated
# rationale is explicitly "to reduce the accumulation of error over time".
#
# Note: this is not the same thing as `finetune_rollout`, which was tried
# before and did not work. That one adjusted, after the fact, a model that
# had already settled into a single-step-optimal local minimum; this one
# embeds the multi-step target inside the optimization.
# D-JEPA -- difference EMBEDDING (delta embedding). Default off.
#
# Rationale (measured, 30 August 2026): the embedding-space SNR is 1.09-1.24
# in all four architecture configurations -- the predictor's error is almost
# as large as the whole signal it has to carry. Root cause: the drug-driven
# motion is only 2.4% of the dynamic range of the embedding (between-patient
# spread 9.748, within-trajectory change 0.2379). The encoder spends its
# capacity on patient identity.
#
# More importantly: the VICReg variance/covariance terms are applied to the
# Absolute embedding, i.e. when they say "let the std of every dimension be
# 1" they regularize the patient spread -- not the motion we want to learn.
#
# D-JEPA makes the working representation a difference:
#     z_t = enc(s_t) - enc(s_0)
# Thus z_0 = 0, patient identity drops out of the dynamics, and the
# regularizers regularize the motion directly. The predictor stays the same:
# when zero is supplied instead of embedding_baseline we obtain
#     z_{t+1} = (1-alpha) z_t + alpha * goal_net(a_t)
# i.e. the existing GoalConditionedPredictor works unchanged.
#
# Why there is hope: it was measured why after-the-fact delta decoding
# (dec(emb_t) - dec(emb_0)) works so well -- the difference of two forward
# passes cancels both the patient offset and the correlated errors (an
# implicit "twin network"). D-JEPA turns this structure from implicit into
# something trainable.
#
# When delta_embedding=True, delta_decoder is turned on mandatorily
# (decoding an absolute value from z is meaningless).
DEFAULT_DELTA_EMBEDDING = False

# CHECKPOINT selection criterion -- default 1 = the old behaviour
# (single-step val_loss).
#
# Measured design flaw (31 August 2026): val_loss is inversely correlated
# with 240-step rollout accuracy. Lowering the learning rate from 1e-5 to
# 1e-6 improved val_loss 5.6-FOLD (0.0028 -> 0.0005) but the rollout got
# worse in all five of the five fields (ef 36%->41%, hr 10%->16%,
# edv 87%->106%).
#
# Reason: val_loss measures the SINGLE-STEP loss. Being better at a single
# step can bring being worse at a long horizon. Because the trainer selects
# the best checkpoint by val_loss, early stopping may be actively selecting
# worse models.
#
# When val_rollout_k > 1 the selection criterion is computed by rolling out
# K steps on the validation set -- much closer to the real usage regime.
# No gradient, measurement only.
DEFAULT_VAL_ROLLOUT_K = 1

DEFAULT_ROLLOUT_K = 1
DEFAULT_ROLLOUT_WEIGHT = 1.0


def train(data_dir: str, out_dir: str, epochs: int = 200, batch_size: int = 64, lr: float = 3e-4,
          embedding_dim: int = DEFAULT_EMBEDDING_DIM, hidden_dim: int = DEFAULT_HIDDEN_DIM,
          momentum: float = 0.99, alpha: float = DEFAULT_ALPHA,
          embedding_l2_weight: float = DEFAULT_EMBEDDING_L2_WEIGHT,
          decoder_loss_weight: float = DEFAULT_DECODER_LOSS_WEIGHT, seed: int = 0,
          patience: int = DEFAULT_PATIENCE,
          covariance_weight: float = DEFAULT_COVARIANCE_WEIGHT,
          state_alpha: bool = False,
          rollout_k: int = DEFAULT_ROLLOUT_K,
          rollout_weight: float = DEFAULT_ROLLOUT_WEIGHT,
          recurrent: bool = False,
          delta_decoder: bool = False,
          delta_embedding: bool = DEFAULT_DELTA_EMBEDDING,
          val_rollout_k: int = DEFAULT_VAL_ROLLOUT_K,
          encoder_cls: type = Encoder,
          encoder_kwargs: dict | None = None,
          extra_config: dict | None = None):
    """
    encoder_cls/encoder_kwargs: the v4 (dual-stream) extension -- their
    Defaults (Encoder, None) preserve the old behaviour exactly (no caller
    other than train_jepa4_dual_stream.py passes them). `encoder_cls` can be
    Any class that takes `state_dim`/`hidden_dim`/`embedding_dim` (see
    model.py::DualStreamEncoder) -- these three are added to `enc_kwargs`
    automatically anyway; `encoder_kwargs` is only for extra/override fields
    (e.g. `covariate_dim`, `patient_hidden_dim`).

    extra_config: extra fields to be merged into model_config.json --
    e.g. `{"jepa_version": "4.0-dual-stream", "dual_stream": True}`. If
    `None`, the old schema is written unchanged.
    """
    if delta_embedding and not delta_decoder:
        # Decoding an absolute value from z is meaningless -- because z_0 = 0
        # the decoder has no way of knowing the patient identity.
        delta_decoder = True
    torch.manual_seed(seed)
    device = get_device()
    print(f"[JEPA v3 goal+joint] device={device} seed={seed} alpha={alpha} "
          f"l2={embedding_l2_weight} decoder_w={decoder_loss_weight} "
          f"cov={covariance_weight} state_alpha={state_alpha} "
          f"rollout_k={rollout_k} recurrent={recurrent} "
          f"delta_decoder={delta_decoder} delta_embedding={delta_embedding} "
          f"val_rollout_k={val_rollout_k}")

    npz_path = os.path.join(data_dir, "dataset.npz")
    # The dataset is built with the LARGER of the K values needed for training and validation.
    veri_k = max(rollout_k, val_rollout_k)
    train_ds = TransientDynamicsDataset(npz_path, split="train", rollout_k=veri_k)
    val_ds = TransientDynamicsDataset(npz_path, split="val", norm_stats=train_ds.norm_stats,
                                      rollout_k=veri_k)

    os.makedirs(out_dir, exist_ok=True)
    train_ds.norm_stats.save(os.path.join(out_dir, "norm_stats.json"))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    enc_kwargs = dict(state_dim=TRANSIENT_STATE_DIM, hidden_dim=hidden_dim, embedding_dim=embedding_dim)
    if encoder_kwargs:
        enc_kwargs.update(encoder_kwargs)
    encoder = encoder_cls(**enc_kwargs).to(device)
    # C0: if state_alpha=True the relaxation rate is learned as a function
    # of state/action; the alpha value is used as the starting point, so
    # that at the start the fixed-alpha behaviour is mimicked exactly.
    if recurrent:
        # B': a recurrent state decoupled from the observation. Because it
        # is meaningless with rollout_k=1, an explicit warning is given.
        if rollout_k <= 1:
            print("  Warning: recurrent=True but rollout_k=1 -- the hidden state is reset"
                  " for every pair and has no past to carry. Use rollout_k>1.")
        goal_predictor = RecurrentGoalPredictor(embedding_dim=embedding_dim, hidden_dim=hidden_dim,
                                                alpha_init=alpha).to(device)
    elif state_alpha:
        goal_predictor = StateAlphaGoalPredictor(embedding_dim=embedding_dim, hidden_dim=hidden_dim,
                                                 alpha_init=alpha).to(device)
    else:
        goal_predictor = GoalConditionedPredictor(embedding_dim=embedding_dim, hidden_dim=hidden_dim,
                                                   fixed_alpha=alpha).to(device)
    decoder = DecoderHead(embedding_dim=embedding_dim, hidden_dim=hidden_dim).to(device)
    target_encoder = encoder_cls(**enc_kwargs).to(device)
    target_encoder.load_state_dict(encoder.state_dict())
    for p in target_encoder.parameters():
        p.requires_grad_(False)

    params = list(encoder.parameters()) + list(goal_predictor.parameters()) + list(decoder.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)
    norm_stats = train_ds.norm_stats

    best_val_loss = float("inf")
    diverged = False
    best_epoch, epochs_without_improvement = 0, 0
    for epoch in range(1, epochs + 1):
        encoder.train(); goal_predictor.train(); decoder.train()
        train_loss_sum, n_batches = 0.0, 0
        for batch in train_loader:
            state = batch["state"].to(device)
            action = batch["action"].to(device)
            next_state = batch["next_state"].to(device)
            baseline_state = batch["baseline_state"].to(device)
            base_targets = scalars_to_tensor(batch["base_scalars"], norm_stats).to(device)
            drug_targets = scalars_to_tensor(batch["drug_scalars"], norm_stats).to(device)
            if delta_decoder:
                # Taking the difference in normalized space is valid: because
                # the z-score is linear, (x-mu)/sd - (b-mu)/sd = (x-b)/sd.
                taban0 = scalars_to_tensor(batch["baseline_scalars"], norm_stats).to(device)
                base_targets = base_targets - taban0
                drug_targets = drug_targets - taban0

            if delta_embedding:
                # Twin network: both passes carry gradient -- symmetry is
                # essential for the cancellation to be learnable (see DEFAULT_DELTA_EMBEDDING).
                online_embedding = encoder(state) - encoder(baseline_state)
                embedding_baseline = torch.zeros_like(online_embedding)
            else:
                online_embedding = encoder(state)
                with torch.no_grad():
                    embedding_baseline = encoder(baseline_state)
            if recurrent:
                gizli = goal_predictor.initial_hidden(online_embedding.shape[0], device)
                predicted_next_embedding, _, gizli_sonraki = goal_predictor(
                    online_embedding, embedding_baseline, action, gizli)
            else:
                gizli_sonraki = None
                predicted_next_embedding, _ = goal_predictor(online_embedding, embedding_baseline, action)
            with torch.no_grad():
                if delta_embedding:
                    target_next_embedding = (target_encoder(next_state)
                                             - target_encoder(baseline_state))
                else:
                    target_next_embedding = target_encoder(next_state)

            prediction_loss = torch.nn.functional.mse_loss(predicted_next_embedding, target_next_embedding)
            var_loss = variance_regularization(online_embedding)
            decoder_loss = (torch.nn.functional.mse_loss(decoder(online_embedding), base_targets) +
                             torch.nn.functional.mse_loss(decoder(predicted_next_embedding), drug_targets))

            loss = (prediction_loss
                    + VARIANCE_LOSS_WEIGHT * var_loss
                    + embedding_l2_weight * online_embedding.pow(2).mean()
                    + decoder_loss_weight * decoder_loss)
            # The covariance term is added only when explicitly requested --
            # at 0.0 it is not even computed; the old behaviour is preserved exactly.
            if covariance_weight > 0.0:
                loss = loss + covariance_weight * covariance_regularization(online_embedding)

            # --- C: multi-step latent rollout loss. The gradient flows
            # Across the steps (intermediate steps are not detached) -- this
            # is the only way to penalize accumulation.
            if rollout_k > 1:
                gelecek_a = batch["future_action"].to(device)        # (B, K, 1)
                gelecek_s = batch["future_next_state"].to(device)    # (B, K, D)
                gelecek_m = batch["future_mask"].to(device)          # (B, K)
                e_k = online_embedding
                # B': the hidden state is carried across the rollout -- this
                # is the only way to carry the past.
                h_k = (goal_predictor.initial_hidden(e_k.shape[0], device)
                       if recurrent else None)
                pay, payda = 0.0, 0.0
                for k in range(rollout_k):
                    if recurrent:
                        e_k, _, h_k = goal_predictor(e_k, embedding_baseline,
                                                     gelecek_a[:, k], h_k)
                    else:
                        e_k, _ = goal_predictor(e_k, embedding_baseline, gelecek_a[:, k])
                    with torch.no_grad():
                        hedef_k = target_encoder(gelecek_s[:, k])
                        if delta_embedding:
                            hedef_k = hedef_k - target_encoder(baseline_state)
                    m = gelecek_m[:, k].unsqueeze(-1)               # (B, 1)
                    pay = pay + (((e_k - hedef_k) ** 2) * m).sum()
                    payda = payda + m.sum() * e_k.shape[-1]
                loss = loss + rollout_weight * (pay / payda.clamp(min=1.0))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            update_target_encoder(target_encoder, encoder, momentum)

            train_loss_sum += loss.item()
            n_batches += 1

        train_avg = train_loss_sum / n_batches
        if not np.isfinite(train_avg) or train_avg > DIVERGENCE_THRESHOLD:
            # Expected behaviour -- see "KNOWN LIMIT" in the module docstring.
            # The best checkpoint was saved before the divergence and is usable.
            diverged = True
            print(f"  epoch {epoch}: diverged (train_loss={train_avg:.3e}) -- stopping early; "
                  f"the saved best checkpoint (val_loss={best_val_loss:.4f}) is valid.")
            break

        encoder.eval(); goal_predictor.eval(); decoder.eval()
        val_loss_sum, val_batches = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                state = batch["state"].to(device)
                action = batch["action"].to(device)
                next_state = batch["next_state"].to(device)
                baseline_state = batch["baseline_state"].to(device)
                base_targets = scalars_to_tensor(batch["base_scalars"], norm_stats).to(device)
                drug_targets = scalars_to_tensor(batch["drug_scalars"], norm_stats).to(device)
                if delta_decoder:
                    taban0 = scalars_to_tensor(batch["baseline_scalars"], norm_stats).to(device)
                    base_targets = base_targets - taban0
                    drug_targets = drug_targets - taban0

                if delta_embedding:
                    online_embedding = encoder(state) - encoder(baseline_state)
                    embedding_baseline = torch.zeros_like(online_embedding)
                else:
                    online_embedding = encoder(state)
                    embedding_baseline = encoder(baseline_state)
                if recurrent:
                    predicted_next_embedding, _, _ = goal_predictor(
                        online_embedding, embedding_baseline, action,
                        goal_predictor.initial_hidden(online_embedding.shape[0], device))
                else:
                    predicted_next_embedding, _ = goal_predictor(online_embedding, embedding_baseline, action)
                _hedef = target_encoder(next_state)
                if delta_embedding:
                    _hedef = _hedef - target_encoder(baseline_state)
                prediction_loss = torch.nn.functional.mse_loss(predicted_next_embedding, _hedef)
                decoder_loss = (torch.nn.functional.mse_loss(decoder(online_embedding), base_targets) +
                                 torch.nn.functional.mse_loss(decoder(predicted_next_embedding), drug_targets))
                if val_rollout_k > 1:
                    # Selection criterion: roll out K steps on the validation
                    # set and measure the masked error to the target embeddings. No gradient.
                    g_a = batch["future_action"].to(device)
                    g_s = batch["future_next_state"].to(device)
                    g_m = batch["future_mask"].to(device)
                    e_k = online_embedding
                    h_k = (goal_predictor.initial_hidden(e_k.shape[0], device)
                           if recurrent else None)
                    pay_v, payda_v = 0.0, 0.0
                    for k in range(val_rollout_k):
                        if recurrent:
                            e_k, _, h_k = goal_predictor(e_k, embedding_baseline, g_a[:, k], h_k)
                        else:
                            e_k, _ = goal_predictor(e_k, embedding_baseline, g_a[:, k])
                        hk = target_encoder(g_s[:, k])
                        if delta_embedding:
                            hk = hk - target_encoder(baseline_state)
                        m = g_m[:, k].unsqueeze(-1)
                        pay_v = pay_v + (((e_k - hk) ** 2) * m).sum()
                        payda_v = payda_v + m.sum() * e_k.shape[-1]
                    val_loss_sum += float(pay_v / payda_v.clamp(min=1.0))
                else:
                    val_loss_sum += (prediction_loss + decoder_loss_weight * decoder_loss).item()
                val_batches += 1
        val_loss = val_loss_sum / max(val_batches, 1)

        if epoch % 25 == 0 or epoch == epochs:
            print(f"  epoch {epoch:3d}/{epochs} | train_loss={train_avg:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch, epochs_without_improvement = epoch, 0
            torch.save(encoder.state_dict(), os.path.join(out_dir, "encoder.pt"))
            torch.save(goal_predictor.state_dict(), os.path.join(out_dir, "goal_predictor.pt"))
            torch.save(target_encoder.state_dict(), os.path.join(out_dir, "target_encoder.pt"))
            torch.save(decoder.state_dict(), os.path.join(out_dir, "decoder.pt"))
        else:
            epochs_without_improvement += 1
            if patience and epochs_without_improvement >= patience:
                print(f"  epoch {epoch}: no improvement for {patience} epochs, stopped early "
                      f"(best: epoch {best_epoch}, val_loss={best_val_loss:.4f}).")
                break

    config = {"embedding_dim": embedding_dim, "hidden_dim": hidden_dim, "state_dim": TRANSIENT_STATE_DIM,
              "fixed_alpha": alpha, "decoder_loss_weight": decoder_loss_weight,
              "embedding_l2_weight": embedding_l2_weight, "diverged_early": diverged,
              "state_alpha": state_alpha, "recurrent": recurrent,
              "delta_decoder": delta_decoder,
              "delta_embedding": delta_embedding,
              "val_rollout_k": val_rollout_k,
              "rollout_k": rollout_k,
              "rollout_weight": rollout_weight,
              "jepa_version": "3.0-goal-joint"}
    if extra_config:
        config.update(extra_config)
    with open(os.path.join(out_dir, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f)
    print(f"Best val_loss={best_val_loss:.4f} (epoch {best_epoch}) -- checkpoints saved to {out_dir}.")
    return best_val_loss, diverged


def main():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=str, default=os.path.join(root, "data", "transient_dataset_large"))
    parser.add_argument("--out-dir", type=str, default=os.path.join(root, "models", "dynamics_jepa3_goal_joint_seed0"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--embedding-dim", type=int, default=DEFAULT_EMBEDDING_DIM)
    parser.add_argument("--hidden-dim", type=int, default=DEFAULT_HIDDEN_DIM)
    parser.add_argument("--momentum", type=float, default=0.99)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--embedding-l2-weight", type=float, default=DEFAULT_EMBEDDING_L2_WEIGHT)
    parser.add_argument("--decoder-loss-weight", type=float, default=DEFAULT_DECODER_LOSS_WEIGHT)
    parser.add_argument("--val-rollout-k", type=int, default=DEFAULT_VAL_ROLLOUT_K,
                        help="checkpoint selection criterion: how many steps to roll out in validation "
                             "(1=old behaviour, single-step val_loss)")
    parser.add_argument("--delta-embedding", action="store_true",
                        help="D-JEPA: make the working representation z=enc(s_t)-enc(s_0) "
                             "(removes patient identity from the dynamics; forces "
                             "--delta-decoder on)")
    parser.add_argument("--delta-decoder", action="store_true",
                        help="train the decoder on the change relative to baseline instead of the "
                             "absolute value (measured root cause: a constant per-patient offset)")
    parser.add_argument("--recurrent", action="store_true",
                        help="B': a recurrent hidden state decoupled from the observation (minGRU). "
                             "Must be used with rollout_k>1.")
    parser.add_argument("--rollout-k", type=int, default=DEFAULT_ROLLOUT_K,
                        help="C: how many steps to roll forward in latent space and match to the target "
                             "(1=off, existing behaviour)")
    parser.add_argument("--rollout-weight", type=float, default=DEFAULT_ROLLOUT_WEIGHT,
                        help="weight of the multi-step loss")
    parser.add_argument("--state-alpha", action="store_true",
                        help="C0: learn the relaxation rate alpha as a function of state/action "
                             "(--alpha becomes the initial value)")
    parser.add_argument("--covariance-weight", type=float, default=DEFAULT_COVARIANCE_WEIGHT,
                        help="weight of the VICReg covariance term (0.0=off, existing behaviour)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    train(args.data, args.out_dir, args.epochs, args.batch_size, args.lr, args.embedding_dim,
          args.hidden_dim, args.momentum, args.alpha, args.embedding_l2_weight,
          args.decoder_loss_weight, seed=args.seed,
          covariance_weight=args.covariance_weight, state_alpha=args.state_alpha,
          rollout_k=args.rollout_k, rollout_weight=args.rollout_weight,
          recurrent=args.recurrent, delta_decoder=args.delta_decoder,
          delta_embedding=args.delta_embedding, val_rollout_k=args.val_rollout_k)


if __name__ == "__main__":
    main()
