"""
JEPA v2 (formerly called JEPA 2.0) -- End-to-End (Joint) Training (2026-08-25)
=====================================================

The two separate phases of JEPA 1.0 (train_jepa.py + train_decoder.py) --
first training the Encoder+Predictor with the embedding-space MSE only and
Freezing them, then training the DecoderHead separately on top of this
frozen embedding -- carried a structural loss-function mismatch: the real
objective of the embedding space that JEPA found "good" (scalar accuracy
of EF/HR/EDV/ESV) was never fed back into JEPA's own training signal.

This module: trains Encoder+Predictor+Decoder with a single joint loss, at
The same time:

    loss = prediction_loss (embedding MSE, JEPA's original loss --
               the stop-gradient/EMA target_encoder against collapse is kept)
         + VARIANCE_LOSS_WEIGHT * var_loss (collapse prevention, unchanged)
         + DECODER_LOSS_WEIGHT * decoder_loss (MSE of the decoded scalars
               against the real EF/HR/EDV/ESV/CO -- for both the base and
               the next state, same as the dual use in train_decoder.py)

decoder_loss is computed on the embedding produced by the predictor --
i.e. the decoder gradient now flows back into encoder+predictor, shaping
JEPA not only by embedding consistency but also directly by scalar
accuracy.

Measured result (data/transient_dataset_large, 1560 trajectories, 3 seeds,
with scripts/joint_jepa_decoder_experiment.py + the decoder_loss_weight
sweep): DECODER_LOSS_WEIGHT=1.0 gave a stable gain in HR/EDV but increased
the error in ESV at long horizon (step 9+) (forcing the encoder too
aggressively towards scalar accuracy damages embedding
consistency/long-horizon stability). DECODER_LOSS_WEIGHT=0.5 fixed this
balance -- on all 3 seeds HR and EDV beat the persistence baseline
(predicting nothing and copying t=0) by a clear margin, the long-horizon
degradation of ESV disappeared, and EF also beats it on 2/3 seeds. That is
why DECODER_LOSS_WEIGHT=0.5 is the default.

CO is still weak (R² between -0.01 and 0.08 across seeds) -- this has
Nothing to do with the training recipe: the CO in
`data/transient_dataset_large/dataset.npz` has mean=5.094 std=0.004 L/min
across all 780 patients (because CircAdapt's PFC component calibrates
every patient to the same cardiac output target, independent of body size)
-- i.e. the real data is almost constant, and no training recipe can teach
a signal that is not there. This source problem was partly addressed with
the BSA-based q0 correction added to
`integrate_drug_with_circadapt.py::calibrate_circadapt_to_patient`
(between-patient diversity) but the data has not yet been regenerated with
this correction -- the data this module was trained on is still the old
(constant CO) data. See the project memory.

Architecture note: the predictor architecture is the delta-Predictor of
JEPA 1.0 (model.py :: Predictor, unbounded additive delta) -- not
goal-conditioned. This is a deliberate choice: the combination of
goal-conditioned + joint training was not tested in this session; it is a
separate experiment.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from torch.utils.data import DataLoader

from worldmodel.learned_dynamics.transient_dataset import TransientDynamicsDataset
from worldmodel.learned_dynamics.model import (
    Encoder, Predictor, DecoderHead, update_target_encoder, get_device, predict_next_embedding,
    DEFAULT_EMBEDDING_DIM, DEFAULT_HIDDEN_DIM,
)
from worldmodel.learned_dynamics.state_repr import TRANSIENT_STATE_DIM
from worldmodel.learned_dynamics.train_jepa import variance_regularization, VARIANCE_LOSS_WEIGHT
from worldmodel.learned_dynamics.train_decoder import scalars_to_tensor

DEFAULT_DECODER_LOSS_WEIGHT = 0.5


def train(data_dir: str, out_dir: str, epochs: int = 200, batch_size: int = 64, lr: float = 3e-4,
          embedding_dim: int = DEFAULT_EMBEDDING_DIM, hidden_dim: int = DEFAULT_HIDDEN_DIM,
          momentum: float = 0.99, decoder_loss_weight: float = DEFAULT_DECODER_LOSS_WEIGHT,
          seed: int = 0):
    torch.manual_seed(seed)
    device = get_device()
    print(f"[JEPA v2 joint] device={device} seed={seed} decoder_loss_weight={decoder_loss_weight}")

    npz_path = os.path.join(data_dir, "dataset.npz")
    train_ds = TransientDynamicsDataset(npz_path, split="train")
    val_ds = TransientDynamicsDataset(npz_path, split="val", norm_stats=train_ds.norm_stats)

    os.makedirs(out_dir, exist_ok=True)
    train_ds.norm_stats.save(os.path.join(out_dir, "norm_stats.json"))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    encoder = Encoder(state_dim=TRANSIENT_STATE_DIM, hidden_dim=hidden_dim, embedding_dim=embedding_dim).to(device)
    predictor = Predictor(embedding_dim=embedding_dim, hidden_dim=hidden_dim).to(device)
    decoder = DecoderHead(embedding_dim=embedding_dim, hidden_dim=hidden_dim).to(device)
    target_encoder = Encoder(state_dim=TRANSIENT_STATE_DIM, hidden_dim=hidden_dim, embedding_dim=embedding_dim).to(device)
    target_encoder.load_state_dict(encoder.state_dict())
    for p in target_encoder.parameters():
        p.requires_grad_(False)

    params = list(encoder.parameters()) + list(predictor.parameters()) + list(decoder.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)
    norm_stats = train_ds.norm_stats

    best_val_loss = float("inf")
    for epoch in range(1, epochs + 1):
        encoder.train(); predictor.train(); decoder.train()
        train_loss_sum, n_batches = 0.0, 0
        for batch in train_loader:
            state = batch["state"].to(device)
            action = batch["action"].to(device)
            next_state = batch["next_state"].to(device)
            base_targets = scalars_to_tensor(batch["base_scalars"], norm_stats).to(device)
            drug_targets = scalars_to_tensor(batch["drug_scalars"], norm_stats).to(device)

            online_embedding = encoder(state)
            predicted_next_embedding = predict_next_embedding(predictor, online_embedding, action)
            with torch.no_grad():
                target_next_embedding = target_encoder(next_state)

            prediction_loss = torch.nn.functional.mse_loss(predicted_next_embedding, target_next_embedding)
            var_loss = variance_regularization(online_embedding)

            decoded_base = decoder(online_embedding)
            decoded_next = decoder(predicted_next_embedding)
            decoder_loss = (torch.nn.functional.mse_loss(decoded_base, base_targets) +
                             torch.nn.functional.mse_loss(decoded_next, drug_targets))

            loss = prediction_loss + VARIANCE_LOSS_WEIGHT * var_loss + decoder_loss_weight * decoder_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            update_target_encoder(target_encoder, encoder, momentum)

            train_loss_sum += loss.item()
            n_batches += 1

        encoder.eval(); predictor.eval(); decoder.eval()
        val_loss_sum, val_batches = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                state = batch["state"].to(device)
                action = batch["action"].to(device)
                next_state = batch["next_state"].to(device)
                base_targets = scalars_to_tensor(batch["base_scalars"], norm_stats).to(device)
                drug_targets = scalars_to_tensor(batch["drug_scalars"], norm_stats).to(device)

                online_embedding = encoder(state)
                predicted_next_embedding = predict_next_embedding(predictor, online_embedding, action)
                target_next_embedding = target_encoder(next_state)
                prediction_loss = torch.nn.functional.mse_loss(predicted_next_embedding, target_next_embedding)
                decoded_base = decoder(online_embedding)
                decoded_next = decoder(predicted_next_embedding)
                decoder_loss = (torch.nn.functional.mse_loss(decoded_base, base_targets) +
                                 torch.nn.functional.mse_loss(decoded_next, drug_targets))
                val_loss_sum += (prediction_loss + decoder_loss_weight * decoder_loss).item()
                val_batches += 1
        val_loss = val_loss_sum / max(val_batches, 1)

        if epoch % 25 == 0 or epoch == epochs:
            print(f"Epoch {epoch:3d}/{epochs} | train_loss={train_loss_sum / n_batches:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(encoder.state_dict(), os.path.join(out_dir, "encoder.pt"))
            torch.save(predictor.state_dict(), os.path.join(out_dir, "predictor.pt"))
            torch.save(target_encoder.state_dict(), os.path.join(out_dir, "target_encoder.pt"))
            torch.save(decoder.state_dict(), os.path.join(out_dir, "decoder.pt"))

    with open(os.path.join(out_dir, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump({"embedding_dim": embedding_dim, "hidden_dim": hidden_dim, "state_dim": TRANSIENT_STATE_DIM,
                    "decoder_loss_weight": decoder_loss_weight, "jepa_version": "2.0-joint"}, f)
    print(f"Best val_loss={best_val_loss:.4f} -- checkpoints saved to {out_dir}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=str, default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
        "data", "transient_dataset_large"))
    parser.add_argument("--out-dir", type=str, default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
        "models", "dynamics_jepa2_joint_seed0"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--embedding-dim", type=int, default=DEFAULT_EMBEDDING_DIM)
    parser.add_argument("--hidden-dim", type=int, default=DEFAULT_HIDDEN_DIM)
    parser.add_argument("--momentum", type=float, default=0.99)
    parser.add_argument("--decoder-loss-weight", type=float, default=DEFAULT_DECODER_LOSS_WEIGHT)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    train(args.data, args.out_dir, args.epochs, args.batch_size, args.lr,
          args.embedding_dim, args.hidden_dim, args.momentum, args.decoder_loss_weight, seed=args.seed)


if __name__ == "__main__":
    main()
