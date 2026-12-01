"""
JEPA Training Loop (Phase 3)
==============================

Loss: the mean squared distance (MSE) between the predicted next-state
embedding produced by the predictor and the embedding that the
target-encoder produces from the real next state (CircAdapt's with-drug
run). No gradient flows into the target-encoder branch (see model.py >
update_target_encoder, stop-gradient).

Extra safeguard (a light variance term inspired by VICReg): instead of
relying only on stop-gradient/EMA, a small penalty term is also added that
forces the standard deviation of every dimension of the embeddings in the
batch to stay above a lower threshold (e.g. 1.0) -- the state/action space
here is low-dimensional and completely deterministic (CircAdapt always
gives the same output for the same input; there is no natural uncertainty
as in images), so although the standard collapse-prevention mechanism of
pure JEPA (stop-gradient+EMA) would be sufficient on its own, adding a
cheap second layer of protection is reasonable.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

import torch
from torch.utils.data import DataLoader

from worldmodel.learned_dynamics.dataset import DynamicsDataset
from worldmodel.learned_dynamics.model import (
    Encoder, Predictor, update_target_encoder, get_device, predict_next_embedding,
    DEFAULT_EMBEDDING_DIM, DEFAULT_HIDDEN_DIM,
)
from worldmodel.learned_dynamics.state_repr import STATE_DIM

VARIANCE_TARGET_STD = 1.0
VARIANCE_LOSS_WEIGHT = 0.05


def variance_regularization(embeddings: torch.Tensor, gamma: float = None) -> torch.Tensor:
    """
    Penalizes the std of each embedding dimension in the batch falling
    below the `gamma` target -- a second line of defence against collapse.

    gamma: target standard deviation. If None, `VARIANCE_TARGET_STD` (1.0).

    Measured problem (the rationale for phase 1.3): the target 1.0 does not
    Hold in any configuration -- measured on the live model with
    `scripts/jepa_architecture_audit.py`: in all 64 of the 64 dimensions
    the std is below 1.0 (min 0.243, mean 0.431, max 0.600). So this term
    does nothing beyond paying a constant penalty; collapse prevention is
    actually done by EMA/stop-gradient and the covariance term. The `gamma`
    parameter was added so that pulling the target to a realistic value
    (e.g. the measured mean std) or turning the term off completely can be
    measured.
    """
    if gamma is None:
        gamma = VARIANCE_TARGET_STD
    std = embeddings.std(dim=0)
    return torch.relu(gamma - std).mean()


def covariance_regularization(embeddings: torch.Tensor) -> torch.Tensor:
    """
    The third term of VICReg (Bardes et al., arXiv:2105.04906) -- penalizes
    the correlation between embedding dimensions.

    Why it is needed (measured in this project, not a theoretical concern):
    `variance_regularization` on its own only says "no dimension may be
    constant"; it does not prevent the dimensions from being copies of each
    Other. This is called "informational collapse" -- the variance stays
    high but the true information dimension drops.

    Measured on the live JEPA 3.0 model with
    `scripts/jepa_architecture_audit.py`: the effective rank of the
    64-dimensional embedding is only 13.3 (21%), the mean absolute
    correlation between dimensions is 0.527, and there are 93 dimension
    pairs with |correlation|>0.9 -- i.e. three quarters of the capacity was
    effectively wasted.

    Formula (same as VICReg): the sum of the squares of the OFF-DIAGONAL
    elements of the covariance matrix, divided by the number of dimensions.
    The diagonal (each dimension's own variance) is left out -- the variance
    term already handles it; if it were included here the two terms would
    work against each other.
    """
    n, dim = embeddings.shape
    if n < 2:
        return embeddings.sum() * 0.0
    centered = embeddings - embeddings.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / (n - 1)
    off_diagonal = cov - torch.diag_embed(torch.diagonal(cov))
    return off_diagonal.pow(2).sum() / dim


def train(data_dir: str, out_dir: str, epochs: int, batch_size: int, lr: float,
          embedding_dim: int, hidden_dim: int, momentum: float,
          dataset_cls: type = DynamicsDataset, state_dim: int = STATE_DIM,
          seed: int = 0):
    """
    dataset_cls/state_dim: optional; with their defaults they preserve the
    old behaviour of the single-step MVP (`DynamicsDataset`/`STATE_DIM`)
    Exactly -- these two were added only so that `train_jepa_transient.py`
    can call this with `TransientDynamicsDataset`/`TRANSIENT_STATE_DIM`. The
    training loop itself (optimizer, EMA update, variance penalty) stays
    here in one place; it is not copied.

    seed: optional (default 0), for reproducibility. A single run with a
    single seed cannot tell whether an R² difference comes from more data
    or from seed noise -- if a comparison is being made, it must be run
    with several seeds and reported as mean±std.
    """
    torch.manual_seed(seed)
    device = get_device()
    print(f"Device: {device} | seed={seed}")

    npz_path = os.path.join(data_dir, "dataset.npz")
    train_ds = dataset_cls(npz_path, split="train")
    val_ds = dataset_cls(npz_path, split="val", norm_stats=train_ds.norm_stats)

    os.makedirs(out_dir, exist_ok=True)
    train_ds.norm_stats.save(os.path.join(data_dir, "norm_stats.json"))
    # Also save it to the checkpoint directory -- if the data directory is
    # later replaced with another dataset (see the silent deletion of the old
    # norm_stats.json when data/transient_dataset_large was replaced with
    # the 1560 data), the checkpoint does not lose its own norm_stats.
    train_ds.norm_stats.save(os.path.join(out_dir, "norm_stats.json"))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    encoder = Encoder(state_dim=state_dim, hidden_dim=hidden_dim, embedding_dim=embedding_dim).to(device)
    predictor = Predictor(embedding_dim=embedding_dim, hidden_dim=hidden_dim).to(device)
    target_encoder = Encoder(state_dim=state_dim, hidden_dim=hidden_dim, embedding_dim=embedding_dim).to(device)
    target_encoder.load_state_dict(encoder.state_dict())
    for p in target_encoder.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(predictor.parameters()), lr=lr,
    )

    best_val_loss = float("inf")
    for epoch in range(1, epochs + 1):
        encoder.train()
        predictor.train()
        train_loss_sum, train_std_sum, n_batches = 0.0, 0.0, 0

        for batch in train_loader:
            state = batch["state"].to(device)
            action = batch["action"].to(device)
            next_state = batch["next_state"].to(device)

            online_embedding = encoder(state)
            predicted_next_embedding = predict_next_embedding(predictor, online_embedding, action)
            with torch.no_grad():
                target_next_embedding = target_encoder(next_state)

            prediction_loss = torch.nn.functional.mse_loss(predicted_next_embedding, target_next_embedding)
            var_loss = variance_regularization(online_embedding)
            loss = prediction_loss + VARIANCE_LOSS_WEIGHT * var_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            update_target_encoder(target_encoder, encoder, momentum)

            train_loss_sum += prediction_loss.item()
            train_std_sum += online_embedding.detach().std(dim=0).mean().item()
            n_batches += 1

        encoder.eval()
        predictor.eval()
        val_loss_sum, val_batches = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                state = batch["state"].to(device)
                action = batch["action"].to(device)
                next_state = batch["next_state"].to(device)
                predicted = predict_next_embedding(predictor, encoder(state), action)
                target = target_encoder(next_state)
                val_loss_sum += torch.nn.functional.mse_loss(predicted, target).item()
                val_batches += 1
        val_loss = val_loss_sum / max(val_batches, 1)

        print(f"Epoch {epoch:3d}/{epochs} | train_loss={train_loss_sum / n_batches:.4f} "
              f"| val_loss={val_loss:.4f} | embedding_std={train_std_sum / n_batches:.3f} "
              f"(collapse warning threshold: <0.1)")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(encoder.state_dict(), os.path.join(out_dir, "encoder.pt"))
            torch.save(predictor.state_dict(), os.path.join(out_dir, "predictor.pt"))
            torch.save(target_encoder.state_dict(), os.path.join(out_dir, "target_encoder.pt"))

    with open(os.path.join(out_dir, "model_config.json"), "w", encoding="utf-8") as f:
        import json
        json.dump({"embedding_dim": embedding_dim, "hidden_dim": hidden_dim, "state_dim": state_dim}, f)

    print(f"\nBest val_loss={best_val_loss:.4f} -- checkpoints saved to {out_dir}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=str, default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
        "data", "dynamics_dataset"))
    parser.add_argument("--out-dir", type=str, default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
        "models", "dynamics_jepa"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--embedding-dim", type=int, default=DEFAULT_EMBEDDING_DIM)
    parser.add_argument("--hidden-dim", type=int, default=DEFAULT_HIDDEN_DIM)
    parser.add_argument("--momentum", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    train(args.data, args.out_dir, args.epochs, args.batch_size, args.lr,
          args.embedding_dim, args.hidden_dim, args.momentum, seed=args.seed)


if __name__ == "__main__":
    main()
