"""
Faz 10 -- DEVIR_RAPORU.md §6'nın "SIRADAKİ İŞ" maddesi: goal_net'e hasta
kovaryatlarını ver: goal_net([a_t, kovaryatlar]) -- 14 ek girdi boyutu.
Gerekçe (ölçülmüş, §2.5): deltanın hastaya bağlı payı ESV'de %56.6, EDV'de
%48.1, CO'da %26.9 -- model şu an bunu yapısal olarak yakalayamıyor
(goal_net SADECE action görüyor).

BU SCRIPT izole bir prototip -- model.py'ye HİÇ dokunmuyor (yeni sınıf bu
dosyada tanımlı), production kodunu etkilemiyor, sadece fikri ucuza
sınıyor (transient_dataset_large, hızlı). İşe yararsa model.py'ye
taşınabilir.

Kovaryatlar, TransientDynamicsDataset'in state tensöründen (offset 200:214
-- bkz. model.py::DualStreamEncoder._split ile AYNI ofset mantığı)
dilimlenerek elde ediliyor; Dataset sınıfına dokunmuyoruz.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from worldmodel.learned_dynamics.transient_dataset import TransientDynamicsDataset
from worldmodel.learned_dynamics.model import (
    Encoder, GoalConditionedPredictor, DecoderHead, update_target_encoder, _mlp,
    DEFAULT_EMBEDDING_DIM, DEFAULT_HIDDEN_DIM,
)
from worldmodel.learned_dynamics.train_jepa import (
    variance_regularization, VARIANCE_LOSS_WEIGHT, covariance_regularization,
)
from worldmodel.learned_dynamics.train_decoder import scalars_to_tensor
from worldmodel.learned_dynamics.state_repr import TRANSIENT_STATE_DIM, PATIENT_COVARIATE_DIM

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "transient_dataset_large")
COVARIATE_OFFSET = 200  # bkz. model.py::DualStreamEncoder._traj_block
ALPHA = 0.7
LR = 3e-4
EPOCHS = 30
COV_WEIGHT = 0.04


class CovariateGoalPredictor(nn.Module):
    """GoalConditionedPredictor'ın AYNISI, TEK fark: goal_net girdisi
    [action, covariates] (action_dim + covariate_dim), sadece [action] değil.
    alpha SABİT (GoalConditionedPredictor ile temiz ablasyon icin ayni)."""

    def __init__(self, embedding_dim, action_dim, covariate_dim, hidden_dim, fixed_alpha):
        super().__init__()
        self.goal_net = _mlp(action_dim + covariate_dim, hidden_dim, embedding_dim)
        self.fixed_alpha = fixed_alpha

    def forward(self, embedding, embedding_baseline, action, covariates):
        goal_embedding = embedding_baseline + self.goal_net(torch.cat([action, covariates], dim=-1))
        alpha = self.fixed_alpha
        return (1 - alpha) * embedding + alpha * goal_embedding, goal_embedding


def train_one(use_covariates: bool, seed: int, test_trajs, norm_stats_ref=None):
    torch.manual_seed(seed)
    device = torch.device("cpu")
    npz = os.path.join(DATA_DIR, "dataset.npz")
    train_ds = TransientDynamicsDataset(npz, split="train")
    val_ds = TransientDynamicsDataset(npz, split="val", norm_stats=train_ds.norm_stats)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    norm_stats = train_ds.norm_stats

    encoder = Encoder(state_dim=TRANSIENT_STATE_DIM, hidden_dim=DEFAULT_HIDDEN_DIM,
                       embedding_dim=DEFAULT_EMBEDDING_DIM).to(device)
    if use_covariates:
        goal_predictor = CovariateGoalPredictor(DEFAULT_EMBEDDING_DIM, 1, PATIENT_COVARIATE_DIM,
                                                 DEFAULT_HIDDEN_DIM, ALPHA).to(device)
    else:
        goal_predictor = GoalConditionedPredictor(embedding_dim=DEFAULT_EMBEDDING_DIM,
                                                   hidden_dim=DEFAULT_HIDDEN_DIM, fixed_alpha=ALPHA).to(device)
    decoder = DecoderHead(embedding_dim=DEFAULT_EMBEDDING_DIM, hidden_dim=DEFAULT_HIDDEN_DIM).to(device)
    target_encoder = Encoder(state_dim=TRANSIENT_STATE_DIM, hidden_dim=DEFAULT_HIDDEN_DIM,
                             embedding_dim=DEFAULT_EMBEDDING_DIM).to(device)
    target_encoder.load_state_dict(encoder.state_dict())
    for p in target_encoder.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(goal_predictor.parameters()) + list(decoder.parameters()), lr=LR)

    best_val, patience_ctr, best_state = float("inf"), 0, None
    for epoch in range(1, EPOCHS + 1):
        encoder.train(); goal_predictor.train(); decoder.train()
        for batch in train_loader:
            state = batch["state"].to(device)
            action = batch["action"].to(device)
            next_state = batch["next_state"].to(device)
            baseline_state = batch["baseline_state"].to(device)
            base_targets = scalars_to_tensor(batch["base_scalars"], norm_stats).to(device)
            drug_targets = scalars_to_tensor(batch["drug_scalars"], norm_stats).to(device)
            covariates = state[:, COVARIATE_OFFSET:COVARIATE_OFFSET + PATIENT_COVARIATE_DIM]

            online_embedding = encoder(state)
            with torch.no_grad():
                embedding_baseline = encoder(baseline_state)
            if use_covariates:
                predicted, _ = goal_predictor(online_embedding, embedding_baseline, action, covariates)
            else:
                predicted, _ = goal_predictor(online_embedding, embedding_baseline, action)
            with torch.no_grad():
                target_next = target_encoder(next_state)

            prediction_loss = torch.nn.functional.mse_loss(predicted, target_next)
            var_loss = variance_regularization(online_embedding)
            decoder_loss = (torch.nn.functional.mse_loss(decoder(online_embedding), base_targets) +
                            torch.nn.functional.mse_loss(decoder(predicted), drug_targets))
            loss = (prediction_loss + VARIANCE_LOSS_WEIGHT * var_loss + 0.5 * decoder_loss
                    + COV_WEIGHT * covariance_regularization(online_embedding))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            update_target_encoder(target_encoder, encoder, momentum=0.99)

        encoder.eval(); goal_predictor.eval(); decoder.eval()
        val_sum, n = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                state = batch["state"].to(device)
                action = batch["action"].to(device)
                next_state = batch["next_state"].to(device)
                baseline_state = batch["baseline_state"].to(device)
                covariates = state[:, COVARIATE_OFFSET:COVARIATE_OFFSET + PATIENT_COVARIATE_DIM]
                if use_covariates:
                    pred, _ = goal_predictor(encoder(state), encoder(baseline_state), action, covariates)
                else:
                    pred, _ = goal_predictor(encoder(state), encoder(baseline_state), action)
                target = target_encoder(next_state)
                val_sum += torch.nn.functional.mse_loss(pred, target).item()
                n += 1
        val_loss = val_sum / max(n, 1)
        if val_loss < best_val:
            best_val = val_loss
            patience_ctr = 0
            best_state = (
                {k: v.clone() for k, v in encoder.state_dict().items()},
                {k: v.clone() for k, v in goal_predictor.state_dict().items()},
                {k: v.clone() for k, v in decoder.state_dict().items()},
            )
        else:
            patience_ctr += 1
            if patience_ctr >= 10:
                break

    encoder.load_state_dict(best_state[0])
    goal_predictor.load_state_dict(best_state[1])
    decoder.load_state_dict(best_state[2])
    encoder.eval(); goal_predictor.eval(); decoder.eval()

    # rollout degerlendirme -- ESV/EDV/CO odakli (hastaya-bagli payi en yuksek alanlar)
    from worldmodel.learned_dynamics.state_repr import SCALAR_TARGET_FIELDS, build_state_vector
    sonuc = {f: [] for f in SCALAR_TARGET_FIELDS}
    with torch.no_grad():
        for fr in test_trajs:
            s0 = build_state_vector(fr[0]["traj_p"], fr[0]["traj_v"], fr[0]["patient_covariates"],
                                    current_hr=fr[0]["current_hr"])
            s0n = norm_stats.normalize_state(s0).astype(np.float32)
            e = encoder(torch.from_numpy(s0n).unsqueeze(0))
            e_base = e
            cov_t = torch.from_numpy(s0n[COVARIATE_OFFSET:COVARIATE_OFFSET + PATIENT_COVARIATE_DIM]).unsqueeze(0)
            taban_gercek = [fr[0]["scalars"][f] for f in SCALAR_TARGET_FIELDS]
            taban_cozum = decoder(e_base).numpy()[0]
            h = {f: [] for f in SCALAR_TARGET_FIELDS}
            for st in range(1, min(16, len(fr) - 1) + 1):
                a = norm_stats.normalize_action(np.array([[fr[st]["conc_mg_L"]]], dtype=np.float32)).astype(np.float32)
                a_t = torch.from_numpy(a)
                if use_covariates:
                    e, _ = goal_predictor(e, e_base, a_t, cov_t)
                else:
                    e, _ = goal_predictor(e, e_base, a_t)
                cikti = decoder(e).numpy()[0]
                for i, f in enumerate(SCALAR_TARGET_FIELDS):
                    tahmin = (taban_gercek[i] + float(norm_stats.denormalize_scalar(f, cikti[i]))
                             - float(norm_stats.denormalize_scalar(f, taban_cozum[i])))
                    h[f].append(abs(fr[st]["scalars"][f] - tahmin))
            for f in SCALAR_TARGET_FIELDS:
                sonuc[f].append(float(np.mean(h[f])))
    return {f: float(np.mean(v)) for f, v in sonuc.items()}, best_val


def main():
    from worldmodel.learned_dynamics.rollout_evaluate import _load_test_trajectories
    test_trajs = _load_test_trajectories(os.path.join(DATA_DIR, "dataset.npz"))
    print(f"test trajectory: {len(test_trajs)}\n")

    from worldmodel.learned_dynamics.state_repr import SCALAR_TARGET_FIELDS
    for seed in [0, 1, 2]:
        print(f"--- seed {seed} ---")
        base_mae, base_vl = train_one(False, seed, test_trajs)
        cov_mae, cov_vl = train_one(True, seed, test_trajs)
        print(f"  {'alan':6s} {'temel (goal_net: action)':28s} {'kovaryatli (goal_net: action+cov)':32s} fark")
        for f in SCALAR_TARGET_FIELDS:
            d = (base_mae[f] - cov_mae[f]) / base_mae[f] * 100
            print(f"  {f:6s} {base_mae[f]:28.4f} {cov_mae[f]:32.4f}  {d:+.1f}%")
        print()


if __name__ == "__main__":
    main()
