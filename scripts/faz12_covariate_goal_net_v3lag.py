"""
Faz 12 -- Faz 10/11'in ("goal_net'e hasta kovaryatlarını ver") GERÇEK hedef
rejiminde (data/transient_dataset_v3_lag, fark-gömülü/delta-embedding temsil,
alpha=0.221, lr=1e-5, kovaryans=0.04 -- JEPA v4/jepa21 ile AYNI tarif) testi.

Faz 10/11, transient_dataset_large (hızlı/eski fizik, MUTLAK gömülü) üzerinde
büyük ve tutarlı kazançlar bulmuştu (EF/EDV/ESV +30-50%). Faz 12'nin sorusu:
bu, GERÇEK üretim rejiminde de geçerli mi?

Karşılaştırılan:
  A) TEK-akışlı Encoder + GoalConditionedPredictor + delta-embedding
     (= models/dynamics_jepa3_v3lag_delta_seed{0,1,2} -- ZATEN eğitilmiş,
     TEKRAR eğitilmiyor, sadece faz4_jepa_rollout_eval.py sonucundan alınıyor)
  B) TEK-akışlı Encoder + CovariateGoalPredictor + delta-embedding (YENİ)

delta-embedding'de goal_embedding = 0 + goal_net([a_t, kovaryatlar]) (çapa
sıfır) -- CovariateGoalPredictor DEĞİŞTİRİLMEDEN kullanılabiliyor, sadece
embedding_baseline=0 veriliyor (bkz. train_jepa3_goal_joint.py'nin
delta_embedding dalı ile AYNI mantık).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from torch.utils.data import DataLoader

from worldmodel.learned_dynamics.transient_dataset import TransientDynamicsDataset
from worldmodel.learned_dynamics.model import (
    Encoder, DecoderHead, update_target_encoder,
    DEFAULT_EMBEDDING_DIM, DEFAULT_HIDDEN_DIM,
)
from worldmodel.learned_dynamics.train_jepa import (
    variance_regularization, VARIANCE_LOSS_WEIGHT, covariance_regularization,
)
from worldmodel.learned_dynamics.train_decoder import scalars_to_tensor
from worldmodel.learned_dynamics.state_repr import (
    TRANSIENT_STATE_DIM, PATIENT_COVARIATE_DIM, SCALAR_TARGET_FIELDS, build_state_vector,
)
from worldmodel.learned_dynamics.rollout_evaluate import _load_test_trajectories
from faz10_covariate_goal_net import CovariateGoalPredictor

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "transient_dataset_v3_lag")
COVARIATE_OFFSET = 200
ALPHA = 0.221
LR = 1e-5
EPOCHS = 60
COV_WEIGHT = 0.04
PATIENCE = 20
SEEDS = [0, 1, 2]

# A) v3-temel-cizgi -- 3 Eylul'de OLCULDU (faz4_jepa_rollout_eval.py, delta-cozme,
# 156 test trajectory, 240 adim) -- tekrar egitilmiyor.
BASELINE_A = {"ef": 0.0460, "co": 0.0143, "hr": 0.0607, "edv": 0.1167, "esv": 0.1166}


def train_one(seed, test_trajs, out_dir):
    torch.manual_seed(seed)
    device = torch.device("cpu")
    npz = os.path.join(DATA_DIR, "dataset.npz")
    train_ds = TransientDynamicsDataset(npz, split="train")
    val_ds = TransientDynamicsDataset(npz, split="val", norm_stats=train_ds.norm_stats)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    norm_stats = train_ds.norm_stats
    os.makedirs(out_dir, exist_ok=True)
    norm_stats.save(os.path.join(out_dir, "norm_stats.json"))

    encoder = Encoder(state_dim=TRANSIENT_STATE_DIM, hidden_dim=DEFAULT_HIDDEN_DIM,
                       embedding_dim=DEFAULT_EMBEDDING_DIM).to(device)
    goal_predictor = CovariateGoalPredictor(DEFAULT_EMBEDDING_DIM, 1, PATIENT_COVARIATE_DIM,
                                             DEFAULT_HIDDEN_DIM, ALPHA).to(device)
    decoder = DecoderHead(embedding_dim=DEFAULT_EMBEDDING_DIM, hidden_dim=DEFAULT_HIDDEN_DIM).to(device)
    target_encoder = Encoder(state_dim=TRANSIENT_STATE_DIM, hidden_dim=DEFAULT_HIDDEN_DIM,
                             embedding_dim=DEFAULT_EMBEDDING_DIM).to(device)
    target_encoder.load_state_dict(encoder.state_dict())
    for p in target_encoder.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(goal_predictor.parameters()) + list(decoder.parameters()), lr=LR)

    best_val, patience_ctr = float("inf"), 0
    diverged = False
    for epoch in range(1, EPOCHS + 1):
        encoder.train(); goal_predictor.train(); decoder.train()
        train_loss_sum, n_batches = 0.0, 0
        for batch in train_loader:
            state = batch["state"].to(device)
            action = batch["action"].to(device)
            next_state = batch["next_state"].to(device)
            baseline_state = batch["baseline_state"].to(device)
            base_targets = scalars_to_tensor(batch["base_scalars"], norm_stats).to(device)
            drug_targets = scalars_to_tensor(batch["drug_scalars"], norm_stats).to(device)
            baseline_scalars = scalars_to_tensor(batch["baseline_scalars"], norm_stats).to(device)
            base_targets = base_targets - baseline_scalars
            drug_targets = drug_targets - baseline_scalars
            covariates = state[:, COVARIATE_OFFSET:COVARIATE_OFFSET + PATIENT_COVARIATE_DIM]

            # D-JEPA: fark gomulusu, IKI gecis de gradyan tasir (ikiz ag).
            online_embedding = encoder(state) - encoder(baseline_state)
            embedding_baseline = torch.zeros_like(online_embedding)
            predicted, _ = goal_predictor(online_embedding, embedding_baseline, action, covariates)
            with torch.no_grad():
                target_next = target_encoder(next_state) - target_encoder(baseline_state)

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
            train_loss_sum += loss.item()
            n_batches += 1

        train_avg = train_loss_sum / max(n_batches, 1)
        if not np.isfinite(train_avg) or train_avg > 1e6:
            diverged = True
            print(f"    seed {seed}: epoch {epoch} ıraksadı, durduruluyor (en iyi val_loss={best_val:.4f})")
            break

        encoder.eval(); goal_predictor.eval(); decoder.eval()
        val_sum, n = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                state = batch["state"].to(device)
                action = batch["action"].to(device)
                next_state = batch["next_state"].to(device)
                baseline_state = batch["baseline_state"].to(device)
                covariates = state[:, COVARIATE_OFFSET:COVARIATE_OFFSET + PATIENT_COVARIATE_DIM]
                emb = encoder(state) - encoder(baseline_state)
                emb_base = torch.zeros_like(emb)
                pred, _ = goal_predictor(emb, emb_base, action, covariates)
                target = target_encoder(next_state) - target_encoder(baseline_state)
                val_sum += torch.nn.functional.mse_loss(pred, target).item()
                n += 1
        val_loss = val_sum / max(n, 1)
        if val_loss < best_val:
            best_val = val_loss
            patience_ctr = 0
            torch.save(encoder.state_dict(), os.path.join(out_dir, "encoder.pt"))
            torch.save(goal_predictor.state_dict(), os.path.join(out_dir, "goal_predictor.pt"))
            torch.save(decoder.state_dict(), os.path.join(out_dir, "decoder.pt"))
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                break

    with open(os.path.join(out_dir, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump({"embedding_dim": DEFAULT_EMBEDDING_DIM, "hidden_dim": DEFAULT_HIDDEN_DIM,
                   "state_dim": TRANSIENT_STATE_DIM, "fixed_alpha": ALPHA,
                   "delta_embedding": True, "delta_decoder": True,
                   "covariate_goal_net": True, "diverged_early": diverged}, f)
    print(f"  seed {seed}: en iyi val_loss={best_val:.4f}, diverged={diverged}")

    # rollout degerlendirme (elde eğitilmiş agirliklarla, EN IYI checkpoint diskten YENIDEN yuklenerek)
    encoder2 = Encoder(state_dim=TRANSIENT_STATE_DIM, hidden_dim=DEFAULT_HIDDEN_DIM,
                       embedding_dim=DEFAULT_EMBEDDING_DIM).to(device)
    goal_predictor2 = CovariateGoalPredictor(DEFAULT_EMBEDDING_DIM, 1, PATIENT_COVARIATE_DIM,
                                             DEFAULT_HIDDEN_DIM, ALPHA).to(device)
    decoder2 = DecoderHead(embedding_dim=DEFAULT_EMBEDDING_DIM, hidden_dim=DEFAULT_HIDDEN_DIM).to(device)
    encoder2.load_state_dict(torch.load(os.path.join(out_dir, "encoder.pt"), map_location=device))
    goal_predictor2.load_state_dict(torch.load(os.path.join(out_dir, "goal_predictor.pt"), map_location=device))
    decoder2.load_state_dict(torch.load(os.path.join(out_dir, "decoder.pt"), map_location=device))
    encoder2.eval(); goal_predictor2.eval(); decoder2.eval()

    sonuc = {f: [] for f in SCALAR_TARGET_FIELDS}
    with torch.no_grad():
        for fr in test_trajs:
            s0 = build_state_vector(fr[0]["traj_p"], fr[0]["traj_v"], fr[0]["patient_covariates"],
                                    current_hr=fr[0]["current_hr"])
            s0n = norm_stats.normalize_state(s0).astype(np.float32)
            s0t = torch.from_numpy(s0n).unsqueeze(0)
            e = encoder2(s0t) - encoder2(s0t)  # = 0, z_0
            e_base = torch.zeros_like(e)
            cov_t = torch.from_numpy(s0n[COVARIATE_OFFSET:COVARIATE_OFFSET + PATIENT_COVARIATE_DIM]).unsqueeze(0)
            taban_gercek = [fr[0]["scalars"][f] for f in SCALAR_TARGET_FIELDS]
            h = {f: [] for f in SCALAR_TARGET_FIELDS}
            for st in range(1, min(240, len(fr) - 1) + 1):
                a = norm_stats.normalize_action(np.array([[fr[st]["conc_mg_L"]]], dtype=np.float32)).astype(np.float32)
                a_t = torch.from_numpy(a)
                e, _ = goal_predictor2(e, e_base, a_t, cov_t)
                cikti = decoder2(e).numpy()[0]
                for i, f in enumerate(SCALAR_TARGET_FIELDS):
                    # delta_decoder: decoder ZATEN delta uretiyor.
                    tahmin = taban_gercek[i] + float(cikti[i]) * norm_stats.scalar_target_std[f]
                    h[f].append(abs(fr[st]["scalars"][f] - tahmin))
            for f in SCALAR_TARGET_FIELDS:
                sonuc[f].append(float(np.mean(h[f])))
    return {f: float(np.mean(v)) for f, v in sonuc.items()}


def main():
    test_trajs = _load_test_trajectories(os.path.join(DATA_DIR, "dataset.npz"))
    print(f"test trajectory: {len(test_trajs)}\n")
    print("=== B) Encoder + CovariateGoalPredictor + delta-embedding, v3_lag (GERCEK rejim) ===")
    results = {}
    for seed in SEEDS:
        out_dir = os.path.join(BASE_DIR, "models", f"dynamics_jepa_covgoal_v3lag_seed{seed}")
        results[seed] = train_one(seed, test_trajs, out_dir)
        print(f"    -> {results[seed]}")

    print("\n" + "=" * 90)
    print("KIYAS -- A: v3-temel (mevcut) vs B: kovaryat-goal_net (YENI), gercek v3_lag rejiminde")
    print("=" * 90)
    print(f"{'alan':6s} {'A (v3-temel)':14s} {'B (kovaryat, ort)':20s} {'fark'}")
    for f in SCALAR_TARGET_FIELDS:
        b_mean = np.mean([results[s][f] for s in SEEDS])
        b_std = np.std([results[s][f] for s in SEEDS])
        d = (BASELINE_A[f] - b_mean) / BASELINE_A[f] * 100
        print(f"{f:6s} {BASELINE_A[f]:14.4f} {b_mean:14.4f}±{b_std:.4f}   {d:+.1f}%")


if __name__ == "__main__":
    main()
