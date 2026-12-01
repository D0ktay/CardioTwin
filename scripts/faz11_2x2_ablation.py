"""
Faz 11 -- Faz 10'un ("goal_net'e hasta kovaryatlarını ver") devamı: TAM 2x2
ablasyon. İki fikir (dual-stream encoder [v5/eski adıyla "4.0"] ve
kovaryat-farkındalıklı goal_net [Faz 10]) BAĞIMSIZ mı yoksa REDÜNDAN mı?

    A) Encoder            + GoalConditionedPredictor      (temel -- v3)
    B) Encoder            + CovariateGoalPredictor         (Faz 10 kazananı)
    C) DualStreamEncoder   + GoalConditionedPredictor      (v5/"4.0")
    D) DualStreamEncoder   + CovariateGoalPredictor         (İKİSİ BİRDEN -- YENİ)

A ve B, Faz 10'da 3 tohumda ZATEN ölçüldü -- burada sonuçlar TEKRAR
ÜRETİLMİYOR (aynı seed'lerle deterministik, gereksiz CPU), doğrudan Faz 10
çıktısından alınıyor. C ve D bu script'te YENİ eğitiliyor.

İstatistik: projenin kendi benimseme-eşiği yöntemi (JEPA_SYSTEM_REPORT.md,
"benimseme eşiği" -- p<0.05 VE |Cliff's delta|>=0.33 VE ayni yon TUM
tohumlarda) -- Wilcoxon signed-rank (eşleştirilmiş, ayni tohum ayni veri
bölünmesini görüyor) + Cliff's delta.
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
    Encoder, DualStreamEncoder, GoalConditionedPredictor, DecoderHead, update_target_encoder, _mlp,
    DEFAULT_EMBEDDING_DIM, DEFAULT_HIDDEN_DIM, DEFAULT_PATIENT_HIDDEN_DIM,
)
from worldmodel.learned_dynamics.train_jepa import (
    variance_regularization, VARIANCE_LOSS_WEIGHT, covariance_regularization,
)
from worldmodel.learned_dynamics.train_decoder import scalars_to_tensor
from worldmodel.learned_dynamics.state_repr import (
    TRANSIENT_STATE_DIM, PATIENT_COVARIATE_DIM, SCALAR_TARGET_FIELDS, build_state_vector,
)
from worldmodel.learned_dynamics.rollout_evaluate import _load_test_trajectories

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "transient_dataset_large")
COVARIATE_OFFSET = 200
ALPHA = 0.7
LR = 3e-4
EPOCHS = 30
COV_WEIGHT = 0.04
SEEDS = [0, 1, 2]

# Faz 10'dan BİREBİR alınan sonuçlar (A ve B) -- tekrar eğitilmiyor.
FAZ10_A = {  # Encoder + GoalConditionedPredictor (temel)
    0: {"ef": 0.2212, "co": 0.0043, "hr": 0.2721, "edv": 0.9428, "esv": 0.5375},
    1: {"ef": 0.3299, "co": 0.0043, "hr": 0.4610, "edv": 0.9820, "esv": 0.6600},
    2: {"ef": 0.3823, "co": 0.0043, "hr": 0.5463, "edv": 1.3046, "esv": 0.6106},
}
FAZ10_B = {  # Encoder + CovariateGoalPredictor
    0: {"ef": 0.2126, "co": 0.0043, "hr": 0.5977, "edv": 0.6176, "esv": 0.3163},
    1: {"ef": 0.1775, "co": 0.0043, "hr": 0.3841, "edv": 0.6889, "esv": 0.4357},
    2: {"ef": 0.1348, "co": 0.0044, "hr": 0.4086, "edv": 0.7097, "esv": 0.3128},
}


class CovariateGoalPredictor(nn.Module):
    def __init__(self, embedding_dim, action_dim, covariate_dim, hidden_dim, fixed_alpha):
        super().__init__()
        self.goal_net = _mlp(action_dim + covariate_dim, hidden_dim, embedding_dim)
        self.fixed_alpha = fixed_alpha

    def forward(self, embedding, embedding_baseline, action, covariates):
        goal_embedding = embedding_baseline + self.goal_net(torch.cat([action, covariates], dim=-1))
        alpha = self.fixed_alpha
        return (1 - alpha) * embedding + alpha * goal_embedding, goal_embedding


def make_encoder(dual_stream, device):
    if dual_stream:
        return DualStreamEncoder(state_dim=TRANSIENT_STATE_DIM, covariate_dim=PATIENT_COVARIATE_DIM,
                                  hidden_dim=DEFAULT_HIDDEN_DIM, patient_hidden_dim=DEFAULT_PATIENT_HIDDEN_DIM,
                                  embedding_dim=DEFAULT_EMBEDDING_DIM).to(device)
    return Encoder(state_dim=TRANSIENT_STATE_DIM, hidden_dim=DEFAULT_HIDDEN_DIM,
                    embedding_dim=DEFAULT_EMBEDDING_DIM).to(device)


def train_one(dual_stream: bool, use_covariates: bool, seed: int, test_trajs):
    torch.manual_seed(seed)
    device = torch.device("cpu")
    npz = os.path.join(DATA_DIR, "dataset.npz")
    train_ds = TransientDynamicsDataset(npz, split="train")
    val_ds = TransientDynamicsDataset(npz, split="val", norm_stats=train_ds.norm_stats)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    norm_stats = train_ds.norm_stats

    encoder = make_encoder(dual_stream, device)
    if use_covariates:
        goal_predictor = CovariateGoalPredictor(DEFAULT_EMBEDDING_DIM, 1, PATIENT_COVARIATE_DIM,
                                                 DEFAULT_HIDDEN_DIM, ALPHA).to(device)
    else:
        goal_predictor = GoalConditionedPredictor(embedding_dim=DEFAULT_EMBEDDING_DIM,
                                                   hidden_dim=DEFAULT_HIDDEN_DIM, fixed_alpha=ALPHA).to(device)
    decoder = DecoderHead(embedding_dim=DEFAULT_EMBEDDING_DIM, hidden_dim=DEFAULT_HIDDEN_DIM).to(device)
    target_encoder = make_encoder(dual_stream, device)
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
    return {f: float(np.mean(v)) for f, v in sonuc.items()}


def cliffs_delta(x, y):
    """Cliff's delta: x - y arasindaki dominans olcusu (projenin kendi
    benimseme-esigi metodolojisiyle AYNI)."""
    n_x, n_y = len(x), len(y)
    gt = sum(1 for xi in x for yi in y if xi > yi)
    lt = sum(1 for xi in x for yi in y if xi < yi)
    return (gt - lt) / (n_x * n_y)


def wilcoxon_report(label_a, a_vals, label_b, b_vals, field):
    import scipy.stats as ss
    a = np.array([a_vals[s][field] for s in SEEDS])
    b = np.array([b_vals[s][field] for s in SEEDS])
    try:
        stat, p = ss.wilcoxon(a, b)
    except ValueError:
        p = float("nan")
    delta = cliffs_delta(list(a), list(b))
    yon_tutarli = all(a[i] > b[i] for i in range(len(a))) or all(a[i] < b[i] for i in range(len(a)))
    mean_diff_pct = float(np.mean((a - b) / a)) * 100
    return p, delta, yon_tutarli, mean_diff_pct


def main():
    test_trajs = _load_test_trajectories(os.path.join(DATA_DIR, "dataset.npz"))
    print(f"test trajectory: {len(test_trajs)}\n")

    print("=== C) DualStreamEncoder + GoalConditionedPredictor (v5, kovaryatsiz goal_net) ===")
    C = {}
    for seed in SEEDS:
        C[seed] = train_one(True, False, seed, test_trajs)
        print(f"  seed {seed}: {C[seed]}")

    print("\n=== D) DualStreamEncoder + CovariateGoalPredictor (IKISI BIRDEN -- YENI) ===")
    D = {}
    for seed in SEEDS:
        D[seed] = train_one(True, True, seed, test_trajs)
        print(f"  seed {seed}: {D[seed]}")

    print("\n" + "=" * 100)
    print("2x2 ABLASYON -- ortalama MAE (3 tohum) + Faz 10'un adil-kiyas istatistigi")
    print("=" * 100)
    header = f"{'alan':6s} {'A: Enc+Goal':13s} {'B: Enc+CovGoal':15s} {'C: Dual+Goal':13s} {'D: Dual+CovGoal':16s}"
    print(header)
    for f in SCALAR_TARGET_FIELDS:
        a_mean = np.mean([FAZ10_A[s][f] for s in SEEDS])
        b_mean = np.mean([FAZ10_B[s][f] for s in SEEDS])
        c_mean = np.mean([C[s][f] for s in SEEDS])
        d_mean = np.mean([D[s][f] for s in SEEDS])
        print(f"{f:6s} {a_mean:13.4f} {b_mean:15.4f} {c_mean:13.4f} {d_mean:16.4f}")

    print("\n--- Istatistiksel testler (Wilcoxon + Cliff's delta, projenin kendi benimseme-esigi: "
          "p<0.05 VE |delta|>=0.33 VE 3/3 tohumda ayni yon) ---")
    for f in SCALAR_TARGET_FIELDS:
        p_ab, d_ab, yon_ab, pct_ab = wilcoxon_report("A", FAZ10_A, "B", FAZ10_B, f)
        p_cd, d_cd, yon_cd, pct_cd = wilcoxon_report("C", C, "D", D, f)
        p_ac, d_ac, yon_ac, pct_ac = wilcoxon_report("A", FAZ10_A, "C", C, f)
        p_ad, d_ad, yon_ad, pct_ad = wilcoxon_report("A", FAZ10_A, "D", D, f)
        print(f"\n  [{f}]")
        print(f"    A->B (sadece kovaryat-goal_net): {pct_ab:+.1f}%  p={p_ab:.3f} delta={d_ab:+.2f} "
              f"yon_tutarli={yon_ab} {'BENIMSE' if p_ab<0.05 and abs(d_ab)>=0.33 and yon_ab else ''}")
        print(f"    A->C (sadece dual-stream):       {pct_ac:+.1f}%  p={p_ac:.3f} delta={d_ac:+.2f} "
              f"yon_tutarli={yon_ac} {'BENIMSE' if p_ac<0.05 and abs(d_ac)>=0.33 and yon_ac else ''}")
        print(f"    C->D (dual-stream'e kovaryat ekle): {pct_cd:+.1f}%  p={p_cd:.3f} delta={d_cd:+.2f} "
              f"yon_tutarli={yon_cd} {'BENIMSE' if p_cd<0.05 and abs(d_cd)>=0.33 and yon_cd else ''}")
        print(f"    A->D (IKISI BIRDEN, temele karsi):  {pct_ad:+.1f}%  p={p_ad:.3f} delta={d_ad:+.2f} "
              f"yon_tutarli={yon_ad} {'BENIMSE' if p_ad<0.05 and abs(d_ad)>=0.33 and yon_ad else ''}")


if __name__ == "__main__":
    main()
