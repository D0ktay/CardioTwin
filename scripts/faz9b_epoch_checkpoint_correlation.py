"""
Faz 9b -- off-manifold amplikasyon (L_hat) ile val_loss'un, GERÇEK rollout
doğruluğuyla AYNI EĞİTİM KOŞUMU İÇİNDE (epoch epoch) ne kadar korele olduğunu
ölçer. Faz 9'un (`faz9_offmanifold_sensitivity.py`) FARKLI modeller ARASI
kıyası metodolojik olarak GEÇERSİZDİ (farklı veri/norm_stats/fizik confound
ediyordu) -- literatürdeki iddia (arXiv:2607.10362) zaten AYNI koşumun
checkpoint'leri arasında sıralama hakkında, modeller arası değil.

BU SCRIPT: transient_dataset_large (hızlı, ~18K satır) üzerinde TEK bir
eğitim koşumunu N epoch boyunca çalıştırır, HER epoch'un checkpoint'ini
diske yazar (train_jepa3_goal_joint.py sadece EN İYİYİ tutuyor, o yüzden
kendi döngümüzü yazıyoruz -- ama AYNI kayıp/güncelleme mantığını
`train_jepa3_goal_joint`'ten import ederek kullanıyoruz, kopyalamıyoruz).
Sonra HER epoch için: (a) val_loss (zaten eğitim döngüsünden), (b) L_hat
(faz9'daki tanı), (c) GERÇEK rollout MAE (test split, faz4'teki `rollout()`
fonksiyonu, delta_decode=True) hesaplanır ve üçü Spearman ile karşılaştırılır.

BEKLENTI (literatur): L_hat, rollout MAE ile val_loss'tan DAHA GUCLU
korele olmali.
"""
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from torch.utils.data import DataLoader

from worldmodel.learned_dynamics.transient_dataset import TransientDynamicsDataset
from worldmodel.learned_dynamics.model import (
    Encoder, GoalConditionedPredictor, DecoderHead, update_target_encoder,
    DEFAULT_EMBEDDING_DIM, DEFAULT_HIDDEN_DIM,
)
from worldmodel.learned_dynamics.train_jepa import (
    variance_regularization, VARIANCE_LOSS_WEIGHT, covariance_regularization,
)
from worldmodel.learned_dynamics.train_decoder import scalars_to_tensor
from worldmodel.learned_dynamics.state_repr import TRANSIENT_STATE_DIM
from worldmodel.learned_dynamics.rollout_evaluate import _load_test_trajectories

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "transient_dataset_large")
TMP_DIR = "/private/tmp/claude-502/-Users-oktay-Klinik-PKPD-World-Model-Base/6e20b9a0-9c2c-4462-a987-68cff77a616b/scratchpad/faz9b_epochs"
N_EPOCHS = 20
ALPHA = 0.7
LR = 3e-4


def offmanifold_sensitivity(enc, val_loader, device, n_batches=15):
    vals = []
    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if i >= n_batches:
                break
            state = batch["state"].to(device)
            base_emb = enc(state)
            for scale in [1.05, 1.10, 1.20, 1.40]:
                perturbed = state.clone()
                perturbed[:, :200] = perturbed[:, :200] * scale
                pert_emb = enc(perturbed)
                eps = (perturbed - state).norm(dim=-1).clamp(min=1e-8)
                vals.append(((pert_emb - base_emb).norm(dim=-1) / eps).mean().item())
    return float(np.mean(vals))


def main():
    if os.path.exists(TMP_DIR):
        shutil.rmtree(TMP_DIR)
    os.makedirs(TMP_DIR, exist_ok=True)

    torch.manual_seed(0)
    device = torch.device("cpu")
    npz = os.path.join(DATA_DIR, "dataset.npz")
    train_ds = TransientDynamicsDataset(npz, split="train")
    val_ds = TransientDynamicsDataset(npz, split="val", norm_stats=train_ds.norm_stats)
    train_ds.norm_stats.save(os.path.join(TMP_DIR, "norm_stats.json"))
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    encoder = Encoder(state_dim=TRANSIENT_STATE_DIM, hidden_dim=DEFAULT_HIDDEN_DIM,
                       embedding_dim=DEFAULT_EMBEDDING_DIM).to(device)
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
    norm_stats = train_ds.norm_stats

    epoch_stats = []
    test_trajs = _load_test_trajectories(npz)
    print(f"egitim baslıyor: {N_EPOCHS} epoch, {len(test_trajs)} test trajectory")

    for epoch in range(1, N_EPOCHS + 1):
        encoder.train(); goal_predictor.train(); decoder.train()
        for batch in train_loader:
            state = batch["state"].to(device)
            action = batch["action"].to(device)
            next_state = batch["next_state"].to(device)
            baseline_state = batch["baseline_state"].to(device)
            base_targets = scalars_to_tensor(batch["base_scalars"], norm_stats).to(device)
            drug_targets = scalars_to_tensor(batch["drug_scalars"], norm_stats).to(device)

            online_embedding = encoder(state)
            with torch.no_grad():
                embedding_baseline = encoder(baseline_state)
            predicted, _ = goal_predictor(online_embedding, embedding_baseline, action)
            with torch.no_grad():
                target_next = target_encoder(next_state)

            prediction_loss = torch.nn.functional.mse_loss(predicted, target_next)
            var_loss = variance_regularization(online_embedding)
            decoder_loss = (torch.nn.functional.mse_loss(decoder(online_embedding), base_targets) +
                            torch.nn.functional.mse_loss(decoder(predicted), drug_targets))
            loss = (prediction_loss + VARIANCE_LOSS_WEIGHT * var_loss + 0.5 * decoder_loss
                    + 0.04 * covariance_regularization(online_embedding))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            update_target_encoder(target_encoder, encoder, momentum=0.99)

        # --- degerlendirme (bu epoch'un checkpoint'i) ---
        encoder.eval(); goal_predictor.eval(); decoder.eval()
        val_loss_sum, n = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                state = batch["state"].to(device)
                action = batch["action"].to(device)
                next_state = batch["next_state"].to(device)
                baseline_state = batch["baseline_state"].to(device)
                pred, _ = goal_predictor(encoder(state), encoder(baseline_state), action)
                target = target_encoder(next_state)
                val_loss_sum += torch.nn.functional.mse_loss(pred, target).item()
                n += 1
        val_loss = val_loss_sum / max(n, 1)
        l_hat = offmanifold_sensitivity(encoder, val_loader, device)

        epoch_dir = os.path.join(TMP_DIR, f"epoch{epoch:03d}")
        os.makedirs(epoch_dir, exist_ok=True)
        torch.save(encoder.state_dict(), os.path.join(epoch_dir, "encoder.pt"))
        torch.save(goal_predictor.state_dict(), os.path.join(epoch_dir, "goal_predictor.pt"))
        torch.save(decoder.state_dict(), os.path.join(epoch_dir, "decoder.pt"))
        shutil.copy(os.path.join(TMP_DIR, "norm_stats.json"), os.path.join(epoch_dir, "norm_stats.json"))
        with open(os.path.join(epoch_dir, "model_config.json"), "w", encoding="utf-8") as f:
            json.dump({"embedding_dim": DEFAULT_EMBEDDING_DIM, "hidden_dim": DEFAULT_HIDDEN_DIM,
                       "state_dim": TRANSIENT_STATE_DIM, "fixed_alpha": ALPHA}, f)

        # gercek rollout MAE (EF alani, delta-cozme) -- faz4'teki fonksiyon
        from faz4_jepa_rollout_eval import rollout as faz4_rollout
        tum, _, _ = faz4_rollout(epoch_dir, test_trajs, norm_stats, max_steps=16, delta_decode=True)
        ef_mae = float(np.mean(tum["ef"]))

        epoch_stats.append({"epoch": epoch, "val_loss": val_loss, "l_hat": l_hat, "ef_mae": ef_mae})
        print(f"  epoch {epoch:2d} | val_loss={val_loss:.4f} | L_hat={l_hat:.4f} | EF_MAE(rollout)={ef_mae:.4f}")

    import scipy.stats as ss
    epochs = [e["epoch"] for e in epoch_stats]
    val_losses = [e["val_loss"] for e in epoch_stats]
    l_hats = [e["l_hat"] for e in epoch_stats]
    ef_maes = [e["ef_mae"] for e in epoch_stats]

    rho_vl, p_vl = ss.spearmanr(val_losses, ef_maes)
    rho_lh, p_lh = ss.spearmanr(l_hats, ef_maes)
    print("\n" + "=" * 70)
    print(f"Spearman(val_loss, EF_rollout_MAE)  = {rho_vl:+.3f} (p={p_vl:.4f})")
    print(f"Spearman(L_hat,    EF_rollout_MAE)  = {rho_lh:+.3f} (p={p_lh:.4f})")
    print("=" * 70)
    print("(Literatur beklentisi: L_hat, val_loss'tan DAHA GUCLU pozitif korele olmali")
    print(" -- yani yuksek L_hat / yuksek val_loss, yuksek/kotu EF_MAE'yi ONGORMELI.)")

    en_iyi_val = min(epoch_stats, key=lambda e: e["val_loss"])
    en_iyi_lhat = min(epoch_stats, key=lambda e: e["l_hat"])
    en_iyi_gercek = min(epoch_stats, key=lambda e: e["ef_mae"])
    print(f"\nval_loss'a gore en iyi epoch: {en_iyi_val['epoch']} (gercek EF_MAE={en_iyi_val['ef_mae']:.4f})")
    print(f"L_hat'a gore en iyi epoch:    {en_iyi_lhat['epoch']} (gercek EF_MAE={en_iyi_lhat['ef_mae']:.4f})")
    print(f"GERCEKTE en iyi epoch:        {en_iyi_gercek['epoch']} (EF_MAE={en_iyi_gercek['ef_mae']:.4f})")


if __name__ == "__main__":
    main()
