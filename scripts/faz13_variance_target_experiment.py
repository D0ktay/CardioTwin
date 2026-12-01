"""
FAZ 1.3 -- Varyans hedefi (gamma) deneyi
===========================================

ÖLÇÜLEN SORUN: `variance_regularization`'ın hedefi (std >= 1.0) hiçbir
yapılandırmada tutmuyor. `scripts/jepa_architecture_audit.py` ile canlı
modelde ölçüldü: 64 boyutun 64'ünde de std 1.0'ın ALTINDA (min 0.243,
ortalama 0.431, maks 0.600). Yani terim sabit bir ceza ödemekten öteye
geçmiyor gibi görünüyor; kolaps önlemeyi fiilen EMA/stop-gradient ve
(FAZ 0'da eklenen) kovaryans terimi yapıyor olabilir.

BU DENEY üç varyantı 3 tohumla karşılaştırır:
  A) gamma = 1.0   (mevcut varsayılan)
  B) gamma = 0.33  (ölçülen ortalama std'ye yakın, ULAŞILABİLİR hedef)
  C) varyans terimi TAMAMEN KAPALI (ağırlık 0)

KARAR, FAZ 1.1'in istatistiksel çerçevesiyle verilir -- ortalama MAE
farkına BAKILMAZ. Benimseme eşiği: p<0.05 VE |Cliff_d|>=0.33 VE 3/3
tohumda aynı yönde.

Kullanım:
    python scripts/faz13_variance_target_experiment.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

import numpy as np
import torch
from torch.utils.data import DataLoader

from worldmodel.learned_dynamics.transient_dataset import TransientDynamicsDataset
from worldmodel.learned_dynamics.model import (
    Encoder, GoalConditionedPredictor, DecoderHead, update_target_encoder, get_device,
    DEFAULT_EMBEDDING_DIM, DEFAULT_HIDDEN_DIM,
)
from worldmodel.learned_dynamics.state_repr import (
    TRANSIENT_STATE_DIM, SCALAR_TARGET_FIELDS, build_state_vector,
)
from worldmodel.learned_dynamics.train_jepa import (
    variance_regularization, covariance_regularization, VARIANCE_LOSS_WEIGHT,
)
from worldmodel.learned_dynamics.train_decoder import scalars_to_tensor
from worldmodel.learned_dynamics.rollout_evaluate import _load_test_trajectories
from worldmodel.learned_dynamics.dataset import load_norm_stats_or_raise
from worldmodel.evaluation.paired_stats import (
    compare_paired_errors, format_comparison_table, meets_adoption_threshold,
)

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
# Veri dizini ORTAM DEGISKENIYLE degistirilebilir -- gece kosumu (FAZ 2)
# ayni deneyi YENI fizikli veriyle tekrarlamak icin bunu kullaniyor.
DATA_DIR = os.environ.get(
    "VIVAX_EXPERIMENT_DATA_DIR",
    os.path.join(BASE_DIR, "data", "transient_dataset_large"))
EPOCHS = 200
BATCH_SIZE = 64
LR = 3e-4
MOMENTUM = 0.99
ALPHA = 0.7
EMBEDDING_L2_WEIGHT = 1e-3
DECODER_LOSS_WEIGHT = 0.5
COVARIANCE_WEIGHT = 0.04          # FAZ 0'da eklendi, sabit tutuluyor
SEEDS = [0, 1, 2]

# Çıktı adlarına veri kümesi eki -- gece koşumu aynı deneyi YENİ veriyle
# tekrarlıyor; ek olmasa eski sonuçların ÜZERİNE yazar ve eski/yeni
# karşılaştırması kaybolurdu.
_DATA_TAG = "" if DATA_DIR.endswith("transient_dataset_large") else "_" + os.path.basename(DATA_DIR)

# ERKEN DURDURMA (sabir). Olculdu: model ~8 epoch'ta yakinsiyor ve
# best-val checkpoint'i cok erken kaydediliyor; 200 epoch'un geri kalani
# bosa gidiyordu (kosum basina 14 dk). Sabir tum varyantlara AYNI
# uygulandigi icin karsilastirma adil kalir.
PATIENCE = 30

# (isim, gamma, varyans_agirligi)
VARIANTS = [
    ("gamma1.0", 1.0, VARIANCE_LOSS_WEIGHT),      # A: mevcut varsayılan (referans)
    ("gamma0.33", 0.33, VARIANCE_LOSS_WEIGHT),    # B: ulaşılabilir hedef
    ("kapali", 1.0, 0.0),                          # C: terim tamamen kapalı
]


def train_one(out_dir, gamma, variance_weight, seed):
    torch.manual_seed(seed)
    device = get_device()
    npz = os.path.join(DATA_DIR, "dataset.npz")
    train_ds = TransientDynamicsDataset(npz, split="train")
    val_ds = TransientDynamicsDataset(npz, split="val", norm_stats=train_ds.norm_stats)
    os.makedirs(out_dir, exist_ok=True)
    train_ds.norm_stats.save(os.path.join(out_dir, "norm_stats.json"))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    norm = train_ds.norm_stats

    enc = Encoder(state_dim=TRANSIENT_STATE_DIM, hidden_dim=DEFAULT_HIDDEN_DIM,
                   embedding_dim=DEFAULT_EMBEDDING_DIM).to(device)
    gp = GoalConditionedPredictor(embedding_dim=DEFAULT_EMBEDDING_DIM,
                                   hidden_dim=DEFAULT_HIDDEN_DIM, fixed_alpha=ALPHA).to(device)
    dec = DecoderHead(embedding_dim=DEFAULT_EMBEDDING_DIM, hidden_dim=DEFAULT_HIDDEN_DIM).to(device)
    tgt = Encoder(state_dim=TRANSIENT_STATE_DIM, hidden_dim=DEFAULT_HIDDEN_DIM,
                   embedding_dim=DEFAULT_EMBEDDING_DIM).to(device)
    tgt.load_state_dict(enc.state_dict())
    for p in tgt.parameters():
        p.requires_grad_(False)

    params = list(enc.parameters()) + list(gp.parameters()) + list(dec.parameters())
    opt = torch.optim.Adam(params, lr=LR)

    best, diverged, last_std = float("inf"), False, float("nan")
    best_epoch, sabirsiz = 0, 0
    for epoch in range(1, EPOCHS + 1):
        enc.train(); gp.train(); dec.train()
        tot, nb, std_sum = 0.0, 0, 0.0
        for batch in train_loader:
            state = batch["state"].to(device)
            action = batch["action"].to(device)
            nxt = batch["next_state"].to(device)
            base = batch["baseline_state"].to(device)
            bt = scalars_to_tensor(batch["base_scalars"], norm).to(device)
            dt = scalars_to_tensor(batch["drug_scalars"], norm).to(device)

            e = enc(state)
            with torch.no_grad():
                e_base = enc(base)
            pred, _ = gp(e, e_base, action)
            with torch.no_grad():
                target = tgt(nxt)

            loss = torch.nn.functional.mse_loss(pred, target)
            if variance_weight > 0:
                loss = loss + variance_weight * variance_regularization(e, gamma=gamma)
            loss = loss + COVARIANCE_WEIGHT * covariance_regularization(e)
            loss = loss + EMBEDDING_L2_WEIGHT * e.pow(2).mean()
            loss = loss + DECODER_LOSS_WEIGHT * (
                torch.nn.functional.mse_loss(dec(e), bt) +
                torch.nn.functional.mse_loss(dec(pred), dt))

            opt.zero_grad(); loss.backward(); opt.step()
            update_target_encoder(tgt, enc, MOMENTUM)
            tot += loss.item(); nb += 1
            std_sum += e.detach().std(dim=0).mean().item()

        avg = tot / nb
        last_std = std_sum / nb
        if not np.isfinite(avg) or avg > 1e6:
            diverged = True
            break

        enc.eval(); gp.eval(); dec.eval()
        vs, vb = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                state = batch["state"].to(device); action = batch["action"].to(device)
                nxt = batch["next_state"].to(device); base = batch["baseline_state"].to(device)
                bt = scalars_to_tensor(batch["base_scalars"], norm).to(device)
                dt = scalars_to_tensor(batch["drug_scalars"], norm).to(device)
                e = enc(state); e_base = enc(base)
                pred, _ = gp(e, e_base, action)
                vs += (torch.nn.functional.mse_loss(pred, tgt(nxt)) + DECODER_LOSS_WEIGHT * (
                    torch.nn.functional.mse_loss(dec(e), bt) +
                    torch.nn.functional.mse_loss(dec(pred), dt))).item()
                vb += 1
        val = vs / max(vb, 1)
        if val < best:
            best, best_epoch, sabirsiz = val, epoch, 0
            torch.save(enc.state_dict(), os.path.join(out_dir, "encoder.pt"))
            torch.save(gp.state_dict(), os.path.join(out_dir, "goal_predictor.pt"))
            torch.save(dec.state_dict(), os.path.join(out_dir, "decoder.pt"))
            torch.save(tgt.state_dict(), os.path.join(out_dir, "target_encoder.pt"))
        else:
            sabirsiz += 1
            if sabirsiz >= PATIENCE:
                break

    with open(os.path.join(out_dir, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump({"embedding_dim": DEFAULT_EMBEDDING_DIM, "hidden_dim": DEFAULT_HIDDEN_DIM,
                    "state_dim": TRANSIENT_STATE_DIM, "fixed_alpha": ALPHA,
                    "variance_gamma": gamma, "variance_weight": variance_weight}, f)
    return best, diverged, last_std, best_epoch


def per_trajectory_mae(out_dir, max_steps=16):
    """Trajectory BASINA MAE -- eşleştirilmiş istatistik için gerekli birim."""
    device = get_device()
    norm = load_norm_stats_or_raise(DATA_DIR, model_dir=out_dir)
    with open(os.path.join(out_dir, "model_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    enc = Encoder(state_dim=cfg["state_dim"], hidden_dim=cfg["hidden_dim"],
                   embedding_dim=cfg["embedding_dim"]).to(device)
    gp = GoalConditionedPredictor(embedding_dim=cfg["embedding_dim"], hidden_dim=cfg["hidden_dim"],
                                   fixed_alpha=cfg["fixed_alpha"]).to(device)
    dec = DecoderHead(embedding_dim=cfg["embedding_dim"], hidden_dim=cfg["hidden_dim"]).to(device)
    enc.load_state_dict(torch.load(os.path.join(out_dir, "encoder.pt"), map_location=device))
    gp.load_state_dict(torch.load(os.path.join(out_dir, "goal_predictor.pt"), map_location=device))
    dec.load_state_dict(torch.load(os.path.join(out_dir, "decoder.pt"), map_location=device))
    enc.eval(); gp.eval(); dec.eval()

    trajs = _load_test_trajectories(os.path.join(DATA_DIR, "dataset.npz"))
    out = {f: [] for f in SCALAR_TARGET_FIELDS}
    with torch.no_grad():
        for frames in trajs:
            s0 = build_state_vector(frames[0]["traj_p"], frames[0]["traj_v"],
                                     frames[0]["patient_covariates"],
                                     current_hr=frames[0]["current_hr"])
            e = enc(torch.from_numpy(norm.normalize_state(s0).astype(np.float32)
                                     ).unsqueeze(0).to(device))
            e_base = e
            errs = {f: [] for f in SCALAR_TARGET_FIELDS}
            for step in range(1, min(max_steps, len(frames) - 1) + 1):
                a = norm.normalize_action(
                    np.array([[frames[step]["conc_mg_L"]]], dtype=np.float32)).astype(np.float32)
                e, _ = gp(e, e_base, torch.from_numpy(a).to(device))
                dn = dec(e).cpu().numpy()[0]
                for i, f in enumerate(SCALAR_TARGET_FIELDS):
                    errs[f].append(abs(frames[step]["scalars"][f] -
                                        float(norm.denormalize_scalar(f, dn[i]))))
            for f in SCALAR_TARGET_FIELDS:
                out[f].append(float(np.mean(errs[f])))
    return out


def main():
    results = {}
    for name, gamma, vw in VARIANTS:
        results[name] = {}
        for seed in SEEDS:
            out_dir = os.path.join(BASE_DIR, "models", f"faz13_{name}_seed{seed}{_DATA_TAG}")
            print(f"  eğitiliyor: {name} tohum={seed} (gamma={gamma}, ağırlık={vw}) ...",
                  flush=True)
            best, div, std, bep = train_one(out_dir, gamma, vw, seed)
            results[name][seed] = per_trajectory_mae(out_dir)
            results[name][seed]["_embedding_std"] = std
            results[name][seed]["_diverged"] = div
            print(f"    val={best:.4f} (epoch {bep}) embedding_std={std:.3f}"
                  f"{' IRAKSADI' if div else ''}", flush=True)

    # --- ortalama MAE tablosu (yalnızca genel bakış; KARAR bunda değil) ---
    print(f"\n\n{'=' * 92}")
    print("ORTALAMA MAE (3 tohum ortalaması) -- karar bu tabloya göre VERİLMEZ")
    print("=" * 92)
    print(f"{'alan':<7}" + "".join(f"{n:<16}" for n, _, _ in VARIANTS))
    for f in SCALAR_TARGET_FIELDS:
        row = f"{f:<7}"
        for n, _, _ in VARIANTS:
            m = np.mean([np.mean(results[n][s][f]) for s in SEEDS])
            row += f"{m:<16.4f}"
        print(row)

    print(f"\n{'embedding_std':<7}", end="")
    for n, _, _ in VARIANTS:
        print(f"{np.mean([results[n][s]['_embedding_std'] for s in SEEDS]):<16.3f}", end="")
    print()

    # --- KARAR: FAZ 1.1 istatistiksel çerçevesi ---
    reference = VARIANTS[0][0]
    for cand, _, _ in VARIANTS[1:]:
        print(f"\n\n{'=' * 92}")
        print(f"İSTATİSTİKSEL KARAR -- {reference} (A) vs {cand} (B), 3 tohum")
        print("=" * 92)
        for f in SCALAR_TARGET_FIELDS:
            comps = [compare_paired_errors(results[reference][s][f], results[cand][s][f], seed=s)
                     for s in SEEDS]
            karar, gerekce = meets_adoption_threshold(comps)
            ort = np.mean([c.mean_diff for c in comps])
            print(f"  {f:<5} ortalama fark={ort:+.4f}  "
                  f"{'BENİMSE' if karar else 'BENİMSEME'} -- {gerekce}")

    with open(os.path.join(BASE_DIR, "logs", f"faz13_variance_target{_DATA_TAG}.json"), "w",
               encoding="utf-8") as fh:
        json.dump({n: {str(s): {k: v for k, v in results[n][s].items()}
                        for s in SEEDS} for n, _, _ in VARIANTS}, fh, indent=2)
    print(f"\nJSON: logs/faz13_variance_target.json")


if __name__ == "__main__":
    main()
