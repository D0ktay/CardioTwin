"""
FAZ 3 -- DELTA DECODER: modeli mutlak değer yerine HAREKETİ öğrenmeye zorla
=============================================================================

BULUNAN SORUN (ölçüldü): Model, klinik büyüklükleri MUTLAK olarak tahmin
ediyor. Ama ilaç öncesi (frame 0) değerler çıkarım anında ZATEN TAM OLARAK
BİLİNİYOR -- rollout gerçek frame 0'dan başlıyor. Model bu bilinen seviyeyi
yeniden üretmeye kapasite harcıyor ve o işteki hatası (0.24-0.38), asıl
öğrenmesi gereken hareketi (0.14-0.15) boğuyor.

Sonuç: sentetik test kümesinde R² 0.999 çıkıyor (hastalar arası varyansa
karşı ölçüldüğü için kolay) ama model, "hiçbir şey tahmin etme, t=0'ı
kopyala" naif taban çizgisini GEÇEMİYOR:

    alan  model MAE   persistence   durum
    EF    0.2404      0.1261        model 1.9x KOTU
    CO    0.0409      0.0301        model 1.4x KOTU
    HR    0.5628      0.5881        berabere
    EDV   0.3809      0.1332        model 2.9x KOTU
    ESV   0.3337      0.1402        model 2.4x KOTU

ÇÖZÜM: Decoder mutlak değer yerine BASELINE'DAN FARKI tahmin etsin:

    tahmin = baseline_skaler + decoder(embedding)

Bunun yapısal getirisi: `decoder(...) = 0` çıktısı TAM OLARAK persistence
demek. Yani model, taban çizgiden yapısal olarak kötü olamaz -- ancak
öğrendiği kadar iyileşir. Tüm kapasite HAREKETİ öğrenmeye gider.

Bu KOPYA ÇEKMEK DEĞİL: baseline, rollout'un zaten gerçek frame 0'dan
başlaması nedeniyle bilinen bir girdi (mevcut kod da `embedding_baseline`'ı
aynı şekilde kullanıyor -- bkz. GoalConditionedPredictor).

Kullanım:
    python scripts/faz3_delta_decoder_experiment.py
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
from worldmodel.learned_dynamics.train_jepa import variance_regularization, VARIANCE_LOSS_WEIGHT
from worldmodel.learned_dynamics.train_decoder import scalars_to_tensor
from worldmodel.learned_dynamics.rollout_evaluate import _load_test_trajectories
from worldmodel.learned_dynamics.dataset import load_norm_stats_or_raise
from worldmodel.evaluation.paired_stats import compare_paired_errors, meets_adoption_threshold

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR = os.environ.get("VIVAX_EXPERIMENT_DATA_DIR",
                           os.path.join(BASE_DIR, "data", "transient_dataset_v2_newphys"))
EPOCHS, BATCH, LR, MOMENTUM = 200, 64, 3e-4, 0.99
ALPHA, L2, DEC_W, PATIENCE = 0.7, 1e-3, 0.5, 30
SEEDS = [0, 1, 2]
MAX_STEPS = 16


def train_delta(out_dir, seed):
    """Decoder'ın BASELINE'DAN FARKI tahmin ettiği eğitim."""
    torch.manual_seed(seed)
    device = get_device()
    npz = os.path.join(DATA_DIR, "dataset.npz")
    train_ds = TransientDynamicsDataset(npz, split="train")
    val_ds = TransientDynamicsDataset(npz, split="val", norm_stats=train_ds.norm_stats)
    os.makedirs(out_dir, exist_ok=True)
    train_ds.norm_stats.save(os.path.join(out_dir, "norm_stats.json"))
    norm = train_ds.norm_stats

    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False)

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

    opt = torch.optim.Adam(list(enc.parameters()) + list(gp.parameters()) +
                            list(dec.parameters()), lr=LR)

    best, best_ep, sabirsiz = float("inf"), 0, 0
    for epoch in range(1, EPOCHS + 1):
        enc.train(); gp.train(); dec.train()
        tot, nb = 0.0, 0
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

            # --- DELTA DECODER ---
            # decoder ciktisi = baseline'dan FARK. Nihai tahmin
            # baseline + fark. `bt` = mevcut karenin skalerleri (baseline
            # olarak kullaniliyor cunku (state, next_state) cifti icin
            # `base_scalars` state'in kendi degerleri).
            dec_base = bt + dec(e)          # state'in kendisi -> fark ~0 olmali
            dec_next = bt + dec(pred)       # bir sonraki kare -> fark = hareket

            loss = (torch.nn.functional.mse_loss(pred, target)
                    + VARIANCE_LOSS_WEIGHT * variance_regularization(e)
                    + L2 * e.pow(2).mean()
                    + DEC_W * (torch.nn.functional.mse_loss(dec_base, bt) +
                                torch.nn.functional.mse_loss(dec_next, dt)))

            opt.zero_grad(); loss.backward(); opt.step()
            update_target_encoder(tgt, enc, MOMENTUM)
            tot += loss.item(); nb += 1

        if not np.isfinite(tot / nb) or tot / nb > 1e6:
            print(f"  epoch {epoch}: ıraksadı -- en iyi checkpoint geçerli.")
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
                vs += (torch.nn.functional.mse_loss(pred, tgt(nxt)) + DEC_W * (
                    torch.nn.functional.mse_loss(bt + dec(e), bt) +
                    torch.nn.functional.mse_loss(bt + dec(pred), dt))).item()
                vb += 1
        val = vs / max(vb, 1)
        if val < best:
            best, best_ep, sabirsiz = val, epoch, 0
            for n, m in [("encoder", enc), ("goal_predictor", gp),
                          ("decoder", dec), ("target_encoder", tgt)]:
                torch.save(m.state_dict(), os.path.join(out_dir, n + ".pt"))
        else:
            sabirsiz += 1
            if sabirsiz >= PATIENCE:
                break

    with open(os.path.join(out_dir, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump({"embedding_dim": DEFAULT_EMBEDDING_DIM, "hidden_dim": DEFAULT_HIDDEN_DIM,
                    "state_dim": TRANSIENT_STATE_DIM, "fixed_alpha": ALPHA,
                    "delta_decoder": True}, f)
    print(f"    val={best:.6f} (epoch {best_ep})", flush=True)


def rollout_delta(out_dir, max_steps=MAX_STEPS):
    """
    Otoregresif rollout. Decoder FARK ürettiği için, her adımda
    tahmin = trajectory'nin GERÇEK frame 0 skalerleri + fark.
    """
    device = get_device()
    norm = load_norm_stats_or_raise(DATA_DIR, model_dir=out_dir)
    with open(os.path.join(out_dir, "model_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    enc = Encoder(state_dim=cfg["state_dim"], hidden_dim=cfg["hidden_dim"],
                   embedding_dim=cfg["embedding_dim"]).to(device)
    gp = GoalConditionedPredictor(embedding_dim=cfg["embedding_dim"],
                                   hidden_dim=cfg["hidden_dim"],
                                   fixed_alpha=cfg["fixed_alpha"]).to(device)
    dec = DecoderHead(embedding_dim=cfg["embedding_dim"], hidden_dim=cfg["hidden_dim"]).to(device)
    for n, m in [("encoder", enc), ("goal_predictor", gp), ("decoder", dec)]:
        m.load_state_dict(torch.load(os.path.join(out_dir, n + ".pt"), map_location=device))
        m.eval()

    trajs = _load_test_trajectories(os.path.join(DATA_DIR, "dataset.npz"))
    per_traj = {f: [] for f in SCALAR_TARGET_FIELDS}
    with torch.no_grad():
        for fr in trajs:
            s0 = build_state_vector(fr[0]["traj_p"], fr[0]["traj_v"],
                                     fr[0]["patient_covariates"], current_hr=fr[0]["current_hr"])
            e = enc(torch.from_numpy(norm.normalize_state(s0).astype(np.float32)
                                     ).unsqueeze(0).to(device))
            e_base = e
            # baseline skalerler NORMALIZE uzayda (decoder orada calisiyor)
            b_norm = np.array([norm.normalize_scalar(f, fr[0]["scalars"][f])
                                for f in SCALAR_TARGET_FIELDS], dtype=np.float32)
            errs = {f: [] for f in SCALAR_TARGET_FIELDS}
            for st in range(1, min(max_steps, len(fr) - 1) + 1):
                a = norm.normalize_action(
                    np.array([[fr[st]["conc_mg_L"]]], dtype=np.float32)).astype(np.float32)
                e, _ = gp(e, e_base, torch.from_numpy(a).to(device))
                fark = dec(e).cpu().numpy()[0]
                tahmin_norm = b_norm + fark
                for i, f in enumerate(SCALAR_TARGET_FIELDS):
                    errs[f].append(abs(fr[st]["scalars"][f] -
                                        float(norm.denormalize_scalar(f, tahmin_norm[i]))))
            for f in SCALAR_TARGET_FIELDS:
                per_traj[f].append(float(np.mean(errs[f])))
    return per_traj


def persistence_baseline(max_steps=MAX_STEPS):
    """t=0'i kopyala -- trajectory basina MAE."""
    trajs = _load_test_trajectories(os.path.join(DATA_DIR, "dataset.npz"))
    out = {f: [] for f in SCALAR_TARGET_FIELDS}
    for fr in trajs:
        errs = {f: [] for f in SCALAR_TARGET_FIELDS}
        for st in range(1, min(max_steps, len(fr) - 1) + 1):
            for f in SCALAR_TARGET_FIELDS:
                errs[f].append(abs(fr[st]["scalars"][f] - fr[0]["scalars"][f]))
        for f in SCALAR_TARGET_FIELDS:
            out[f].append(float(np.mean(errs[f])))
    return out


def main():
    print(f"Veri: {os.path.basename(DATA_DIR)}\n")
    pers = persistence_baseline()

    sonuc = {}
    for seed in SEEDS:
        out_dir = os.path.join(BASE_DIR, "models", f"faz3_delta_decoder_seed{seed}")
        print(f"  eğitiliyor: delta-decoder tohum={seed} ...", flush=True)
        train_delta(out_dir, seed)
        sonuc[seed] = rollout_delta(out_dir)

    print(f"\n{'=' * 92}")
    print("DELTA DECODER vs PERSISTENCE (naif taban çizgi) -- 3 tohum")
    print("=" * 92)
    print(f"{'alan':<6}{'delta-dec':<13}{'persistence':<14}{'oran':<9}{'durum'}")
    for f in SCALAR_TARGET_FIELDS:
        m = np.mean([np.mean(sonuc[s][f]) for s in SEEDS])
        p = np.mean(pers[f])
        oran = p / max(m, 1e-12)
        durum = ("GEÇTİ" if oran > 1.0 else "geçemedi")
        print(f"{f:<6}{m:<13.4f}{p:<14.4f}{oran:<9.2f}{durum}")

    print(f"\n{'=' * 92}")
    print("İSTATİSTİKSEL KARAR -- persistence (A) vs delta-decoder (B)")
    print("=" * 92)
    for f in SCALAR_TARGET_FIELDS:
        comps = [compare_paired_errors(pers[f], sonuc[s][f], seed=s) for s in SEEDS]
        karar, gerekce = meets_adoption_threshold(comps)
        ort = np.mean([c.mean_diff for c in comps])
        print(f"  {f:<5} fark={ort:+.4f}  {'BENİMSE' if karar else 'BENİMSEME'} -- {gerekce}")

    with open(os.path.join(BASE_DIR, "logs", "faz3_delta_decoder.json"), "w",
               encoding="utf-8") as fh:
        json.dump({"delta": {str(s): sonuc[s] for s in SEEDS}, "persistence": pers}, fh, indent=2)
    print("\nJSON: logs/faz3_delta_decoder.json")


if __name__ == "__main__":
    main()
