"""
Faz 34 -- Topluluk BEDAVAYA gelebilir mi? (epoch/snapshot topluluğu)
=====================================================================

`faz26`-`faz33` gösterdi ki 3 tohumun tahminlerini birleştirmek 5/5 alanda
kazandırıyor (nabızda −%24). Ama maliyeti var: 3 AYRI eğitim koşumu.

SORU: aynı kazanç TEK bir eğitim koşumundan alınabilir mi? Literatürdeki
"snapshot ensembling" (Huang ve ark. 2017) fikri: eğitim boyunca farklı
epoch'larda kaydedilen checkpoint'ler farklı yerel çözümlerdir ve
birleştirilebilir.

BU PROJEDE ŞÜPHELİ, ÇÜNKÜ: §18.23 ve tüm faz17/faz23 koşumları gösteriyor
ki bu rejimde en iyi epoch neredeyse HER ZAMAN 1, ve val_loss sonraki
epoch'larda MONOTON ARTIYOR. Yani epoch 2..8 checkpoint'leri sadece "farklı"
değil, muhtemelen "daha kötü". İyi bir modeli giderek kötüleşen modellerle
ortalamak genelde ZARAR verir.

Bu yüzden öngörü NEGATİF: epoch topluluğu, tohum topluluğunun kazancını
vermemeli. Ama ölçüm ucuz (tek eğitim koşumu) ve cevap gerçekten bilinmiyor;
üstelik NEGATİF sonuç da değerli -- "tohum topluluğunun bedeli gerçekten
3 koşum, kısayolu yok" demek olur.

Ek olarak ölçülür: hangi epoch ÇİFTİ/ÜÇLÜSÜ en iyi? Eğer sadece erken
epoch'lar (1-2-3) iyi sonuç veriyorsa, kısmi bir kısayol var demektir.
"""
import argparse
import itertools
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
from worldmodel.learned_dynamics.state_repr import (
    TRANSIENT_STATE_DIM, SCALAR_TARGET_FIELDS, build_state_vector,
)
from worldmodel.learned_dynamics.rollout_evaluate import _load_test_trajectories

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALPHA, LR, COV_WEIGHT = 0.221, 1e-5, 0.04


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(BASE_DIR, "data", "transient_dataset_v3_lag"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=240)
    ap.add_argument("--out-dir", default=os.path.join(BASE_DIR, "models", "faz34_epochlar"))
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "logs", "faz34_epoch_toplulugu.log"))
    ap.add_argument("--results-json", default=os.path.join(BASE_DIR, "logs", "faz34_sonuc.json"))
    args = ap.parse_args()

    def log(msg):
        print(msg, flush=True)
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    device = torch.device("cpu")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    npz = os.path.join(args.data, "dataset.npz")
    os.makedirs(args.out_dir, exist_ok=True)

    log(f"\n{'#' * 96}\nFAZ 34 -- epoch (snapshot) topluluğu | veri={os.path.basename(args.data)} "
        f"| tohum={args.seed}\n{'#' * 96}")

    train_ds = TransientDynamicsDataset(npz, split="train")
    val_ds = TransientDynamicsDataset(npz, split="val", norm_stats=train_ds.norm_stats)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    norm = train_ds.norm_stats
    norm.save(os.path.join(args.out_dir, "norm_stats.json"))

    enc = Encoder(state_dim=TRANSIENT_STATE_DIM, hidden_dim=DEFAULT_HIDDEN_DIM,
                  embedding_dim=DEFAULT_EMBEDDING_DIM).to(device)
    tgt = Encoder(state_dim=TRANSIENT_STATE_DIM, hidden_dim=DEFAULT_HIDDEN_DIM,
                  embedding_dim=DEFAULT_EMBEDDING_DIM).to(device)
    tgt.load_state_dict(enc.state_dict())
    for p in tgt.parameters():
        p.requires_grad_(False)
    gp = GoalConditionedPredictor(embedding_dim=DEFAULT_EMBEDDING_DIM,
                                  hidden_dim=DEFAULT_HIDDEN_DIM, fixed_alpha=ALPHA).to(device)
    dec = DecoderHead(embedding_dim=DEFAULT_EMBEDDING_DIM, hidden_dim=DEFAULT_HIDDEN_DIM).to(device)
    opt = torch.optim.Adam(list(enc.parameters()) + list(gp.parameters()) + list(dec.parameters()),
                           lr=LR)

    val_gecmis = {}
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        enc.train(); gp.train(); dec.train()
        toplam, nb = 0.0, 0
        for batch in train_loader:
            state = batch["state"].to(device)
            action = batch["action"].to(device)
            next_state = batch["next_state"].to(device)
            baseline_state = batch["baseline_state"].to(device)
            base_t = scalars_to_tensor(batch["base_scalars"], norm).to(device)
            drug_t = scalars_to_tensor(batch["drug_scalars"], norm).to(device)
            taban_t = scalars_to_tensor(batch["baseline_scalars"], norm).to(device)
            base_t, drug_t = base_t - taban_t, drug_t - taban_t

            z = enc(state) - enc(baseline_state)
            z_base = torch.zeros_like(z)
            pred, _ = gp(z, z_base, action)
            with torch.no_grad():
                hedef = tgt(next_state) - tgt(baseline_state)
            kayip = (torch.nn.functional.mse_loss(pred, hedef)
                     + VARIANCE_LOSS_WEIGHT * variance_regularization(z)
                     + 0.5 * (torch.nn.functional.mse_loss(dec(z), base_t)
                              + torch.nn.functional.mse_loss(dec(pred), drug_t))
                     + COV_WEIGHT * covariance_regularization(z))
            opt.zero_grad(); kayip.backward(); opt.step()
            update_target_encoder(tgt, enc, momentum=0.99)
            toplam += kayip.item(); nb += 1

        enc.eval(); gp.eval(); dec.eval()
        vs, vn = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                state = batch["state"].to(device)
                baseline_state = batch["baseline_state"].to(device)
                z = enc(state) - enc(baseline_state)
                pred, _ = gp(z, torch.zeros_like(z), batch["action"].to(device))
                hedef = tgt(batch["next_state"].to(device)) - tgt(baseline_state)
                vs += torch.nn.functional.mse_loss(pred, hedef).item(); vn += 1
        val = vs / max(vn, 1)
        val_gecmis[epoch] = val

        ed = os.path.join(args.out_dir, f"epoch{epoch}")
        os.makedirs(ed, exist_ok=True)
        torch.save(enc.state_dict(), os.path.join(ed, "encoder.pt"))
        torch.save(gp.state_dict(), os.path.join(ed, "goal_predictor.pt"))
        torch.save(dec.state_dict(), os.path.join(ed, "decoder.pt"))
        log(f"  epoch {epoch}/{args.epochs}: train={toplam / max(nb, 1):.5f} val={val:.5f} "
            f"({time.time() - t0:.0f} sn) -> {os.path.basename(ed)}")

    # ---------------- DEĞERLENDİRME: her epoch ayrı + kombinasyonlar ----------
    log("\n  epoch checkpoint'leri değerlendiriliyor...")
    trajs = _load_test_trajectories(npz)
    std = np.array([norm.scalar_target_std[f] for f in SCALAR_TARGET_FIELDS], dtype=float)

    def epoch_yukle(e):
        E = Encoder(state_dim=TRANSIENT_STATE_DIM, hidden_dim=DEFAULT_HIDDEN_DIM,
                    embedding_dim=DEFAULT_EMBEDDING_DIM)
        G = GoalConditionedPredictor(embedding_dim=DEFAULT_EMBEDDING_DIM,
                                     hidden_dim=DEFAULT_HIDDEN_DIM, fixed_alpha=ALPHA)
        D = DecoderHead(embedding_dim=DEFAULT_EMBEDDING_DIM, hidden_dim=DEFAULT_HIDDEN_DIM)
        ed = os.path.join(args.out_dir, f"epoch{e}")
        for ad, m in [("encoder", E), ("goal_predictor", G), ("decoder", D)]:
            m.load_state_dict(torch.load(os.path.join(ed, ad + ".pt"), map_location=device))
            m.eval()
        return E, G, D

    modeller = {e: epoch_yukle(e) for e in range(1, args.epochs + 1)}
    tahmin = {e: [] for e in modeller}
    gercek = []
    with torch.no_grad():
        for fr in trajs:
            s0 = build_state_vector(fr[0]["traj_p"], fr[0]["traj_v"], fr[0]["patient_covariates"],
                                    current_hr=fr[0]["current_hr"])
            s0t = torch.from_numpy(norm.normalize_state(s0).astype(np.float32)).unsqueeze(0)
            taban = np.array([fr[0]["scalars"][f] for f in SCALAR_TARGET_FIELDS], dtype=float)
            L = min(args.max_steps, len(fr) - 1)
            aksiyonlar = [norm.normalize_action(
                np.array([[fr[st]["conc_mg_L"]]], dtype=np.float32)).astype(np.float32)
                for st in range(1, L + 1)]
            for e, (E, G, D) in modeller.items():
                z = E(s0t) - E(s0t)
                zb = torch.zeros_like(z)
                seri = []
                for a in aksiyonlar:
                    z, _ = G(z, zb, torch.from_numpy(a))
                    seri.append(taban + D(z).numpy()[0] * std)
                tahmin[e].append(np.asarray(seri))
            gercek.append(np.array([[fr[st]["scalars"][f] for f in SCALAR_TARGET_FIELDS]
                                    for st in range(1, L + 1)], dtype=float))

    def mae(uyeler):
        out = {f: [] for f in SCALAR_TARGET_FIELDS}
        for ti in range(len(gercek)):
            P = np.mean([tahmin[e][ti] for e in uyeler], axis=0)
            for j, f in enumerate(SCALAR_TARGET_FIELDS):
                out[f].append(float(np.mean(np.abs(gercek[ti][:, j] - P[:, j]))))
        return {f: float(np.mean(v)) for f, v in out.items()}

    log(f"\n  {'epoch':<12} {'val_loss':>9} " + " ".join(f"{f:>9}" for f in SCALAR_TARGET_FIELDS))
    tekil = {}
    for e in modeller:
        tekil[e] = mae([e])
        log(f"  {'epoch ' + str(e):<12} {val_gecmis[e]:>9.5f} "
            + " ".join(f"{tekil[e][f]:>9.4f}" for f in SCALAR_TARGET_FIELDS))

    en_iyi_e = min(val_gecmis, key=val_gecmis.get)
    log(f"\n  val_loss'a göre seçilen epoch: {en_iyi_e} (üretimde kullanılan bu)")

    log(f"\n  {'kombinasyon':<22} " + " ".join(f"{f:>9}" for f in SCALAR_TARGET_FIELDS)
        + "     (epoch " + str(en_iyi_e) + "'e göre %)")
    adaylar = [tuple(range(1, k + 1)) for k in range(2, args.epochs + 1)]
    adaylar += [(1, 2), (1, 3), (1, 2, 3), (1, 2, 3, 4), (1, 4, 8), (2, 4, 6, 8)]
    gorulen, kayit = set(), {}
    for komb in adaylar:
        komb = tuple(sorted(set(k for k in komb if k in modeller)))
        if len(komb) < 2 or komb in gorulen:
            continue
        gorulen.add(komb)
        m = mae(komb)
        kayit[str(komb)] = m
        log(f"  {str(komb):<22} " + " ".join(f"{m[f]:>9.4f}" for f in SCALAR_TARGET_FIELDS)
            + "   " + " ".join(f"{100 * (m[f] - tekil[en_iyi_e][f]) / tekil[en_iyi_e][f]:>+6.1f}%"
                               for f in SCALAR_TARGET_FIELDS))

    log("\n  HÜKÜM: herhangi bir kombinasyon epoch " + str(en_iyi_e) +
        "'i 5 alanda da geçiyorsa epoch topluluğu ucuz bir kısayol demektir.")
    with open(args.results_json, "w", encoding="utf-8") as f:
        json.dump({"data": args.data, "seed": args.seed, "val_gecmis": val_gecmis,
                   "tekil": {str(k): v for k, v in tekil.items()},
                   "kombinasyonlar": kayit, "val_secilen_epoch": en_iyi_e}, f, indent=2)
    log(f"  kaydedildi: {args.results_json}")


if __name__ == "__main__":
    main()
