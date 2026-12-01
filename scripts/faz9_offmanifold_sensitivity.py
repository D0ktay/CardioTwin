"""
Faz 9 -- "Off-manifold amplification" (L-hat) tanısı, arXiv:2607.10362'den
uyarlandı (bkz. 4 Eylül 2026 araştırma oturumu). Amaç: DEVIR_RAPORU.md
§4.1'in "çözülmemiş tasarım sorunu" dediği şeye (val_loss, rollout
doğruluğuyla TERS KORELE) alternatif, ucuz bir tanı ölçütünün BU projenin
KENDİ model ailesinde gerçekten iş görüp görmediğini ölçmek.

FİKİR: embedding_t'yi küçük bir gürültüyle (öğrenim verisinin manifoldu
dışına iten bir bozulma) perturbe edip, GoalConditionedPredictor'ın buna
ne kadar duyarlı (Jacobian-benzeri, sonlu-fark hassasiyeti) tepki verdiğini
ölç. Makalenin bulgusu: bu duyarlılık, kontrol/rollout başarısıyla val_loss'tan
ÇOK daha güçlü korele (rank-korelasyon 0.62 vs 0.024).

BU SCRIPT NE YAPIYOR: birden fazla ZATEN EĞİTİLMİŞ checkpoint'te (farklı
mimari/veri/tarif) bu duyarlılığı ölçüp, projenin KENDİ ölçtüğü (README.md/
DEVIR_RAPORU.md'de belgeli) rollout doğruluğuyla (persistence'ın yüzdesi)
karşılaştırıyor -- amaç YENİ bir eğitim değil, mevcut kanıtla bu fikrin
İŞE YARAYIP YARAMADIĞINI ucuza sınamak.

KULLANIM:
    python scripts/faz9_offmanifold_sensitivity.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from worldmodel.learned_dynamics.model import (
    Encoder, DualStreamEncoder, GoalConditionedPredictor,
)
from worldmodel.learned_dynamics.transient_dataset import TransientDynamicsDataset
from worldmodel.learned_dynamics.state_repr import NormStats

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (etiket, model_dizini, veri_dizini, bilinen_rollout_EF_persistence_yuzdesi)
# EF secildi -- tum modellerde OLCULMUS, karsilastirilabilir tek alan.
CHECKPOINTS = [
    ("v3 (eski fizik)", "models/dynamics_jepa3_goal_joint_seed0", "data/transient_dataset_large", 41.0),
    ("v2 (delta, eski fizik)", "models/dynamics_jepa2_joint_seed0", "data/transient_dataset_large", None),
    ("v4/jepa21 (yeni fizik+lag, delta-emb)", "models/jepa21", "data/transient_dataset_v3_lag", 36.0),
    ("v5-eski (dual-stream, v2newphys)", "models/dynamics_jepa4_dual_stream_newphys_seed0",
     "data/transient_dataset_v2_newphys", 35.0),
]


def load_encoder_predictor(dirpath, device):
    with open(os.path.join(dirpath, "model_config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    encoder_cls = DualStreamEncoder if cfg.get("dual_stream") else Encoder
    enc_kwargs = dict(state_dim=cfg["state_dim"], hidden_dim=cfg["hidden_dim"], embedding_dim=cfg["embedding_dim"])
    if cfg.get("dual_stream"):
        enc_kwargs["covariate_dim"] = cfg.get("covariate_dim", 14)
        enc_kwargs["patient_hidden_dim"] = cfg.get("patient_hidden_dim", 32)
    enc = encoder_cls(**enc_kwargs).to(device)
    enc.load_state_dict(torch.load(os.path.join(dirpath, "encoder.pt"), map_location=device))
    pred = GoalConditionedPredictor(embedding_dim=cfg["embedding_dim"], hidden_dim=cfg["hidden_dim"],
                                     fixed_alpha=cfg.get("fixed_alpha")).to(device)
    pred_path = os.path.join(dirpath, "goal_predictor.pt")
    if not os.path.exists(pred_path):
        return None, None, cfg
    pred.load_state_dict(torch.load(pred_path, map_location=device))
    enc.eval(); pred.eval()
    return enc, pred, cfg


def offmanifold_sensitivity(enc, pred, val_loader, device, n_batches=20, eps=0.1, n_dirs=8):
    """
    ILK DENEME (embedding'i perturbe et) DEJENERE CIKTI: GoalConditionedPredictor
    goal_embedding = baseline + goal_net(action) hesaplarken embedding_t'ye HIC
    bakmiyor, yani predictor'in embedding'e gore ciktisi TAM OLARAK dogrusal
    (1-alpha) katsayili -- olculen "hassasiyet" HER ZAMAN sabit |1-alpha|,
    hicbir bilgi tasimiyor (bkz. bu script'in ilk calistirilmasinda std=0.0000
    cikmasi, v3/jepa21/v5 icin sirasiyla tam 0.3/0.779/0.3 = 1-alpha degerleri).

    BU YUZDEN: perturbasyonu ENCODER'A tasidik. State vektorunu egitim
    dagiliminin KENARINA/DISINA iten bir yonde olcekleyip (traj_p/traj_v
    genligini buyuterek -- "asiri/anormal bir P-V egrisi" simulasyonu),
    encoder ciktisinin (embedding) ne kadar ORANTISIZ buyudugunu olcuyoruz.
    DUSUK deger = encoder, veri-disi girdilerde DAHA KARARLI/DOGRUSAL
    davraniyor (ekstrapolasyonda daha guvenilir).
    """
    torch.manual_seed(0)
    vals = []
    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if i >= n_batches:
                break
            state = batch["state"].to(device)
            base_emb = enc(state)
            for scale_factor in [1.05, 1.10, 1.20, 1.40]:
                # Sadece trajectory blogunu (ilk 200 boyut -- traj_p+traj_v)
                # olcekle; hasta kovaryatlarina (SONRAKI 14/15 boyut) dokunma --
                # onlar zaten normalize, "asiri" bir P-V egrisi simule etmek
                # istiyoruz, gecersiz bir hasta profili degil.
                perturbed_state = state.clone()
                perturbed_state[:, :200] = perturbed_state[:, :200] * scale_factor
                pert_emb = enc(perturbed_state)
                # eps = perturbasyonun GERCEK buyuklugu (olceklemenin state'i
                # ne kadar degistirdigi) -- boylece farkli scale_factor'ler
                # AYNI birimde karsilastirilabilir (birim-basina hassasiyet).
                eps = (perturbed_state - state).norm(dim=-1).clamp(min=1e-8)
                sensitivity = (pert_emb - base_emb).norm(dim=-1) / eps
                vals.append(sensitivity.mean().item())
    return float(np.mean(vals)), float(np.std(vals))


def main():
    device = torch.device("cpu")
    print(f"{'model':45s} {'L_hat (ort±std)':22s} {'bilinen EF rollout %':20s}")
    print("-" * 90)
    sonuclar = []
    for label, dirpath, data_dir, known_ef in CHECKPOINTS:
        full_dir = os.path.join(BASE_DIR, dirpath)
        full_data = os.path.join(BASE_DIR, data_dir)
        if not os.path.exists(os.path.join(full_dir, "model_config.json")):
            print(f"{label:45s} ATLANDI (checkpoint yok: {dirpath})")
            continue
        enc, pred, cfg = load_encoder_predictor(full_dir, device)
        if enc is None:
            print(f"{label:45s} ATLANDI (goal_predictor.pt yok -- delta mimarisi, farklı sınıf)")
            continue
        npz_path = os.path.join(full_data, "dataset.npz")
        if not os.path.exists(npz_path):
            print(f"{label:45s} ATLANDI (veri yok: {data_dir})")
            continue
        norm_stats = NormStats.load(os.path.join(full_dir, "norm_stats.json"))
        val_ds = TransientDynamicsDataset(npz_path, split="val", norm_stats=norm_stats)
        from torch.utils.data import DataLoader
        val_loader = DataLoader(val_ds, batch_size=32, shuffle=True)
        mean_l, std_l = offmanifold_sensitivity(enc, pred, val_loader, device)
        known_str = f"%{known_ef:.0f}" if known_ef is not None else "?"
        print(f"{label:45s} {mean_l:8.4f}±{std_l:.4f}        {known_str:20s}")
        sonuclar.append((label, mean_l, known_ef))

    print()
    print("Not: DUSUK L_hat = predictor rollout'un surukleyecegi 'veri-disi' bolgede DAHA KARARLI.")
    print("Beklenti (literatur): dusuk L_hat <-> dusuk (iyi) rollout hata yuzdesi.")
    gecerli = [(l, ef) for _, l, ef in sonuclar if ef is not None]
    if len(gecerli) >= 2:
        import scipy.stats as ss
        ls, efs = zip(*gecerli)
        rho, p = ss.spearmanr(ls, efs)
        print(f"\nSpearman(L_hat, EF-rollout-yuzdesi) = {rho:.3f} (p={p:.3f}, n={len(gecerli)})")
        print("(pozitif ve anlamli ise: yuksek L_hat -> yuksek/kotu rollout hatasi -- beklenti dogrulanir)")


if __name__ == "__main__":
    main()
