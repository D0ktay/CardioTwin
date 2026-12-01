"""
Faz 23 -- Hasta bilgisini DİNAMİĞE değil OKUMAYA (decode) vermek
================================================================

SORU: Şimdiye kadar denenen üç hasta-koşullandırma yolu da DİNAMİĞE
dokundu ve üçü de başarısız oldu:

  * `FiLMDualStreamEncoder` (encoder tarafı)   -> faz17 C/D: eşiği geçemedi
  * `PatientGoalPredictor`  (tahminci tarafı)  -> faz17 B: v3_lag'de kazandı,
                                                  v5'te TERSİNE DÖNDÜ
  * eski mutlak-gömülü `DualStreamEncoder`     -> faz22: KATASTROFİK
                                                  (persistence'ın altında)

Bunun yapısal bir nedeni var: §2.5'te ölçüldü ki D-JEPA'nın deltası
`z_{t+1} = (1-α)z_t + α·goal_net(a_t)`, yani YALNIZCA doz dizisinin
fonksiyonu -- hasta bilgisini dinamiğe sokmak, çalışan bir mekanizmayı
bozma riski taşıyor.

BU DENEY FARKLI BİR YERE DOKUNUYOR: dinamik (encoder + predictor + α +
rollout) AYNEN KALIYOR. Yalnızca decoder, yani "bu normalize edilmiş
embedding değişimi BU hastada kaç birimlik fiziksel değişime karşılık
gelir" eşlemesi hastaya göre kalibre ediliyor.

GEREKÇE (ölçülmüş, faz16): doz kontrol edildikten sonra hasta
kovaryatlarının açıkladığı EK varyans EDV'de +0.192, ESV'de +0.138 R²,
nabızda -0.002 (sıfır). EDV/ESV (sol karıncığın -- kalbin vücuda kan
pompalayan ana odacığının -- dolum ve boşalma sonu hacimleri) MUTLAK
ölçekli, vücut büyüklüğüne bağlı büyüklükler: aynı yüzdelik değişim büyük
ve küçük hastada farklı mL demektir. Bu tam olarak bir OKUMA kalibrasyonu
problemidir, bir dinamik problemi değil.

ÖNGÖRÜ (deneyden ÖNCE yazıldı, yanlışlanabilir olsun diye):
  1. F (çarpımsal decoder) EDV ve ESV'de kazanmalı, nabızda NÖTR kalmalı.
  2. G (concat decoder) F'den KÖTÜ olmalı -- çünkü `net([0,c]) ≠ 0`
     olabildiği için "ilaç yokken taban" değişmezini bozabiliyor
     (faz12'nin nabızda -%226 yapan hatasının okuma katmanı karşılığı).
  Öngörü 2 tutmazsa "değişmez koruma" açıklamamız YANLIŞ demektir.

REJİM: faz17 ile BİREBİR aynı (v3_lag/jepa21 tarifi: fark-gömülü,
delta-decoder, alpha=0.221, lr=1e-5, kovaryans=0.04, 240 adım). Eğitim
döngüsü faz17'den KOPYALANDI, tek fark decoder çağrılarına kovaryatın
geçmesi -- böylece fark kesin olarak bu değişikliğe atfedilebilir.

SIZINTI: faz18 denetimiyle aynı -- rollout yalnızca frame 0'ın durumunu
(ilaç ÖNCESİ taban) ve `conc_mg_L`'yi (PK modelinden gelen aksiyon)
kullanır. Kovaryatlar da frame 0'ın state vektöründen okunur (yaş/kilo/
bazal değerler -- hepsi ilaç verilmeden ÖNCE bilinen, gerçek klinikte de
elde olan bilgiler). t>0'daki hiçbir CircAdapt çıktısı girdiye girmez.
"""
import argparse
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
from worldmodel.learned_dynamics.model_v5 import (
    CovariateDecoderHead, ConcatCovariateDecoderHead, MaskedConcatDecoderHead,
    SharedTrunkCovariateDecoderHead,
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
COVARIATE_OFFSET = 200
ALPHA = 0.221
LR = 1e-5
COV_WEIGHT = 0.04

_ORTAK = dict(embedding_dim=DEFAULT_EMBEDDING_DIM, hidden_dim=DEFAULT_HIDDEN_DIM)

# varyant -> (decoder fabrikası, decoder kovaryat alıyor mu)
# H_dec_maskeli: kazanç YALNIZCA faz16'nın kovaryat sinyali ÖLÇTÜĞÜ alanlarda
# açık (EDV +0.192, ESV +0.138, CO +0.032 R²); EF ve nabız maskeli, çünkü
# nabızda sinyal SIFIR (-0.002) ve faz24 orada 3/3 tohumda kötüleşme ölçtü.
VARYANTLAR = {
    "A_temel":          (lambda: DecoderHead(**_ORTAK), False),
    "F_dec_carpimsal":  (lambda: CovariateDecoderHead(covariate_dim=PATIENT_COVARIATE_DIM,
                                                      **_ORTAK), True),
    "G_dec_toplamsal":  (lambda: ConcatCovariateDecoderHead(covariate_dim=PATIENT_COVARIATE_DIM,
                                                            **_ORTAK), True),
    "H_dec_maskeli":    (lambda: CovariateDecoderHead(covariate_dim=PATIENT_COVARIATE_DIM,
                                                      active_fields=["edv", "esv", "co"],
                                                      **_ORTAK), True),
    # I: faz23'un KENDI ara sonucundan dogdu -- G (tam concat) EDV'de -%21,
    # ESV'de -%9 kazandirdi ama nabzi +%338 bozdu. Demek ki sorun TOPLAMSAL
    # BICIM degil, kovaryatin sinyalin OLMADIGI alanlara da gitmesi. I, concat
    # yolunu yalnizca EDV/ESV/CO cikislarina baglar; EF/nabiz kovaryati HIC gormez.
    "I_maskeli_concat": (lambda: MaskedConcatDecoderHead(covariate_dim=PATIENT_COVARIATE_DIM,
                                                         **_ORTAK), True),
    # J: I'de CO %11 kotulesti; CO'nun kovaryat sinyali zaten en zayifi
    # (+0.032 R2). Kovaryati YALNIZCA EDV/ESV'ye vererek CO'yu da korur.
    "J_yalniz_edv_esv": (lambda: MaskedConcatDecoderHead(covariate_dim=PATIENT_COVARIATE_DIM,
                                                         kovaryatli_alanlar=("edv", "esv"),
                                                         **_ORTAK), True),
    # K: I'de nabiz hala +%58 kotuydu. Hipotez: kalan sizinti PAYLASILAN
    # ENCODER uzerinden. detach o yolu kapatir -- hipotezin dogrudan sinavi.
    "K_detach_encoder": (lambda: MaskedConcatDecoderHead(covariate_dim=PATIENT_COVARIATE_DIM,
                                                         kovaryatli_alanlar=("edv", "esv"),
                                                         embedding_detach=True,
                                                         **_ORTAK), True),
    # L: KARISTIRICI KONTROLU. J ile AYNI bolme, ama kovaryat YOK. J'nin
    # nabizdaki hasari bolmeden mi kovaryattan mi geliyor, bunu ayirir.
    # L'de de nabiz bozuluyorsa suclu BOLME, kovaryat degil.
    "L_bolme_kontrolu": (lambda: MaskedConcatDecoderHead(covariate_dim=PATIENT_COVARIATE_DIM,
                                                         kovaryatli_alanlar=("edv", "esv"),
                                                         kovaryatsiz_kontrol=True,
                                                         **_ORTAK), True),
    # M: L kontrolunun sonucundan dogdu. L, kovaryat OLMADAN da nabzi bozdu
    # (+%45) -- yani suclu BOLME. M, A_temel'in PAYLASILAN govdesini korur
    # ve kovaryati yalnizca EDV/ESV cikisina EK bir duzeltme olarak verir.
    "M_paylasilan_govde": (lambda: SharedTrunkCovariateDecoderHead(
        covariate_dim=PATIENT_COVARIATE_DIM, **_ORTAK), True),
}


def _kur(varyant, state_dim, device):
    enc_cls = lambda: Encoder(state_dim=state_dim, hidden_dim=DEFAULT_HIDDEN_DIM,
                              embedding_dim=DEFAULT_EMBEDDING_DIM)
    encoder = enc_cls().to(device)
    target_encoder = enc_cls().to(device)
    target_encoder.load_state_dict(encoder.state_dict())
    for p in target_encoder.parameters():
        p.requires_grad_(False)
    gp = GoalConditionedPredictor(embedding_dim=DEFAULT_EMBEDDING_DIM,
                                  hidden_dim=DEFAULT_HIDDEN_DIM, fixed_alpha=ALPHA).to(device)
    dec = VARYANTLAR[varyant][0]().to(device)
    return encoder, target_encoder, gp, dec


def _coz(dec, varyant, z, cov):
    """Decoder çağrısı -- kovaryat alan varyantlarda cov geçilir."""
    return dec(z, cov) if VARYANTLAR[varyant][1] else dec(z)


def egit_ve_degerlendir(varyant, seed, data_dir, out_dir, epochs, max_steps, log):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cpu")
    npz = os.path.join(data_dir, "dataset.npz")

    train_ds = TransientDynamicsDataset(npz, split="train")
    val_ds = TransientDynamicsDataset(npz, split="val", norm_stats=train_ds.norm_stats)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    norm = train_ds.norm_stats
    os.makedirs(out_dir, exist_ok=True)
    norm.save(os.path.join(out_dir, "norm_stats.json"))

    encoder, target_encoder, gp, dec = _kur(varyant, TRANSIENT_STATE_DIM, device)
    opt = torch.optim.Adam(list(encoder.parameters()) + list(gp.parameters())
                           + list(dec.parameters()), lr=LR)

    best_val, best_epoch, diverged = float("inf"), -1, False
    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        encoder.train(); gp.train(); dec.train()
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
            cov = state[:, COVARIATE_OFFSET:COVARIATE_OFFSET + PATIENT_COVARIATE_DIM]

            # D-JEPA: fark gömülüsü, iki geçiş de gradyan taşır (ikiz ağ).
            z = encoder(state) - encoder(baseline_state)
            z_base = torch.zeros_like(z)
            pred, _ = gp(z, z_base, action)
            with torch.no_grad():
                hedef = target_encoder(next_state) - target_encoder(baseline_state)

            kayip = (torch.nn.functional.mse_loss(pred, hedef)
                     + VARIANCE_LOSS_WEIGHT * variance_regularization(z)
                     + 0.5 * (torch.nn.functional.mse_loss(_coz(dec, varyant, z, cov), base_t)
                              + torch.nn.functional.mse_loss(_coz(dec, varyant, pred, cov), drug_t))
                     + COV_WEIGHT * covariance_regularization(z))
            opt.zero_grad()
            kayip.backward()
            opt.step()
            update_target_encoder(target_encoder, encoder, momentum=0.99)
            toplam += kayip.item(); nb += 1

        ort = toplam / max(nb, 1)
        if not np.isfinite(ort) or ort > 1e6:
            diverged = True
            log(f"      seed {seed} {varyant}: epoch {epoch} IRAKSADI, duruluyor")
            break

        encoder.eval(); gp.eval(); dec.eval()
        vs, vn = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                state = batch["state"].to(device)
                baseline_state = batch["baseline_state"].to(device)
                z = encoder(state) - encoder(baseline_state)
                pred, _ = gp(z, torch.zeros_like(z), batch["action"].to(device))
                hedef = target_encoder(batch["next_state"].to(device)) - target_encoder(baseline_state)
                vs += torch.nn.functional.mse_loss(pred, hedef).item(); vn += 1
        val = vs / max(vn, 1)
        if val < best_val:
            best_val, best_epoch = val, epoch
            torch.save(encoder.state_dict(), os.path.join(out_dir, "encoder.pt"))
            torch.save(gp.state_dict(), os.path.join(out_dir, "goal_predictor.pt"))
            torch.save(dec.state_dict(), os.path.join(out_dir, "decoder.pt"))
        log(f"      seed {seed} {varyant}: epoch {epoch}/{epochs} "
            f"train={ort:.5f} val={val:.5f} {'*' if best_epoch == epoch else ' '} "
            f"({time.time() - t_ep:.0f} sn)")

    with open(os.path.join(out_dir, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump({"embedding_dim": DEFAULT_EMBEDDING_DIM, "hidden_dim": DEFAULT_HIDDEN_DIM,
                   "state_dim": TRANSIENT_STATE_DIM, "fixed_alpha": ALPHA,
                   "delta_embedding": True, "delta_decoder": True,
                   "covariate_decoder": type(dec).__name__,
                   "decoder_kovaryat_aliyor": VARYANTLAR[varyant][1],
                   "variant": varyant, "seed": seed, "best_val_loss": best_val,
                   "best_epoch": best_epoch, "diverged_early": diverged}, f, indent=2)

    # --- EN İYİ checkpoint'i diskten YENİDEN yükle (bellekteki son epoch DEĞİL)
    encoder2, _, gp2, dec2 = _kur(varyant, TRANSIENT_STATE_DIM, device)
    for ad, m in [("encoder", encoder2), ("goal_predictor", gp2), ("decoder", dec2)]:
        m.load_state_dict(torch.load(os.path.join(out_dir, ad + ".pt"), map_location=device))
        m.eval()

    test_trajs = _load_test_trajectories(npz)
    per_traj = {f: [] for f in SCALAR_TARGET_FIELDS}
    with torch.no_grad():
        for fr in test_trajs:
            s0 = build_state_vector(fr[0]["traj_p"], fr[0]["traj_v"], fr[0]["patient_covariates"],
                                    current_hr=fr[0]["current_hr"])
            s0n = norm.normalize_state(s0).astype(np.float32)
            s0t = torch.from_numpy(s0n).unsqueeze(0)
            z = encoder2(s0t) - encoder2(s0t)          # z_0 = 0 (D-JEPA)
            z_base = torch.zeros_like(z)
            cov = torch.from_numpy(
                s0n[COVARIATE_OFFSET:COVARIATE_OFFSET + PATIENT_COVARIATE_DIM]).unsqueeze(0)
            taban = [fr[0]["scalars"][f] for f in SCALAR_TARGET_FIELDS]
            # DECODE-DELTA: okunan DEĞİŞİM = dec(z_t) - dec(z_0). z_0 = 0 olduğu
            # için mevcut DecoderHead'de dec(0) da öğrenilmiş olarak ~0'dır ve
            # faz17 bunu ihmal ediyordu. Kovaryat alan decoder'da dec(0,c) sıfır
            # OLMAYABİLİR (concat varyantında kesinlikle değil), o yüzden farkı
            # AÇIKÇA alıyoruz -- her üç varyant için de AYNI formül kullanılıyor,
            # yani kıyas adil kalıyor.
            taban_cozum = _coz(dec2, varyant, z_base, cov).numpy()[0]
            h = {f: [] for f in SCALAR_TARGET_FIELDS}
            for st in range(1, min(max_steps, len(fr) - 1) + 1):
                a = norm.normalize_action(
                    np.array([[fr[st]["conc_mg_L"]]], dtype=np.float32)).astype(np.float32)
                z, _ = gp2(z, z_base, torch.from_numpy(a))
                cikti = _coz(dec2, varyant, z, cov).numpy()[0]
                for i, f in enumerate(SCALAR_TARGET_FIELDS):
                    tahmin = taban[i] + float(cikti[i] - taban_cozum[i]) * norm.scalar_target_std[f]
                    h[f].append(abs(fr[st]["scalars"][f] - tahmin))
            for f in SCALAR_TARGET_FIELDS:
                per_traj[f].append(float(np.mean(h[f])))
    return {f: np.array(v) for f, v in per_traj.items()}, best_val, best_epoch, diverged


def cliffs_delta(x, y):
    """P(x>y) - P(x<y). Negatif = x daha KÜÇÜK (hata için DAHA İYİ)."""
    x, y = np.asarray(x), np.asarray(y)
    return ((x[:, None] > y[None, :]).sum() - (x[:, None] < y[None, :]).sum()) / (len(x) * len(y))


def main():
    global LR                      # argparse varsayilanindan ONCE bildirilmeli
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(BASE_DIR, "data", "transient_dataset_v5"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=LR,
                    help="öğrenme oranı; varsayılan 1e-5 = jepa21/üretim tarifi. "
                         "DEĞİŞTİRİLİRSE sonuçlar üretim tarifiyle kıyaslanamaz.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--max-steps", type=int, default=240)
    ap.add_argument("--variants", nargs="+", default=list(VARYANTLAR))
    ap.add_argument("--out-root", default=os.path.join(BASE_DIR, "models", "faz23"))
    ap.add_argument("--results-json", default=os.path.join(BASE_DIR, "logs", "faz23_sonuc.json"))
    args = ap.parse_args()
    LR = args.lr

    os.makedirs(os.path.dirname(args.results_json), exist_ok=True)
    log_yolu = args.results_json.replace(".json", ".log")

    def log(msg):
        print(msg, flush=True)
        with open(log_yolu, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    log(f"\n{'=' * 92}\nFAZ 23 -- decoder-kovaryat | veri={os.path.basename(args.data)} "
        f"| epochs={args.epochs} | tohum={args.seeds} | lr={LR:g}\n{'=' * 92}")

    sonuc = {}
    for varyant in args.variants:
        sonuc[varyant] = {}
        for seed in args.seeds:
            t0 = time.time()
            out_dir = os.path.join(args.out_root, f"{varyant}_seed{seed}")
            mae, bv, be, dv = egit_ve_degerlendir(varyant, seed, args.data, out_dir,
                                                  args.epochs, args.max_steps, log)
            sonuc[varyant][seed] = {f: mae[f].tolist() for f in mae}
            log(f"  {varyant} seed{seed}: val={bv:.5f} (epoch {be}) iraksadi={dv} "
                f"| MAE " + " ".join(f"{f}={mae[f].mean():.4f}" for f in SCALAR_TARGET_FIELDS)
                + f" | {(time.time() - t0) / 60:.1f} dk")
            with open(args.results_json, "w", encoding="utf-8") as f:
                json.dump(sonuc, f)

    # --- KIYAS
    if "A_temel" in sonuc and len(sonuc["A_temel"]) > 0:
        log(f"\n{'=' * 92}\nKIYAS -- A_temel'e göre (negatif fark = DAHA İYİ)\n{'=' * 92}")
        for varyant in sonuc:
            if varyant == "A_temel":
                continue
            log(f"\n--- {varyant} ---")
            log(f"  {'alan':<8} {'A (MAE)':>10} {'yeni (MAE)':>11} {'değişim':>9} "
                f"{'ort δ':>8} {'yön':>5}")
            for f in SCALAR_TARGET_FIELDS:
                a_seeds = [np.mean(sonuc["A_temel"][s][f]) for s in sonuc["A_temel"]]
                y_seeds = [np.mean(sonuc[varyant][s][f]) for s in sonuc[varyant]]
                a_all = np.concatenate([sonuc["A_temel"][s][f] for s in sonuc["A_temel"]])
                y_all = np.concatenate([sonuc[varyant][s][f] for s in sonuc[varyant]])
                a_m, y_m = float(np.mean(a_seeds)), float(np.mean(y_seeds))
                degisim = 100.0 * (y_m - a_m) / a_m if a_m else float("nan")
                yon = sum(1 for i in range(min(len(a_seeds), len(y_seeds)))
                          if y_seeds[i] < a_seeds[i])
                log(f"  {f:<8} {a_m:>10.4f} {y_m:>11.4f} {degisim:>+8.1f}% "
                    f"{cliffs_delta(y_all, a_all):>+8.3f} {yon}/{len(y_seeds)}")
        log("\nÖNGÖRÜ KONTROLÜ: F EDV/ESV'de kazanmalı, nabızda nötr; G ise F'den KÖTÜ olmalı.")


if __name__ == "__main__":
    main()
