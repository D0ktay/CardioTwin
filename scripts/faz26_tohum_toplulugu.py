"""
Faz 26 -- Tohum topluluğu (seed ensemble): bedava kazanç var mı?
=================================================================

NEDEN: `faz25` bu projede tohumlar arası oynaklığın BÜYÜK olduğunu ölçtü
(nabızda cv 0.53'e, EF'te 0.33'e kadar; 105 satırın 13'ü tohum seçimine göre
hüküm değiştiriyor). Oynaklık bu kadar büyükse, bağımsız tohumların
ORTALAMASI tek bir tohumdan sistematik olarak daha iyi olmalı -- bu,
istatistiğin en eski ve en güvenilir sonuçlarından biri (varyans azaltma).

Bu projede ŞİMDİYE KADAR HİÇ denenmedi: çok tohumlu koşumlar hep AYRI AYRI
değerlendirilip ortalamaları raporlandı ("3 tohumun ortalama MAE'si"), ama
tohumlar hiç BİRLİKTE tahmin yapmadı.

DİKKAT -- İKİSİ AYNI ŞEY DEĞİL:
  * "tohumların MAE ortalaması" = her model ayrı tahmin eder, hatalar
    ortalanır. Şu ana kadar raporlanan bu.
  * "topluluk MAE'si"          = modeller tahminlerini ortalar, SONRA tek
    bir hata hesaplanır. Bu betiğin ölçtüğü bu. Jensen eşitsizliği gereği
    ikincisi birincisinden KÖTÜ OLAMAZ ve hatalar bağımsız olduğu ölçüde
    belirgin daha iyi olur.

NASIL: FİZİKSEL BİRİMDE ortalama alınır (her model kendi rollout'unu tam
yapar, tahmin ettiği EF/CO/nabız/EDV/ESV değerleri ortalanır).
GÖMÜLÜ (embedding) UZAYINDA ORTALAMA ALMAK YASAK -- farklı tohumların latent
uzayları hizalı değildir, ortalamaları anlamsızdır. Bu betik bunu YAPMAZ.

ÖNGÖRÜ (deneyden önce): kazanç, `faz25`'in ölçtüğü tohum-oynaklığıyla
ORANTILI olmalı -- yani nabız ve EF'te büyük, CO/EDV/ESV'de küçük.
Orantı tutmazsa "varyans azaltma" açıklaması yanlış demektir.
"""
import argparse
import glob
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from worldmodel.learned_dynamics.model import (
    Encoder, GoalConditionedPredictor, DecoderHead, DEFAULT_EMBEDDING_DIM, DEFAULT_HIDDEN_DIM,
)
from worldmodel.learned_dynamics.model_v5 import (
    CovariateDecoderHead, ConcatCovariateDecoderHead, PatientGoalPredictor,
    MaskedConcatDecoderHead, SharedTrunkCovariateDecoderHead,
)
from worldmodel.learned_dynamics.state_repr import (
    TRANSIENT_STATE_DIM, PATIENT_COVARIATE_DIM, SCALAR_TARGET_FIELDS, build_state_vector,
)
from worldmodel.learned_dynamics.dataset import load_norm_stats_or_raise
from worldmodel.learned_dynamics.rollout_evaluate import _load_test_trajectories

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COVARIATE_OFFSET = 200


def _model_yukle(model_dir, data_dir, device):
    """faz17/faz23 şemasındaki checkpoint'i config'ine göre kurar ve yükler."""
    with open(os.path.join(model_dir, "model_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    e_dim = cfg.get("embedding_dim", DEFAULT_EMBEDDING_DIM)
    h_dim = cfg.get("hidden_dim", DEFAULT_HIDDEN_DIM)
    enc = Encoder(state_dim=cfg.get("state_dim", TRANSIENT_STATE_DIM),
                  hidden_dim=h_dim, embedding_dim=e_dim).to(device)

    if cfg.get("patient_goal", False):
        gp = PatientGoalPredictor(embedding_dim=e_dim, hidden_dim=h_dim,
                                  fixed_alpha=cfg["fixed_alpha"],
                                  patient_alpha=cfg.get("patient_alpha", False)).to(device)
    else:
        gp = GoalConditionedPredictor(embedding_dim=e_dim, hidden_dim=h_dim,
                                      fixed_alpha=cfg["fixed_alpha"]).to(device)

    dec_ad = cfg.get("covariate_decoder")
    if dec_ad == "CovariateDecoderHead":
        dec = CovariateDecoderHead(embedding_dim=e_dim, hidden_dim=h_dim,
                                   covariate_dim=PATIENT_COVARIATE_DIM).to(device)
    elif dec_ad == "ConcatCovariateDecoderHead":
        dec = ConcatCovariateDecoderHead(embedding_dim=e_dim, hidden_dim=h_dim,
                                         covariate_dim=PATIENT_COVARIATE_DIM).to(device)
    elif dec_ad == "MaskedConcatDecoderHead":
        # varyant I/J/K/L: aktif alan kumesi ve bayraklar checkpoint'in
        # state_dict'inden TURETILIR -- config'te saklanmadigi icin
        # yukleme sirasinda cikarim yapiliyor (yanlis kurulum sessizce
        # yanlis sayi uretir, o yuzden strict=True ile dogrulaniyor).
        import torch as _t
        _sd = _t.load(os.path.join(model_dir, "decoder.pt"), map_location="cpu")
        _n_kov = _sd["net_sinyalli.4.weight"].shape[0]
        _giris = _sd["net_sinyalli.0.weight"].shape[1]
        _alanlar = ("edv", "esv", "co") if _n_kov == 3 else ("edv", "esv")
        dec = MaskedConcatDecoderHead(embedding_dim=e_dim, hidden_dim=h_dim,
                                      covariate_dim=PATIENT_COVARIATE_DIM,
                                      kovaryatli_alanlar=_alanlar,
                                      kovaryatsiz_kontrol=(_giris == e_dim)).to(device)
    elif dec_ad == "SharedTrunkCovariateDecoderHead":
        dec = SharedTrunkCovariateDecoderHead(embedding_dim=e_dim, hidden_dim=h_dim,
                                              covariate_dim=PATIENT_COVARIATE_DIM).to(device)
    else:
        dec = DecoderHead(embedding_dim=e_dim, hidden_dim=h_dim).to(device)

    for ad, m in [("encoder", enc), ("goal_predictor", gp), ("decoder", dec)]:
        m.load_state_dict(torch.load(os.path.join(model_dir, ad + ".pt"), map_location=device),
                          strict=True)
        m.eval()
    # HER model KENDİ eğitildiği norm_stats ile okunmalı -- tohumlar aynı
    # veriyle eğitildiği için pratikte aynı, ama varsayıma dayanmıyoruz.
    norm = load_norm_stats_or_raise(data_dir, model_dir=model_dir)
    return enc, gp, dec, norm, cfg


def _tahmin_serisi(model, fr, max_steps, device, taban_cikar=True):
    """Tek modelin bir trajectory için adım adım FİZİKSEL BİRİMDE tahminleri.
    Dönen: (n_adim, 5) dizi -- SCALAR_TARGET_FIELDS sırasında."""
    enc, gp, dec, norm, cfg = model
    kov_alan = cfg.get("decoder_kovaryat_aliyor",
                       cfg.get("covariate_decoder") is not None)
    hasta_gp = cfg.get("patient_goal", False)

    s0 = build_state_vector(fr[0]["traj_p"], fr[0]["traj_v"], fr[0]["patient_covariates"],
                            current_hr=fr[0]["current_hr"])
    s0n = norm.normalize_state(s0).astype(np.float32)
    s0t = torch.from_numpy(s0n).unsqueeze(0).to(device)
    z = enc(s0t) - enc(s0t)                     # z_0 = 0 (D-JEPA)
    z_base = torch.zeros_like(z)
    cov = torch.from_numpy(
        s0n[COVARIATE_OFFSET:COVARIATE_OFFSET + PATIENT_COVARIATE_DIM]).unsqueeze(0).to(device)
    taban = np.array([fr[0]["scalars"][f] for f in SCALAR_TARGET_FIELDS], dtype=float)
    std = np.array([norm.scalar_target_std[f] for f in SCALAR_TARGET_FIELDS], dtype=float)

    coz = (lambda zz: dec(zz, cov)) if kov_alan else (lambda zz: dec(zz))
    taban_cozum = (coz(z_base).cpu().numpy()[0] if taban_cikar
                   else np.zeros(len(SCALAR_TARGET_FIELDS)))

    out = []
    for st in range(1, min(max_steps, len(fr) - 1) + 1):
        a = norm.normalize_action(
            np.array([[fr[st]["conc_mg_L"]]], dtype=np.float32)).astype(np.float32)
        a_t = torch.from_numpy(a).to(device)
        z = gp(z, z_base, a_t, cov)[0] if hasta_gp else gp(z, z_base, a_t)[0]
        cikti = coz(z).cpu().numpy()[0]
        out.append(taban + (cikti - taban_cozum) * std)
    return np.asarray(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(BASE_DIR, "data", "transient_dataset_v5"))
    ap.add_argument("--model-dirs", nargs="+", required=True,
                    help="AYNI varyantın farklı tohumları")
    ap.add_argument("--max-steps", type=int, default=240)
    ap.add_argument("--etiket", default="topluluk")
    ap.add_argument("--taban-cozumu-cikarma", action="store_true",
                    help="ÜRETİM okuması: tahmin = taban + dec(z_t)*sd, yani dec(0) "
                         "ÇIKARILMAZ (faz17/faz4 ve canlı jepa21 bunu kullanıyor). "
                         "Varsayılan (kapalı) faz23 okuması: dec(0) çıkarılır.")
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "logs", "faz26_topluluk.log"))
    ap.add_argument("--results-json", default=os.path.join(BASE_DIR, "logs", "faz26_topluluk.json"))
    args = ap.parse_args()

    def log(msg):
        print(msg, flush=True)
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    device = torch.device("cpu")
    log(f"\n{'=' * 96}\nFAZ 26 -- tohum topluluğu | {args.etiket} | "
        f"veri={os.path.basename(args.data)} | {len(args.model_dirs)} model\n{'=' * 96}")

    modeller = [_model_yukle(d, args.data, device) for d in args.model_dirs]
    for d, m in zip(args.model_dirs, modeller):
        log(f"  yüklendi: {os.path.basename(d)}  "
            f"[varyant={m[4].get('variant', '?')}, tohum={m[4].get('seed', '?')}]")

    trajs = _load_test_trajectories(os.path.join(args.data, "dataset.npz"))
    log(f"  test trajectory: {len(trajs)}")

    n = len(modeller)
    tekil = [{f: [] for f in SCALAR_TARGET_FIELDS} for _ in range(n)]
    top = {f: [] for f in SCALAR_TARGET_FIELDS}
    # İŞARETLİ ortalama hata (bias): topluluk asıl burada kazanır --
    # iki model aynı hastada TERS yönlerde yanılıyorsa ortalama onları
    # birbirine götürür. Büyüklük korelasyonu bunu GÖREMEZ.
    isaretli = [{f: [] for f in SCALAR_TARGET_FIELDS} for _ in range(n)]

    with torch.no_grad():
        for fr in trajs:
            seriler = [_tahmin_serisi(m, fr, args.max_steps, device,
                                      taban_cikar=not args.taban_cozumu_cikarma)
                      for m in modeller]
            L = min(len(s) for s in seriler)
            seriler = [s[:L] for s in seriler]
            gercek = np.array([[fr[st]["scalars"][f] for f in SCALAR_TARGET_FIELDS]
                               for st in range(1, L + 1)], dtype=float)
            ort_tahmin = np.mean(seriler, axis=0)
            for i, s in enumerate(seriler):
                for j, f in enumerate(SCALAR_TARGET_FIELDS):
                    tekil[i][f].append(float(np.mean(np.abs(gercek[:, j] - s[:, j]))))
                    isaretli[i][f].append(float(np.mean(s[:, j] - gercek[:, j])))
            for j, f in enumerate(SCALAR_TARGET_FIELDS):
                top[f].append(float(np.mean(np.abs(gercek[:, j] - ort_tahmin[:, j]))))

    log(f"\n  {'alan':<6} {'tohumlar tek tek (MAE)':<34} {'ort. tohum':>11} "
        f"{'EN İYİ tohum':>13} {'TOPLULUK':>10} {'kazanç':>9}")
    ozet = {}
    for f in SCALAR_TARGET_FIELDS:
        tek = [float(np.mean(tekil[i][f])) for i in range(n)]
        t = float(np.mean(top[f]))
        ort_t, en_iyi = float(np.mean(tek)), float(np.min(tek))
        kazanc = 100.0 * (t - ort_t) / ort_t
        ozet[f] = {"tohumlar": tek, "ortalama_tohum": ort_t, "en_iyi_tohum": en_iyi,
                   "topluluk": t, "kazanc_yuzde": kazanc,
                   "en_iyi_tohuma_gore": 100.0 * (t - en_iyi) / en_iyi}
        log(f"  {f:<6} {str([round(x, 4) for x in tek]):<34} {ort_t:>11.4f} "
            f"{en_iyi:>13.4f} {t:>10.4f} {kazanc:>+8.1f}%")

    log(f"\n  EN İYİ TEK TOHUMA göre topluluk (bu daha zorlu bir sınav --")
    log(f"  en iyi tohumu SEÇEBİLDİĞİMİZİ varsayar, ki gerçekte seçemeyiz):")
    for f in SCALAR_TARGET_FIELDS:
        log(f"    {f:<6} {ozet[f]['en_iyi_tohuma_gore']:>+7.1f}%")

    log("\n  ÖNGÖRÜ KONTROLÜ: kazanç, tohum oynaklığıyla orantılı olmalı.")
    log(f"  {'alan':<6} {'tohum cv':>9} {'topluluk kazancı':>18}")
    for f in SCALAR_TARGET_FIELDS:
        tek = np.array(ozet[f]["tohumlar"])
        cv = float(tek.std() / tek.mean()) if tek.mean() else float("nan")
        log(f"  {f:<6} {cv:>9.3f} {ozet[f]['kazanc_yuzde']:>17.1f}%")

    with open(args.results_json, "w", encoding="utf-8") as f:
        json.dump({"data": args.data, "etiket": args.etiket,
                   "model_dirs": args.model_dirs, "ozet": ozet,
                   "tekil_per_traj": [{k: v for k, v in t.items()} for t in tekil],
                   "isaretli_per_traj": [{k: v for k, v in t.items()} for t in isaretli],
                   "uretim_okumasi": bool(args.taban_cozumu_cikarma),
                   "topluluk_per_traj": top}, f)
    log(f"\n  kaydedildi: {args.results_json}")


if __name__ == "__main__":
    main()
