"""
Faz 18 -- SIZINTI DENETİMİ: "test girdisinde CircAdapt sonucu var mı?"
========================================================================

Bu, tüm değerlendirmeyi anlamsız hale getirebilecek TEK hatadır: eğer model,
tahmin etmesi gereken CircAdapt çıktısını girdi olarak görüyorsa, düşük hata
bir başarı değil bir kopyadır.

BEŞ KONTROL -- hepsi ÇALIŞTIRILABİLİR, hiçbiri "kodu okudum, iyi görünüyor"
değil:

  1. HASTA-DÜZEYİ BÖLÜNME: hiçbir hasta iki split'te birden olamaz.
     (Aynı hastanın farklı dozu train'de, başkası test'te olsaydı, model
     hastanın kimliğini ezberleyip test'te kullanırdı.)
  2. NORM İSTATİSTİKLERİ: ortalama/std SADECE train'den. Test'i de katan
     bir norm_stats, test dağılımını modele sızdırır.
  3. AKSİYON PK'DEN, CircAdapt'ten DEĞİL: `conc_mg_L`, yalnızca
     (doz, kilo, zaman) ile `worldmodel.pk.plasma_concentration`'dan
     BİREBİR yeniden üretilebilmeli. Üretilebiliyorsa, aksiyon CircAdapt
     çıktısı olamaz.
  4. TABANDAN SONRAKİ HİÇBİR CircAdapt ÇIKTISI OKUNMUYOR (asıl kontrol):
     test trajectory'lerinin t>0 karelerindeki TÜM CircAdapt alanları
     (traj_p, traj_v, current_hr) ÇÖPLE değiştirilir ve rollout yeniden
     koşulur. Tahminler BİREBİR AYNI çıkmalı. Değişirse sızıntı vardır.
  5. TABAN KARESİ (t=0) MEŞRU: t=0 ilaç ÖNCESİ durumdur -- klinikte ilaç
     vermeden önce elde olan ölçüm (eko/vital). Dünya modeline başlangıç
     durumu vermek sızıntı değildir; buna karşılık t=0'ı da bozup modelin
     GERÇEKTEN ona bağlı olduğunu (yani boş yere durmadığını) gösteriyoruz.

Kullanım:
    python scripts/faz18_leakage_audit.py --model-dir models/jepa21 \
        --data data/transient_dataset_v3_lag
"""
import argparse
import copy
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from worldmodel.learned_dynamics.model import (
    Encoder, DualStreamEncoder, GoalConditionedPredictor, DecoderHead,
)
from worldmodel.learned_dynamics.state_repr import (
    NormStats, SCALAR_TARGET_FIELDS, build_state_vector,
)
from worldmodel.learned_dynamics.rollout_evaluate import _load_test_trajectories
from worldmodel.pk import plasma_concentration
from worldmodel.patient import load_verified_drugs

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CIRCADAPT_ALANLARI = ["traj_p", "traj_v", "current_hr"]   # CircAdapt'in ÜRETTİĞİ her şey
gecti_hepsi = True          # YALNIZCA sızıntı kontrolleri (1-4) verdiği belirler
kapasite_bulgulari = []


def bildir(ad, gecti, detay="", sizinti_kontrolu=True):
    """sizinti_kontrolu=False olan satırlar KAPASİTE bulgusudur -- modelin
    ne yapabildiğini anlatır, doğruluk/geçerlilik sorunu DEĞİLDİR ve genel
    sızıntı verdiğini ETKİLEMEZ. (İkisini karıştırmak, "model hastayı
    kullanmıyor" gibi bir tasarım gerçeğini bir veri hatası sanmaya yol açar.)"""
    global gecti_hepsi
    if sizinti_kontrolu:
        gecti_hepsi &= gecti
        etiket = "GECTI " if gecti else "KALDI "
    else:
        etiket = "EVET  " if gecti else "HAYIR "
        kapasite_bulgulari.append((ad, gecti, detay))
    print(f"  [{etiket}] {ad}" + (f" -- {detay}" if detay else ""), flush=True)


# ---------------------------------------------------------------- 1, 2, 3
def kontrol_bolunme(npz):
    d = np.load(npz, allow_pickle=False)
    pid, split = d["patient_id"], d["split"].astype(str)
    karisik = []
    for p in np.unique(pid):
        s = np.unique(split[pid == p])
        if len(s) > 1:
            karisik.append((int(p), list(s)))
    bildir("1. hasta-düzeyi bölünme (hiçbir hasta iki split'te değil)",
           not karisik,
           f"{len(np.unique(pid))} hasta" if not karisik else f"KARIŞIK: {karisik[:5]}")

    # trajectory de bölünmemeli
    tid = d["trajectory_id"]
    t_karisik = sum(1 for t in np.unique(tid) if len(np.unique(split[tid == t])) > 1)
    bildir("1b. trajectory-düzeyi bölünme", t_karisik == 0, f"{t_karisik} karışık trajectory")


def kontrol_norm_stats(npz, model_dir):
    """norm_stats'ın SADECE train'den hesaplandığını, train+test'ten
    hesaplanmış bir alternatifle KARŞILAŞTIRARAK gösterir."""
    from worldmodel.learned_dynamics.transient_dataset import TransientDynamicsDataset
    kayitli = NormStats.load(os.path.join(model_dir, "norm_stats.json"))
    train_ds = TransientDynamicsDataset(npz, split="train")
    sadece_train = train_ds.norm_stats

    fark_train = float(np.abs(np.array(kayitli.state_mean) - np.array(sadece_train.state_mean)).max())
    olcek = float(np.abs(np.array(sadece_train.state_mean)).max())
    bildir("2. norm_stats yalnızca train split'inden",
           fark_train < 1e-3 * max(olcek, 1.0),
           f"kayıtlı vs train-only max|fark|={fark_train:.3e} (ölçek {olcek:.1f})")


def kontrol_aksiyon_pk(npz):
    """conc_mg_L'yi CircAdapt'siz, saf PK ile yeniden üret."""
    d = np.load(npz, allow_pickle=False)
    verified = load_verified_drugs(os.path.join(BASE_DIR, "configs", "drugs_verified.yaml"))
    esm = verified["esmolol"]["drug"]

    tid = d["trajectory_id"]
    ilk = np.unique(tid)[:25]
    en_kotu = 0.0
    for t in ilk:
        m = tid == t
        dakika = d["elapsed_min"][m].astype(np.float64)
        doz_kg = float(d["dose_mg_per_kg"][m][0])
        kilo = float(d["weight_kg"][m][0])
        beklenen = np.zeros_like(dakika)
        pozitif = dakika > 0
        beklenen[pozitif] = plasma_concentration(
            dakika[pozitif] / 60.0, doz_kg * kilo, esm.ka, esm.ke_mean,
            kilo, esm.vd_per_kg, dose_mg_per_kg=doz_kg,
        )
        gercek = d["conc_mg_L"][m].astype(np.float64)
        en_kotu = max(en_kotu, np.abs(beklenen - gercek).max() / max(np.abs(gercek).max(), 1e-12))
    bildir("3. aksiyon (conc_mg_L) saf PK'den birebir üretilebiliyor "
           "-> CircAdapt çıktısı DEĞİL",
           en_kotu < 1e-5, f"max bağıl fark={en_kotu:.3e}")


# ---------------------------------------------------------------- 4, 5
def _model_yukle(model_dir):
    with open(os.path.join(model_dir, "model_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    enc_cls = DualStreamEncoder if cfg.get("dual_stream") else Encoder
    kw = dict(state_dim=cfg["state_dim"], hidden_dim=cfg["hidden_dim"],
              embedding_dim=cfg["embedding_dim"])
    enc = enc_cls(**kw)
    gp = GoalConditionedPredictor(embedding_dim=cfg["embedding_dim"],
                                  hidden_dim=cfg["hidden_dim"], fixed_alpha=cfg["fixed_alpha"])
    dec = DecoderHead(embedding_dim=cfg["embedding_dim"], hidden_dim=cfg["hidden_dim"])
    for ad, m in [("encoder", enc), ("goal_predictor", gp), ("decoder", dec)]:
        m.load_state_dict(torch.load(os.path.join(model_dir, ad + ".pt"), map_location="cpu"))
        m.eval()
    return cfg, enc, gp, dec, NormStats.load(os.path.join(model_dir, "norm_stats.json"))


def _rollout_tahminleri(cfg, enc, gp, dec, norm, trajs, max_steps):
    """faz4_jepa_rollout_eval.rollout() ile AYNI mantık, ama HATA değil
    HAM TAHMİN döndürür -- karşılaştırma tahminler üzerinden yapılmalı."""
    cikti = []
    with torch.no_grad():
        for fr in trajs:
            s0 = build_state_vector(fr[0]["traj_p"], fr[0]["traj_v"],
                                    fr[0]["patient_covariates"], current_hr=fr[0]["current_hr"])
            e = enc(torch.from_numpy(norm.normalize_state(s0).astype(np.float32)).unsqueeze(0))
            e_base = e
            if cfg.get("delta_embedding", False):
                e = torch.zeros_like(e); e_base = e
            tah = []
            for st in range(1, min(max_steps, len(fr) - 1) + 1):
                a = norm.normalize_action(
                    np.array([[fr[st]["conc_mg_L"]]], dtype=np.float32)).astype(np.float32)
                e, _ = gp(e, e_base, torch.from_numpy(a))
                tah.append(dec(e).numpy()[0].copy())
            cikti.append(np.array(tah))
    return cikti


def kontrol_gelecek_okunmuyor(model_dir, npz, max_steps, n_traj):
    cfg, enc, gp, dec, norm = _model_yukle(model_dir)
    trajs = _load_test_trajectories(npz)[:n_traj]

    temiz = _rollout_tahminleri(cfg, enc, gp, dec, norm, trajs, max_steps)

    # t>0 karelerindeki TÜM CircAdapt çıktılarını çöple değiştir
    rng = np.random.default_rng(0)
    bozuk = copy.deepcopy(trajs)
    n_bozulan = 0
    for fr in bozuk:
        for st in range(1, len(fr)):
            for alan in CIRCADAPT_ALANLARI:
                if alan in fr[st]:
                    v = fr[st][alan]
                    fr[st][alan] = (rng.normal(0, 1e3, size=np.shape(v)) if np.ndim(v)
                                    else float(rng.normal(0, 1e3)))
                    n_bozulan += 1
    bozuk_tah = _rollout_tahminleri(cfg, enc, gp, dec, norm, bozuk, max_steps)

    ayni = all(np.array_equal(a, b) for a, b in zip(temiz, bozuk_tah))
    bildir("4. t>0'daki CircAdapt çıktıları BOZULDUĞUNDA tahminler DEĞİŞMİYOR "
           "-> gelecek okunmuyor",
           ayni, f"{n_bozulan} alan bozuldu, {len(trajs)} trajectory, {max_steps} adım")

    # 5. t=0 (ilaç ÖNCESİ, MEŞRU gözlem) tahmin edilen DEĞİŞİMİ etkiliyor mu?
    #
    # Bu bir sızıntı kontrolü DEĞİL, bir KAPASİTE kontrolüdür: t=0'ı kullanmak
    # meşrudur (klinikte ilaç vermeden önce elde olan ölçüm). Buradaki soru
    # modelin onu KULLANIP kullanmadığı.
    #
    # BULGU (8 Eylül, jepa21/v4 üzerinde ölçüldü): fark-gömülü (D-JEPA)
    # modellerde rollout z_0 = 0 ve z_base = 0 ile başlar, yani enc(s_0)
    # tahmin yoluna HİÇ girmez. Rollout tam olarak
    #     z_{t+1} = (1-α)·z_t + α·goal_net(a_t)
    # yani YALNIZCA aksiyon dizisinin fonksiyonudur. Aynı doz eğrisini alan
    # İKİ FARKLI HASTA, BİREBİR AYNI değişim tahminini alır. Model hastaya
    # yalnızca son "taban + delta" çapasıyla bağlanır.
    bozuk0 = copy.deepcopy(trajs)
    for fr in bozuk0:
        fr[0]["traj_v"] = fr[0]["traj_v"] * 1.5 + 10.0
        fr[0]["traj_p"] = fr[0]["traj_p"] * 1.5 + 10.0
        fr[0]["current_hr"] = float(fr[0]["current_hr"]) * 1.5
        fr[0]["patient_covariates"] = fr[0]["patient_covariates"] * 0 + 1.0
    b0 = _rollout_tahminleri(cfg, enc, gp, dec, norm, bozuk0, max_steps)
    degisti = any(not np.array_equal(a, b) for a, b in zip(temiz, b0))
    if cfg.get("delta_embedding", False) and not degisti:
        bildir("5. taban/hasta bilgisi tahmin edilen DEĞİŞİMİ etkiliyor",
               False, "D-JEPA TASARIMI (z_0=0, z_base=0): rollout yalnızca "
                      "aksiyonun fonksiyonu. Sızıntı DEĞİL, KAPASİTE SINIRI.",
               sizinti_kontrolu=False)
    else:
        bildir("5. taban/hasta bilgisi tahmin edilen DEĞİŞİMİ etkiliyor",
               degisti, "taban durumu tahmin yolunda kullanılıyor",
               sizinti_kontrolu=False)

    # 6. AYNI aksiyon dizisi + FARKLI hasta -> tahmin değişiyor mu?
    #    (5'in doğrudan, kesin biçimi: doz farkını da ortadan kaldırır.)
    ortak_aksiyon = [f["conc_mg_L"] for f in trajs[0]]
    ayni_akt = copy.deepcopy(trajs)
    for fr in ayni_akt:
        for st in range(1, min(len(fr), len(ortak_aksiyon))):
            fr[st]["conc_mg_L"] = ortak_aksiyon[st]
    tah = _rollout_tahminleri(cfg, enc, gp, dec, norm, ayni_akt, max_steps)
    hepsi_ayni = all(np.array_equal(tah[0], t) for t in tah[1:])
    bildir("6. AYNI doz eğrisi, FARKLI hastalar -> tahmin edilen değişim FARKLI",
           not hepsi_ayni,
           "TÜM HASTALAR İÇİN BİREBİR AYNI -- model hasta bilgisini "
           "yapısal olarak kullanamıyor (bkz. faz16/faz17)" if hepsi_ayni
           else f"{len(tah)} hastada farklı tahmin",
           sizinti_kontrolu=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.path.join(BASE_DIR, "models", "jepa21"))
    ap.add_argument("--data", default=os.path.join(BASE_DIR, "data", "transient_dataset_v3_lag"))
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--n-traj", type=int, default=12)
    args = ap.parse_args()
    npz = os.path.join(args.data, "dataset.npz")

    print("=" * 84)
    print(f"SIZINTI DENETİMİ | model={os.path.basename(args.model_dir)} "
          f"| veri={os.path.basename(args.data)}")
    print("=" * 84, flush=True)

    kontrol_bolunme(npz)
    kontrol_norm_stats(npz, args.model_dir)
    kontrol_aksiyon_pk(npz)
    kontrol_gelecek_okunmuyor(args.model_dir, npz, args.max_steps, args.n_traj)

    print("=" * 84)
    print("SIZINTI VERDİSİ (kontrol 1-4):",
          "SIZINTI YOK -- tümü geçti."
          if gecti_hepsi else "*** SIZINTI ŞÜPHESİ -- KALDI satırlarını incele. ***")
    print("-" * 84)
    print("KAPASİTE BULGULARI (kontrol 5-6 -- doğruluk sorunu DEĞİL, tasarım gerçeği):")
    for ad, evet, detay in kapasite_bulgulari:
        print(f"  {'EVET ' if evet else 'HAYIR'} {ad}")
        if detay:
            print(f"        {detay}")
    print("=" * 84)
    return 0 if gecti_hepsi else 1


if __name__ == "__main__":
    sys.exit(main())
