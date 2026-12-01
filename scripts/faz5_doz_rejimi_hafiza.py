"""
FAZ 5 — DOZ REJIMI ve HAFIZANIN KAPSAMI
=========================================

OLCULEN SORUN (30 Agustos 2026): etki-bolmesi gecikmesi veriye gercek bir
hafiza kazandirdi (%1.7 -> %14.5), AMA bu hafiza trajectory'nin yalnizca
**%13.8'inde** is yapiyor. Sebep yapisal: tek bolus dozda konsantrasyon 40
dakikalik pencerenin ilk 5 dakikasinda pik yapiyor, kalan 35 dakika tek
yonlu inis. Tek yonlu inişte gecmis bilgi TASIMAZ -- konsantrasyonun
kendisi zaten zamani belirler.

Bunun olculen sonucu: hafizasiz dogrudan model, hafiza eklendikten sonra
BILE bozulmadi (CO MAE 0.0056 -> 0.0057), cunku hatanin buyudugu bolge
karelerin sadece %13.8'i ve genel ortalamada seyreliyor.

BU SCRIPT, doz rejiminin bu kapsami degistirip degistirmedigini olcuyor.
Coklu doz her seferinde YENI bir yukselen kol acar; infuzyon plato ve
dalgalanma uretir.

GENEL HAFIZA OLCUTU (tek-pik varsayimi YAPMAZ): ayni konsantrasyona sahip
TUM kare ciftleri esleştirilir ve ciktilarinin ne kadar farkli oldugu
olculur. Hafizasiz bir sistemde ayni konsantrasyon -> ayni cikti, fark ~0.
Ayrica **kac karenin** boyle bir esi oldugu (kapsam) raporlanir -- asil
mesele buydu.

PK SUPERPOZISYONU: tek bolus egrisi zamanda otelenip toplanir. Tek-bolmeli
lineer PK modelinde bu gecerlidir (superpozisyon ilkesi); dogrusal olmayan
eliminasyon MODELLENMIYOR.

GECICI/deneysel script -- gercek pipeline'a DOKUNMUYOR.

Kullanim:
    python scripts/faz5_doz_rejimi_hafiza.py
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

os.environ.setdefault("VIVAX_APPLY_BSA_Q0_FIX", "1")

import numpy as np
from circadapt.error import CircAdaptException

from integrate_drug_with_circadapt import run_baseline, lv_pressure_volume, VENTRICLE_WALL_INDICES
from transient_integration import compute_absolute_targets, apply_effect_lag
from worldmodel.pk import plasma_concentration
from worldmodel.pd import emax_effect, apply_effect_to_vitals
from worldmodel.patient import load_patients, load_drugs
from worldmodel.clinical_metrics import cardiac_output

CONFIG_DIR = os.path.join(os.path.dirname(__file__), "..", "configs")


def konsantrasyon_egrisi(zaman_dk, patient, drug, doz_zamanlari_dk, doz_paylari):
    """
    Coklu doz konsantrasyon egrisi -- tek bolus egrisinin zamanda otelenmis
    toplami (lineer PK superpozisyonu).
    """
    toplam = np.zeros_like(zaman_dk, dtype=float)
    for t0, pay in zip(doz_zamanlari_dk, doz_paylari):
        gecen = zaman_dk - t0
        maske = gecen > 0
        if not np.any(maske):
            continue
        tek = plasma_concentration(gecen[maske] / 60.0, drug.dose_mg * pay, drug.ka,
                                   drug.ke_mean, patient.weight_kg, drug.vd_per_kg,
                                   dose_mg_per_kg=drug.dose_mg_per_kg * pay)
        toplam[maske] += np.asarray(tek, dtype=float)
    return toplam


def kosu(patient, drug, window_min, dt_min, doz_zamanlari, doz_paylari, tau_s=40.0):
    n_frames = round(window_min / dt_min)
    model = run_baseline(patient)
    model["PFC"]["is_active"] = False

    b_tc = float(model["General"]["t_cycle"])
    b_sf = np.array(model["Patch"]["Sf_act"][VENTRICLE_WALL_INDICES])
    b_ct = float(model["Timings"]["c_tau_av1"][0])

    _, _, v0 = lv_pressure_volume(model)
    hr0 = 60.0 / b_tc
    konz_kayit = [0.0]
    co_kayit = [cardiac_output(float(v0.max()), float(v0.min()), hr0)]

    zamanlar = np.arange(1, n_frames + 1) * dt_min
    konz = konsantrasyon_egrisi(zamanlar, patient, drug, doz_zamanlari, doz_paylari)
    dt_s = dt_min * 60.0
    etki = 0.0
    for i in range(n_frames):
        c = float(konz[i])
        hedef = float(emax_effect(np.array([c]), drug.ec50, sensitivity=1.0)[0])
        etki = apply_effect_lag(hedef, etki, dt_s, tau_s)
        hr_t, sbp_t = apply_effect_to_vitals(patient.baseline_hr, patient.baseline_sbp,
                                             np.array([etki]), drug.emax_hr, drug.emax_sbp)
        tc, sf, ct = compute_absolute_targets(b_tc, b_sf, b_ct,
                                              float(hr_t[0]) / patient.baseline_hr,
                                              float(sbp_t[0]) / patient.baseline_sbp)
        model["General"]["t_cycle"] = tc
        sfa = model["Patch"]["Sf_act"]; sfa[VENTRICLE_WALL_INDICES] = sf
        cta = model["Timings"]["c_tau_av1"]; cta[0] = ct
        try:
            model.run(n_beats=max(1, round(dt_s / model["General"]["t_cycle"])), stable=False)
        except CircAdaptException:
            break
        _, _, v = lv_pressure_volume(model)
        hr = 60.0 / float(model["General"]["t_cycle"])
        konz_kayit.append(c)
        co_kayit.append(cardiac_output(float(v.max()), float(v.min()), hr))
    return np.array(konz_kayit), np.array(co_kayit)


def indirgenemez_artik(konz, co, n_kutu=40):
    """
    ASIL OLCUT: konsantrasyonun TEK DEGERLI en iyi fonksiyonu ile
    aciklanamayan cikti degisimi -- yani HAFIZASIZ bir modelin yapisal
    olarak yakalayamayacagi pay.

    Konsantrasyon eksenini kutulara ayirip her kutuda CO'nun ortalamasini
    "en iyi hafizasiz tahmin" olarak alir; artik, o tahminden sapmadir.
    TUM kareler uzerinden ortalanir -- bu, daha once yaptigim metodolojik
    hatanin (yalnizca yukselen kolda hesaplanan bir istatistigi tum
    karelerdeki MAE ile karsilastirmak) duzeltilmis halidir.

    Doner: artigin, trajectory ici CO hareketine orani. Hafizasiz bir
    sistemde ~0 olur.
    """
    hareket = float(co.max() - co.min())
    if hareket < 1e-12 or len(konz) < 4:
        return None
    # esit-SAYILI kutular (esit-genislik degil) -- konsantrasyon dagilimi
    # cok carpik oldugu icin esit genislik kutularin cogunu bosaltirdi.
    sira = np.argsort(konz)
    kutu = np.array_split(sira, min(n_kutu, len(sira) // 3))
    artik = np.zeros(len(co))
    for idx in kutu:
        if len(idx) == 0:
            continue
        artik[idx] = np.abs(co[idx] - co[idx].mean())
    return float(artik.mean() / hareket)


def genel_hafiza(konz, co, tolerans=0.02):
    """
    Tek-pik VARSAYMAYAN hafiza olcutu: ayni konsantrasyona sahip TUM kare
    ciktileri karsilastirilir.

    Doner: (hafiza_orani, kapsam) -- kapsam, en az bir esi olan karelerin
    orani (asil mesele buydu: eski rejimde yalnizca %13.8).
    """
    hareket = float(co.max() - co.min())
    if hareket < 1e-12:
        return None, 0.0
    n = len(konz)
    farklar, esli = [], np.zeros(n, dtype=bool)
    for i in range(n):
        for j in range(i + 1, n):
            if abs(j - i) < 2:
                continue                      # komsu kareler -- ayni nokta sayilmaz
            ols = max(abs(konz[i]), abs(konz[j]), 1e-12)
            if abs(konz[i] - konz[j]) / ols < tolerans:
                farklar.append(abs(co[i] - co[j]))
                esli[i] = esli[j] = True
    if not farklar:
        return None, 0.0
    return float(np.mean(farklar) / hareket), float(esli.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window-min", type=float, default=40.0)
    ap.add_argument("--dt-s", type=float, default=10.0)
    ap.add_argument("--tau", type=float, default=40.0)
    ap.add_argument("--patient", type=str, default="hasta_a")
    args = ap.parse_args()

    patients = load_patients(os.path.join(CONFIG_DIR, "patients.yaml"))
    drugs = load_drugs(os.path.join(CONFIG_DIR, "drugs.yaml"))
    patient = patients[args.patient]
    drug = drugs["beta_bloker"]
    dt_min = args.dt_s / 60.0
    W = args.window_min

    rejimler = [
        ("tek bolus (mevcut)",      [0.0],                                    [1.0]),
        ("2 doz (0, 15 dk)",        [0.0, 15.0],                              [0.6, 0.4]),
        ("3 doz (0, 12, 24 dk)",    [0.0, 12.0, 24.0],                        [0.5, 0.3, 0.3]),
        ("4 doz (0,8,16,24 dk)",    [0.0, 8.0, 16.0, 24.0],                   [0.4, 0.3, 0.3, 0.3]),
        ("azalan 3 doz",            [0.0, 10.0, 20.0],                        [0.7, 0.3, 0.15]),
        ("infuzyon benzeri (12x)",  list(np.linspace(0, 24, 12)),             [0.12] * 12),
    ]

    print(f"Hasta {patient.name} | pencere {W:.0f} dk | dt {args.dt_s:.0f} s | tau {args.tau:.0f} s")
    print()
    print(f"{'rejim':<26}{'sure_s':>8}{'CO_hareket':>12}{'kapsam_%':>10}{'ARTIK_%':>10}{'mutlak_artik':>14}{'karar':>12}")
    print("-" * 94)
    referans_artik = None
    for ad, zamanlar, paylar in rejimler:
        t0 = time.time()
        konz, co = kosu(patient, drug, W, dt_min, zamanlar, paylar, args.tau)
        sure = time.time() - t0
        _, kapsam = genel_hafiza(konz, co)
        artik = indirgenemez_artik(konz, co)
        hareket = float(co.max() - co.min())
        ar = "-" if artik is None else f"{100*artik:.1f}"
        mutlak = 0.0 if artik is None else artik * hareket
        if referans_artik is None and artik is not None:
            referans_artik = mutlak
        # ARANAN: MUTLAK artik referansin (tek bolus) uzerine ciksin.
        # Orani degil mutlagi karsilastiriyoruz -- hareket kucululdugunde
        # oran buyur ama ogrenilecek gercek bilgi artmaz.
        karar = ""
        if referans_artik and mutlak > 1.15 * referans_artik:
            karar = "DAHA IYI"
        elif referans_artik and mutlak < 0.85 * referans_artik:
            karar = "daha kotu"
        print(f"{ad:<26}{sure:>8.1f}{hareket:>12.4f}{100*kapsam:>9.1f}%"
              f"{ar:>10}{mutlak:>14.5f}{karar:>12}")

    print("\nKAPSAM = en az bir 'ayni konsantrasyon' esi olan karelerin orani.")
    print("Mevcut tek-bolus rejiminde hafiza yalnizca karelerin %13.8'inde is")
    print("yapiyordu; genel MAE'de seyreldigi icin mimari secimini degistiremedi.")
    print("Kapsam %40'in uzerine cikarsa hafiza artik seyrelemez.")


if __name__ == "__main__":
    main()
