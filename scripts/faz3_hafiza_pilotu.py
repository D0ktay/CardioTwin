"""
HAFIZA PILOTU — ince zaman cozunurlugunde gercek dinamik beliriyor mu?
=======================================================================

ARKA PLAN (olculdu, 2026-08-29): mevcut veri setinde
`transient_dataset_v2_newphys` sistem HAFIZASIZ. Konsantrasyon egrisinin
YUKSELEN kolundaki bir deger ile DUSEN kolundaki ayni deger, birbirinden
ayirt edilemez CO uretiyor (3120 nokta, medyan fark 0.000000 L/dk).

IKI SEBEP TESPIT EDILDI:
  1. `compute_absolute_targets()` her kareyi baseline'dan hesaplar
     (parametre hafizasi yok).
  2. Kare araligi 150 s; nabiz ~70 iken kare basina ~175 kalp atisi kosuluyor.
     CircAdapt bu sure icinde yeni parametrelerine TAMAMEN dengeye oturuyor,
     yani gecis dinamigi biz bakmadan bitiyor (durum hafizasi da yok).

BU PILOT, uzun bir yeniden uretime girmeden once sunu olcuyor: ince
ornekleme (5 s) ve/veya fizyolojik gecikme mekanizmalari, ayirt edilebilir
bir hafiza uretiyor mu?

VARYANTLAR (tek hasta, tek doz -- mekanizmalari izole etmek icin):
  V0  dt=150s  mutlak     PFC kapali   <- mevcut pipeline (kontrol; hafizasiz cikmali)
  V1  dt=5s    mutlak     PFC kapali   <- sadece ince ornekleme
  V2  dt=5s    mutlak     PFC ACIK     <- barorefleks geri beslemesi
  V3  dt=5s    gecikmeli  PFC kapali   <- etki-bolmesi gecikmesi
  V4  dt=5s    gecikmeli  PFC ACIK     <- ikisi birden

"gecikmeli" = standart PK/PD etki-bolmesi (effect compartment, Sheiner ve
ark. 1979): ilacin plazma konsantrasyonu ile ETKISI arasinda birinci
dereceden gecikme vardir. Etki fraksiyonu ani degil, tau zaman sabitiyle
hedefine yaklasir:
    eff_t = eff_{t-1} + (eff_hedef - eff_{t-1}) * (1 - exp(-dt/tau))
TAU DEGERI KALIBRE EDILMEMISTIR -- burada taranan bir parametredir, bir
ilac sabiti olarak ONE SURULMEMEKTEDIR (bkz. --tau).

OLCUT (hafiza testi): konsantrasyon egrisinin yukselen kolundaki her nokta
icin, dusen kolda AYNI konsantrasyona karsilik gelen CO enterpolasyonla
bulunur. Sistem hafizasizsa fark ~0'dir. Fark, trajectory ici toplam CO
hareketine oranlanarak raporlanir.

GECICI/deneysel script -- gercek pipeline'a DOKUNMUYOR.

Kullanim:
    python scripts/faz3_hafiza_pilotu.py
    python scripts/faz3_hafiza_pilotu.py --window-min 30 --dt-s 5 --tau 60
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

# Yeni fizik ayari -- uretilen v2_newphys verisiyle ayni rejimde olmak icin.
# (import'lardan ONCE ayarlanmali; modul seviyesinde okunuyor.)
os.environ.setdefault("VIVAX_APPLY_BSA_Q0_FIX", "1")

import numpy as np
from circadapt.error import CircAdaptException

from integrate_drug_with_circadapt import run_baseline, lv_pressure_volume, VENTRICLE_WALL_INDICES
from transient_integration import compute_absolute_targets
from worldmodel.pk import plasma_concentration
from worldmodel.pd import emax_effect, apply_effect_to_vitals
from worldmodel.patient import load_patients, load_drugs
from worldmodel.clinical_metrics import ejection_fraction, cardiac_output

CONFIG_DIR = os.path.join(os.path.dirname(__file__), "..", "configs")


def kosu(patient, drug, window_min, frame_interval_min, pfc_acik, tau_s=None):
    """
    `run_transient_trajectory()` ile AYNI mekanizma; uc kontrollu fark:
      * frame_interval_min serbest (kare basina atis sayisini belirler),
      * PFC ilac penceresinde acik birakilabilir,
      * tau_s verilirse etki fraksiyonuna birinci dereceden gecikme uygulanir.
    """
    n_frames = round(window_min / frame_interval_min)
    model = run_baseline(patient)
    if not pfc_acik:
        model["PFC"]["is_active"] = False

    baseline_t_cycle = float(model["General"]["t_cycle"])
    baseline_sf_act = np.array(model["Patch"]["Sf_act"][VENTRICLE_WALL_INDICES])
    baseline_c_tau_av1 = float(model["Timings"]["c_tau_av1"][0])

    t0, p0, v0 = lv_pressure_volume(model)
    edv0, esv0 = float(v0.max()), float(v0.min())
    hr0 = 60.0 / baseline_t_cycle
    frames = [{"elapsed_min": 0.0, "conc_mg_L": 0.0, "current_hr": hr0,
               "edv": edv0, "esv": esv0, "ef": ejection_fraction(edv0, esv0),
               "co": cardiac_output(edv0, esv0, hr0)}]

    frame_times_min = np.arange(1, n_frames + 1) * frame_interval_min
    conc_curve = plasma_concentration(
        frame_times_min / 60.0, drug.dose_mg, drug.ka, drug.ke_mean,
        patient.weight_kg, drug.vd_per_kg, dose_mg_per_kg=drug.dose_mg_per_kg,
    )

    dt_s = frame_interval_min * 60.0
    # gecikme katsayisi; tau yoksa 1.0 (ani etki = mevcut davranis)
    alpha_lag = 1.0 if not tau_s else float(1.0 - np.exp(-dt_s / tau_s))
    eff_gecikmeli = 0.0
    toplam_atis = 0
    kesildi = False

    for i in range(n_frames):
        conc_t = float(conc_curve[i])
        eff_hedef = float(emax_effect(np.array([conc_t]), drug.ec50, sensitivity=1.0)[0])
        # ETKI-BOLMESI GECIKMESI: hafizanin girdigi tek nokta.
        eff_gecikmeli += (eff_hedef - eff_gecikmeli) * alpha_lag
        eff = np.array([eff_gecikmeli])

        hr_target, sbp_target = apply_effect_to_vitals(
            patient.baseline_hr, patient.baseline_sbp, eff, drug.emax_hr, drug.emax_sbp,
        )
        hr_fraction = float(hr_target[0]) / patient.baseline_hr
        sbp_fraction = float(sbp_target[0]) / patient.baseline_sbp

        new_t_cycle, new_sf_act, new_c_tau_av1 = compute_absolute_targets(
            baseline_t_cycle, baseline_sf_act, baseline_c_tau_av1, hr_fraction, sbp_fraction,
        )
        model["General"]["t_cycle"] = new_t_cycle
        sf = model["Patch"]["Sf_act"]
        sf[VENTRICLE_WALL_INDICES] = new_sf_act
        ct = model["Timings"]["c_tau_av1"]
        ct[0] = new_c_tau_av1

        n_beats = max(1, round(dt_s / model["General"]["t_cycle"]))
        toplam_atis += n_beats
        try:
            model.run(n_beats=n_beats, stable=False)
        except CircAdaptException:
            kesildi = True
            break

        t, p, v = lv_pressure_volume(model)
        edv, esv = float(v.max()), float(v.min())
        hr = 60.0 / float(model["General"]["t_cycle"])
        frames.append({"elapsed_min": (i + 1) * frame_interval_min, "conc_mg_L": conc_t,
                       "current_hr": hr, "edv": edv, "esv": esv,
                       "ef": ejection_fraction(edv, esv), "co": cardiac_output(edv, esv, hr)})

    return frames, toplam_atis, kesildi


def hafiza_olc(frames, alan="co"):
    """Yukselen kol vs dusen kol: ayni konsantrasyon, farkli deger mi?"""
    c = np.array([f["conc_mg_L"] for f in frames], dtype=float)
    y = np.array([f[alan] for f in frames], dtype=float)
    hareket = float(y.max() - y.min())
    pk = int(np.argmax(c))
    if pk < 1 or pk > len(c) - 3 or hareket < 1e-12:
        return None
    cd = c[pk:][::-1]      # dusen kol, artan konsantrasyon sirasi
    yd = y[pk:][::-1]
    farklar = []
    for i in range(1, pk + 1):
        if cd.min() <= c[i] <= cd.max():
            farklar.append(abs(np.interp(c[i], cd, yd) - y[i]))
    if not farklar:
        return None
    farklar = np.array(farklar)
    return {"n": len(farklar), "ort": float(farklar.mean()), "med": float(np.median(farklar)),
            "maks": float(farklar.max()), "hareket": hareket,
            "oran": float(farklar.mean() / hareket)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window-min", type=float, default=30.0)
    ap.add_argument("--dt-s", type=float, default=5.0, help="ince ornekleme kare araligi (saniye)")
    ap.add_argument("--tau", type=float, default=60.0,
                    help="etki-bolmesi zaman sabiti (saniye) -- TARANAN parametre, ilac sabiti degil")
    ap.add_argument("--patient", type=str, default="hasta_a")
    args = ap.parse_args()

    patients = load_patients(os.path.join(CONFIG_DIR, "patients.yaml"))
    drugs = load_drugs(os.path.join(CONFIG_DIR, "drugs.yaml"))
    patient = patients[args.patient]
    drug = drugs["beta_bloker"]
    ince = args.dt_s / 60.0

    print(f"Hasta: {patient.name} ({patient.weight_kg}kg, BSA={patient.bsa:.2f})")
    print(f"Ilac : beta_bloker, dose_mg={drug.dose_mg}, EC50={drug.ec50}")
    print(f"Pencere {args.window_min:.0f} dk | ince dt={args.dt_s:.0f}s | tau={args.tau:.0f}s\n")

    varyantlar = [
        ("V0 mevcut pipeline", 2.5,  False, None),
        ("V1 ince ornekleme",  ince, False, None),
        ("V2 ince + PFC acik", ince, True,  None),
        ("V3 ince + gecikme",  ince, False, args.tau),
        ("V4 ince+gecikme+PFC", ince, True, args.tau),
    ]

    print(f"{'varyant':<22}{'kare':>6}{'atis':>7}{'sure_s':>8}{'CO_hareket':>12}"
          f"{'hafiza_ort':>12}{'hafiza_maks':>12}{'oran_%':>9}")
    print("-" * 88)
    sonuclar = []
    for ad, dt_dk, pfc, tau in varyantlar:
        t0 = time.time()
        frames, atis, kesildi = kosu(patient, drug, args.window_min, dt_dk, pfc, tau)
        sure = time.time() - t0
        m = hafiza_olc(frames)
        co = np.array([f["co"] for f in frames])
        hareket = float(co.max() - co.min())
        if m is None:
            print(f"{ad:<22}{len(frames):>6}{atis:>7}{sure:>8.1f}{hareket:>12.4f}"
                  f"{'-':>12}{'-':>12}{'-':>9}")
            sonuclar.append((ad, hareket, None, frames))
        else:
            print(f"{ad:<22}{len(frames):>6}{atis:>7}{sure:>8.1f}{hareket:>12.4f}"
                  f"{m['ort']:>12.5f}{m['maks']:>12.5f}{100*m['oran']:>9.1f}"
                  + ("  KESILDI" if kesildi else ""))
            sonuclar.append((ad, hareket, m, frames))

    print("\n" + "=" * 88)
    print("YORUM")
    print("=" * 88)
    print("  oran_% = ayni konsantrasyonda yukselen/dusen kol farki, trajectory ici")
    print("           toplam CO hareketine bolunmus. Hafizasiz sistemde ~0 olur.")
    print("  Esik: %10 altinda ANLAMLI HAFIZA YOK, %10 uzerinde hafiza var.\n")
    for ad, hareket, m, _ in sonuclar:
        if m is None:
            print(f"  {ad:<22} olculemedi")
            continue
        karar = "HAFIZA VAR" if m["oran"] > 0.10 else "hafizasiz"
        print(f"  {ad:<22} oran %{100*m['oran']:5.1f}  -> {karar}")

    out = os.path.join(os.path.dirname(__file__), "..", "faz3_hafiza_pilotu_frames.npy")
    np.save(out, np.array([s[3] for s in sonuclar], dtype=object), allow_pickle=True)
    print(f"\n  kareler kaydedildi: {os.path.basename(out)}")


if __name__ == "__main__":
    main()
