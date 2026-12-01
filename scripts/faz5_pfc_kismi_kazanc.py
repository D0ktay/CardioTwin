"""
FAZ 5 — KISMI KAZANCLI BAROREFLEKS (PFC) taramasi
===================================================

ARKA PLAN: PFC (PressureFlowControl -- CircAdapt'in basinc-akis
duzenleyicisi, vucudun kan basincini sabit tutmaya calisan barorefleks
geri besleme dongusunun karsiligi) ilac penceresinde KAPATILMISTI, cunku
tam kazancta ilacin etkisini neredeyse tamamen iptal ediyordu: olculdu,
CO hareketi 0.206 -> 0.017 (sinyalin %92'si yok oluyor).

ANCAK bu yalnizca TAM KAZANCTA olculdu. Ikili (acik/kapali) bir test,
aradaki butun rejimi atliyor. Klinik olarak da barorefleks duyarliligi
(BRS) kademeli olarak azalan bir buyukluktur, ikili degil.

BU SCRIPT NE ARIYOR: PFC'yi tamamen kapatmadan YAVASLATAN bir ayar var mi?
Oyle bir ayar, ilac sinyalini korurken GERCEK bir geri besleme dinamigi
(dolayisiyla gercek hafiza) uretebilir -- otoregresif bir dunya modelinin
ogrenmeye deger buldugu sey tam da budur.

`PressureFlowControl`'un surekli parametreleri (kaynak: CircAdapt
`components/global_functions.py` docstring'i, KOD'dan okundu, uydurulmadi):
    alpha   [-]  "Exponent to control speed"           <- hiz
    fac     [-]  p0'dan sapma, kan hacmini degistiren surukleyici faktor
    epsilon [-]  PFC'nin devreye girmesi icin gereken minimum kararlilik
    stable_threshold [-]  hemodinamik kararlilik esigi

OLCUTLER (her ikisi de gerekli, biri yeterli DEGIL):
  1. CO hareketi  -- ilac sinyali korunuyor mu? (PFC kapali referansa oran)
  2. Hafiza orani -- yukselen/dusen kol farki (bkz. faz3_hafiza_pilotu)

ARANAN: sinyalin buyuk kismini koruyup (>%50) hafizayi ARTIRAN bir ayar.

GECICI/deneysel script -- gercek pipeline'a DOKUNMUYOR.

Kullanim:
    python scripts/faz5_pfc_kismi_kazanc.py
    python scripts/faz5_pfc_kismi_kazanc.py --window-min 30 --dt-s 10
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
from worldmodel.clinical_metrics import ejection_fraction, cardiac_output

CONFIG_DIR = os.path.join(os.path.dirname(__file__), "..", "configs")


def kosu(patient, drug, window_min, dt_min, pfc_ayarlari, tau_s=40.0):
    """
    `run_transient_trajectory()` ile ayni mekanizma; tek fark PFC
    parametrelerinin disaridan verilebilmesi.

    pfc_ayarlari: None ise PFC KAPATILIR (mevcut pipeline davranisi).
        dict ise PFC ACIK birakilir ve verilen anahtarlar model['PFC']'ye
        yazilir (bos dict = varsayilan parametrelerle acik).
    """
    n_frames = round(window_min / dt_min)
    model = run_baseline(patient)

    if pfc_ayarlari is None:
        model["PFC"]["is_active"] = False
    else:
        for anahtar, deger in pfc_ayarlari.items():
            model["PFC"][anahtar] = deger

    baseline_t_cycle = float(model["General"]["t_cycle"])
    baseline_sf_act = np.array(model["Patch"]["Sf_act"][VENTRICLE_WALL_INDICES])
    baseline_c_tau_av1 = float(model["Timings"]["c_tau_av1"][0])

    t0, p0, v0 = lv_pressure_volume(model)
    edv0, esv0 = float(v0.max()), float(v0.min())
    hr0 = 60.0 / baseline_t_cycle
    kareler = [{"conc": 0.0, "co": cardiac_output(edv0, esv0, hr0),
                "ef": ejection_fraction(edv0, esv0), "hr": hr0}]

    zamanlar = np.arange(1, n_frames + 1) * dt_min
    konz = plasma_concentration(zamanlar / 60.0, drug.dose_mg, drug.ka, drug.ke_mean,
                                patient.weight_kg, drug.vd_per_kg,
                                dose_mg_per_kg=drug.dose_mg_per_kg)
    dt_s = dt_min * 60.0
    etki = 0.0
    for i in range(n_frames):
        c = float(konz[i])
        hedef = float(emax_effect(np.array([c]), drug.ec50, sensitivity=1.0)[0])
        etki = apply_effect_lag(hedef, etki, dt_s, tau_s)
        hr_t, sbp_t = apply_effect_to_vitals(patient.baseline_hr, patient.baseline_sbp,
                                             np.array([etki]), drug.emax_hr, drug.emax_sbp)
        hr_f = float(hr_t[0]) / patient.baseline_hr
        sbp_f = float(sbp_t[0]) / patient.baseline_sbp
        tc, sf, ct = compute_absolute_targets(baseline_t_cycle, baseline_sf_act,
                                              baseline_c_tau_av1, hr_f, sbp_f)
        model["General"]["t_cycle"] = tc
        sfa = model["Patch"]["Sf_act"]; sfa[VENTRICLE_WALL_INDICES] = sf
        cta = model["Timings"]["c_tau_av1"]; cta[0] = ct
        n_beats = max(1, round(dt_s / model["General"]["t_cycle"]))
        try:
            model.run(n_beats=n_beats, stable=False)
        except CircAdaptException:
            return kareler, True
        _, p, v = lv_pressure_volume(model)
        edv, esv = float(v.max()), float(v.min())
        hr = 60.0 / float(model["General"]["t_cycle"])
        kareler.append({"conc": c, "co": cardiac_output(edv, esv, hr),
                        "ef": ejection_fraction(edv, esv), "hr": hr})
    return kareler, False


def olc(kareler):
    """CO hareketi ve hafiza orani."""
    c = np.array([k["conc"] for k in kareler])
    y = np.array([k["co"] for k in kareler])
    hareket = float(y.max() - y.min())
    pk = int(np.argmax(c))
    if pk < 1 or pk > len(c) - 3 or hareket < 1e-12:
        return hareket, None
    cd, yd = c[pk:][::-1], y[pk:][::-1]
    f = [abs(np.interp(c[i], cd, yd) - y[i]) for i in range(1, pk + 1)
         if cd.min() <= c[i] <= cd.max()]
    if not f:
        return hareket, None
    return hareket, float(np.mean(f) / hareket)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window-min", type=float, default=30.0)
    ap.add_argument("--dt-s", type=float, default=10.0)
    ap.add_argument("--tau", type=float, default=40.0)
    ap.add_argument("--patient", type=str, default="hasta_a")
    args = ap.parse_args()

    patients = load_patients(os.path.join(CONFIG_DIR, "patients.yaml"))
    drugs = load_drugs(os.path.join(CONFIG_DIR, "drugs.yaml"))
    patient = patients[args.patient]
    drug = drugs["beta_bloker"]
    dt_min = args.dt_s / 60.0

    # --- Once GERCEK varsayilanlari OKU (tahmin etme, bkz. CLAUDE.md)
    from circadapt import VanOsta2024
    m = VanOsta2024()
    varsayilan = {}
    for ad in ["alpha", "fac", "epsilon", "stable_threshold"]:
        try:
            varsayilan[ad] = float(np.asarray(m["PFC"][ad]).flatten()[0])
        except Exception:
            varsayilan[ad] = None
    print("PFC varsayilan parametreleri (KOD'dan okundu):")
    for k, v in varsayilan.items():
        print(f"   {k:<18} = {v}")
    print(f"\nHasta {patient.name} | pencere {args.window_min:.0f} dk | "
          f"dt {args.dt_s:.0f} s | tau {args.tau:.0f} s\n")

    senaryolar = [("PFC KAPALI (mevcut)", None), ("PFC ACIK varsayilan", {})]
    if varsayilan["alpha"] is not None:
        for carpan in [0.1, 0.3, 3.0, 10.0]:
            senaryolar.append((f"alpha x{carpan}", {"alpha": varsayilan["alpha"] * carpan}))
    if varsayilan["fac"] is not None:
        for carpan in [0.05, 0.2, 0.5]:
            senaryolar.append((f"fac x{carpan}", {"fac": varsayilan["fac"] * carpan}))
    if varsayilan["epsilon"] is not None:
        for carpan in [0.1, 5.0, 20.0]:
            senaryolar.append((f"epsilon x{carpan}", {"epsilon": varsayilan["epsilon"] * carpan}))

    print(f"{'senaryo':<26}{'sure_s':>8}{'CO_hareket':>12}{'sinyal_%':>10}{'hafiza_%':>10}{'karar':>22}")
    print("-" * 90)
    referans = None
    for ad, ayar in senaryolar:
        t0 = time.time()
        try:
            kareler, kesildi = kosu(patient, drug, args.window_min, dt_min, ayar, args.tau)
        except Exception as e:
            print(f"{ad:<26}{'-':>8}  HATA: {type(e).__name__}: {e}")
            continue
        sure = time.time() - t0
        hareket, hafiza = olc(kareler)
        if referans is None:
            referans = hareket
        sinyal = 100.0 * hareket / max(referans, 1e-12)
        hf = "-" if hafiza is None else f"{100*hafiza:.1f}"
        karar = ""
        if hafiza is not None and sinyal > 50.0 and hafiza > 0.145:
            karar = "ADAY"        # sinyali koruyup mevcut %14.5'i asiyor
        elif sinyal <= 50.0:
            karar = "sinyal kayboldu"
        print(f"{ad:<26}{sure:>8.1f}{hareket:>12.4f}{sinyal:>9.0f}%{hf:>10}{karar:>22}"
              + ("  KESILDI" if kesildi else ""))

    print("\nARANAN: sinyalin >%50'sini koruyup hafizayi mevcut %14.5'in")
    print("uzerine cikaran bir ayar. Boyle bir ayar yoksa PFC yolu kapanir")
    print("ve geriye tek kaldirac olarak doz rejimi (coklu doz/infuzyon) kalir.")


if __name__ == "__main__":
    main()
