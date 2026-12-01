"""
FAZ 8 — Kalan fark BILGIDEN mi MIMARIDEN mi geliyor?
======================================================

OLCULEN DURUM: en iyi otoregresif model (D-JEPA) bes alanin besinde de
persistence'i geciyor ama dogrudan model hala 2-4 kat onde:

    alan   D-JEPA K=1   dogrudan D2
    ef        %36           %20
    co        %47           %16
    hr        %10            %4
    edv       %87           %38
    esv       %83           %22

IKI RAKIP ACIKLAMA:
  (A) BILGI: dogrudan model 17 sayiyi (baseline skalerler + kovaryatlar +
      konsantrasyon) DOGRUDAN kullaniyor; JEPA 215 boyutlu durumu (200'u
      basinc-hacim egrisi) 64 boyuta sikistiriyor ve sikistirma
      cozunurluk kaybettiriyor.
  (B) MIMARI: fark otoregresif yuvarlamadan geliyor.

BU SCRIPT (A)'yi izole eder: dogrudan modele JEPA'nin gordugu TUM bilgiyi
verir ve daha iyi olup olmadigina bakar.

  E1  baseline skalerler + kovaryatlar + konsantrasyon      (mevcut D1)
  E2  E1 + baseline'in TAM P-V egrileri (200 boyut)
  E3  E2 + o ANKI karenin P-V egrileri                      (ust sinir --
      pratikte kullanilamaz, cunku tahmin edilecek seyin kendisini icerir;
      yalnizca "bu bilgi ne kadar degerli" sorusunu yanitlar)

YORUM:
  E2 > E1 ise  -> P-V egrileri gercekten bilgi tasiyor, JEPA'nin onlari
                  kullanmasi dogru; sikistirma kayip veriyor. (A) lehine.
  E2 ~ E1 ise  -> P-V egrileri baseline skalerlerin otesinde bilgi
                  tasimiyor; JEPA'nin dezavantaji bilgi degil MIMARI. (B)
                  lehine ve JEPA'nin 215 boyutlu girdisi gereksiz.

GERCEK HASTANE VERISI ICIN ONEMI: P-V egrileri klinikte YOK (bkz. rapor
"gercek hasta verisi" bolumu -- encoder'in 215 boyutunun ~200'u orada
bulunmuyor). E2 ~ E1 cikarsa bu bir SORUN OLMAKTAN CIKAR.

Kullanim:
    python scripts/faz8_bilgi_mi_mimari_mi.py --data data/transient_dataset_v3_lag
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

import numpy as np
import torch
import torch.nn as nn

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")

KOVARYATLAR = ["age", "weight_kg", "height_cm", "baseline_hr", "baseline_sbp",
               "baseline_dbp", "baseline_spo2", "renal_function",
               "hepatic_function", "potassium_mEqL", "calcium_mgdL"]
HEDEFLER = ["ef", "co", "current_hr", "edv", "esv"]


def yukle(data_dir):
    d = np.load(os.path.join(data_dir, "dataset.npz"), allow_pickle=True)
    order = np.lexsort((d["frame_idx"], d["trajectory_id"]))
    gerekli = (["trajectory_id", "frame_idx", "conc_mg_L", "split", "traj_p", "traj_v"]
               + KOVARYATLAR + HEDEFLER)
    cols = {k: d[k][order] for k in gerekli}
    tid = cols["trajectory_id"]
    return cols, np.split(np.arange(len(tid)), np.where(np.diff(tid) != 0)[0] + 1)


def kur(cols, dilimler, split):
    """Doner: (taban17, taban_pv, anlik_pv, konz, hedef_delta)."""
    T17, TPV, APV, KON, Y = [], [], [], [], []
    for s in dilimler:
        if str(cols["split"][s[0]]) != split:
            continue
        b = np.array([cols[t][s[0]] for t in HEDEFLER], dtype=np.float64)
        cov = np.array([cols[c][s[0]] for c in KOVARYATLAR], dtype=np.float64)
        taban17 = np.concatenate([b, cov])
        taban_pv = np.concatenate([cols["traj_p"][s[0]], cols["traj_v"][s[0]]]).astype(np.float64)
        for k in range(1, len(s)):
            i = s[k]
            T17.append(taban17)
            TPV.append(taban_pv)
            APV.append(np.concatenate([cols["traj_p"][i], cols["traj_v"][i]]).astype(np.float64))
            KON.append([cols["conc_mg_L"][i]])
            Y.append(np.array([cols[t][i] for t in HEDEFLER], dtype=np.float64) - b)
    return (np.array(T17), np.array(TPV), np.array(APV),
            np.array(KON), np.array(Y))


def egit(Xtr, Dtr, Xte, seed, epochs, hidden=128, lr=1e-3, batch=256):
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd < 1e-9] = 1.0
    dmu, dsd = Dtr.mean(0), Dtr.std(0)
    dsd[dsd < 1e-12] = 1.0
    net = nn.Sequential(nn.Linear(Xtr.shape[1], hidden), nn.ReLU(),
                        nn.Linear(hidden, hidden), nn.ReLU(),
                        nn.Linear(hidden, len(HEDEFLER)))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    xt = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    yt = torch.tensor((Dtr - dmu) / dsd, dtype=torch.float32)
    xe = torch.tensor((Xte - mu) / sd, dtype=torch.float32)
    for _ in range(epochs):
        idx = torch.randperm(len(xt))
        for i in range(0, len(xt), batch):
            b = idx[i:i + batch]
            opt.zero_grad()
            nn.functional.mse_loss(net(xt[b]), yt[b]).backward()
            opt.step()
    with torch.no_grad():
        return net(xe).numpy() * dsd + dmu


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=str,
                    default=os.path.join(BASE_DIR, "data", "transient_dataset_v3_lag"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    cols, dil = yukle(args.data)
    tr = kur(cols, dil, "train")
    te = kur(cols, dil, "test")
    print(f"Veri: {os.path.basename(args.data)} | egitim {len(tr[4])}, test {len(te[4])}")

    varyantlar = {
        "E1 (17 sayi)": lambda d: np.concatenate([d[0], d[3]], axis=1),
        "E2 (+taban P-V)": lambda d: np.concatenate([d[0], d[1], d[3]], axis=1),
        "E3 (+anlik P-V)": lambda d: np.concatenate([d[0], d[1], d[2], d[3]], axis=1),
    }
    Yte = te[4]
    pers = {t: float(np.mean(np.abs(Yte[:, j]))) for j, t in enumerate(HEDEFLER)}

    sonuc = {}
    for ad, f in varyantlar.items():
        Xtr, Xte = f(tr), f(te)
        tohum = {t: [] for t in HEDEFLER}
        for seed in args.seeds:
            pred = egit(Xtr, tr[4], Xte, seed, args.epochs)
            for j, t in enumerate(HEDEFLER):
                tohum[t].append(float(np.mean(np.abs(Yte[:, j] - pred[:, j]))))
        sonuc[ad] = tohum
        print(f"  {ad} bitti ({Xtr.shape[1]} ozellik)")

    print("\n" + "=" * 92)
    print(f"BILGI mi MIMARI mi — test MAE ({len(args.seeds)} tohum)")
    print("=" * 92)
    print(f"{'alan':<12}{'persistence':>13}" + "".join(f"{a:>22}" for a in varyantlar))
    print("-" * 92)
    for t in HEDEFLER:
        satir = f"{t:<12}{pers[t]:>13.4f}"
        for ad in varyantlar:
            a = np.array(sonuc[ad][t])
            satir += f"{a.mean():>14.4f} {100*a.mean()/pers[t]:>5.0f}%"
        print(satir)

    print("\nYORUM")
    print("-" * 92)
    for t in HEDEFLER:
        e1 = float(np.mean(sonuc["E1 (17 sayi)"][t]))
        e2 = float(np.mean(sonuc["E2 (+taban P-V)"][t]))
        pay = 100.0 * (e1 - e2) / pers[t]
        karar = "P-V EGRILERI BILGI TASIYOR" if pay > 5 else "P-V egrileri ek bilgi tasimiyor"
        print(f"  {t:<12} E1->E2 kazanci sinyalin %{pay:5.1f}'i   {karar}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"data": args.data, "persistence": pers, "sonuc": sonuc}, fh,
                      indent=2, ensure_ascii=False)
        print(f"\nkaydedildi: {args.out}")


if __name__ == "__main__":
    main()
