"""
FAZ 4 — DOGRUDAN ESLEME MODELI (otoregresif JEPA'ya karsi referans)
====================================================================

NEDEN VAR: `transient_dataset_v2_newphys` uzerinde olculdugu gibi, veri
HAFIZASIZ oldugu icin otoregresif JEPA persistence baseline'in bile
altinda kaliyordu; rollout'suz basit bir MLP onu 2-12 kat yeniyordu.
Yeni veri (`transient_dataset_v3_lag`) etki-bolmesi gecikmesi iceriyor ve
OLCULEN hafiza orani ~%13. Bu script, o hafizanin mimari secimini
gercekten degistirip degistirmedigini test eder.

UC VARYANT (hafiza iddiasini IZOLE etmek icin):

  D1  baseline + kovaryatlar + O ANKI konsantrasyon
      -> gecmise erisimi YOK. Veri hafizasizsa bu yeterlidir; hafiza
         varsa D1 sistematik olarak yanilmak ZORUNDADIR (ayni
         konsantrasyon, yukselen/dusen kolda farkli cikti).

  D2  D1 + son K karenin konsantrasyon penceresi
      -> gecmise SINIRLI erisim. D2 > D1 ise hafiza gercekten
         kullanilabilir bilgidir (sadece gurultu degil).

  D3  D1 + analitik gecikmeli etki (tau BILINIYOR varsayimi)
      -> ust sinir. Gercek hastane verisinde tau bilinmedigi icin bu
         varyant PRATIKTE kullanilamaz; yalnizca "hafiza ne kadar
         aciklanabilir" sorusunun tavanini olcer.

Ayrica PERSISTENCE (hic degisme) baseline'i her alan icin raporlanir --
bir modelin ondan kotu olmasi, hicbir sey ogrenmedigi anlamina gelir.

3 TOHUM kurali: hicbir varyant tek tohumla "kazandi" diye
isaretlenmez (bkz. `worldmodel.evaluation.paired_stats`).

Kullanim:
    python scripts/faz4_dogrudan_model.py --data data/transient_dataset_v3_lag
    python scripts/faz4_dogrudan_model.py --data ... --history-k 12 --tau 40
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
    gerekli = (["trajectory_id", "frame_idx", "conc_mg_L", "split", "elapsed_min"]
               + KOVARYATLAR + HEDEFLER)
    cols = {k: d[k][order] for k in gerekli}
    tid = cols["trajectory_id"]
    sinirlar = np.where(np.diff(tid) != 0)[0] + 1
    return cols, np.split(np.arange(len(tid)), sinirlar)


def ozellik_kur(cols, dilimler, split, history_k, tau_s):
    """
    Her kare icin (ozellikler, hedef, baseline) uclusu uretir.

    Donen X'in sutun duzeni:
      [baseline hedefleri (5)] [kovaryatlar (11)] [conc_t]
      [gecmis penceresi (history_k)] [gecikmeli etki (1)]
    Varyantlar bu sutunlarin ALT KUMELERINI kullanir (bkz. sutun_maskesi).
    """
    X, Y, B = [], [], []
    for s in dilimler:
        if str(cols["split"][s[0]]) != split:
            continue
        b = np.array([cols[t][s[0]] for t in HEDEFLER], dtype=np.float64)
        cov = np.array([cols[c][s[0]] for c in KOVARYATLAR], dtype=np.float64)
        conc = cols["conc_mg_L"][s].astype(np.float64)
        t_dk = cols["elapsed_min"][s].astype(np.float64)
        dt_s = float(np.median(np.diff(t_dk))) * 60.0 if len(t_dk) > 1 else 0.0

        # analitik gecikmeli etki (D3 icin) -- ETKI degil, konsantrasyonun
        # gecikmeli hali; olcek farki agin ilk katmaninda ogrenilir.
        gecikmeli = np.zeros_like(conc)
        alpha = 1.0 - np.exp(-dt_s / tau_s) if (tau_s and tau_s > 0 and dt_s > 0) else 1.0
        x = 0.0
        for i in range(len(conc)):
            x += (conc[i] - x) * alpha
            gecikmeli[i] = x

        for k, idx in enumerate(s):
            if k == 0:
                continue                      # frame 0 = ilac oncesi, hedef degil
            pencere = np.zeros(history_k)
            for j in range(history_k):
                kk = k - 1 - j
                pencere[j] = conc[kk] if kk >= 0 else 0.0
            X.append(np.concatenate([b, cov, [conc[k]], pencere, [gecikmeli[k]]]))
            Y.append(np.array([cols[t][idx] for t in HEDEFLER], dtype=np.float64))
            B.append(b)
    return np.array(X), np.array(Y), np.array(B)


def sutun_maskesi(varyant, history_k):
    """Varyantin kullanacagi sutunlari secen boolean maske."""
    n_taban = len(HEDEFLER) + len(KOVARYATLAR) + 1      # baseline + kovaryat + conc_t
    toplam = n_taban + history_k + 1
    m = np.zeros(toplam, dtype=bool)
    m[:n_taban] = True                                   # D1 hepsinde var
    if varyant == "D2":
        m[n_taban:n_taban + history_k] = True
    elif varyant == "D3":
        m[-1] = True
    return m


def egit_ve_olc(Xtr, Dtr, Xte, seed, epochs, hidden=128, lr=1e-3, batch=256):
    torch.manual_seed(seed)
    np.random.seed(seed)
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
    ap.add_argument("--history-k", type=int, default=12,
                    help="D2 icin gecmis penceresi uzunlugu (kare)")
    ap.add_argument("--tau", type=float, default=40.0,
                    help="D3 icin analitik gecikme sabiti (s) -- veriyi ureten degerle AYNI olmali")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    print(f"Veri: {os.path.basename(args.data)}")
    cols, dilimler = yukle(args.data)
    Xtr, Ytr, Btr = ozellik_kur(cols, dilimler, "train", args.history_k, args.tau)
    Xte, Yte, Bte = ozellik_kur(cols, dilimler, "test", args.history_k, args.tau)
    print(f"  egitim ornegi {len(Xtr)}, test ornegi {len(Xte)}, "
          f"ozellik {Xtr.shape[1]} (gecmis K={args.history_k}, tau={args.tau:.0f}s)")

    Dtr = Ytr - Btr
    persistence = {t: float(np.mean(np.abs(Yte[:, j] - Bte[:, j])))
                   for j, t in enumerate(HEDEFLER)}

    sonuc = {}
    for varyant in ["D1", "D2", "D3"]:
        m = sutun_maskesi(varyant, args.history_k)
        tohum_mae = {t: [] for t in HEDEFLER}
        for seed in args.seeds:
            pred = egit_ve_olc(Xtr[:, m], Dtr, Xte[:, m], seed, args.epochs) + Bte
            for j, t in enumerate(HEDEFLER):
                tohum_mae[t].append(float(np.mean(np.abs(Yte[:, j] - pred[:, j]))))
        sonuc[varyant] = tohum_mae
        print(f"  {varyant} bitti ({int(m.sum())} ozellik, {len(args.seeds)} tohum)")

    print("\n" + "=" * 92)
    print("SONUC — test MAE (3 tohum ortalamasi +- std)")
    print("=" * 92)
    print(f"{'alan':<12}{'persistence':>13}{'D1 anlik':>20}{'D2 +gecmis':>20}{'D3 +analitik':>20}")
    print("-" * 92)
    for t in HEDEFLER:
        satir = f"{t:<12}{persistence[t]:>13.4f}"
        for v in ["D1", "D2", "D3"]:
            a = np.array(sonuc[v][t])
            satir += f"{a.mean():>13.4f}±{a.std():<6.4f}"
        print(satir)

    print("\nYORUM — gecmis eklemenin kazanci")
    print("-" * 92)
    print("  DIKKAT: kazanci D1'in HATASINA oranlamak yaniltir -- hata zaten")
    print("  kucuk oldugu icin kucuk bir mutlak iyilesme buyuk yuzde gosterir.")
    print("  Asagida kazanc, SINYAL olceginde (persistence MAE) normalize edildi:")
    print("  persistence, 'hic degisme' diyen modelin hatasi, yani ogrenilecek")
    print("  hareketin buyuklugu.\n")
    print(f"{'alan':<12}{'mutlak kazanc':>16}{'sinyalin yuzdesi':>20}{'karar':>26}")
    for t in HEDEFLER:
        d1 = float(np.mean(sonuc["D1"][t]))
        d2 = float(np.mean(sonuc["D2"][t]))
        mutlak = d1 - d2
        pay = 100.0 * mutlak / persistence[t] if persistence[t] > 0 else 0.0
        # Esik: sinyalin %5'i. Bunun altinda kalan bir kazanc, mimari
        # secimini degistirmeye yetmez.
        karar = "hafiza ANLAMLI" if pay > 5.0 else "ihmal edilebilir"
        print(f"  {t:<12}{mutlak:>14.5f}{pay:>19.1f}%{karar:>26}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"data": args.data, "persistence": persistence,
                       "sonuc": sonuc, "history_k": args.history_k,
                       "tau": args.tau, "epochs": args.epochs,
                       "seeds": args.seeds}, f, indent=2, ensure_ascii=False)
        print(f"\nkaydedildi: {args.out}")


if __name__ == "__main__":
    main()
