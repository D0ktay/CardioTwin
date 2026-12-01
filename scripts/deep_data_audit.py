"""
DERİN VERİ DENETİMİ — yeni fizikli veri gerçekten doğru mu?
==============================================================

FAZ 0 doğrulamaları veriyi "biçimsel" olarak kontrol ediyordu (iç
tutarlılık, varyans, fizyolojik aralık) ve hepsi geçti. Ama biçimsel
doğruluk, verinin FİZYOLOJİK OLARAK ANLAMLI olduğunu göstermez.

ASIL SORU: Kardiyak debideki (CO) hareket, gerçekten ilaca verilen bir
yanıt mı — yoksa PFC'yi (basınç-akış düzenleyici) kapatmanın sayısal bir
yan etkisi mi?

Bu ayrımı yapmak kritik, çünkü:
  * İlaca bağlı gerçek bir yanıtsa -> model bunu ÖĞRENEBİLİR ve öğrenmeli.
  * Sayısal bir kayma/artefaktsa -> model onu öğrenmeye çalışmak zaman
    kaybı; hatta gürültüyü ezberler.

DENETİMLER:
  A. YÖN     -- esmolol bir beta-blokerdir; nabzı ve kasılmayı azaltır,
                dolayısıyla CO'yu DÜŞÜRMELİ. Yükseltiyorsa fizyoloji ters.
  B. ZAMANLAMA -- CO, ilaç konsantrasyonu eğrisini TAKİP ETMELİ: konsantrasyon
                pikteyken en düşük, ilaç temizlenirken toparlanmalı.
                Etmiyorsa hareket ilaçtan gelmiyor demektir.
  C. TUTARLILIK -- yanıt hastadan hastaya tutarlı mı, yoksa rastgele mi?
  D. DÜZGÜNLÜK -- eğriler pürüzsüz mü, yoksa sayısal sıçramalar var mı?
  E. BÜYÜKLÜK  -- yanıt klinik olarak makul mü?
  F. BAŞLANGIÇ -- ilaç öncesi (frame 0) durum hastalar arası tutarlı mı?
  G. BOZUK KAYIT -- NaN/sonsuz, kesilmiş trajectory, tekrar eden kayıt.

Kullanım:
    python scripts/deep_data_audit.py
    python scripts/deep_data_audit.py --data data/transient_dataset_large
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

import numpy as np

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
FIELDS = ["ef", "co", "edv", "esv"]


def yukle(path):
    d = np.load(os.path.join(path, "dataset.npz"), allow_pickle=True)
    tid = d["trajectory_id"]
    fi = d["frame_idx"]
    order = np.lexsort((fi, tid))
    out = {k: d[k][order] for k in
           ["trajectory_id", "frame_idx", "conc_mg_L", "current_hr", "ef", "co",
            "edv", "esv", "weight_kg", "dose_mg_per_kg", "truncated", "split"]}
    return out


def trajectory_dilimleri(a):
    tid = a["trajectory_id"]
    sinirlar = np.where(np.diff(tid) != 0)[0] + 1
    return np.split(np.arange(len(tid)), sinirlar)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=str,
                         default=os.path.join(BASE_DIR, "data", "transient_dataset_v2_newphys"))
    args = parser.parse_args()

    a = yukle(args.data)
    dilimler = trajectory_dilimleri(a)
    print(f"Veri: {os.path.basename(args.data)}")
    print(f"  {len(dilimler)} trajectory, {len(a['trajectory_id'])} kare\n")

    # ---------------------------------------------------------------
    print("=" * 88)
    print("G. BOZUK KAYIT KONTROLÜ")
    print("=" * 88)
    for f in FIELDS + ["current_hr", "conc_mg_L"]:
        v = a[f].astype(float)
        n_nan = int(np.sum(~np.isfinite(v)))
        print(f"  {f:<10} NaN/sonsuz: {n_nan}")
    n_trunc = int(np.sum(a["truncated"]))
    print(f"  kesilmiş (truncated) kare: {n_trunc}")
    uzunluklar = [len(d) for d in dilimler]
    print(f"  trajectory uzunlukları: min={min(uzunluklar)} maks={max(uzunluklar)} "
          f"(hepsi aynı mı: {len(set(uzunluklar)) == 1})")

    # ---------------------------------------------------------------
    print("\n" + "=" * 88)
    print("A. YÖN — esmolol (beta-bloker) CO'yu DÜŞÜRMELİ")
    print("=" * 88)
    dusen, yukselen, degismeyen = 0, 0, 0
    co_degisim = []
    for d in dilimler:
        co = a["co"][d].astype(float)
        conc = a["conc_mg_L"][d].astype(float)
        pik_i = int(np.argmax(conc))              # ilacın en yoğun olduğu kare
        delta = co[pik_i] - co[0]                 # ilaç öncesine göre değişim
        co_degisim.append(delta)
        if delta < -1e-6:
            dusen += 1
        elif delta > 1e-6:
            yukselen += 1
        else:
            degismeyen += 1
    co_degisim = np.array(co_degisim)
    print(f"  Konsantrasyon pikinde CO, ilaç öncesine göre:")
    print(f"    DÜŞEN     : {dusen}/{len(dilimler)}  (%{100*dusen/len(dilimler):.1f})  <- beklenen")
    print(f"    YÜKSELEN  : {yukselen}/{len(dilimler)}  (%{100*yukselen/len(dilimler):.1f})")
    print(f"    değişmeyen: {degismeyen}")
    print(f"  ortalama değişim: {co_degisim.mean():+.4f} L/dk "
          f"(medyan {np.median(co_degisim):+.4f})")
    yon_ok = dusen / len(dilimler) > 0.9
    print(f"  -> {'GEÇTİ' if yon_ok else 'SORUN'}: "
          f"{'yön fizyolojik olarak doğru' if yon_ok else 'YÖN BEKLENENİN TERSİ'}")

    # ---------------------------------------------------------------
    print("\n" + "=" * 88)
    print("B. ZAMANLAMA — CO, ilaç konsantrasyonunu takip ediyor mu?")
    print("=" * 88)
    korelasyonlar = []
    for d in dilimler:
        co = a["co"][d].astype(float)
        conc = a["conc_mg_L"][d].astype(float)
        if co.std() > 1e-12 and conc.std() > 1e-12:
            korelasyonlar.append(np.corrcoef(conc, co)[0, 1])
    korelasyonlar = np.array(korelasyonlar)
    print(f"  trajectory içi korelasyon(konsantrasyon, CO):")
    print(f"    ortalama {korelasyonlar.mean():+.3f}, medyan {np.median(korelasyonlar):+.3f}")
    print(f"    güçlü NEGATİF (< -0.7) olan: "
          f"{int(np.sum(korelasyonlar < -0.7))}/{len(korelasyonlar)} "
          f"(%{100*np.sum(korelasyonlar < -0.7)/len(korelasyonlar):.1f})  <- beklenen")
    print(f"    pozitif (> 0) olan          : {int(np.sum(korelasyonlar > 0))}")
    zaman_ok = np.median(korelasyonlar) < -0.7
    print(f"  -> {'GEÇTİ' if zaman_ok else 'SORUN'}: "
          f"{'CO ilaç eğrisini takip ediyor' if zaman_ok else 'CO ilaçla İLİŞKİSİZ hareket ediyor'}")

    # ---------------------------------------------------------------
    print("\n" + "=" * 88)
    print("C. DOZ-YANIT — yüksek doz daha büyük CO düşüşü üretmeli")
    print("=" * 88)
    dozlar = np.array([a["dose_mg_per_kg"][d][0] for d in dilimler], dtype=float)
    if dozlar.std() > 1e-12:
        r = np.corrcoef(np.log(dozlar + 1e-12), co_degisim)[0, 1]
        print(f"  korelasyon(log doz, CO değişimi): {r:+.3f}   <- NEGATİF beklenir")
        # doz çeyrekleri
        q = np.quantile(dozlar, [0.25, 0.5, 0.75])
        for ad, maske in [("en düşük %25", dozlar <= q[0]),
                           ("orta %50", (dozlar > q[0]) & (dozlar <= q[2])),
                           ("en yüksek %25", dozlar > q[2])]:
            print(f"    {ad:<15} doz {dozlar[maske].mean():.4f} -> "
                  f"CO değişimi {co_degisim[maske].mean():+.4f}")
        doz_ok = r < -0.3
        print(f"  -> {'GEÇTİ' if doz_ok else 'SORUN'}: "
              f"{'doz-yanıt ilişkisi var' if doz_ok else 'DOZ-YANIT İLİŞKİSİ ZAYIF/YOK'}")
    else:
        print("  tek doz -- doz-yanıt ölçülemez")

    # ---------------------------------------------------------------
    print("\n" + "=" * 88)
    print("D. DÜZGÜNLÜK — sayısal sıçrama var mı?")
    print("=" * 88)
    for f in ["co", "ef", "edv", "current_hr"]:
        sicrama_orani = []
        for d in dilimler[:400]:
            v = a[f][d].astype(float)
            if len(v) < 3:
                continue
            adim = np.abs(np.diff(v))
            if adim.mean() > 1e-12:
                sicrama_orani.append(adim.max() / adim.mean())
        sicrama_orani = np.array(sicrama_orani)
        print(f"  {f:<11} en büyük adım / ortalama adım: "
              f"ortalama {sicrama_orani.mean():.1f}, maks {sicrama_orani.max():.1f}")

    # ---------------------------------------------------------------
    print("\n" + "=" * 88)
    print("E. BÜYÜKLÜK — yanıt klinik olarak makul mü?")
    print("=" * 88)
    for f in FIELDS + ["current_hr"]:
        ic_degisim, hastalar_arasi = [], []
        for d in dilimler:
            v = a[f][d].astype(float)
            ic_degisim.append(v.max() - v.min())
            hastalar_arasi.append(v[0])
        ic = np.mean(ic_degisim)
        arasi = np.std(hastalar_arasi)
        print(f"  {f:<11} trajectory içi hareket {ic:8.4f} | "
              f"hastalar arası std {arasi:8.4f} | oran {ic/max(arasi,1e-12):.3f}")
    print("\n  (oran, modelin öğrenmesi gereken DİNAMİĞİN, hastalar arası")
    print("   farktan ne kadar küçük olduğunu gösterir -- 0.1'in altı, R²'nin")
    print("   dinamiği gizlemesi anlamına gelir)")

    # ---------------------------------------------------------------
    print("\n" + "=" * 88)
    print("F. BAŞLANGIÇ DURUMU — ilaç öncesi (frame 0) tutarlı mı?")
    print("=" * 88)
    for f in FIELDS + ["current_hr"]:
        bas = np.array([a[f][d][0] for d in dilimler], dtype=float)
        print(f"  {f:<11} ortalama {bas.mean():9.4f}  std {bas.std():8.4f}  "
              f"aralık [{bas.min():.3f}, {bas.max():.3f}]")
    # aynı hastanın iki dozunda başlangıç AYNI olmalı (ilaç öncesi!)
    hasta_bas = {}
    for d in dilimler:
        w = round(float(a["weight_kg"][d][0]), 6)
        hasta_bas.setdefault(w, []).append(float(a["co"][d][0]))
    farkli = [max(v) - min(v) for v in hasta_bas.values() if len(v) > 1]
    if farkli:
        print(f"\n  Aynı hastanın farklı dozlarında ilaç-öncesi CO farkı:")
        print(f"    ortalama {np.mean(farkli):.6f}, maks {np.max(farkli):.6f}")
        print(f"    -> {'GEÇTİ (ilaç öncesi doza bağlı değil, doğru)' if np.max(farkli) < 1e-6 else 'SORUN: ilaç ÖNCESİ durum doza göre değişiyor'}")


if __name__ == "__main__":
    main()
