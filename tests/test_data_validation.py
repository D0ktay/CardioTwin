"""
`worldmodel.data_validation` testleri (FAZ 0).

Bu kontroller projede GERÇEKTEN yaşanmış bir hatayı yeniden yakalamak için
yazıldı: kardiyak debi (CO) 780 hastanın tamamında fiilen sabit çıkıyordu
(std 0.004) ve bu aylarca "model öğrenemiyor" sanılmıştı. Testler, alarmın
o durumu yakaladığını VE normal fizyolojik değişkenliği yanlışlıkla
işaretlemediğini doğruluyor.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from worldmodel.data_validation import (
    check_internal_consistency,
    check_variance,
    check_physiological_range,
    out_of_range_mask,
    validate_dataset_arrays,
    PHYSIOLOGICAL_RANGES,
    VARIANCE_CV_THRESHOLD,
)


# --------------------------------------------------------------------------
# İç tutarlılık
# --------------------------------------------------------------------------

def test_ic_tutarlilik_dogru_veride_gecer():
    """EF/CO, EDV/ESV/HR'den doğru hesaplanmışsa hiçbir ihlal olmamalı."""
    edv = np.array([120.0, 140.0, 100.0])
    esv = np.array([50.0, 60.0, 45.0])
    hr = np.array([70.0, 80.0, 65.0])
    ef = (edv - esv) / edv * 100.0
    co = (edv - esv) * hr / 1000.0

    ef_res, co_res = check_internal_consistency(edv, esv, hr, ef, co)

    assert ef_res.passed and ef_res.n_violations == 0
    assert co_res.passed and co_res.n_violations == 0


def test_ic_tutarlilik_bozuk_ef_yakalanir():
    """EF kasıtlı olarak bozulursa alarm vermeli."""
    edv = np.array([120.0, 140.0, 100.0])
    esv = np.array([50.0, 60.0, 45.0])
    hr = np.array([70.0, 80.0, 65.0])
    ef = (edv - esv) / edv * 100.0
    co = (edv - esv) * hr / 1000.0
    ef_bozuk = ef.copy()
    ef_bozuk[1] *= 1.5          # %50 sapma

    ef_res, co_res = check_internal_consistency(edv, esv, hr, ef_bozuk, co)

    assert not ef_res.passed
    assert ef_res.n_violations == 1
    assert co_res.passed          # CO'ya dokunulmadı


def test_ic_tutarlilik_sifir_edv_cokmez():
    """EDV=0 (bölme hatası riski) kontrolü çökertmemeli."""
    edv = np.array([0.0, 120.0])
    esv = np.array([0.0, 50.0])
    hr = np.array([70.0, 70.0])
    ef = np.array([0.0, (120.0 - 50.0) / 120.0 * 100.0])
    co = (edv - esv) * hr / 1000.0

    ef_res, co_res = check_internal_consistency(edv, esv, hr, ef, co)

    assert np.isfinite(ef_res.n_violations)
    assert co_res.passed


# --------------------------------------------------------------------------
# Varyans alarmı -- projenin gerçek hatasını yakalaması gereken kontrol
# --------------------------------------------------------------------------

def test_varyans_alarmi_gercek_co_hatasini_yakalar():
    """
    REGRESYON TESTİ: eski veri setindeki CO dağılımı (ortalama 5.094,
    std 0.004) mutlaka UYARI vermeli. Bu kontrol olmasaydı aynı hata
    tekrar sessizce geçebilirdi.
    """
    rng = np.random.default_rng(0)
    co_bozuk = rng.normal(5.0938, 0.0040, size=2000)

    sonuc = check_variance(co_bozuk, "CO")

    assert not sonuc.passed
    assert "constant" in sonuc.detail


def test_varyans_alarmi_saglikli_co_yu_isaretlemez():
    """Yeni fizikle üretilen CO (std 0.74) alarm VERMEMELİ."""
    rng = np.random.default_rng(0)
    co_saglikli = rng.normal(5.55, 0.735, size=2000)

    sonuc = check_variance(co_saglikli, "CO")

    assert sonuc.passed


def test_varyans_alarmi_normal_fizyolojik_alanlari_isaretlemez():
    """EF/HR/EDV/ESV'nin gerçek ölçülen değişkenliği eşiğin çok üstünde."""
    rng = np.random.default_rng(1)
    for ad, ortalama, std in [("EF", 54.15, 8.58), ("HR", 76.27, 15.83),
                               ("EDV", 129.50, 21.36), ("ESV", 59.51, 16.78)]:
        sonuc = check_variance(rng.normal(ortalama, std, size=1000), ad)
        assert sonuc.passed, f"{ad} yanlışlıkla sabit sayıldı: {sonuc.detail}"


def test_varyans_esigi_sinirda_dogru_davranir():
    """Varyasyon katsayısı tam eşiğin altında/üstünde doğru karar verilmeli."""
    ortalama = 100.0
    altinda = np.array([ortalama - 0.1, ortalama + 0.1] * 50)      # CV ~ %0.1
    ustunde = np.array([ortalama - 5.0, ortalama + 5.0] * 50)      # CV ~ %5

    assert not check_variance(altinda, "test").passed
    assert check_variance(ustunde, "test").passed
    assert VARIANCE_CV_THRESHOLD == 0.01


def test_varyans_bos_dizi_cokmez():
    sonuc = check_variance(np.array([]), "bos")
    assert not sonuc.passed


# --------------------------------------------------------------------------
# Fizyolojik aralık
# --------------------------------------------------------------------------

def test_fizyolojik_aralik_normal_degerler_gecer():
    ef = np.array([45.0, 55.0, 65.0])
    assert check_physiological_range(ef, "ef").passed


def test_fizyolojik_aralik_ihlali_yakalanir():
    """Aralık dışı değerler sayılmalı ama SİLİNMEMELİ (sadece rapor)."""
    hr = np.array([70.0, 250.0, 30.0, 80.0])      # 250 ve 30 aralık dışı
    sonuc = check_physiological_range(hr, "hr")

    assert not sonuc.passed
    assert sonuc.n_violations == 2
    assert sonuc.n_total == 4


def test_out_of_range_mask_dogru_satirlari_isaretler():
    edv = np.array([120.0, 20.0, 300.0, 150.0])   # 20 ve 300 aralık dışı
    maske = out_of_range_mask(edv, "edv")
    assert maske.tolist() == [False, True, True, False]


def test_tanimsiz_alan_atlanir():
    sonuc = check_physiological_range(np.array([1.0, 2.0]), "bilinmeyen_alan")
    assert sonuc.passed


def test_ef_ust_siniri_hiperdinamik_kalbi_kabul_eder():
    """
    EF üst sınırı 75 iken pilot veride 12 kare (75.03-75.99) işaretlenmişti.
    Bu değerler fizyolojik olarak geçerli (hiperdinamik dolaşım), bu yüzden
    sınır 80'e genişletildi. Test bu kararı sabitliyor.
    """
    assert PHYSIOLOGICAL_RANGES["ef"][1] == 80.0
    assert check_physiological_range(np.array([75.99]), "ef").passed
    assert not check_physiological_range(np.array([85.0]), "ef").passed


# --------------------------------------------------------------------------
# Uçtan uca
# --------------------------------------------------------------------------

def test_validate_dataset_arrays_hicbir_seyi_silmez():
    """Doğrulama sadece rapor üretir; girdi dizilerini DEĞİŞTİRMEZ."""
    rng = np.random.default_rng(2)
    n = 200
    edv = rng.normal(130, 20, n)
    esv = rng.normal(60, 15, n)
    hr = rng.normal(76, 16, n)
    arrays = {
        "edv": edv.copy(), "esv": esv.copy(), "current_hr": hr.copy(),
        "ef": (edv - esv) / edv * 100.0,
        "co": (edv - esv) * hr / 1000.0,
    }
    kopya = {k: v.copy() for k, v in arrays.items()}

    sonuclar = validate_dataset_arrays(arrays, verbose=False)

    assert len(sonuclar) > 0
    for k in arrays:
        np.testing.assert_array_equal(arrays[k], kopya[k]), f"{k} değiştirildi"


def test_validate_dataset_arrays_eksik_alanla_cokmez():
    """Bazı alanlar yoksa kontrol atlanmalı, hata fırlatmamalı."""
    sonuclar = validate_dataset_arrays({"ef": np.array([50.0, 60.0])}, verbose=False)
    assert isinstance(sonuclar, list)


# --------------------------------------------------------------------------
# FAZ 0.5 -- doz orneklemesi (digoxin/OOD kapsami)
# --------------------------------------------------------------------------

def test_doz_araligi_digoksini_kapsiyor():
    """
    Eski aralik (0.1, 1.0) -> pik konsantrasyon 0.0325-0.3251 mg/L.
    Digoksinin varsayilan dozdaki piki 0.00099 mg/L, yani alt sinirin
    33 KATI ALTINDA idi. Yeni alt sinir (0.003 mg/kg -> pik 0.000975)
    o calisma noktasini kapsamali.
    """
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from generate_dynamics_dataset import ESMOLOL_DOSE_RANGE_MG_PER_KG

    lo, hi = ESMOLOL_DOSE_RANGE_MG_PER_KG
    assert lo <= 0.003, "alt sinir digoksinin calisma noktasini kapsamiyor"
    assert hi == 1.0


def test_sabit_izgara_geriye_donuk_uyumlu():
    """rng verilmezse eski (deterministik) davranis korunmali."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from generate_dynamics_dataset import sample_dose_grid, ESMOLOL_DOSE_RANGE_MG_PER_KG

    lo, hi = ESMOLOL_DOSE_RANGE_MG_PER_KG
    g = sample_dose_grid(4)
    assert len(g) == 4
    assert np.isclose(g[0], lo) and np.isclose(g[-1], hi)
    # log araligi: ardisik oranlar esit olmali
    oranlar = g[1:] / g[:-1]
    assert np.allclose(oranlar, oranlar[0]), "logaritmik aralik degil"


def test_rastgele_doz_ornekleme_araligi_surekli_kapsiyor():
    """
    BULUNAN KUSUR: eski kod her hastaya AYNI izgarayi veriyordu; 1560
    trajectory'lik veride yalnizca 2 farkli doz vardi. rng ile ornekleme
    populasyon genelinde araligi SUREKLI kapsamali.
    """
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from generate_dynamics_dataset import sample_dose_grid, ESMOLOL_DOSE_RANGE_MG_PER_KG

    lo, hi = ESMOLOL_DOSE_RANGE_MG_PER_KG
    rng = np.random.default_rng(0)
    tum = np.concatenate([sample_dose_grid(2, rng=rng) for _ in range(400)])

    assert len(np.unique(tum)) > 700, "dozlar hala ayrik/tekrarli"
    assert tum.min() >= lo and tum.max() <= hi
    # log-uniform: log uzayinda kabaca duzgun dagilmali (ceyreklikler esit)
    log_t = np.log(tum)
    ceyrekler = np.percentile(log_t, [25, 50, 75])
    beklenen = np.log(lo) + np.array([0.25, 0.5, 0.75]) * (np.log(hi) - np.log(lo))
    assert np.allclose(ceyrekler, beklenen, atol=0.35), \
        f"log-uniform degil: {ceyrekler} vs {beklenen}"


def test_doz_rng_hasta_dizisini_bozmuyor():
    """
    Doz ornekleme AYRI bir rng kullanmali -- ana rng'den cekmek hasta
    dizisini kaydirir ve ayni seed'in ayni hastalari uretme garantisini
    bozardi.
    """
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from generate_dynamics_dataset import sample_synthetic_patient, sample_dose_grid

    # doz cekmeden
    rng_a = np.random.default_rng(42)
    hastalar_a = [sample_synthetic_patient(rng_a, i) for i in range(5)]

    # arada AYRI rng'den doz cekerek
    rng_b = np.random.default_rng(42)
    dose_rng = np.random.default_rng(42 + 1_000_000)
    hastalar_b = []
    for i in range(5):
        hastalar_b.append(sample_synthetic_patient(rng_b, i))
        sample_dose_grid(2, rng=dose_rng)

    for a, b in zip(hastalar_a, hastalar_b):
        assert a.weight_kg == b.weight_kg and a.baseline_hr == b.baseline_hr
