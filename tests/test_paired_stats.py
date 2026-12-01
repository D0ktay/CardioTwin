"""
`worldmodel.evaluation.paired_stats` testleri (FAZ 1.1).

İstatistik kodu sessizce yanlış olabilir -- bu yüzden testler BİLİNEN doğru
cevaplara ve elle doğrulanabilir küçük örneklere dayanıyor.

En kritik test: `test_benimseme_esigi_v4_hatasini_engellerdi` -- bu proje
daha önce tek tohumlu bir kazancı benimseyip geri almak zorunda kaldı
(bkz. JEPA_SYSTEM_REPORT.md §10.6). Benimseme eşiği o hatayı yakalamalı.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from worldmodel.evaluation.paired_stats import (
    cliffs_delta,
    cliffs_magnitude,
    paired_permutation_test,
    compare_paired_errors,
    meets_adoption_threshold,
    format_comparison_table,
    ADOPTION_P_THRESHOLD,
    ADOPTION_CLIFF_DELTA_THRESHOLD,
)


# --------------------------------------------------------------------------
# Cliff's delta -- elle doğrulanabilir değerler
# --------------------------------------------------------------------------

def test_cliffs_delta_tam_ayrisma():
    """b'nin TÜM değerleri a'dan büyükse δ = +1."""
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([10.0, 11.0, 12.0])
    assert cliffs_delta(a, b) == pytest.approx(1.0)


def test_cliffs_delta_ters_tam_ayrisma():
    """b'nin TÜM değerleri a'dan küçükse δ = -1."""
    a = np.array([10.0, 11.0, 12.0])
    b = np.array([1.0, 2.0, 3.0])
    assert cliffs_delta(a, b) == pytest.approx(-1.0)


def test_cliffs_delta_ayni_dagilim_sifira_yakin():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = np.array([1.0, 2.0, 3.0, 4.0])
    assert cliffs_delta(a, b) == pytest.approx(0.0)


def test_cliffs_delta_elle_hesaplanabilir_ornek():
    """
    a = [1, 3], b = [2, 4]
    Ciftler: (b=2 vs a=1) buyuk, (2 vs 3) kucuk, (4 vs 1) buyuk, (4 vs 3) buyuk
    greater = 3, less = 1, n*m = 4  ->  delta = (3-1)/4 = 0.5
    """
    assert cliffs_delta(np.array([1.0, 3.0]), np.array([2.0, 4.0])) == pytest.approx(0.5)


def test_cliffs_magnitude_esikleri():
    assert cliffs_magnitude(0.10) == "negligible"
    assert cliffs_magnitude(0.25) == "small"
    assert cliffs_magnitude(0.40) == "medium"
    assert cliffs_magnitude(0.80) == "large"
    assert cliffs_magnitude(-0.80) == "large"        # işaretten bağımsız
    assert cliffs_magnitude(float("nan")) == "not computable"


# --------------------------------------------------------------------------
# Permütasyon testi
# --------------------------------------------------------------------------

def test_permutasyon_belirgin_farki_yakalar():
    """b sistematik olarak daha iyiyse p küçük olmalı."""
    rng = np.random.default_rng(0)
    a = rng.normal(10.0, 1.0, 40)
    b = a - 2.0                       # her çiftte 2 birim daha iyi
    p = paired_permutation_test(a, b, n_permutations=5000, seed=0)
    assert p < 0.01


def test_permutasyon_fark_yokken_buyuk_p_verir():
    rng = np.random.default_rng(1)
    a = rng.normal(10.0, 1.0, 40)
    b = a + rng.normal(0.0, 0.01, 40)   # sadece gürültü
    p = paired_permutation_test(a, b, n_permutations=5000, seed=0)
    assert p > 0.05


def test_permutasyon_p_asla_sifir_olmaz():
    """Sonlu permütasyonda p=0 yanlıştır; +1 düzeltmesi bunu engeller."""
    a = np.arange(50, dtype=float)
    b = a - 100.0                      # aşırı belirgin fark
    p = paired_permutation_test(a, b, n_permutations=1000, seed=0)
    assert p > 0.0
    assert p == pytest.approx(1.0 / 1001, rel=1e-6)


def test_permutasyon_ozdes_diziler_p_bir():
    a = np.array([1.0, 2.0, 3.0])
    assert paired_permutation_test(a, a.copy()) == 1.0


# --------------------------------------------------------------------------
# Uçtan uca karşılaştırma
# --------------------------------------------------------------------------

def test_karsilastirma_daha_iyi_adayi_dogru_isaretler():
    rng = np.random.default_rng(2)
    a = rng.normal(5.0, 0.5, 30)
    b = a - 1.0
    c = compare_paired_errors(a, b, n_permutations=2000, n_bootstrap=2000)

    assert c.b_is_better
    assert c.mean_diff < 0
    assert c.wilcoxon_p < 0.01
    assert c.permutation_p < 0.01
    assert c.cliffs_delta < 0            # aday daha AZ hata -> negatif
    assert c.n_pairs == 30


def test_karsilastirma_bca_ve_percentile_ayri_raporlanir():
    """Farklar DEĞİŞKEN olduğunda iki güven aralığı da gerçek bir aralık olmalı."""
    rng = np.random.default_rng(3)
    a = rng.normal(5.0, 1.0, 40)
    b = a - 0.5 + rng.normal(0.0, 0.3, 40)      # farklar sabit DEĞİL

    c = compare_paired_errors(a, b, n_permutations=1000, n_bootstrap=2000)

    assert len(c.bca_ci) == 2 and len(c.percentile_ci) == 2
    assert c.bca_ci[0] < c.bca_ci[1]
    assert c.percentile_ci[0] < c.percentile_ci[1]
    # gerçek ortalama fark (~ -0.5) her iki aralığın da içinde olmalı
    assert c.bca_ci[0] <= -0.5 <= c.bca_ci[1]
    assert c.percentile_ci[0] <= -0.5 <= c.percentile_ci[1]


def test_sabit_farkta_guven_araligi_noktaya_coker():
    """
    Tüm farklar birebir aynıysa bootstrap dağılımı dejenere olur; scipy
    bu durumda hata verebilir. Kod bunu yakalayıp aralığı tek noktaya
    çökertmeli (matematiksel olarak doğru davranış).
    """
    a = np.arange(30, dtype=float)
    b = a - 0.5                                  # farkların varyansı SIFIR

    c = compare_paired_errors(a, b, n_permutations=500, n_bootstrap=500)

    assert c.bca_ci == pytest.approx((-0.5, -0.5))
    assert c.percentile_ci == pytest.approx((-0.5, -0.5))


def test_karsilastirma_farkli_uzunlukta_hata_verir():
    with pytest.raises(ValueError):
        compare_paired_errors(np.array([1.0, 2.0]), np.array([1.0]))


def test_karsilastirma_kucuk_orneklemde_uyarir():
    c = compare_paired_errors(np.array([1.0, 2.0, 3.0]), np.array([1.1, 2.1, 3.1]),
                               n_permutations=500, n_bootstrap=500)
    assert any("statistical power" in n for n in c.notes)


def test_karsilastirma_nan_iceren_satirlari_atlar():
    a = np.array([1.0, np.nan, 3.0, 4.0])
    b = np.array([1.5, 2.0, np.nan, 4.5])
    c = compare_paired_errors(a, b, n_permutations=500, n_bootstrap=500)
    assert c.n_pairs == 2          # yalnızca 1. ve 4. çift geçerli


# --------------------------------------------------------------------------
# BENİMSEME EŞİĞİ -- projenin gerçek hatasını engellemesi gereken kural
# --------------------------------------------------------------------------

def test_benimseme_esigi_v4_hatasini_engellerdi():
    """
    GERÇEK VAKA (JEPA_SYSTEM_REPORT §10.6): v4, tohum 0'da v3'ü belirgin
    geçti ama tohum 1 ve 2'de geçemedi. O zaman "kazandı" denmişti ve geri
    alınmak zorunda kalındı. Eşik bu durumu REDDETMELİ.
    """
    rng = np.random.default_rng(4)
    karsilastirmalar = []
    # tohum 0: aday belirgin daha iyi
    a0 = rng.normal(1.0, 0.2, 26)
    karsilastirmalar.append(compare_paired_errors(a0, a0 - 0.4, n_permutations=1000, n_bootstrap=1000))
    # tohum 1 ve 2: aday daha KÖTÜ
    for _ in range(2):
        a = rng.normal(1.0, 0.2, 26)
        karsilastirmalar.append(compare_paired_errors(a, a + 0.3, n_permutations=1000, n_bootstrap=1000))

    benimse, gerekce = meets_adoption_threshold(karsilastirmalar)

    assert not benimse
    assert "inconsistent direction" in gerekce


def test_benimseme_esigi_tek_tohumu_reddeder():
    """Tek tohumlu 'kazanç' asla benimsenmemeli -- projenin ana dersi."""
    rng = np.random.default_rng(5)
    a = rng.normal(1.0, 0.2, 26)
    tek = [compare_paired_errors(a, a - 0.5, n_permutations=1000, n_bootstrap=1000)]

    benimse, gerekce = meets_adoption_threshold(tek)

    assert not benimse
    assert "seed" in gerekce


def test_benimseme_esigi_gercek_kazanci_kabul_eder():
    """3/3 tohumda tutarlı, anlamlı ve büyük etkili kazanç KABUL edilmeli."""
    rng = np.random.default_rng(6)
    karsilastirmalar = []
    for _ in range(3):
        a = rng.normal(1.0, 0.2, 26)
        karsilastirmalar.append(
            compare_paired_errors(a, a - 0.5, n_permutations=1000, n_bootstrap=1000))

    benimse, gerekce = meets_adoption_threshold(karsilastirmalar)

    assert benimse
    assert "3/3" in gerekce


def test_benimseme_esigi_kucuk_etkiyi_reddeder():
    """
    Yön tutarlı ve p küçük olsa bile, etki büyüklüğü eşiğin altındaysa
    reddedilmeli -- 'istatistiksel olarak anlamlı ama pratikte önemsiz'
    tuzağı.
    """
    rng = np.random.default_rng(7)
    karsilastirmalar = []
    for _ in range(3):
        a = rng.normal(1.0, 1.0, 200)
        # cok kucuk ama tutarli fark: buyuk n sayesinde p kucuk cikar,
        # Cliff's delta ise kucuk kalir
        karsilastirmalar.append(
            compare_paired_errors(a, a - 0.02, n_permutations=1000, n_bootstrap=1000))

    benimse, gerekce = meets_adoption_threshold(karsilastirmalar)

    assert not benimse
    assert "effect size" in gerekce


def test_benimseme_esigi_sabitleri_degismedi():
    """Eşik değerleri bilinçli bir karar olmadan değişmemeli."""
    assert ADOPTION_P_THRESHOLD == 0.05
    assert ADOPTION_CLIFF_DELTA_THRESHOLD == 0.33


def test_bos_karsilastirma_listesi_reddedilir():
    benimse, _ = meets_adoption_threshold([])
    assert not benimse


# --------------------------------------------------------------------------
# Biçimlendirme
# --------------------------------------------------------------------------

def test_tablo_bicimlendirme_tum_alanlari_icerir():
    rng = np.random.default_rng(8)
    a = rng.normal(1.0, 0.2, 20)
    sonuclar = {"ef": compare_paired_errors(a, a - 0.1, n_permutations=500, n_bootstrap=500)}
    tablo = format_comparison_table(sonuclar, "v3", "v4")

    assert "ef" in tablo and "v3" in tablo and "v4" in tablo
    assert "Cliff" in tablo and "BCa" in tablo
