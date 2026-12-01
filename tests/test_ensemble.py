"""
`worldmodel.evaluation.ensemble` testleri (FAZ 1.5).

Ensemble anlaşmazlığı, mevcut konsantrasyon-tabanlı kırmızı uyarının
YANINA eklenen ikinci bir güvenilirlik sinyali. Testler iki şeyi
doğruluyor: (1) anlaşmazlık gerçekten model dağılımını ölçüyor,
(2) eşik uydurulmuyor, dağılım-içi veriden kalibre ediliyor.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from worldmodel.evaluation.ensemble import (
    ensemble_statistics,
    calibrate_disagreement_threshold,
    disagreement_level,
    format_disagreement_message,
    MINIMUM_ENSEMBLE_SIZE,
    RECOMMENDED_ENSEMBLE_SIZE,
)


def test_ozdes_modeller_sifir_anlasmazlik():
    """Tüm modeller aynı tahmini verirse anlaşmazlık sıfır olmalı."""
    tahmin = {"ef": 55.0, "co": 5.0, "hr": 70.0, "edv": 130.0, "esv": 58.0}
    sonuc = ensemble_statistics([dict(tahmin) for _ in range(5)])

    assert sonuc.disagreement == pytest.approx(0.0)
    assert sonuc.mean["ef"] == pytest.approx(55.0)
    assert all(s == pytest.approx(0.0) for s in sonuc.std.values())


def test_dagilmis_modeller_yuksek_anlasmazlik():
    tahminler = [{"ef": v} for v in (40.0, 50.0, 60.0, 70.0, 80.0)]
    sonuc = ensemble_statistics(tahminler)

    assert sonuc.mean["ef"] == pytest.approx(60.0)
    assert sonuc.std["ef"] > 10.0
    assert sonuc.disagreement > 0.1


def test_anlasmazlik_birimden_bagimsiz():
    """
    Alanların birimleri çok farklı (CO ~5 L/dk, EDV ~130 mL). Ham standart
    sapma toplansaydı hacim skoru domine ederdi. Göreli ölçekleme bunu
    engellemeli: AYNI göreli yayılıma sahip iki alan AYNI katkıyı vermeli.
    """
    # her iki alan da ortalamasinin %10'u kadar yayilim
    tahminler = [{"co": 4.5, "edv": 117.0},
                 {"co": 5.0, "edv": 130.0},
                 {"co": 5.5, "edv": 143.0}]
    sonuc = ensemble_statistics(tahminler)

    co_rel = sonuc.std["co"] / sonuc.mean["co"]
    edv_rel = sonuc.std["edv"] / sonuc.mean["edv"]
    assert co_rel == pytest.approx(edv_rel, rel=1e-6)
    assert sonuc.disagreement == pytest.approx(co_rel, rel=1e-6)


def test_normalizer_verilirse_kullanilir():
    tahminler = [{"co": 4.0}, {"co": 6.0}]
    varsayilan = ensemble_statistics(tahminler)
    olcekli = ensemble_statistics(tahminler, normalizers={"co": 100.0})

    assert olcekli.disagreement < varsayilan.disagreement


def test_yetersiz_model_sayisi_hata_verir():
    with pytest.raises(ValueError):
        ensemble_statistics([{"ef": 55.0}])


def test_esik_dagilim_ici_veriden_kalibre_edilir():
    """Eşik uydurulmamalı -- dağılım-içi anlaşmazlığın yüzdeliği olmalı."""
    rng = np.random.default_rng(0)
    ic_dagilim = rng.gamma(2.0, 0.01, size=1000)

    esik = calibrate_disagreement_threshold(ic_dagilim, percentile=95.0)

    # dağılım-içi vakaların ~%5'i eşiği aşmalı (yanlış alarm oranı)
    asan_oran = float(np.mean(ic_dagilim > esik))
    assert asan_oran == pytest.approx(0.05, abs=0.02)


def test_esik_bos_veride_cokmez():
    assert np.isnan(calibrate_disagreement_threshold([]))


def test_seviye_esiklere_gore_dogru():
    esik = 0.10
    assert disagreement_level(0.05, esik) == "normal"
    assert disagreement_level(0.10, esik) == "normal"     # tam eşikte hâlâ normal
    assert disagreement_level(0.15, esik) == "yuksek"
    assert disagreement_level(0.25, esik) == "cok_yuksek"
    assert disagreement_level(float("nan"), esik) == "bilinmiyor"
    assert disagreement_level(0.15, 0.0) == "bilinmiyor"


def test_mesaj_normal_durumda_uyari_icermez():
    mesaj = format_disagreement_message(0.02, 0.10)
    assert "agree with each other" in mesaj
    assert "disagree**" not in mesaj


def test_mesaj_yuksek_anlasmazlikta_uyarir():
    mesaj = format_disagreement_message(0.30, 0.10)
    assert "disagree**" in mesaj
    assert "caution" in mesaj


def test_onerilen_ensemble_boyutu():
    assert RECOMMENDED_ENSEMBLE_SIZE == 5
    assert MINIMUM_ENSEMBLE_SIZE == 2


def test_ood_vakada_anlasmazlik_ic_dagilimdan_yuksek():
    """
    KABUL KRİTERİ (FAZ 1.5): dağılım-dışı vakalarda anlaşmazlık belirgin
    şekilde yükselmeli, dağılım-içinde düşük kalmalı. Burada simüle
    ediliyor; gerçek modellerle ölçüm ayrı script'te.
    """
    rng = np.random.default_rng(1)
    # dağılım içi: modeller birbirine yakın
    ic = [ensemble_statistics([{"ef": 55.0 + rng.normal(0, 0.5)} for _ in range(5)]).disagreement
          for _ in range(200)]
    # dağılım dışı: modeller savruluyor
    dis = [ensemble_statistics([{"ef": 55.0 + rng.normal(0, 8.0)} for _ in range(5)]).disagreement
           for _ in range(200)]

    esik = calibrate_disagreement_threshold(ic, percentile=95.0)
    ood_yakalama = float(np.mean(np.array(dis) > esik))

    assert np.mean(dis) > 5 * np.mean(ic)
    assert ood_yakalama > 0.8, f"OOD vakaların yalnızca %{100*ood_yakalama:.0f}'i yakalandı"
