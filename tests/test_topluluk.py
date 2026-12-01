"""
`topluluk.py` testleri -- tohum topluluğu birleştirme mantığı.

Test edilen KRİTİK özellikler:
  1. TEK ÜYE = DEĞİŞİKLİK YOK. Bir üyeli topluluk, o üyenin tahminini
     BİREBİR döndürmeli (canlıya alırken "topluluk açık ama tek model var"
     durumunda davranışın değişmediği garantisi).
  2. MEDYAN KÖTÜ ÜYEYİ ELER. faz31'de ölçüldü: karma toplulukta ortalama
     nabzı 0.0547'ye çıkarırken medyan 0.0380'e indirdi.
  3. SESSİZ YANLIŞ GÜVENCE YOK. 2 üyede medyan matematiksel olarak
     ortalamaya eşittir; sessizce aynı şeyi yapmak yerine hata verilir.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np
import pytest

from worldmodel.learned_dynamics.topluluk import (
    birlestir, TopluTahminci, alan_sozlugune, GECERLI_KURALLAR,
)
from worldmodel.learned_dynamics.state_repr import SCALAR_TARGET_FIELDS


def test_tek_uye_degisiklik_yok():
    tek = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
    assert np.array_equal(birlestir(tek, "ortalama"), tek[0])


def test_ortalama_dogru():
    P = np.array([[1.0, 2.0, 3.0, 4.0, 5.0], [3.0, 4.0, 5.0, 6.0, 7.0]])
    assert np.allclose(birlestir(P, "ortalama"), [2.0, 3.0, 4.0, 5.0, 6.0])


def test_medyan_kotu_uyeyi_eliyor():
    """İki iyi + bir çok kötü üye: medyan kötüden etkilenmemeli."""
    gercek = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
    P = np.array([
        [10.1, 10.1, 10.1, 10.1, 10.1],     # iyi
        [9.9, 9.9, 9.9, 9.9, 9.9],          # iyi
        [99.0, 99.0, 99.0, 99.0, 99.0],     # felaket
    ])
    ort_hata = np.abs(gercek - birlestir(P, "ortalama")).mean()
    med_hata = np.abs(gercek - birlestir(P, "medyan")).mean()
    assert med_hata < ort_hata / 10, "medyan kötü üyeyi elemeli"


def test_iki_uyede_medyan_hata_veriyor():
    P = np.zeros((2, 5))
    with pytest.raises(ValueError):
        birlestir(P, "medyan")


def test_bilinmeyen_kural_hata_veriyor():
    with pytest.raises(ValueError):
        birlestir(np.zeros((3, 5)), "agirlikli")


def test_bos_topluluk_hata_veriyor():
    with pytest.raises(ValueError):
        TopluTahminci([])


def test_rollout_uyeleri_BAGIMSIZ_yuvarliyor():
    """Her üye KENDİ durumunu taşımalı -- durumların karışması, gömülü
    uzaylarının hizasız olduğu için sessiz ve ölümcül bir hata olurdu."""
    def adim_fn(uye, durum, aksiyon):
        yeni = durum + uye          # her üye kendi sabitini ekler
        return yeni, np.full(len(SCALAR_TARGET_FIELDS), float(yeni))

    t = TopluTahminci([1.0, 10.0], kural="ortalama")
    out = t.rollout(adim_fn, [0.0, 0.0], aksiyonlar=[None, None, None])
    assert out.shape == (3, len(SCALAR_TARGET_FIELDS))
    # üye1: 1,2,3   üye2: 10,20,30  -> ortalama: 5.5, 11, 16.5
    assert np.allclose(out[:, 0], [5.5, 11.0, 16.5])


def test_rollout_tek_uye_tekil_ile_ayni():
    def adim_fn(uye, durum, aksiyon):
        yeni = durum * 2 + 1
        return yeni, np.full(len(SCALAR_TARGET_FIELDS), float(yeni))

    t = TopluTahminci([None], kural="ortalama")
    out = t.rollout(adim_fn, [1.0], aksiyonlar=[None, None, None])
    assert np.allclose(out[:, 0], [3.0, 7.0, 15.0])


def test_baslangic_durumu_sayisi_uyusmazsa_hata():
    t = TopluTahminci([1.0, 2.0])
    with pytest.raises(ValueError):
        t.rollout(lambda u, d, a: (d, np.zeros(5)), [0.0], aksiyonlar=[None])


def test_alan_sozlugune_sirasi_dogru():
    d = alan_sozlugune(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert list(d) == SCALAR_TARGET_FIELDS
    assert d[SCALAR_TARGET_FIELDS[0]] == 1.0 and d[SCALAR_TARGET_FIELDS[-1]] == 5.0


def test_alan_sozlugune_yanlis_boyut_hata():
    with pytest.raises(ValueError):
        alan_sozlugune(np.zeros(4))


@pytest.mark.parametrize("kural", GECERLI_KURALLAR)
def test_kurallar_sekli_koruyor(kural):
    P = np.random.default_rng(0).normal(size=(3, 7, len(SCALAR_TARGET_FIELDS)))
    assert birlestir(P, kural).shape == (7, len(SCALAR_TARGET_FIELDS))
