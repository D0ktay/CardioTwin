"""
`scripts/generate_transient_dataset.py::determine_split()` için testler.

İKİ DAVRANIŞ test ediliyor:

  1. **Eski (legacy) bölünme** -- `boundary=130`. Bu davranış artık
     VARSAYILAN DEĞİL, ama mevcut veri kümelerinin (özellikle
     `data/transient_dataset_large`) bölünmesini birebir yeniden üretmek
     için korunuyor. Eski testler bu parametreyle korunuyor.

  2. **Yeni varsayılan** (FAZ 1.2) -- sınır kapalı, tüm hastalar
     hasta-düzeyi modulo-10 kuralına tabi. Sebep: eski kural yüzünden veri
     ne kadar büyürse büyüsün val/test 13'er hastada sabit kalıyordu ve 26
     gözlemle istatistiksel güç çok düşüktü.

Saf fonksiyon, CircAdapt/rastgelelik İÇERMEZ -- hızlı testler.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from generate_transient_dataset import (
    determine_split, SPLIT_BOUNDARY_PATIENT_INDEX, LEGACY_SPLIT_BOUNDARY,
)


# data/transient_dataset_large/dataset.npz üzerinde ADIM 0'da DOĞRUDAN
# doğrulanmış, gerçek test hasta index'leri -- bu liste UYDURULMADI.
EXISTING_TEST_PATIENT_INDICES = [9, 19, 29, 39, 49, 59, 69, 79, 89, 99, 109, 119, 129]
EXISTING_VAL_PATIENT_INDICES = [8, 18, 28, 38, 48, 58, 68, 78, 88, 98, 108, 118, 128]


# ---------------------------------------------------------------------------
# 1) ESKİ BÖLÜNME -- geriye dönük yeniden üretilebilirlik
# ---------------------------------------------------------------------------

def test_legacy_test_hastalari_yeniden_uretilebilir():
    """Mevcut veri kümesinin 13 test hastası, `boundary=130` ile BİREBİR
    aynı split'e düşmeli -- eski R² sonuçları yeniden üretilebilir kalsın."""
    for i in EXISTING_TEST_PATIENT_INDICES:
        assert determine_split(i, boundary=LEGACY_SPLIT_BOUNDARY) == "test", \
            f"hasta {i} eski kuralda artık 'test' değil -- REGRESYON"


def test_legacy_val_hastalari_yeniden_uretilebilir():
    for i in EXISTING_VAL_PATIENT_INDICES:
        assert determine_split(i, boundary=LEGACY_SPLIT_BOUNDARY) == "val", \
            f"hasta {i} eski kuralda artık 'val' değil -- REGRESYON"


def test_legacy_train_hastalari_yeniden_uretilebilir():
    for i in range(LEGACY_SPLIT_BOUNDARY):
        if i % 10 < 8:
            assert determine_split(i, boundary=LEGACY_SPLIT_BOUNDARY) == "train", \
                f"hasta {i} eski kuralda artık 'train' değil -- REGRESYON"


def test_legacy_kuralinda_yeni_hastalar_hep_train():
    """Eski kuralda i>=130 HER ZAMAN train idi."""
    for i in [130, 131, 139, 140, 149, 199, 999, 2599]:
        assert determine_split(i, boundary=LEGACY_SPLIT_BOUNDARY) == "train"


def test_legacy_sinir_degeri_korundu():
    """Eski sınır sabiti, yeniden üretilebilirlik için silinmemeli."""
    assert LEGACY_SPLIT_BOUNDARY == 130
    assert determine_split(129, boundary=130) == "test"
    assert determine_split(130, boundary=130) == "train"


# ---------------------------------------------------------------------------
# 2) YENİ VARSAYILAN (FAZ 1.2) -- test kümesi veriyle birlikte büyüyor
# ---------------------------------------------------------------------------

def test_yeni_varsayilan_sinir_kapali():
    assert SPLIT_BOUNDARY_PATIENT_INDEX is None


def test_yeni_kuralda_130_ustu_hastalar_da_bolunuyor():
    """
    ESKİ kuralda i>=130 hep train'di; YENİ kuralda modulo-10 geçerli.
    Bu, test kümesinin veriyle birlikte büyümesini sağlayan asıl değişiklik.
    """
    assert determine_split(139) == "test"     # 139 % 10 == 9
    assert determine_split(138) == "val"      # 138 % 10 == 8
    assert determine_split(137) == "train"    # 137 % 10 == 7
    assert determine_split(149) == "test"
    assert determine_split(779) == "test"
    assert determine_split(778) == "val"
    assert determine_split(777) == "train"


def test_yeni_kuralda_mevcut_test_hastalari_hala_test():
    """Yeni kural eski test hastalarını DIŞARIDA bırakmıyor -- sadece
    üzerine yenilerini ekliyor. Eski/yeni karşılaştırma tamamen kopmuyor."""
    for i in EXISTING_TEST_PATIENT_INDICES:
        assert determine_split(i) == "test"
    for i in EXISTING_VAL_PATIENT_INDICES:
        assert determine_split(i) == "val"


def test_yeni_kuralda_test_kumesi_780_hastada_6_kat_buyuyor():
    """
    ÖLÇÜLEBİLİR KABUL KRİTERİ: 780 hastalık üretimde test/val kümeleri
    13'er hastadan 78'er hastaya çıkmalı (6 kat).
    """
    n_hasta = 780
    yeni = [determine_split(i) for i in range(n_hasta)]
    eski = [determine_split(i, boundary=LEGACY_SPLIT_BOUNDARY) for i in range(n_hasta)]

    assert eski.count("test") == 13 and eski.count("val") == 13
    assert yeni.count("test") == 78 and yeni.count("val") == 78
    assert yeni.count("test") == 6 * eski.count("test")


def test_hasta_sizintisi_yok():
    """Bir hasta index'i her zaman TEK bir split'e düşmeli (deterministik)."""
    for i in range(0, 800, 7):
        assert determine_split(i) == determine_split(i), "deterministik değil"
        assert determine_split(i) in {"train", "val", "test"}


def test_split_oranlari_makul():
    """Yeni kuralda kabaca %80 train, %10 val, %10 test olmalı."""
    n = 1000
    splits = [determine_split(i) for i in range(n)]
    assert splits.count("train") / n == 0.8
    assert splits.count("val") / n == 0.1
    assert splits.count("test") / n == 0.1
