"""
`worldmodel.evaluation.drug_coverage` testleri.

Bu kontrol, ÖLÇÜLMÜŞ bir güvenlik açığını kapatıyor: model yalnızca
esmolol'ün farmakodinamiğiyle eğitiliyor ve diğer ilaçlarda nabız hatası
7-14 KAT büyüyor, ama mevcut konsantrasyon-tabanlı uyarı bunu yakalamıyordu
(dobutamin hiç uyarı almıyordu).
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from worldmodel.evaluation.drug_coverage import (
    pd_mismatch, assess_drug, TRAINING_DRUG_EC50,
    PD_MISMATCH_WARN, PD_MISMATCH_SEVERE,
)

# configs/drugs.yaml'daki gerçek değerler (uydurulmadı)
EC50_ESMOLOL = 0.737
EC50_DOBUTAMINE = 0.05
EC50_DIGOXIN = 0.0008

# Gerçek pik konsantrasyonlar (ölçüldü, bkz. drug_coverage docstring'i)
KONZ_ESMOLOL = np.linspace(0.001, 0.1626, 16)
KONZ_DOBUTAMINE = np.linspace(0.001, 0.0998, 16)
KONZ_DIGOXIN = np.linspace(0.0001, 0.00099, 16)


def test_egitim_ilacinda_uyumsuzluk_sifir():
    """Modelin eğitildiği ilaçta fark tam olarak sıfır olmalı."""
    assert pd_mismatch(KONZ_ESMOLOL, EC50_ESMOLOL) == pytest.approx(0.0, abs=1e-12)


def test_egitim_ilaci_uyari_vermez():
    s = assess_drug("esmolol", EC50_ESMOLOL, KONZ_ESMOLOL)
    assert s.is_training_drug
    assert s.level == "egitim_ilaci"
    assert "compatible" in s.message


def test_digoksin_ciddi_uyari_verir():
    """
    ÖLÇÜLDÜ: digoksin EC50'si 921 kat farklı, nabız hatası 14 kat.
    Konsantrasyon olarak artık dağılım İÇİNDE olmasına rağmen uyarı
    VERİLMELİ -- eski konsantrasyon-tabanlı kontrol bunu kaçırıyordu.
    """
    s = assess_drug("digoksin", EC50_DIGOXIN, KONZ_DIGOXIN)
    assert s.level == "ciddi"
    assert s.pd_mismatch > PD_MISMATCH_SEVERE
    assert s.ec50_ratio > 900
    assert "not reliable" in s.message


def test_dobutamin_uyari_verir():
    """
    KRİTİK: dobutamin konsantrasyon olarak HER ZAMAN dağılım içindeydi ve
    HİÇ uyarı almıyordu -- ama nabızda 7.4 kat daha kötü. Bu kontrol onu
    yakalamalı.
    """
    s = assess_drug("dobutamin", EC50_DOBUTAMINE, KONZ_DOBUTAMINE)
    assert not s.is_training_drug
    assert s.level in ("uyari", "ciddi")
    assert s.pd_mismatch > PD_MISMATCH_WARN


def test_uyumsuzluk_ec50_farkiyla_artar():
    """Fark, ilacın eğitim ilacından uzaklığıyla monoton artmalı."""
    konz = np.linspace(0.001, 0.16, 16)
    esm = pd_mismatch(konz, EC50_ESMOLOL)
    dob = pd_mismatch(konz, EC50_DOBUTAMINE)
    dig = pd_mismatch(konz, EC50_DIGOXIN)
    assert esm < dob < dig


def test_uyumsuzluk_sinirli_araliktadir():
    """Etki fraksiyonu [0,1] olduğu için fark da [0,1] olmalı."""
    for ec50 in [1e-6, 0.001, 0.05, 0.737, 10.0]:
        m = pd_mismatch(np.linspace(0.0001, 1.0, 50), ec50)
        assert 0.0 <= m <= 1.0


def test_bos_konsantrasyon_cokmez():
    assert pd_mismatch([], EC50_DIGOXIN) == 0.0
    assert pd_mismatch([np.nan, -1.0], EC50_DIGOXIN) == 0.0


def test_sifir_ec50_cokmez():
    """EC50=0 bölme hatası vermemeli."""
    m = pd_mismatch(np.linspace(0.001, 0.1, 10), 0.0)
    assert np.isfinite(m)


def test_esikler_degismedi():
    """Eşikler bilinçli bir karar olmadan değişmemeli."""
    assert PD_MISMATCH_WARN == 0.10
    assert PD_MISMATCH_SEVERE == 0.35
    assert TRAINING_DRUG_EC50 == 0.737


def test_mesajlar_ilac_adini_icerir():
    for ad, ec50, konz in [("esmolol", EC50_ESMOLOL, KONZ_ESMOLOL),
                            ("dobutamin", EC50_DOBUTAMINE, KONZ_DOBUTAMINE),
                            ("digoksin", EC50_DIGOXIN, KONZ_DIGOXIN)]:
        assert ad in assess_drug(ad, ec50, konz).message
