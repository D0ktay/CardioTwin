"""
`transient_integration.apply_effect_lag` testleri — etki-bölmesi gecikmesi.

BU MEKANİZMA NEDEN VAR: ölçüldü (2026-08-29) ki mevcut veri seti yapısal
olarak hafızasız — konsantrasyon eğrisinin yükselen ve düşen kollarındaki
aynı değer, ayırt edilemez CO üretiyor. `scripts/faz3_hafiza_pilotu.py`
üç mekanizmayı karşılaştırdı; ince örnekleme (%0.0) ve barorefleks (%3.8,
üstelik sinyalin %92'sini yok ederek) elendi, geriye tek çalışan mekanizma
olarak etki-bölmesi gecikmesi (%19.7, sinyal korunuyor) kaldı.

EN KRİTİK TEST: `test_tau_sifirken_hedef_aynen_donuyor` — gecikme kapalıyken
(varsayılan) davranışın bit-bazında değişmediğini garanti eder. Bu, mevcut
veri setinin ve tüm golden-snapshot testlerinin geçerli kalmasının koşulu.
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from transient_integration import apply_effect_lag, EFFECT_LAG_TAU_S


def test_varsayilan_kapali():
    """Ortam değişkeni verilmediğinde gecikme KAPALI olmalı."""
    assert EFFECT_LAG_TAU_S == 0.0


@pytest.mark.parametrize("tau", [0.0, None, -1.0, -60.0])
def test_tau_sifirken_hedef_aynen_donuyor(tau):
    """
    Gecikme kapalıyken fonksiyon hedefi AYNEN döndürmeli — yaklaşık değil,
    birebir. Mevcut verinin geçerliliği buna bağlı.
    """
    for hedef in [0.0, 0.123456789, 0.5, 1.0]:
        for onceki in [0.0, 0.3, 0.99]:
            assert apply_effect_lag(hedef, onceki, 150.0, tau) == hedef


def test_dt_sifirsa_hedef_donuyor():
    """dt<=0 savunma amaçlı; sıfıra bölme/negatif üs üretmemeli."""
    assert apply_effect_lag(0.7, 0.1, 0.0, 60.0) == 0.7
    assert apply_effect_lag(0.7, 0.1, -5.0, 60.0) == 0.7


def test_bir_tau_sonra_yaklasik_yuzde_63():
    """dt=tau iken sıfırdan hedefe mesafenin (1 - 1/e)'si kapanmalı."""
    sonuc = apply_effect_lag(1.0, 0.0, 60.0, 60.0)
    assert sonuc == pytest.approx(1.0 - math.exp(-1.0), rel=1e-12)


def test_uc_tau_sonra_yuzde_95_uzeri():
    """Ardışık üç adımda (her biri dt=tau) hedefin %95'i aşılmalı."""
    x = 0.0
    for _ in range(3):
        x = apply_effect_lag(1.0, x, 60.0, 60.0)
    assert x > 0.95


def test_asla_hedefi_asmiyor():
    """Birinci dereceden gecikme monoton yaklaşır, salınım/aşım yapmaz."""
    x = 0.0
    for _ in range(200):
        yeni = apply_effect_lag(1.0, x, 5.0, 60.0)
        assert x <= yeni <= 1.0
        x = yeni
    assert x == pytest.approx(1.0, abs=1e-6)


def test_dusen_hedefte_de_calisiyor():
    """İlaç temizlenirken etki de gecikmeli DÜŞMELİ (tek yönlü değil)."""
    x = 0.8
    yeni = apply_effect_lag(0.0, x, 5.0, 60.0)
    assert 0.0 < yeni < 0.8


def test_gecmise_bagimli():
    """
    ASIL MESELE: aynı hedef, farklı geçmişten farklı sonuç vermeli.
    Hafızanın tanımı budur; bu test geçmezse mekanizma işe yaramıyor demektir.
    """
    hedef = 0.5
    a = apply_effect_lag(hedef, 0.0, 5.0, 60.0)   # aşağıdan yaklaşan
    b = apply_effect_lag(hedef, 1.0, 5.0, 60.0)   # yukarıdan yaklaşan
    assert a < hedef < b
    assert abs(b - a) > 0.01


def test_buyuk_tau_daha_yavas():
    """Zaman sabiti büyüdükçe aynı adımda daha az yol alınmalı."""
    adimlar = [apply_effect_lag(1.0, 0.0, 5.0, tau) for tau in [15, 30, 60, 120, 300]]
    assert adimlar == sorted(adimlar, reverse=True)


def test_sinirli_araliktan_cikmiyor():
    """Etki fraksiyonu [0,1] girdilerle [0,1] dışına taşmamalı."""
    for hedef in [0.0, 0.25, 1.0]:
        for onceki in [0.0, 0.5, 1.0]:
            x = apply_effect_lag(hedef, onceki, 5.0, 60.0)
            assert 0.0 <= x <= 1.0
