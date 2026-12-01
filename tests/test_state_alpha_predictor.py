"""
`StateAlphaGoalPredictor` testleri — C0: duruma bağımlı gevşeme hızı.

BU SINIF NEDEN VAR (ölçüldü, 30 Ağustos 2026): `GoalConditionedPredictor`'ın
sabit alfası, kare aralığına kilitli bir zaman sabiti dayatıyor
(`tau = -dt / ln(1-alpha)`). Kare aralığı 150 s'den 10 s'ye inince
alpha=0.7'nin zaman sabiti 125 s'den 8.3 s'ye düştü ve veriye konan 40
saniyelik etki-bölmesi gecikmesini (ilacın kandaki yoğunluğu ile dokudaki
etkisi arasındaki gecikme) temsil edemez hâle geldi. Ölçülen sonuç:
alpha=0.7 ile eğitim val_loss'u 3.3-5.9 milyon, alpha=0.221 ile 0.0017.

EN KRİTİK TEST: `test_baslangicta_sabit_alfayi_birebir_taklit_ediyor` —
yeni sınıf, eğitimin başında eskisiyle AYNI çıktıyı vermeli. Aksi hâlde
ablasyon kirli olur: gözlenen fark mimariden mi başlangıç noktasından mı
gelir, ayırt edilemez.
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch

from worldmodel.learned_dynamics.model import (
    StateAlphaGoalPredictor, GoalConditionedPredictor, DEFAULT_EMBEDDING_DIM,
)

TOHUM = 0


def _girdiler(n=6, dim=DEFAULT_EMBEDDING_DIM):
    torch.manual_seed(TOHUM)
    return torch.randn(n, dim), torch.randn(n, dim), torch.randn(n, 1)


def test_baslangic_alfasi_tam_istenen_deger():
    """alpha_init ne verilirse, başlangıçta HER girdi için o değer çıkmalı."""
    for a0 in [0.1, 0.221, 0.5, 0.7]:
        p = StateAlphaGoalPredictor(alpha_init=a0)
        emb, _, act = _girdiler()
        alfa = p.alpha_of(emb, act).flatten()
        assert torch.allclose(alfa, torch.full_like(alfa, a0), atol=1e-5)


def test_baslangicta_sabit_alfayi_birebir_taklit_ediyor():
    """
    TEMİZ ABLASYON KOŞULU: aynı goal_net ağırlıklarıyla, yeni sınıfın
    başlangıç çıktısı eski sınıfınkiyle aynı olmalı.
    """
    a0 = 0.221
    yeni = StateAlphaGoalPredictor(alpha_init=a0)
    eski = GoalConditionedPredictor(fixed_alpha=a0)
    eski.goal_net.load_state_dict(yeni.goal_net.state_dict())

    emb, taban, act = _girdiler()
    with torch.no_grad():
        y, gy = yeni(emb, taban, act)
        e, ge = eski(emb, taban, act)
    assert torch.allclose(y, e, atol=1e-5)
    assert torch.allclose(gy, ge, atol=1e-6)


def test_alfa_sifir_bir_araliginda():
    """
    Sigmoid çıktısı olduğu için alpha daima [0,1] içinde kalmalı.

    ARALIK KAPALI, açık değil: çok büyük ağırlıklarda sigmoid float32'de
    tam 0.0 veya 1.0'a doyuyor. Bu bir sorun DEĞİL -- dışbükey birleşim
    garantisi (1-a)+a = 1 uçlarda da geçerli: alpha=1 "tamamen hedefe
    atla", alpha=0 "hiç hareket etme" demek; ikisi de sınırlı.
    """
    p = StateAlphaGoalPredictor(alpha_init=0.221)
    with torch.no_grad():
        for katman in p.alpha_net:
            if hasattr(katman, "weight"):
                katman.weight.normal_(0, 5.0)   # kasten büyük ağırlıklar
    emb, _, act = _girdiler(n=64)
    alfa = p.alpha_of(emb, act)
    assert torch.all(alfa >= 0.0) and torch.all(alfa <= 1.0)
    assert torch.all(torch.isfinite(alfa))


def test_cikti_dogru_parcasi_uzerinde():
    """
    KARARLILIK GARANTİSİ: (1-a)+a = 1 olduğu için sonuç, embedding ile
    goal_embedding arasındaki doğru parçası üzerinde olmalı -- serbest
    formlu delta gibi sınırsız büyüyemez.
    """
    p = StateAlphaGoalPredictor(alpha_init=0.221)
    emb, taban, act = _girdiler(n=32)
    with torch.no_grad():
        sonraki, hedef = p(emb, taban, act)
        alfa = p.alpha_of(emb, act)
    beklenen = (1 - alfa) * emb + alfa * hedef
    assert torch.allclose(sonraki, beklenen, atol=1e-6)
    # her boyutta, sonuç iki ucun arasında (ya da eşit) olmalı
    alt = torch.minimum(emb, hedef) - 1e-6
    ust = torch.maximum(emb, hedef) + 1e-6
    assert torch.all(sonraki >= alt) and torch.all(sonraki <= ust)


def test_egitimden_sonra_alfa_duruma_gore_degisiyor():
    """
    ASIL MESELE: ağırlıklar sıfırdan farklı olunca alpha girdiye göre
    DEĞİŞMELİ. Değişmiyorsa sınıf sabit-alfadan farksızdır.
    """
    p = StateAlphaGoalPredictor(alpha_init=0.221)
    with torch.no_grad():
        p.alpha_net[-1].weight.normal_(0, 1.0)
    emb, _, act = _girdiler(n=32)
    alfa = p.alpha_of(emb, act).flatten()
    assert alfa.std() > 0.01


def test_gradyan_akiyor():
    """
    alpha_net gerçekten öğreniliyor mu?

    ÖLÇÜLEN DAVRANIŞ (testin ortaya çıkardığı, belgelenmeye değer):
    son katmanın ağırlığı SIFIRLA başlatıldığı için ilk geri yayılımda
    İLK katmana gradyan AKMIYOR (zincir kuralı sıfır ağırlıkla çarpılıyor).
    Bu kalıcı bir ölüm değil -- ilk güncellemeden sonra son katman
    sıfırdan çıkar ve ilk katman da öğrenmeye başlar. "Son katmanı
    sıfırla başlat" yaygın ve kasıtlı bir tekniktir (yeni dal başlangıçta
    kimliği bozmaz); burada temiz ablasyon için gerekli.
    """
    p = StateAlphaGoalPredictor(alpha_init=0.221)
    emb, taban, act = _girdiler()

    # 1. adim: yalnizca SON katman gradyan alir
    p(emb, taban, act)[0].pow(2).mean().backward()
    assert torch.any(p.alpha_net[-1].weight.grad != 0), "son katman gradyan almali"
    assert torch.all(p.alpha_net[0].weight.grad == 0), "ilk adimda ilk katman gradyan ALMAZ"

    # bir optimizasyon adimi at, sonra tekrar dene
    opt = torch.optim.SGD(p.parameters(), lr=0.1)
    opt.step()
    opt.zero_grad()

    # 2. adim: artik ILK katman da gradyan almali
    p(emb, taban, act)[0].pow(2).mean().backward()
    assert torch.any(p.alpha_net[0].weight.grad != 0), "ikinci adimda ilk katman ogrenmeli"


def test_ek_parametre_maliyeti_kucuk():
    """
    C0'ın gerekçesi ucuz olması. Sabit-alfa sürümüne göre ek maliyet
    toplam model boyutunun küçük bir kesri kalmalı.
    """
    yeni = sum(x.numel() for x in StateAlphaGoalPredictor(alpha_init=0.221).parameters())
    eski = sum(x.numel() for x in GoalConditionedPredictor(fixed_alpha=0.221).parameters())
    assert 0 < yeni - eski < 2000


def test_alfa_init_uc_degerlerde_cokmez():
    """0 ve 1'e çok yakın başlangıçlarda log(0) / bölme hatası olmamalı."""
    for a0 in [0.0, 1.0, 1e-9, 1 - 1e-9]:
        p = StateAlphaGoalPredictor(alpha_init=a0)
        emb, _, act = _girdiler()
        assert torch.all(torch.isfinite(p.alpha_of(emb, act)))


def test_tau_alpha_iliskisi_dogru():
    """
    Belgelenen `tau = -dt / ln(1-alpha)` ilişkisi -- varsayılan 0.221,
    dt=10 s ve tau=40 s için hesaplanmış değer olmalı (uydurulmadı).
    """
    dt, tau = 10.0, 40.0
    beklenen = 1.0 - math.exp(-dt / tau)
    assert beklenen == pytest.approx(0.221, abs=0.001)
    assert StateAlphaGoalPredictor().alpha_init == pytest.approx(0.221, abs=1e-9)
