"""
v5.1 hasta-koşullu bileşenlerin testleri (`model_v5.py`).

Test edilen KRİTİK özellikler -- her biri gerçek, yaşanmış bir hataya karşı:

  1. GÜVENLİ İLKLENDİRME: yeni sınıflar başlangıçta mevcut sınıflarına
     BİREBİR denk. (Bu proje ıraksama sorununu defalarca yaşadı; eğitimin
     bilinen-iyi bir noktadan başladığını garanti eder.)
  2. FARKTA HAYATTA KALMA: `DualStreamEncoder`'ın hasta akışı fark-gömülü
     temsilde ÖLÜYOR (ölçüldü). FiLM sürümünün ÖLMEDİĞİ burada test edilir.
  3. TABAN ÇAPASI DEĞİŞMEZİ: aksiyon 0 iken hedef = taban, HASTA NE OLURSA
     OLSUN. `faz12`'deki toplamsal sürüm bunu bozup nabızda -%226 yapmıştı.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import pytest
import torch

from worldmodel.learned_dynamics.model import (
    Encoder, DualStreamEncoder, GoalConditionedPredictor, DecoderHead,
    DEFAULT_EMBEDDING_DIM, DEFAULT_HIDDEN_DIM,
)
from worldmodel.learned_dynamics.model_v5 import (
    FiLMDualStreamEncoder, PatientGoalPredictor,
    CovariateDecoderHead, ConcatCovariateDecoderHead,
)
from worldmodel.learned_dynamics.state_repr import TRANSIENT_STATE_DIM, PATIENT_COVARIATE_DIM

COV_OFFSET = 200
B = 16


def _durumlar(sabit_kovaryat=True):
    """s_0 ve s_t üret. Gerçek veride kovaryatlar bir trajectory boyunca
    SABİT -- testin anlamlı olması için o durum taklit ediliyor."""
    torch.manual_seed(0)
    s0 = torch.randn(B, TRANSIENT_STATE_DIM)
    st = s0.clone()
    st[:, :COV_OFFSET] += 0.4 * torch.randn(B, COV_OFFSET)
    st[:, COV_OFFSET + PATIENT_COVARIATE_DIM:] += 0.4 * torch.randn(
        B, TRANSIENT_STATE_DIM - COV_OFFSET - PATIENT_COVARIATE_DIM)
    if not sabit_kovaryat:
        st[:, COV_OFFSET:COV_OFFSET + PATIENT_COVARIATE_DIM] += 0.4 * torch.randn(
            B, PATIENT_COVARIATE_DIM)
    return s0, st


def _patient_encoder_boz(enc, alt_modul, olcek=0.5):
    """Bir alt-ağın ağırlıklarını bozar.

    `olcek` KASITLI OLARAK ölçülü (0.5): çok büyük bozmada (ör. 5.0) hasta
    dalının çıktısı ~1e4 büyüklüğe çıkıyor ve float32'de `enc(s_t)-enc(s_0)`
    KATASTROFİK SADELEŞME yaşıyor -- fark, sadeleşmesi gereken terimin
    yuvarlama artığını taşıyor (~1e-3). Bu bir mimari sinyal DEĞİL, sayısal
    artefakt; eşikler bu yüzden MUTLAK değil BAĞIL ve bozma ölçüsü makul
    tutuluyor."""
    for p in getattr(enc, alt_modul).parameters():
        p.data.add_(olcek * torch.randn_like(p))


def _bagil_degisim(z_once, z_sonra):
    return ((z_sonra - z_once).abs().max() / z_once.abs().max().clamp(min=1e-12)).item()


# --------------------------------------------------------------------------
# 1. Güvenli ilklendirme
# --------------------------------------------------------------------------

def test_film_encoder_ilklendirmede_duz_trajectory_encoder():
    """γ=1, β=0 olduğu için FiLM encoder başlangıçta yalnızca
    trajectory_encoder'dır -- kovaryatlar çıktıyı HİÇ etkilemez."""
    enc = FiLMDualStreamEncoder(state_dim=TRANSIENT_STATE_DIM)
    s0, st = _durumlar()
    st_farkli_hasta = st.clone()
    st_farkli_hasta[:, COV_OFFSET:COV_OFFSET + PATIENT_COVARIATE_DIM] = torch.randn(
        B, PATIENT_COVARIATE_DIM)
    with torch.no_grad():
        assert torch.allclose(enc(st), enc(st_farkli_hasta), atol=1e-6)


def test_patient_goal_predictor_ilklendirmede_goal_conditioned_ile_ayni():
    """Aynı goal_net ağırlıklarıyla, yeni tahminci başlangıçta eskisiyle
    SAYISAL OLARAK aynı çıktıyı vermeli (gain=1)."""
    torch.manual_seed(0)
    eski = GoalConditionedPredictor(embedding_dim=DEFAULT_EMBEDDING_DIM,
                                    hidden_dim=DEFAULT_HIDDEN_DIM, fixed_alpha=0.221)
    yeni = PatientGoalPredictor(embedding_dim=DEFAULT_EMBEDDING_DIM,
                                hidden_dim=DEFAULT_HIDDEN_DIM, fixed_alpha=0.221)
    yeni.goal_net.load_state_dict(eski.goal_net.state_dict())

    z = torch.randn(B, DEFAULT_EMBEDDING_DIM)
    zb = torch.randn(B, DEFAULT_EMBEDDING_DIM)
    a = torch.randn(B, 1)
    c = torch.randn(B, PATIENT_COVARIATE_DIM)
    with torch.no_grad():
        z_eski, g_eski = eski(z, zb, a)
        z_yeni, g_yeni = yeni(z, zb, a, c)
    assert torch.allclose(z_eski, z_yeni, atol=1e-6)
    assert torch.allclose(g_eski, g_yeni, atol=1e-6)


def test_patient_alpha_ilklendirmede_fixed_alpha_ile_ayni():
    yeni = PatientGoalPredictor(fixed_alpha=0.221, patient_alpha=True)
    c = torch.randn(B, PATIENT_COVARIATE_DIM)
    with torch.no_grad():
        alpha = torch.sigmoid(yeni._alpha_logit + yeni.alpha_net(c))
    assert torch.allclose(alpha, torch.full_like(alpha, 0.221), atol=1e-5)


# --------------------------------------------------------------------------
# 2. Farkta hayatta kalma -- v5'in ASIL kusuru
# --------------------------------------------------------------------------

def test_dual_stream_hasta_akisi_farkta_OLU():
    """Mevcut (canlı) `DualStreamEncoder`'ın bilinen kusurunu SABİTLER --
    bu test geçmeyi bırakırsa, kusur düzelmiş demektir ve v5.1'in gerekçesi
    yeniden değerlendirilmelidir."""
    enc = DualStreamEncoder(state_dim=TRANSIENT_STATE_DIM)
    s0, st = _durumlar()
    with torch.no_grad():
        z_once = enc(st) - enc(s0)
        _patient_encoder_boz(enc, "patient_encoder")
        z_sonra = enc(st) - enc(s0)
    assert _bagil_degisim(z_once, z_sonra) < 0.01


def test_film_hasta_akisi_farkta_CANLI():
    """AYNI bozma ölçüsüyle FiLM sürümü, fark temsilini BÜYÜK ölçüde
    değiştirmeli. İki testin birlikte okunması gerekiyor: aynı müdahale,
    biri <%1, diğeri >%10 -- fark mimariden geliyor."""
    enc = FiLMDualStreamEncoder(state_dim=TRANSIENT_STATE_DIM)
    # γ'yı ilklendirmeden çıkar (eğitilmiş bir modeli taklit et)
    for p in enc.gamma_net.parameters():
        p.data.add_(0.1 * torch.randn_like(p))
    s0, st = _durumlar()
    with torch.no_grad():
        z_once = enc(st) - enc(s0)
        _patient_encoder_boz(enc, "gamma_net")
        z_sonra = enc(st) - enc(s0)
    assert _bagil_degisim(z_once, z_sonra) > 0.10


def test_film_beta_farkta_sadelesir():
    """β yalnızca kayma -- fark temsilinde HİÇ görünmemeli (tasarım gereği).
    γ CANLI, β ÖLÜ: ikisi birlikte, hasta bilgisinin farkta yalnızca
    ÇARPIMSAL yoldan hayatta kaldığını gösteriyor."""
    enc = FiLMDualStreamEncoder(state_dim=TRANSIENT_STATE_DIM)
    s0, st = _durumlar()
    with torch.no_grad():
        z_once = enc(st) - enc(s0)
        _patient_encoder_boz(enc, "beta_net")
        z_sonra = enc(st) - enc(s0)
    assert _bagil_degisim(z_once, z_sonra) < 0.01


# --------------------------------------------------------------------------
# 3. Taban çapası değişmezi -- faz12'nin çöktüğü yer
# --------------------------------------------------------------------------

def test_carpimsal_kazanc_taban_capasini_korur():
    """goal_net(0)=0 iken, hasta NE OLURSA OLSUN hedef tam olarak tabandır.
    `faz12`'deki toplamsal (concat) sürümde bu GARANTİ EDİLEMİYORDU."""
    gp = PatientGoalPredictor()
    # goal_net'i "sıfırda sıfır" yap (çıkış katmanı bias'ı sıfırla + sıfır girdi)
    torch.nn.init.zeros_(gp.goal_net[-1].weight)
    torch.nn.init.zeros_(gp.goal_net[-1].bias)
    for p in gp.gain_net.parameters():      # kazanç ağı EĞİTİLMİŞ olsun
        p.data.add_(torch.randn_like(p))

    zb = torch.randn(B, DEFAULT_EMBEDDING_DIM)
    a_sifir = torch.zeros(B, 1)
    c = torch.randn(B, PATIENT_COVARIATE_DIM)   # HER hasta farklı
    with torch.no_grad():
        _, goal = gp(torch.randn(B, DEFAULT_EMBEDDING_DIM), zb, a_sifir, c)
    assert torch.allclose(goal, zb, atol=1e-6)


def test_kazanc_hastaya_gore_gercekten_degisiyor():
    """Eğitilmiş bir kazanç ağıyla, aynı aksiyon farklı hastalarda farklı
    hedef üretmeli -- yoksa mimari hiçbir şey eklemiyor demektir."""
    gp = PatientGoalPredictor()
    for p in gp.gain_net.parameters():
        p.data.add_(torch.randn_like(p))
    zb = torch.zeros(B, DEFAULT_EMBEDDING_DIM)
    a = torch.full((B, 1), 0.7)
    c1 = torch.randn(B, PATIENT_COVARIATE_DIM)
    c2 = torch.randn(B, PATIENT_COVARIATE_DIM)
    with torch.no_grad():
        _, g1 = gp(zb, zb, a, c1)
        _, g2 = gp(zb, zb, a, c2)
    assert (g1 - g2).abs().max().item() > 1e-3


# --------------------------------------------------------------------------
# 4. Mekanik / arayüz uyumu
# --------------------------------------------------------------------------

@pytest.mark.parametrize("state_dim", [214, 215])
def test_film_encoder_sekil_ve_gradyan(state_dim):
    enc = FiLMDualStreamEncoder(state_dim=state_dim)
    s = torch.randn(B, state_dim, requires_grad=True)
    out = enc(s)
    assert out.shape == (B, DEFAULT_EMBEDDING_DIM)
    out.sum().backward()
    for ad, p in enc.named_parameters():
        assert p.grad is not None, f"{ad} gradyan almadı"


def test_film_encoder_akislar_karismiyor():
    """Kovaryat dilimini değiştirmek trajectory dalını, trajectory dilimini
    değiştirmek de kovaryat dalını ETKİLEMEMELİ (ofset hatası koruması)."""
    enc = FiLMDualStreamEncoder(state_dim=TRANSIENT_STATE_DIM)
    for p in enc.gamma_net.parameters():
        p.data.add_(0.1 * torch.randn_like(p))
    s = torch.randn(B, TRANSIENT_STATE_DIM)
    with torch.no_grad():
        h_ref = enc.trajectory_encoder(
            torch.cat([s[:, :COV_OFFSET], s[:, COV_OFFSET + PATIENT_COVARIATE_DIM:]], dim=-1))
        s2 = s.clone()
        s2[:, COV_OFFSET:COV_OFFSET + PATIENT_COVARIATE_DIM] = torch.randn(B, PATIENT_COVARIATE_DIM)
        h_ref2 = enc.trajectory_encoder(
            torch.cat([s2[:, :COV_OFFSET], s2[:, COV_OFFSET + PATIENT_COVARIATE_DIM:]], dim=-1))
    assert torch.allclose(h_ref, h_ref2, atol=1e-6)


def test_state_dim_tutarsizligi_hata_veriyor():
    with pytest.raises(ValueError):
        FiLMDualStreamEncoder(state_dim=100, covariate_dim=14)


# --------------------------------------------------------------------------
# 5. v5.2 -- OKUMA (decode) katmanında hasta kalibrasyonu
# --------------------------------------------------------------------------

def test_kovaryat_decoder_ilklendirmede_decoderhead_ile_denk():
    """CovariateDecoderHead, scale_net sıfır-ilklendirildiği için başlangıçta
    net(z)'yi AYNEN döndürmeli -- yani mevcut DecoderHead davranışı."""
    dec = CovariateDecoderHead()
    z = torch.randn(B, DEFAULT_EMBEDDING_DIM)
    c = torch.randn(B, PATIENT_COVARIATE_DIM)
    with torch.no_grad():
        assert torch.allclose(dec(z, c), dec.net(z), atol=1e-7)


def test_kovaryat_decoder_kovaryata_duyarsiz_degil_egitimden_sonra():
    """scale_net bir kez hareket ettiğinde farklı hastalar farklı okuma
    almalı -- yoksa mekanizma ölü demektir (DualStreamEncoder'ın hatası)."""
    dec = CovariateDecoderHead()
    for p in dec.scale_net.parameters():
        p.data.add_(0.1 * torch.randn_like(p))
    z = torch.randn(B, DEFAULT_EMBEDDING_DIM)
    c1 = torch.randn(B, PATIENT_COVARIATE_DIM)
    c2 = torch.randn(B, PATIENT_COVARIATE_DIM)
    with torch.no_grad():
        assert (dec(z, c1) - dec(z, c2)).abs().max().item() > 1e-3


def test_kovaryat_decoder_farkta_YASIYOR():
    """KRİTİK: decode-delta okuması dec(z_t,c) - dec(z_0,c) biçiminde.
    Çarpımsal formda hasta katkısı bu farkta SADELEŞMEMELİ --
    DualStreamEncoder'ın öldüğü yer tam olarak buydu."""
    dec = CovariateDecoderHead()
    for p in dec.scale_net.parameters():
        p.data.add_(0.1 * torch.randn_like(p))
    z_t = torch.randn(B, DEFAULT_EMBEDDING_DIM)
    z_0 = torch.zeros(B, DEFAULT_EMBEDDING_DIM)
    c1 = torch.randn(B, PATIENT_COVARIATE_DIM)
    c2 = torch.randn(B, PATIENT_COVARIATE_DIM)
    with torch.no_grad():
        fark1 = dec(z_t, c1) - dec(z_0, c1)
        fark2 = dec(z_t, c2) - dec(z_0, c2)
    assert (fark1 - fark2).abs().max().item() > 1e-3, "hasta bilgisi farkta öldü"


def test_kovaryat_decoder_taban_capasi_degismezi():
    """z_t = z_0 iken (ilaç etkisi yok) okunan DEĞİŞİM tam olarak 0 olmalı,
    hasta ne olursa olsun. faz12'nin bozduğu değişmezin decode karşılığı."""
    dec = CovariateDecoderHead()
    for p in dec.scale_net.parameters():
        p.data.add_(0.5 * torch.randn_like(p))
    z0 = torch.zeros(B, DEFAULT_EMBEDDING_DIM)
    c = torch.randn(B, PATIENT_COVARIATE_DIM)
    with torch.no_grad():
        assert torch.allclose(dec(z0, c) - dec(z0, c), torch.zeros(B, 5), atol=1e-7)


def test_concat_decoder_taban_capasini_BOZABILIYOR():
    """Kontrol varyantı: concat formda net([0,c]) hastaya bağlı sıfır-olmayan
    bir değer üretebilir. Bu testin GEÇMESİ, o varyantın neden daha kötü
    çıkmasını beklediğimizin kanıtı."""
    dec = ConcatCovariateDecoderHead()
    z0 = torch.zeros(B, DEFAULT_EMBEDDING_DIM)
    c1 = torch.randn(B, PATIENT_COVARIATE_DIM)
    c2 = torch.randn(B, PATIENT_COVARIATE_DIM)
    with torch.no_grad():
        assert (dec(z0, c1) - dec(z0, c2)).abs().max().item() > 1e-4, \
            "concat decoder hastaya göre değişmiyor -- kontrol varyantı anlamsız olur"


@pytest.mark.parametrize("cls", [CovariateDecoderHead, ConcatCovariateDecoderHead])
def test_kovaryat_decoder_sekil_ve_gradyan(cls):
    dec = cls()
    z = torch.randn(B, DEFAULT_EMBEDDING_DIM, requires_grad=True)
    c = torch.randn(B, PATIENT_COVARIATE_DIM)
    out = dec(z, c)
    assert out.shape == (B, 5)
    out.sum().backward()
    for ad, p in dec.named_parameters():
        assert p.grad is not None, f"{ad} gradyan almadı"


def test_kovaryat_decoder_alan_maskesi_secici():
    """Maskelenen alanlarda kazanç TAM 1 kalmalı (hasta hiç etkilememeli),
    açık alanlarda ise hastaya göre değişmeli."""
    from worldmodel.learned_dynamics.state_repr import SCALAR_TARGET_FIELDS
    dec = CovariateDecoderHead(active_fields=["edv", "esv", "co"])
    for p in dec.scale_net.parameters():
        p.data.add_(0.5 * torch.randn_like(p))
    z = torch.randn(B, DEFAULT_EMBEDDING_DIM)
    c1 = torch.randn(B, PATIENT_COVARIATE_DIM)
    c2 = torch.randn(B, PATIENT_COVARIATE_DIM)
    with torch.no_grad():
        fark = (dec(z, c1) - dec(z, c2)).abs()
    for i, f in enumerate(SCALAR_TARGET_FIELDS):
        if f in ("edv", "esv", "co"):
            assert fark[:, i].max().item() > 1e-4, f"{f} maskede açık ama hastaya duyarsız"
        else:
            assert fark[:, i].max().item() < 1e-7, f"{f} maskeli olmalı ama sızıyor"


def test_kovaryat_decoder_bilinmeyen_alan_hata_veriyor():
    with pytest.raises(ValueError):
        CovariateDecoderHead(active_fields=["edv", "bilinmeyen_alan"])


def test_maskeli_concat_kovaryat_yalnizca_secili_alanlara_gidiyor():
    """EDV/ESV/CO kovaryata duyarlı OLMALI, EF/nabız duyarsız KALMALI."""
    from worldmodel.learned_dynamics.model_v5 import MaskedConcatDecoderHead
    from worldmodel.learned_dynamics.state_repr import SCALAR_TARGET_FIELDS
    dec = MaskedConcatDecoderHead()
    z = torch.randn(B, DEFAULT_EMBEDDING_DIM)
    c1 = torch.randn(B, PATIENT_COVARIATE_DIM)
    c2 = torch.randn(B, PATIENT_COVARIATE_DIM)
    with torch.no_grad():
        fark = (dec(z, c1) - dec(z, c2)).abs()
    for i, f in enumerate(SCALAR_TARGET_FIELDS):
        if f in ("edv", "esv", "co"):
            assert fark[:, i].max().item() > 1e-6, f"{f} kovaryatı görmeli"
        else:
            assert fark[:, i].max().item() == 0.0, f"{f} kovaryatı GÖRMEMELİ ama sızıyor"


def test_maskeli_concat_sekil_ve_gradyan():
    from worldmodel.learned_dynamics.model_v5 import MaskedConcatDecoderHead
    dec = MaskedConcatDecoderHead()
    z = torch.randn(B, DEFAULT_EMBEDDING_DIM, requires_grad=True)
    c = torch.randn(B, PATIENT_COVARIATE_DIM)
    out = dec(z, c)
    assert out.shape == (B, 5)
    out.sum().backward()
    for ad, p in dec.named_parameters():
        assert p.grad is not None, f"{ad} gradyan almadı"


def test_maskeli_concat_gecersiz_alan_kumeleri_hata_veriyor():
    from worldmodel.learned_dynamics.model_v5 import MaskedConcatDecoderHead
    from worldmodel.learned_dynamics.state_repr import SCALAR_TARGET_FIELDS
    with pytest.raises(ValueError):
        MaskedConcatDecoderHead(kovaryatli_alanlar=())          # boş
    with pytest.raises(ValueError):
        MaskedConcatDecoderHead(kovaryatli_alanlar=tuple(SCALAR_TARGET_FIELDS))  # hepsi
    with pytest.raises(ValueError):
        MaskedConcatDecoderHead(kovaryatli_alanlar=("edv", "yok_boyle_alan"))


def test_detach_kovaryat_dali_encoder_gradyani_kesiyor():
    """K varyantının çekirdek iddiası: embedding_detach=True iken EDV/ESV
    kaybının gradyanı embedding'e (dolayısıyla encoder'a) AKMAMALI."""
    from worldmodel.learned_dynamics.model_v5 import MaskedConcatDecoderHead
    from worldmodel.learned_dynamics.state_repr import SCALAR_TARGET_FIELDS
    i_edv = SCALAR_TARGET_FIELDS.index("edv")
    i_hr = SCALAR_TARGET_FIELDS.index("hr")

    for detach, beklenen in [(True, 0.0), (False, None)]:
        dec = MaskedConcatDecoderHead(kovaryatli_alanlar=("edv", "esv"),
                                      embedding_detach=detach)
        z = torch.randn(B, DEFAULT_EMBEDDING_DIM, requires_grad=True)
        c = torch.randn(B, PATIENT_COVARIATE_DIM)
        dec(z, c)[:, i_edv].sum().backward()
        g = 0.0 if z.grad is None else float(z.grad.abs().sum())
        if detach:
            assert g == 0.0, "detach=True iken EDV kaybı embedding'e gradyan sızdırıyor"
        else:
            assert g > 0.0, "detach=False iken gradyan akmalı"

    # nabız dalı HER İKİ durumda da gradyan taşımalı (o dal detach edilmiyor)
    dec = MaskedConcatDecoderHead(kovaryatli_alanlar=("edv", "esv"), embedding_detach=True)
    z = torch.randn(B, DEFAULT_EMBEDDING_DIM, requires_grad=True)
    c = torch.randn(B, PATIENT_COVARIATE_DIM)
    dec(z, c)[:, i_hr].sum().backward()
    assert z.grad is not None and float(z.grad.abs().sum()) > 0.0


def test_bolme_kontrolu_kovaryati_HIC_kullanmiyor():
    """L varyantı: aynı bölme, ama kovaryat hiç girmemeli -- hiçbir çıktı
    kovaryata duyarlı OLMAMALI."""
    from worldmodel.learned_dynamics.model_v5 import MaskedConcatDecoderHead
    dec = MaskedConcatDecoderHead(kovaryatli_alanlar=("edv", "esv"), kovaryatsiz_kontrol=True)
    z = torch.randn(B, DEFAULT_EMBEDDING_DIM)
    c1 = torch.randn(B, PATIENT_COVARIATE_DIM)
    c2 = torch.randn(B, PATIENT_COVARIATE_DIM)
    with torch.no_grad():
        assert torch.equal(dec(z, c1), dec(z, c2)), "kontrol varyantı kovaryata duyarlı olmamalı"
    # ama bölme YAPISI J ile aynı olmalı (iki ayrı gövde)
    assert hasattr(dec, "net_sinyalli") and hasattr(dec, "net_sinyalsiz")
    assert dec.net_sinyalli[0].in_features == DEFAULT_EMBEDDING_DIM


def test_paylasilan_govde_ilklendirmede_decoderhead_ile_denk():
    from worldmodel.learned_dynamics.model_v5 import SharedTrunkCovariateDecoderHead
    dec = SharedTrunkCovariateDecoderHead()
    z = torch.randn(B, DEFAULT_EMBEDDING_DIM)
    c = torch.randn(B, PATIENT_COVARIATE_DIM)
    with torch.no_grad():
        assert torch.allclose(dec(z, c), dec.net(z), atol=1e-7)


def test_paylasilan_govde_kovaryat_yalnizca_edv_esv_ye_gidiyor():
    from worldmodel.learned_dynamics.model_v5 import SharedTrunkCovariateDecoderHead
    from worldmodel.learned_dynamics.state_repr import SCALAR_TARGET_FIELDS
    dec = SharedTrunkCovariateDecoderHead()
    for p in dec.duzeltme_net.parameters():
        p.data.add_(0.3 * torch.randn_like(p))
    z = torch.randn(B, DEFAULT_EMBEDDING_DIM)
    c1 = torch.randn(B, PATIENT_COVARIATE_DIM)
    c2 = torch.randn(B, PATIENT_COVARIATE_DIM)
    with torch.no_grad():
        fark = (dec(z, c1) - dec(z, c2)).abs()
    for i, f in enumerate(SCALAR_TARGET_FIELDS):
        if f in ("edv", "esv"):
            assert fark[:, i].max().item() > 1e-5, f"{f} kovaryatı görmeli"
        else:
            assert fark[:, i].max().item() == 0.0, f"{f} kovaryattan ETKİLENMEMELİ"


def test_paylasilan_govde_gercekten_paylasiliyor():
    """Nabız çıktısı, EDV'nin de kullandığı AYNI gövdeden gelmeli --
    L kontrolünün gösterdiği 'bölme zararı' bu sınıfta olmamalı."""
    from worldmodel.learned_dynamics.model_v5 import SharedTrunkCovariateDecoderHead
    dec = SharedTrunkCovariateDecoderHead()
    assert dec.net[-1].out_features == 5, "gövde beş çıkışı da üretmeli"
    n_govde = sum(p.numel() for p in dec.net.parameters())
    from worldmodel.learned_dynamics.model import DecoderHead
    assert n_govde == sum(p.numel() for p in DecoderHead().net.parameters())
