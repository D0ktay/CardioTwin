"""
`DualStreamEncoder` testleri -- v4: hasta kovaryatları ile trajectory/aksiyon
dinamiğini İKİ AYRI akışta işleyen encoder (bkz. model.py::DualStreamEncoder
docstring'i, gerekçe orada).

EN KRİTİK TEST: `test_akislar_birbirinden_bagimsiz_okunuyor` -- bir akışın
ağırlıkları sıfırlansa bile diğer akışın girdisindeki değişikliğin çıktıyı
etkilediğini, ama SIFIRLANAN akışın girdisindeki değişikliğin çıktıyı
ETKİLEMEDİĞİNİ kanıtlar. Bu, `_split()`'in state vektörünü DOĞRU ofsetlerden
böldüğünü (hasta kovaryatlarının trajectory'ye, ya da tam tersi, SIZMADIĞINI)
doğrudan gösterir -- aksi halde "iki ayrı akış" iddiası boş olurdu.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from worldmodel.learned_dynamics.state_repr import (
    STATE_DIM, TRANSIENT_STATE_DIM, PATIENT_COVARIATE_DIM, TRAJECTORY_N_POINTS,
)

torch = pytest.importorskip("torch")

from worldmodel.learned_dynamics.model import (  # noqa: E402
    DualStreamEncoder, GoalConditionedPredictor, DecoderHead, update_target_encoder,
)

TRAJ_BLOCK = 2 * TRAJECTORY_N_POINTS  # 200


def test_forward_shape_state_dim():
    enc = DualStreamEncoder(state_dim=STATE_DIM, covariate_dim=PATIENT_COVARIATE_DIM,
                             hidden_dim=16, patient_hidden_dim=8, embedding_dim=8)
    state = torch.randn(4, STATE_DIM)
    embedding = enc(state)
    assert embedding.shape == (4, 8)


def test_forward_shape_transient_state_dim():
    """current_hr eklenmiş 215 boyutlu (transient) girdi de calismali --
    trajectory akışı 200 DEĞİL 201 boyut alır (current_hr dahil)."""
    enc = DualStreamEncoder(state_dim=TRANSIENT_STATE_DIM, covariate_dim=PATIENT_COVARIATE_DIM,
                             hidden_dim=16, patient_hidden_dim=8, embedding_dim=8)
    state = torch.randn(4, TRANSIENT_STATE_DIM)
    embedding = enc(state)
    assert embedding.shape == (4, 8)


def test_covariate_dim_state_dim_tutarsizsa_hata():
    """covariate_dim, trajectory bloğuyla (2*TRAJECTORY_N_POINTS) birlikte
    state_dim'i AŞARSA yapıcı açıkça hata vermeli -- sessizce yanlış bir
    ofsetle bölmek yerine (bkz. CLAUDE.md: CircAdapt parametrelerini asla
    tahmin etme kuralının aynı ruhu -- sessiz yanlış sonuç yerine patlasın)."""
    with pytest.raises(ValueError):
        DualStreamEncoder(state_dim=50, covariate_dim=PATIENT_COVARIATE_DIM,
                           hidden_dim=16, patient_hidden_dim=8, embedding_dim=8)


def test_akislar_birbirinden_bagimsiz_okunuyor():
    """
    Hasta-akışının ağırlıklarını sıfırlarsak (çıktısı HER ZAMAN sabit),
    trajectory kısmını değiştirmek çıktıyı DEĞİŞTİRMELİ ama kovaryat kısmını
    değiştirmek DEĞİŞTİRMEMELİ -- ve simetrik olarak tersi.
    """
    torch.manual_seed(0)
    enc = DualStreamEncoder(state_dim=STATE_DIM, covariate_dim=PATIENT_COVARIATE_DIM,
                             hidden_dim=16, patient_hidden_dim=8, embedding_dim=8)

    base_state = torch.randn(3, STATE_DIM)

    # --- Hasta akışını sıfırla: kovaryat degisikligi ciktiyi ETKILEMEMELI ---
    with torch.no_grad():
        for p in enc.patient_encoder.parameters():
            torch.nn.init.zeros_(p)
    state_farkli_kovaryat = base_state.clone()
    state_farkli_kovaryat[:, TRAJ_BLOCK:TRAJ_BLOCK + PATIENT_COVARIATE_DIM] += 5.0
    with torch.no_grad():
        out_a = enc(base_state)
        out_b = enc(state_farkli_kovaryat)
    torch.testing.assert_close(out_a, out_b)

    state_farkli_traj = base_state.clone()
    state_farkli_traj[:, :TRAJ_BLOCK] += 5.0
    with torch.no_grad():
        out_c = enc(state_farkli_traj)
    assert not torch.allclose(out_a, out_c), (
        "hasta akışı sıfırken bile trajectory değişikliği çıktıyı etkilemeli"
    )

    # --- Simetrik: trajectory akışını sıfırla ---
    torch.manual_seed(1)
    enc2 = DualStreamEncoder(state_dim=STATE_DIM, covariate_dim=PATIENT_COVARIATE_DIM,
                              hidden_dim=16, patient_hidden_dim=8, embedding_dim=8)
    with torch.no_grad():
        for p in enc2.trajectory_encoder.parameters():
            torch.nn.init.zeros_(p)
    with torch.no_grad():
        out_d = enc2(base_state)
        out_e = enc2(state_farkli_traj)
    torch.testing.assert_close(out_d, out_e)
    with torch.no_grad():
        out_f = enc2(state_farkli_kovaryat)
    assert not torch.allclose(out_d, out_f), (
        "trajectory akışı sıfırken bile kovaryat değişikliği çıktıyı etkilemeli"
    )


def test_gradyan_her_iki_akisa_da_akiyor():
    enc = DualStreamEncoder(state_dim=STATE_DIM, covariate_dim=PATIENT_COVARIATE_DIM,
                             hidden_dim=16, patient_hidden_dim=8, embedding_dim=8)
    state = torch.randn(4, STATE_DIM, requires_grad=False)
    enc(state).pow(2).mean().backward()
    assert any(p.grad is not None and torch.any(p.grad != 0) for p in enc.trajectory_encoder.parameters())
    assert any(p.grad is not None and torch.any(p.grad != 0) for p in enc.patient_encoder.parameters())
    assert any(p.grad is not None and torch.any(p.grad != 0) for p in enc.fusion.parameters())


def test_update_target_encoder_calisir_dual_stream_ile():
    """`update_target_encoder` parametre isimlerine değil yalnızca
    `.parameters()` sırasına bakıyor -- DualStreamEncoder ile de sorunsuz
    çalışmalı (Encoder'a özel bir varsayım YOK)."""
    online = DualStreamEncoder(state_dim=STATE_DIM, hidden_dim=16, patient_hidden_dim=8, embedding_dim=8)
    target = DualStreamEncoder(state_dim=STATE_DIM, hidden_dim=16, patient_hidden_dim=8, embedding_dim=8)
    for p in target.parameters():
        torch.nn.init.zeros_(p)
    before = [p.clone() for p in target.parameters()]
    update_target_encoder(target, online, momentum=0.5)
    after = list(target.parameters())
    assert any(not torch.allclose(b, a) for b, a in zip(before, after))


def test_goal_conditioned_predictor_ile_ucdan_uca_ezberleyebiliyor():
    """
    Tam boru hattı sağlık testi (bkz. test_learned_dynamics.py ::
    test_jepa_can_overfit_tiny_batch ile aynı desen): DualStreamEncoder +
    GoalConditionedPredictor + DecoderHead küçük bir sahte batch'i
    ezberleyebilmeli -- forward/backward/optimizer.step bağlantısının
    bozuk olmadığının ucuz kanıtı.
    """
    torch.manual_seed(0)
    n, embedding_dim, hidden_dim = 10, 8, 16
    state = torch.randn(n, STATE_DIM)
    action = torch.randn(n, 1)
    next_state = torch.randn(n, STATE_DIM)
    baseline_state = torch.randn(n, STATE_DIM)

    encoder = DualStreamEncoder(state_dim=STATE_DIM, hidden_dim=hidden_dim,
                                 patient_hidden_dim=8, embedding_dim=embedding_dim)
    predictor = GoalConditionedPredictor(embedding_dim=embedding_dim, action_dim=1,
                                          hidden_dim=hidden_dim, fixed_alpha=0.7)
    target_encoder = DualStreamEncoder(state_dim=STATE_DIM, hidden_dim=hidden_dim,
                                        patient_hidden_dim=8, embedding_dim=embedding_dim)
    target_encoder.load_state_dict(encoder.state_dict())

    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(predictor.parameters()), lr=1e-2)

    losses = []
    for _ in range(300):
        online_embedding = encoder(state)
        embedding_baseline = encoder(baseline_state)
        predicted, _ = predictor(online_embedding, embedding_baseline, action)
        with torch.no_grad():
            target = target_encoder(next_state)
        loss = torch.nn.functional.mse_loss(predicted, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        update_target_encoder(target_encoder, encoder, momentum=0.9)
        losses.append(loss.item())

    assert losses[-1] < losses[0] * 0.5, (
        f"Kayıp yeterince düşmedi (başlangıç={losses[0]:.4f}, son={losses[-1]:.4f})"
    )


def test_parametre_sayisi_makul():
    """Encoder'a göre parametre maliyeti kontrolsüzce büyümemeli (kaba üst sınır)."""
    from worldmodel.learned_dynamics.model import Encoder
    plain = sum(p.numel() for p in Encoder(state_dim=STATE_DIM, hidden_dim=128, embedding_dim=64).parameters())
    dual = sum(p.numel() for p in DualStreamEncoder(
        state_dim=STATE_DIM, hidden_dim=128, patient_hidden_dim=32, embedding_dim=64).parameters())
    assert dual > plain  # iki ayrı dal + fusion katmanı kesinlikle daha büyük olmalı
    assert dual < plain * 2.0  # ama kontrolsüzce şişmemeli
