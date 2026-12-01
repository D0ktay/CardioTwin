"""
`TransientDynamicsDataset(rollout_k=K)` testleri — C: çok adımlı latent hedef.

BU ÖZELLİK NEDEN VAR (ölçüldü, 30 Ağustos 2026): tek-adımlık hedefle
eğitilen model, 240 adımlık otoregresif rollout'ta persistence'ın
("hiç değişme" demenin) altında kalıyor — EF %209, CO %139, EDV %395.
Hatanın kaynağı hafıza değil BİRİKME: modelin yükselen/düşen kol hata
oranı 1.1× (doğrudan modelde 2.0×), yani hafızayı hiç kullanmıyor, sadece
adım adım sapıyor. Latent'e "K adım sonra da doğru ol" baskısı hiçbir
yerde uygulanmıyordu.

EN KRİTİK TESTLER:
  * `test_varsayilan_geriye_donuk_uyumlu` — K=1 iken yeni alanlar mevcut
    `next_state`/`action` ile BİREBİR aynı olmalı; aksi hâlde eski
    sonuçlar geçersizleşir.
  * `test_trajectory_sonunda_maske_sifir` — trajectory bitince UYDURMA
    hedef üretilmemeli, maske ile kaybın dışında bırakılmalı.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from worldmodel.learned_dynamics.state_repr import TRAJECTORY_N_POINTS
from worldmodel.learned_dynamics.transient_dataset import TransientDynamicsDataset

KARE_A = 6      # tam trajectory  -> 5 ardışık çift
KARE_B = 3      # kısa trajectory -> 2 ardışık çift


def _sahte_npz(tmp_path):
    n = KARE_A + KARE_B
    rng = np.random.default_rng(0)
    arrays = {
        "trajectory_id": np.array([0] * KARE_A + [1] * KARE_B, dtype=np.int64),
        "frame_idx": np.array(list(range(KARE_A)) + list(range(KARE_B)), dtype=np.int64),
        "patient_id": np.array([0] * KARE_A + [1] * KARE_B, dtype=np.int64),
        "split": np.array(["train"] * n),
        "dose_mg_per_kg": rng.uniform(0.1, 1.0, n).astype(np.float32),
        "elapsed_min": np.zeros(n, dtype=np.float32),
        # konsantrasyonu ARTAN yap ki hangi karenin geldiğini gözle izleyebilelim
        "conc_mg_L": np.arange(1, n + 1, dtype=np.float32) / 10.0,
        "current_hr": rng.uniform(50, 100, n).astype(np.float32),
        "age": rng.uniform(20, 80, n).astype(np.float32),
        "weight_kg": rng.uniform(50, 100, n).astype(np.float32),
        "height_cm": rng.uniform(150, 190, n).astype(np.float32),
        "baseline_hr": rng.uniform(50, 100, n).astype(np.float32),
        "baseline_sbp": rng.uniform(90, 180, n).astype(np.float32),
        "baseline_dbp": rng.uniform(60, 100, n).astype(np.float32),
        "baseline_spo2": rng.uniform(90, 100, n).astype(np.float32),
        "renal_function": np.ones(n, dtype=np.float32),
        "hepatic_function": np.ones(n, dtype=np.float32),
        "potassium_mEqL": np.full(n, 4.25, dtype=np.float32),
        "calcium_mgdL": np.full(n, 9.5, dtype=np.float32),
        "comorbidity": np.array(["none"] * n),
        "traj_p": rng.uniform(0, 120, (n, TRAJECTORY_N_POINTS)).astype(np.float32),
        "traj_v": rng.uniform(40, 130, (n, TRAJECTORY_N_POINTS)).astype(np.float32),
        "ef": rng.uniform(40, 70, n).astype(np.float32),
        "co": rng.uniform(3, 7, n).astype(np.float32),
        "edv": rng.uniform(90, 140, n).astype(np.float32),
        "esv": rng.uniform(30, 60, n).astype(np.float32),
    }
    yol = str(tmp_path / "sahte.npz")
    np.savez(yol, **arrays)
    return yol


def test_varsayilan_geriye_donuk_uyumlu(tmp_path):
    """
    K=1 (varsayılan) iken yeni alanlar mevcut olanlarla BİREBİR aynı
    olmalı. Bu tutmazsa daha önce ölçülmüş tüm sonuçlar geçersizleşir.
    """
    ds = TransientDynamicsDataset(_sahte_npz(tmp_path), split="train")
    assert ds.rollout_k == 1
    assert np.allclose(ds.future_next_state_norm[:, 0, :], ds.next_state_norm)
    assert np.allclose(ds.future_action_norm[:, 0, :], ds.action_norm)
    assert np.all(ds.future_mask == 1.0)


def test_bicimler_dogru(tmp_path):
    K = 4
    ds = TransientDynamicsDataset(_sahte_npz(tmp_path), split="train", rollout_k=K)
    ornek = ds[0]
    assert ornek["future_action"].shape == (K, 1)
    assert ornek["future_next_state"].shape == (K, ornek["state"].shape[0])
    assert ornek["future_mask"].shape == (K,)
    assert len(ds) == (KARE_A - 1) + (KARE_B - 1)


def test_trajectory_sonunda_maske_sifir(tmp_path):
    """
    Trajectory bitince UYDURMA hedef üretilmemeli. Son çiftten itibaren
    taşan adımların maskesi 0 olmalı.
    """
    K = 4
    ds = TransientDynamicsDataset(_sahte_npz(tmp_path), split="train", rollout_k=K)
    # A trajectory'sinin son çifti (kare 4 -> 5): sadece 1 geçerli adım var
    son_a = KARE_A - 2                       # A'nın çiftleri: indeks 0..KARE_A-2
    assert ds.future_mask[son_a].tolist() == [1.0, 0.0, 0.0, 0.0]
    # A'nın ilk çifti: 4 adımın hepsi geçerli (kare 1,2,3,4 mevcut)
    assert ds.future_mask[0].tolist() == [1.0, 1.0, 1.0, 1.0]


def test_kisa_trajectory_tasmiyor(tmp_path):
    """3 kareli trajectory'de K=4 istenirse taşan adımlar maskelenmeli."""
    ds = TransientDynamicsDataset(_sahte_npz(tmp_path), split="train", rollout_k=4)
    b_ciftleri = ds.future_mask[KARE_A - 1:]         # B trajectory'sinin çiftleri
    assert b_ciftleri.shape[0] == KARE_B - 1
    assert b_ciftleri[0].tolist() == [1.0, 1.0, 0.0, 0.0]
    assert b_ciftleri[1].tolist() == [1.0, 0.0, 0.0, 0.0]


def test_gelecek_aksiyonlar_dogru_kareden(tmp_path):
    """
    K. adımın aksiyonu, gerçekten (t+1+k). karenin konsantrasyonu olmalı.
    Fixture'da konsantrasyon 0.1, 0.2, ... şeklinde artıyor, bu yüzden
    doğrudan okunabilir.
    """
    K = 3
    ds = TransientDynamicsDataset(_sahte_npz(tmp_path), split="train", rollout_k=K)
    # ilk çift: t=kare0 -> hedefler kare 1, 2, 3 => ham konz 0.2, 0.3, 0.4
    ham = ds.future_action[0].flatten()
    assert np.allclose(ham, [0.2, 0.3, 0.4], atol=1e-6)


def test_maskelenen_adim_son_gecerliye_sabitleniyor(tmp_path):
    """
    Maskelenen adımlarda hedef, uydurma bir değer değil SON GEÇERLİ kare
    olmalı -- kayıp zaten maskeliyor, ama NaN/çöp veri de bulunmamalı.
    """
    ds = TransientDynamicsDataset(_sahte_npz(tmp_path), split="train", rollout_k=4)
    son_a = KARE_A - 2
    hedefler = ds.future_next_state_norm[son_a]
    assert np.all(np.isfinite(hedefler))
    # maskelenen 3 adım birbirinin aynısı (hepsi son kareye sabitlendi)
    assert np.allclose(hedefler[1], hedefler[2])
    assert np.allclose(hedefler[2], hedefler[3])


def test_gecerli_adim_orani_makul(tmp_path):
    """K büyüdükçe geçerli adım oranı düşmeli ama sıfırlanmamalı."""
    yol = _sahte_npz(tmp_path)
    oranlar = [TransientDynamicsDataset(yol, split="train", rollout_k=k).future_mask.mean()
               for k in [1, 2, 4]]
    assert oranlar[0] == 1.0
    assert oranlar[0] >= oranlar[1] >= oranlar[2] > 0.0
