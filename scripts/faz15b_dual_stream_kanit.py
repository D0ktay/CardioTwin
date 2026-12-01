"""
KANIT: DualStreamEncoder + fark-gomulu (delta-embedding) temsilde HASTA
AKISI MATEMATIKSEL OLARAK OLU.

Iddia:
  fusion dogrusal (nn.Linear) oldugu icin
     enc(s) = W_t @ traj_enc(x)  +  W_p @ patient_enc(c)  +  b
  Fark-gomulu temsil ise  z_t = enc(s_t) - enc(s_0).
  Kovaryatlar (c) trajectory boyunca SABIT (yas/kilo/boy/bazal degerler
  kareden kareye degismiyor), yani c_t == c_0, dolayisiyla
     z_t = W_t @ (traj_enc(x_t) - traj_enc(x_0))
  -- hasta akisinin katkisi TAM OLARAK sifir, bias da dusuyor.

Bu script iki seyi olcer:
  (A) Sentetik: patient_encoder'in TUM agirliklarini rastgele degistirince
      z_t degisir mi? (Degismezse akis olu.)
  (B) GERCEK egitilmis model (dynamics_jepa4_dual_stream_v3lag_seed0) ve
      GERCEK v3_lag verisiyle ayni test.
"""
import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, BASE)

import numpy as np
import torch

from worldmodel.learned_dynamics.model import DualStreamEncoder
from worldmodel.learned_dynamics.state_repr import (
    TRANSIENT_STATE_DIM, PATIENT_COVARIATE_DIM, NormStats, build_state_vector,
)

torch.manual_seed(0)


def rapor(baslik, z_once, z_sonra):
    fark = (z_sonra - z_once).abs().max().item()
    norm = z_once.abs().max().item()
    print(f"  {baslik:52s} max|degisim|={fark:.3e}   (z olcegi={norm:.3e})")
    return fark


print("=" * 78)
print("(A) SENTETIK -- rastgele agirlikli DualStreamEncoder")
print("=" * 78)
enc = DualStreamEncoder(state_dim=TRANSIENT_STATE_DIM)
B = 8
s0 = torch.randn(B, TRANSIENT_STATE_DIM)
st = s0.clone()
# SADECE trajectory kismi (ve current_hr) degissin; kovaryatlar AYNI kalsin
# -- gercek veride oldugu gibi.
st[:, :200] += 0.3 * torch.randn(B, 200)
st[:, 214:] += 0.3 * torch.randn(B, 1)
assert torch.equal(st[:, 200:214], s0[:, 200:214]), "kovaryatlar ayni olmali"

with torch.no_grad():
    z_mutlak_once = enc(st)
    z_fark_once = enc(st) - enc(s0)
    # patient_encoder'i TAMAMEN boz
    for p in enc.patient_encoder.parameters():
        p.add_(5.0 * torch.randn_like(p))
    z_mutlak_sonra = enc(st)
    z_fark_sonra = enc(st) - enc(s0)

print("patient_encoder agirliklari BUYUK olcude bozuldu. Sonuc:")
d_mut = rapor("MUTLAK gomulu  z = enc(s_t)", z_mutlak_once, z_mutlak_sonra)
d_fark = rapor("FARK gomulu    z = enc(s_t) - enc(s_0)", z_fark_once, z_fark_sonra)
print(f"\n  -> mutlak temsilde hasta akisi CANLI (degisim {d_mut:.3e})")
print(f"  -> fark temsilinde hasta akisi OLU   (degisim {d_fark:.3e})")

print()
print("=" * 78)
print("(B) GERCEK model + GERCEK veri (v3_lag test split)")
print("=" * 78)
mdir = os.path.join(BASE, "models", "dynamics_jepa4_dual_stream_v3lag_seed0")
with open(os.path.join(mdir, "model_config.json"), encoding="utf-8") as f:
    cfg = json.load(f)
print(f"  model_config: dual_stream={cfg.get('dual_stream')} "
      f"delta_embedding={cfg.get('delta_embedding')}")
enc2 = DualStreamEncoder(state_dim=cfg["state_dim"], hidden_dim=cfg["hidden_dim"],
                         embedding_dim=cfg["embedding_dim"],
                         covariate_dim=cfg.get("covariate_dim", 14),
                         patient_hidden_dim=cfg.get("patient_hidden_dim", 32))
enc2.load_state_dict(torch.load(os.path.join(mdir, "encoder.pt"), map_location="cpu"))
enc2.eval()
norm = NormStats.load(os.path.join(mdir, "norm_stats.json"))

from worldmodel.learned_dynamics.rollout_evaluate import _load_test_trajectories
trajs = _load_test_trajectories(os.path.join(BASE, "data", "transient_dataset_v3_lag", "dataset.npz"))
print(f"  test trajectory sayisi: {len(trajs)}")

# ilk 20 trajectory, birkac kare
S0, ST = [], []
for fr in trajs[:20]:
    s0v = build_state_vector(fr[0]["traj_p"], fr[0]["traj_v"], fr[0]["patient_covariates"],
                             current_hr=fr[0]["current_hr"])
    for k in [1, 20, 60, 120, 240]:
        if k < len(fr):
            stv = build_state_vector(fr[k]["traj_p"], fr[k]["traj_v"], fr[k]["patient_covariates"],
                                     current_hr=fr[k]["current_hr"])
            S0.append(norm.normalize_state(s0v))
            ST.append(norm.normalize_state(stv))
S0 = torch.from_numpy(np.array(S0, dtype=np.float32))
ST = torch.from_numpy(np.array(ST, dtype=np.float32))
print(f"  ornek sayisi: {len(S0)}")
print(f"  kovaryat bloklari ayni mi (s_t[200:214] == s_0[200:214])? "
      f"{torch.allclose(ST[:, 200:214], S0[:, 200:214])}")

with torch.no_grad():
    zm_once = enc2(ST)
    zf_once = enc2(ST) - enc2(S0)
    for p in enc2.patient_encoder.parameters():
        p.add_(5.0 * torch.randn_like(p))
    zm_sonra = enc2(ST)
    zf_sonra = enc2(ST) - enc2(S0)

print("\npatient_encoder BOZULDU. Sonuc:")
rapor("MUTLAK gomulu  z = enc(s_t)", zm_once, zm_sonra)
rapor("FARK gomulu    z = enc(s_t) - enc(s_0)  <-- v5'in kullandigi", zf_once, zf_sonra)

print("\n" + "=" * 78)
print("SONUC: v5 (dual-stream) fark-gomulu rejimde, TEK-AKISLI bir trajectory")
print("encoder'ina + dogrusal projeksiyona MATEMATIKSEL OLARAK DENKTIR.")
print("Mimarinin tum yeniligi (hasta akisi) bu rejimde hicbir sey yapmiyor.")
print("=" * 78)
