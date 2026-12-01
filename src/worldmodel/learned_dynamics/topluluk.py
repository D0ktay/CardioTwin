"""
Seed ensemble -- uses several checkpoints as a single predictor
=======================================================================================

Why (measured, 9 September 2026 -- `DEVIR_RAPORU.md` EK 5):
models trained with the same recipe from different seeds are
systematically better than a single model when their predictions are
Combined. Measured on the three seeds of the production recipe (v3_lag,
156 test trajectories, 240 steps):

    heart rate −24.4% | EDV −5.6% | EF −1.9% | ESV −1.0% | CO −0.7%

The mechanism was proven (`faz32`): the error consists of a "bias" common
to all seeds and a seed-specific "noise"; averaging removes the noise and
cannot touch the bias. The gain is proportional to the noise share of the
field (rank correlation +0.80…+0.90). Because the noise share in heart
rate is 45-51%, the gain is largest there.

The competing explanation ("it just shrinks the predictions") was refuted
in `faz33`.

Speed: every member performs a full rollout, so the cost grows linearly
with the number of members. But in JEPA v4 a 240-step rollout takes 0.059
s; 3 members = 0.18 s. Because the baseline CircAdapt call (0.45 s) is
Shared, the total goes from 0.50 s → 0.63 s, i.e. the speed-up over
CircAdapt goes from 98.7x → ~79x. Negligible.

Combination rule (`faz31`) -- the rule names are lookup keys and are kept
as they are:
  * `"ortalama"` (mean)   -- best when the members are of similar quality
                             (default).
  * `"medyan"` (median)   -- safer if one of the members may be bad; the bad
                             member is outvoted. Requires at least 3 members.

Critical constraint -- no averaging in EMBEDDING space. The latent spaces
of different seeds are not aligned; averaging embeddings produces
meaningless numbers. This module combines only the predictions in physical
units (EF/CO/heart rate/EDV/ESV).
"""

from __future__ import annotations

import numpy as np

from worldmodel.learned_dynamics.state_repr import SCALAR_TARGET_FIELDS

GECERLI_KURALLAR = ("ortalama", "medyan")


def birlestir(tahminler, kural: str = "ortalama") -> np.ndarray:
    """Reduces the member predictions to a single prediction.

    tahminler: an (n_members, ...) array or a list of arrays of shape (n_members, ...).
               The last axis is in physical units, in SCALAR_TARGET_FIELDS order.
    kural:     "ortalama" (mean) or "medyan" (median).
    """
    if kural not in GECERLI_KURALLAR:
        raise ValueError(f"rule {kural!r} is invalid -- {GECERLI_KURALLAR}")
    P = np.asarray(tahminler, dtype=float)
    if P.ndim < 2:
        raise ValueError(f"at least 2 dimensions expected (n_members, ...), got: {P.shape}")
    if P.shape[0] < 1:
        raise ValueError("at least one member is required")
    if kural == "medyan" and P.shape[0] < 3:
        # With 2 members median = mean; warning the caller is safer than
        # silently doing the same thing (so it gives no false assurance).
        raise ValueError("the median rule requires at least 3 members (with 2 members median = mean)")
    return np.median(P, axis=0) if kural == "medyan" else P.mean(axis=0)


class TopluTahminci:
    """Uses several (encoder, goal_predictor, decoder, norm_stats) tuples as
    a single predictor.

    The callable `adim_fn(uye, durum) -> (yeni_durum, degerler)` must
    advance a single member by one step and return 5 values in physical
    units. This keeps the module independent of the rollout details (D-JEPA
    difference embedding, delta readout, etc.) -- the caller passes its own
    verified rollout step.
    """

    def __init__(self, uyeler, kural: str = "ortalama"):
        if not uyeler:
            raise ValueError("at least one member is required")
        if kural not in GECERLI_KURALLAR:
            raise ValueError(f"rule {kural!r} is invalid -- {GECERLI_KURALLAR}")
        if kural == "medyan" and len(uyeler) < 3:
            raise ValueError("the median rule requires at least 3 members")
        self.uyeler = list(uyeler)
        self.kural = kural

    def __len__(self):
        return len(self.uyeler)

    def rollout(self, adim_fn, baslangic_durumlari, aksiyonlar):
        """Rolls each member out independently with its own state and
        combines the physical predictions at every step.

        baslangic_durumlari: initial state per member (list, len == number of members)
        aksiyonlar:          step-by-step action sequence
        returns:             (n_steps, len(SCALAR_TARGET_FIELDS)) combined prediction
        """
        if len(baslangic_durumlari) != len(self.uyeler):
            raise ValueError(f"for {len(self.uyeler)} members, "
                             f"{len(baslangic_durumlari)} initial states were given")
        durumlar = list(baslangic_durumlari)
        cikti = []
        for a in aksiyonlar:
            adim_degerleri = []
            for i, uye in enumerate(self.uyeler):
                durumlar[i], degerler = adim_fn(uye, durumlar[i], a)
                adim_degerleri.append(np.asarray(degerler, dtype=float))
            cikti.append(birlestir(adim_degerleri, self.kural))
        return np.asarray(cikti)


def alan_sozlugune(dizi) -> dict:
    """Maps the last axis of a (..., 5) array to the SCALAR_TARGET_FIELDS names."""
    d = np.asarray(dizi, dtype=float)
    if d.shape[-1] != len(SCALAR_TARGET_FIELDS):
        raise ValueError(f"the last axis must be {len(SCALAR_TARGET_FIELDS)}, got {d.shape}")
    return {f: d[..., i] for i, f in enumerate(SCALAR_TARGET_FIELDS)}
