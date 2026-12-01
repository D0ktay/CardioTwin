"""
v5.1 -- PATIENT-CONDITIONED JEPA components
===============================================================

A separate file, deliberately: `model.py` feeds five live models (v1..v5).
The classes here plug into the existing training/rollout infrastructure
only through the `embedding_dim` interface, without touching that file at
All.

----------------------------------------------------------------------------
Why: the measured flaw of v5 (dual-stream encoder)
----------------------------------------------------------------------------
`DualStreamEncoder.fusion` is linear (`nn.Linear`) and the patient
covariates are constant along a trajectory. Because in the
difference-embedding (D-JEPA) representation the working variable is
    z_t = enc(s_t) - enc(s_0)
we have:
    z_t = W_traj·(traj_enc(x_t) - traj_enc(x_0))
        + W_patient·(patient_enc(c) - patient_enc(c))   <-- exactly zero
        + (b - b)                                        <-- exactly zero

So in this regime the patient stream is mathematically dead. Measured (8
September): when the `patient_encoder` weights of the trained
`dynamics_jepa4_dual_stream_v3lag_seed0` are completely corrupted, the
absolute embedding changes by 1.3e4 while the difference embedding changes
by only 1.1e-3 (float32 rounding noise; the scale of z is 0.65). This is
the proof for the question "why did v5 give no gain at all in the
full-parity regime" -- the whole novelty of the architecture did nothing
in that regime.

----------------------------------------------------------------------------
Solution: supply the patient information by multiplying, not by adding
----------------------------------------------------------------------------
An additive contribution cancels in the difference; a multiplicative
contribution does not:
    z_t = γ(c) ⊙ (h_t - h_0)
The patient now lives on as "the gain of the motion" -- i.e. "how strongly
does this patient's heart respond to the same drug level". This is the FiLM
conditioning from the literature (Feature-wise Linear Modulation, Perez et
al. 2018, arXiv:1709.07871); in pharmacometrics too, the standard approach
is to feed the covariates to the dynamics through a "context encoder" (the
population PK/PD latent-ODE literature).

----------------------------------------------------------------------------
Safe INITIALIZATION (essential because of the recurring divergence problem in this project)
----------------------------------------------------------------------------
Every class here is exactly equivalent to its existing counterpart at
initialization time (γ≡1, β≡0, α≡α0). So training starts from a known-good
point and any divergence seen later can be attributed with certainty to
the new path. This is achieved with final layers initialized via
`torch.zeros_`.
"""

import torch
import torch.nn as nn

from worldmodel.learned_dynamics.model import _mlp, DEFAULT_EMBEDDING_DIM, DEFAULT_HIDDEN_DIM
from worldmodel.learned_dynamics.state_repr import (
    STATE_DIM, ACTION_DIM, PATIENT_COVARIATE_DIM, TRAJECTORY_N_POINTS,
    SCALAR_TARGET_FIELDS,
)

DEFAULT_PATIENT_HIDDEN_DIM = 32


def _sifir_baslatilmis_mlp(in_dim, hidden_dim, out_dim):
    """An MLP whose last layer is zero -- its output is exactly 0 at the start.
    Thus γ = 1 + net(c) is exactly 1 at the start and β = net(c) exactly 0."""
    net = _mlp(in_dim, hidden_dim, out_dim)
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


def split_state(state: torch.Tensor, traj_block: int, covariate_dim: int):
    """`build_state_vector()` order: [traj_p, traj_v, covariates, current_hr?].
    The same offset logic as `DualStreamEncoder._split()` -- because there
    is no single source of truth, both document the same assumption."""
    cov = state[..., traj_block:traj_block + covariate_dim]
    traj = torch.cat([state[..., :traj_block], state[..., traj_block + covariate_dim:]], dim=-1)
    return traj, cov


class FiLMDualStreamEncoder(nn.Module):
    """
    v5.1-A. The patient stream modulates the dynamics stream multiplicatively:

        h    = trajectory_encoder(x)
        γ    = 1 + gamma_net(c)          (zero-initialized -> 1 at the start)
        β    =     beta_net(c)           (zero-initialized -> 0 at the start)
        enc(s) = γ ⊙ h + β

    In the difference-embedding representation:
        z_t = enc(s_t) - enc(s_0) = γ(c) ⊙ (h_t - h_0)
    β cancels but **γ survives** -- the patient information is preserved as
    the gain of the motion. This is exactly where `DualStreamEncoder`
    collapsed.

    Same interface as `Encoder`/`DualStreamEncoder`: forward(state) -> embedding.
    """

    def __init__(self, state_dim: int = STATE_DIM, covariate_dim: int = PATIENT_COVARIATE_DIM,
                 hidden_dim: int = DEFAULT_HIDDEN_DIM,
                 patient_hidden_dim: int = DEFAULT_PATIENT_HIDDEN_DIM,
                 embedding_dim: int = DEFAULT_EMBEDDING_DIM):
        super().__init__()
        traj_block = 2 * TRAJECTORY_N_POINTS
        if covariate_dim < 0 or traj_block + covariate_dim > state_dim:
            raise ValueError(f"covariate_dim={covariate_dim} is inconsistent with state_dim={state_dim}")
        self._traj_block = traj_block
        self.covariate_dim = covariate_dim
        self.trajectory_encoder = _mlp(state_dim - covariate_dim, hidden_dim, embedding_dim)
        self.gamma_net = _sifir_baslatilmis_mlp(covariate_dim, patient_hidden_dim, embedding_dim)
        self.beta_net = _sifir_baslatilmis_mlp(covariate_dim, patient_hidden_dim, embedding_dim)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        traj, cov = split_state(state, self._traj_block, self.covariate_dim)
        h = self.trajectory_encoder(traj)
        return (1.0 + self.gamma_net(cov)) * h + self.beta_net(cov)


class PatientGoalPredictor(nn.Module):
    """
    v5.1-B. The same equation as `GoalConditionedPredictor`, with a single
    difference: the goal is scaled by a patient-specific gain and
    (optionally) the approach rate α is patient-specific.

        goal_t = e_base + (1 + gain_net(c)) ⊙ goal_net(a_t)
        α_i    = sigmoid(logit(α0) + alpha_net(c))          [patient_alpha=True]
        z_{t+1} = (1-α_i)·z_t + α_i·goal_t

    Why multiplicative, and not like the additive (concat) version in `faz12`:
    `faz12_covariate_goal_net_v3lag.py` added the covariates to the input of
    `goal_net([a, c])` and it was a disaster in the real regime (-226% in
    heart rate). The reason is structural: in that form
    `goal_net([0, c]) ≠ 0` is possible, i.e. the invariant "with no drug the
    system returns to baseline" is broken -- the model can learn a
    patient-dependent constant offset and undermine the baseline anchor.
    In the multiplicative form this is impossible: since goal_net(a)→0 as
    a→0, goal→e_base whatever the patient. The invariant is preserved
    Structurally.

    Rationale (measured, `faz16_patient_gain_identifiability.py`, v3_lag
    test): after controlling for dose, the patient covariates explain +19.2%
    of the variance of the response gain in EDV and +13.8% in ESV (R2
    increase) -- exactly the two fields where D-JEPA is weakest. In heart
    rate the contribution is -0.002, i.e. zero -- and heart rate is the
    field where D-JEPA is already strongest. According to this measurement
    the architecture predicts a gain in EDV/ESV and a neutral effect on
    heart rate.
    """

    def __init__(self, embedding_dim: int = DEFAULT_EMBEDDING_DIM,
                 action_dim: int = ACTION_DIM, covariate_dim: int = PATIENT_COVARIATE_DIM,
                 hidden_dim: int = DEFAULT_HIDDEN_DIM,
                 patient_hidden_dim: int = DEFAULT_PATIENT_HIDDEN_DIM,
                 fixed_alpha: float = 0.221, patient_alpha: bool = False):
        super().__init__()
        self.goal_net = _mlp(action_dim, hidden_dim, embedding_dim)
        self.gain_net = _sifir_baslatilmis_mlp(covariate_dim, patient_hidden_dim, embedding_dim)
        self.fixed_alpha = float(fixed_alpha)
        self.patient_alpha = patient_alpha
        if patient_alpha:
            a = min(max(self.fixed_alpha, 1e-4), 1 - 1e-4)
            self.register_buffer("_alpha_logit", torch.tensor(float(torch.logit(torch.tensor(a)))))
            self.alpha_net = _sifir_baslatilmis_mlp(covariate_dim, patient_hidden_dim, 1)

    def forward(self, embedding, embedding_baseline, action, covariates):
        goal = embedding_baseline + (1.0 + self.gain_net(covariates)) * self.goal_net(action)
        if self.patient_alpha:
            alpha = torch.sigmoid(self._alpha_logit + self.alpha_net(covariates))
        else:
            alpha = self.fixed_alpha
        return (1 - alpha) * embedding + alpha * goal, goal


class CovariateDecoderHead(nn.Module):
    """
    v5.2. Supplies the patient information not to the dynamics but to the
    READOUT (decode).

        dec(z, c) = (1 + scale_net(c)) ⊙ net(z)

    Why here: it was measured in §2.5 that the delta of D-JEPA (how the
    embedding changes over time) is structurally independent of the patient
    -- `z_{t+1} = (1-α)z_t + α·goal_net(a_t)`, i.e. a function of the dose
    sequence only. The three routes tried so far (FiLMDualStreamEncoder,
    PatientGoalPredictor, the old absolute-embedding DualStreamEncoder) all
    tried to tie this dynamics to the patient, and all three failed (see
    DEVIR_RAPORU EK 3/EK 4).

    This class touches a different place: the dynamics stay exactly as they
    Are; only the mapping "how many units of physical change does this
    normalized embedding change correspond to in this patient" is calibrated
    per patient. Rationale: EDV / ESV (the end-filling and end-emptying
    volumes of the left ventricle -- the main chamber of the heart that
    pumps blood to the body) are ABSOLUTE-scale variables that depend on
    body size; the same percentage change means a different number of mL in
    a large and in a small patient. `faz16` measured this: after controlling
    for dose, the additional variance explained by the covariates is +0.192
    R² in EDV and +0.138 in ESV.

    Multiplicative, deliberately: the decode-delta readout has the form
    `baseline + (dec(z_t,c) - dec(z_0,c))·σ`. In the multiplicative form
    this becomes `baseline + (1+s(c)) ⊙ (net(z_t) - net(z_0))·σ` -- i.e.
    when z_0 = 0 (no drug) the prediction stays exactly equal to baseline,
    whatever the patient. The additive/concat form
    (`ConcatCovariateDecoderHead`) does not have this guarantee.

    Field mask (`active_fields`): patient calibration can be applied only
    to fields where a covariate signal was measured. The additional variance
    (R²) measured by `faz16`: EDV +0.192, ESV +0.138, CO +0.032, EF +0.016,
    heart rate −0.002. Because the signal in heart rate is zero, opening a
    gain there only adds noise -- `faz24` measured this live:
    `PatientGoalPredictor` made heart rate worse on 3/3 seeds and in 77% of
    the trajectories. The mask confines the mechanism to where the signal
    Is; for masked fields the gain is exactly 1.
    """

    def __init__(self, embedding_dim: int = DEFAULT_EMBEDDING_DIM,
                 covariate_dim: int = PATIENT_COVARIATE_DIM,
                 hidden_dim: int = DEFAULT_HIDDEN_DIM,
                 patient_hidden_dim: int = DEFAULT_PATIENT_HIDDEN_DIM,
                 active_fields: "list[str] | None" = None):
        super().__init__()
        self.net = _mlp(embedding_dim, hidden_dim, len(SCALAR_TARGET_FIELDS))
        self.scale_net = _sifir_baslatilmis_mlp(covariate_dim, patient_hidden_dim,
                                                len(SCALAR_TARGET_FIELDS))
        if active_fields is None:
            mask = torch.ones(len(SCALAR_TARGET_FIELDS))
        else:
            bilinmeyen = set(active_fields) - set(SCALAR_TARGET_FIELDS)
            if bilinmeyen:
                raise ValueError(f"unknown field(s): {sorted(bilinmeyen)} "
                                 f"-- valid fields: {SCALAR_TARGET_FIELDS}")
            mask = torch.tensor([1.0 if f in active_fields else 0.0
                                 for f in SCALAR_TARGET_FIELDS])
        self.active_fields = active_fields
        self.register_buffer("_alan_maskesi", mask)

    def forward(self, embedding: torch.Tensor, covariates: torch.Tensor) -> torch.Tensor:
        return (1.0 + self._alan_maskesi * self.scale_net(covariates)) * self.net(embedding)


class ConcatCovariateDecoderHead(nn.Module):
    """
    v5.2-control. A deliberately "wrong" form: the covariate is supplied by
    Appending it (concat) to the embedding.

        dec(z, c) = net([z, c])

    This variant was written with the prediction that it would FAIL -- it
    tests whether the rule measured in `faz16e` and observed live in `faz12`
    (the additive form breaks the "baseline when there is no drug"
    invariant) also holds in the readout layer. Here the violation works as
    follows: because `net([0, c]) ≠ 0` is possible, even when z_0 = 0 the
    decoder can produce a patient-dependent constant offset, and the
    difference `dec(z_t,c) - dec(z_0,c)` cannot remove it completely (net is
    not linear).

    The prediction is written down and falsifiable: this variant must come
    out worse than the multiplicative one. If it does not, our "invariant
    preservation" explanation is wrong.
    """

    def __init__(self, embedding_dim: int = DEFAULT_EMBEDDING_DIM,
                 covariate_dim: int = PATIENT_COVARIATE_DIM,
                 hidden_dim: int = DEFAULT_HIDDEN_DIM,
                 patient_hidden_dim: int = DEFAULT_PATIENT_HIDDEN_DIM):
        super().__init__()
        self.net = _mlp(embedding_dim + covariate_dim, hidden_dim, len(SCALAR_TARGET_FIELDS))

    def forward(self, embedding: torch.Tensor, covariates: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([embedding, covariates], dim=-1))


class MaskedConcatDecoderHead(nn.Module):
    """
    v5.3. Two separate readout heads: it supplies the covariate only to the
    fields where the signal was measured and never shows it to the others.

        {EDV, ESV, CO}     <- net_sinyalli([z, c])      (sees the covariate)
        {EF, heart rate}   <- net_sinyalsiz(z)          (does not)

    Why (measured in faz23): `ConcatCovariateDecoderHead` (full concat)
    unexpectedly gained −21% in EDV and −9% in ESV -- i.e. the additive form
    is even better than the multiplicative form in the fields where the
    covariate signal is strongest. But at the same time it degraded heart
    rate by +338% and EF by +49%. Together these two observations say that
    the problem is not the form but the place: the covariate is useful where
    there is signal and a pure source of noise where there is none.

    `CovariateDecoderHead(active_fields=...)` applied the mask on the
    Multiplicative path; this class applies the same idea on the additive
    (concat) path -- because the measurement showed that the real gain in
    EDV/ESV comes from the additive form.

    The field selection is not arbitrary; it rests on the additional
    explained variance (R²) that `faz16` measured after controlling for
    dose: EDV +0.192, ESV +0.138, CO +0.032 (signal present) -- EF +0.016,
    heart rate −0.002 (absent).
    """

    VARSAYILAN_SINYALLI = ("edv", "esv", "co")

    def __init__(self, embedding_dim: int = DEFAULT_EMBEDDING_DIM,
                 covariate_dim: int = PATIENT_COVARIATE_DIM,
                 hidden_dim: int = DEFAULT_HIDDEN_DIM,
                 patient_hidden_dim: int = DEFAULT_PATIENT_HIDDEN_DIM,
                 kovaryatli_alanlar: "tuple[str, ...] | None" = None,
                 embedding_detach: bool = False,
                 kovaryatsiz_kontrol: bool = False):
        super().__init__()
        # kovaryatsiz_kontrol (no-covariate control): confound control. In
        # I/J/K, EF/heart rate are in a separate 2-output head; in A_temel
        # the decoder is a single MLP and the five outputs share a common
        # hidden layer. It cannot be told whether the damage to heart rate
        # comes from the covariate or from splitting the decoder. If this
        # flag is on, the groups are split the same way but the covariate is
        # Not supplied at all -- the difference comes from the split alone.
        self.kovaryatsiz_kontrol = bool(kovaryatsiz_kontrol)
        # embedding_detach: the z entering the covariate branch is supplied
        # with its gradient cut.
        # Why (measured in faz23/I): I fully protected EF (+43% -> -4.1%)
        # but could not protect heart rate (+58%). The trunks were separate,
        # so the remaining leak goes through the shared ENCODER: the
        # gradient of the EDV/ESV decoder loss changes the encoder, and the
        # changed encoder shifts the heart rate output. detach closes that
        # path completely -- the encoder is now shaped, as in A_temel, only
        # by the EF/heart rate decoder loss + the JEPA prediction loss.
        # The cost: the EDV/ESV decoder loss can no longer shape the
        # representation, so the gain may shrink too. Exactly this trade-off
        # is being measured.
        self.embedding_detach = bool(embedding_detach)
        # `or` is not used: because an empty tuple is falsy it would silently
        # fall back to the default -- a request to "give the covariate to no
        # field" would silently turn into "give it to three fields". None
        # (not specified) and () (deliberately empty) are distinct.
        alanlar = tuple(self.VARSAYILAN_SINYALLI if kovaryatli_alanlar is None
                        else kovaryatli_alanlar)
        bilinmeyen = set(alanlar) - set(SCALAR_TARGET_FIELDS)
        if bilinmeyen:
            raise ValueError(f"unknown field(s): {sorted(bilinmeyen)}")
        if not alanlar or len(alanlar) == len(SCALAR_TARGET_FIELDS):
            raise ValueError("the set of covariate-fed fields cannot be empty or all fields -- "
                             "in that case use ConcatCovariateDecoderHead")
        self.kovaryatli_alanlar = alanlar
        self._kov_idx = [SCALAR_TARGET_FIELDS.index(f) for f in alanlar]
        self._duz_idx = [i for i in range(len(SCALAR_TARGET_FIELDS)) if i not in self._kov_idx]
        _giris = embedding_dim if self.kovaryatsiz_kontrol else embedding_dim + covariate_dim
        self.net_sinyalli = _mlp(_giris, hidden_dim, len(self._kov_idx))
        self.net_sinyalsiz = _mlp(embedding_dim, hidden_dim, len(self._duz_idx))

    def forward(self, embedding: torch.Tensor, covariates: torch.Tensor) -> torch.Tensor:
        z_kov = embedding.detach() if self.embedding_detach else embedding
        kov = (self.net_sinyalli(z_kov) if self.kovaryatsiz_kontrol
               else self.net_sinyalli(torch.cat([z_kov, covariates], dim=-1)))
        duz = self.net_sinyalsiz(embedding)
        cikti = torch.empty(*embedding.shape[:-1], len(SCALAR_TARGET_FIELDS),
                            dtype=kov.dtype, device=kov.device)
        cikti[..., self._kov_idx] = kov
        cikti[..., self._duz_idx] = duz
        return cikti


class SharedTrunkCovariateDecoderHead(nn.Module):
    """
    v5.4. Keeps the shared trunk of `A_temel` and adds the covariate
    correction only to the outputs of the selected fields:

        cikti      = net(z)                      (exactly the same trunk as A_temel)
        cikti[EDV] += duzeltme_net([z, c])[0]
        cikti[ESV] += duzeltme_net([z, c])[1]

    Why (measured in faz23/L -- confound control):
    `MaskedConcatDecoderHead` used two separate trunks and degraded heart
    rate. The L variant (same split, no covariate) degraded heart rate
    **even without the covariate** -- in fact more. So the source of the
    damage is not the covariate but splitting the decoder: in `A_temel` the
    five outputs share a common hidden layer and heart rate benefits from
    this multi-task sharing. When it is split, that benefit is lost.

    This class combines two observations:
      * the shared trunk must be kept  (for heart rate/EF)
      * the covariate must go only to EDV/ESV (faz16: R² +0.192 / +0.138,
        −0.002 in heart rate)

    Safe INITIALIZATION: `duzeltme_net` is zero-initialized, so at the start
    the model is exactly the same as `DecoderHead`; every difference seen
    later can be attributed with certainty to the covariate path.
    """

    VARSAYILAN_ALANLAR = ("edv", "esv")

    def __init__(self, embedding_dim: int = DEFAULT_EMBEDDING_DIM,
                 covariate_dim: int = PATIENT_COVARIATE_DIM,
                 hidden_dim: int = DEFAULT_HIDDEN_DIM,
                 patient_hidden_dim: int = DEFAULT_PATIENT_HIDDEN_DIM,
                 kovaryatli_alanlar: "tuple[str, ...] | None" = None):
        super().__init__()
        alanlar = tuple(self.VARSAYILAN_ALANLAR if kovaryatli_alanlar is None
                        else kovaryatli_alanlar)
        bilinmeyen = set(alanlar) - set(SCALAR_TARGET_FIELDS)
        if bilinmeyen:
            raise ValueError(f"unknown field(s): {sorted(bilinmeyen)}")
        if not alanlar:
            raise ValueError("at least one covariate-fed field is required")
        self.kovaryatli_alanlar = alanlar
        self._idx = [SCALAR_TARGET_FIELDS.index(f) for f in alanlar]
        self.net = _mlp(embedding_dim, hidden_dim, len(SCALAR_TARGET_FIELDS))
        self.duzeltme_net = _sifir_baslatilmis_mlp(
            embedding_dim + covariate_dim, patient_hidden_dim, len(alanlar))

    def forward(self, embedding: torch.Tensor, covariates: torch.Tensor) -> torch.Tensor:
        cikti = self.net(embedding)
        duzeltme = self.duzeltme_net(torch.cat([embedding, covariates], dim=-1))
        # explicit addition instead of index_add: the masked fields stay
        # Exactly net(z), with no numerical difference at all.
        ek = torch.zeros_like(cikti)
        ek[..., self._idx] = duzeltme
        return cikti + ek
