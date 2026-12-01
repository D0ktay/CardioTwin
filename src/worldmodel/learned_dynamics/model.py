"""
JEPA Architecture (Phase 3)
========================

Three parts:

  Encoder    -- compresses the state vector (see state_repr.STATE_DIM) into a
                low-dimensional "embedding" (an abstract representation).
                Trained with gradients.
  Predictor  -- takes [embedding, action] and predicts a difference
                (delta/residual) -- not the "next embedding" but "HOW much
                the embedding will change". The actual next embedding is
                computed as `embedding + delta` by the helper function
                `predict_next_embedding()` (see that function's docstring --
                the rationale for this design decision: on a weak/noisy
                signal, direct-prediction models tend to "regress to the
                mean"; delta prediction structurally prevents this problem).
  TargetEncoder -- the same architecture as the Encoder, but its weights are
                updated not by backprop but with the moving average (EMA --
                exponential moving average) of the online Encoder's weights,
                and no gradient flows into this branch (stop-gradient). This
                is the very mechanism that makes JEPA a JEPA: if the network
                producing the target were also trained freely, the model
                would map every state to the same constant embedding and
                zero the loss ("collapse") but learn nothing. EMA +
                stop-gradient blocks this shortcut.

  DecoderHead -- (trained separately by train_decoder.py in Phase 4)
                converts the embedding back into human-readable
                physiological numbers (EF, CO, HR, EDV, ESV).
"""

import numpy as np
import torch
import torch.nn as nn

from worldmodel.learned_dynamics.state_repr import (
    STATE_DIM, ACTION_DIM, SCALAR_TARGET_FIELDS, PATIENT_COVARIATE_DIM, TRAJECTORY_N_POINTS,
)

DEFAULT_EMBEDDING_DIM = 64
DEFAULT_HIDDEN_DIM = 128
DEFAULT_PATIENT_HIDDEN_DIM = 32


def _mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, out_dim),
    )


class Encoder(nn.Module):
    def __init__(self, state_dim: int = STATE_DIM, hidden_dim: int = DEFAULT_HIDDEN_DIM,
                 embedding_dim: int = DEFAULT_EMBEDDING_DIM):
        super().__init__()
        self.net = _mlp(state_dim, hidden_dim, embedding_dim)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class DualStreamEncoder(nn.Module):
    """
    v4 (2026-09-03) -- an alternative to the SINGLE-MLP architecture of
    `Encoder` that splits the state vector into two separate streams and
    processes them separately:

      1) "patient stream" -- patient covariates that are constant throughout
         the trajectory, such as age/weight/height/baseline values
         (`covariate_dim`, the 14 dimensions produced by
         `state_repr.build_patient_covariate_vector()`).
      2) "dynamics stream" (trajectory/dynamics stream) -- the LV (left
         ventricle -- the main chamber of the heart that pumps blood to the
         body) pressure+volume curves (`2*TRAJECTORY_N_POINTS` dimensions)
         and, if present, the heart rate of that frame (`current_hr` -- the
         +1 dimension added in the transient pipeline) -- i.e. the part that
         Changes from frame to frame under the effect of the drug.

    The two streams pass through separate small MLPs and produce separate
    embeddings of size `embedding_dim`, which are then merged into the final
    `embedding_dim` with a single linear layer (`fusion`).

    Why: the single MLP of `Encoder` mixes the 14-dimensional (patient)
    input with the 200+-dimensional (curve) input in the same first layer --
    the low-dimensional patient signal can get lost in the noise of the
    high-dimensional curve signal. Two separate branches let each learn at
    its own scale/speed (`patient_hidden_dim` is deliberately small -- a
    14-dimensional input does not need a large hidden layer).

    The input interface is deliberately the same as `Encoder`:
    `forward(state)` takes a single flat tensor -- the same vector produced
    by `state_repr.build_state_vector()`, in the order
    `[traj_p, traj_v, patient_covariates, current_hr?]` -- and splits it
    internally at fixed offsets (see `_split()`). Thanks to this the Dataset
    classes (`DynamicsDataset`, `TransientDynamicsDataset`) can be used
    Unchanged, simply by replacing the `Encoder(...)` call with
    `DualStreamEncoder(...)` -- all downstream classes such as
    `Predictor`/`GoalConditionedPredictor`/`StateAlphaGoalPredictor`/
    `RecurrentGoalPredictor`/`DecoderHead` operate only on `embedding_dim`
    (they never touch state_dim), so they keep being used without changing
    even A single line.
    """

    def __init__(self, state_dim: int = STATE_DIM, covariate_dim: int = PATIENT_COVARIATE_DIM,
                 hidden_dim: int = DEFAULT_HIDDEN_DIM, patient_hidden_dim: int = DEFAULT_PATIENT_HIDDEN_DIM,
                 embedding_dim: int = DEFAULT_EMBEDDING_DIM):
        super().__init__()
        traj_block = 2 * TRAJECTORY_N_POINTS  # traj_p + traj_v -- always comes before the covariates
        if covariate_dim < 0 or traj_block + covariate_dim > state_dim:
            raise ValueError(
                f"covariate_dim={covariate_dim} is inconsistent with state_dim={state_dim} -- "
                f"build_state_vector() assumes the order [traj_p+traj_v ({traj_block}), covariates, current_hr?], "
                f"i.e. traj_block+covariate_dim <= state_dim must hold."
            )
        self.state_dim = state_dim
        self.covariate_dim = covariate_dim
        self._traj_block = traj_block
        # current_hr (if present) comes after the trajectory block and also
        # After the covariates (see build_state_vector) -- we include it in
        # the dynamics stream because, like the heart rate it is, it changes
        # From frame to frame.
        trajectory_dim = state_dim - covariate_dim
        self.trajectory_encoder = _mlp(trajectory_dim, hidden_dim, embedding_dim)
        self.patient_encoder = _mlp(covariate_dim, patient_hidden_dim, embedding_dim)
        self.fusion = nn.Linear(2 * embedding_dim, embedding_dim)

    def _split(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        covariate_part = state[..., self._traj_block:self._traj_block + self.covariate_dim]
        trajectory_part = torch.cat(
            [state[..., :self._traj_block], state[..., self._traj_block + self.covariate_dim:]], dim=-1,
        )
        return trajectory_part, covariate_part

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        trajectory_part, covariate_part = self._split(state)
        trajectory_embedding = self.trajectory_encoder(trajectory_part)
        patient_embedding = self.patient_encoder(covariate_part)
        return self.fusion(torch.cat([trajectory_embedding, patient_embedding], dim=-1))


class Predictor(nn.Module):
    """The output of forward() is a delta (not the next embedding) --
    see predict_next_embedding()."""

    def __init__(self, embedding_dim: int = DEFAULT_EMBEDDING_DIM, action_dim: int = ACTION_DIM,
                 hidden_dim: int = DEFAULT_HIDDEN_DIM):
        super().__init__()
        self.net = _mlp(embedding_dim + action_dim, hidden_dim, embedding_dim)

    def forward(self, embedding: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([embedding, action], dim=-1))


def predict_next_embedding(predictor: Predictor, embedding: torch.Tensor,
                            action: torch.Tensor) -> torch.Tensor:
    """
    Single source of truth: every calling code (train_jepa.py, evaluate.py,
    rollout_evaluate.py) obtains here, in one place, the fact that
    `Predictor.forward()` returns a delta (difference) and that the actual
    "next embedding" is `embedding + delta` -- otherwise, if the residual
    were added in one file and forgotten in another (inconsistent
    interpretation), training and inference would misunderstand each other.
    This function removes that risk structurally.

    Why delta (instead of predicting the "next embedding" directly): when
    the action is weak/has a small effect (e.g. when the drug concentration
    is low), a "direct prediction" model minimizing the MSE loss converges,
    as its safest option, to the mean next-embedding of the training set --
    it is pulled to a constant point independent of the patient (the
    observed "collapse" symptom). With delta prediction the safest/easiest
    solution in the same situation is delta≈0 -- i.e. "the state did not
    change" -- which coincides with the physically correct behaviour (weak
    action = small change) and structurally prevents the model from being
    flung to an arbitrary mean.
    """
    return embedding + predictor(embedding, action)


class GoalConditionedPredictor(nn.Module):
    """
    Experiment (2026-08-01): an alternative to the free-form `Predictor`
    ("add a delta", unbounded) that uses the physical structure of the system
    -- the user suggested it in chat: "the vector we have, together with the
    action, is trying to reach a goal STATE". This is the embedding-space
    counterpart of what `transient_integration.py::compute_absolute_targets()`
    Already does on the CircAdapt side (at every step computing the absolute
    target "WHERE does the heart settle at this concentration" and letting
    the heart relax towards it -- with no memory of the previous step).

    embedding_{t+1} = (1 - alpha) * embedding_t + alpha * goal_embedding_t
    goal_embedding_t = embedding_baseline + goal_net(action_t)

    embedding_baseline: the real, pre-drug (frame_idx=0) embedding of that
        trajectory -- a KNOWN/FIXED anchor to which the system must return
        as action->0 (in training from the `baseline_state` field of
        TransientDynamicsDataset, in rollout from frame 0's own embedding --
        Neither is a model prediction, both are real data).
    goal_net: a small MLP that learns, from the action only, the difference
        (relative to baseline) "where does the system settle at this drug
        level".
    alpha: a single learned scalar shared across all steps/patients
        (squashed into (0,1) with a sigmoid) -- the ratio "how much of the
        way towards the goal is covered on average in 2.5 minutes".

    Why it is structurally more stable: embedding_{t+1} is a point on the
    Line segment between embedding_t and goal_embedding_t (their weighted
    average) -- it cannot grow by compounding over 16 steps like the
    unbounded additive delta of the old `Predictor` (see the blow-up of the
    trend-feature experiment, measured earlier the same day).
    """

    def __init__(self, embedding_dim: int = DEFAULT_EMBEDDING_DIM, action_dim: int = ACTION_DIM,
                 hidden_dim: int = DEFAULT_HIDDEN_DIM, fixed_alpha: float | None = None):
        """
        fixed_alpha: experiment 2 fix -- in the first attempt (2026-08-01,
        seed0) alpha was learnable (`nn.Parameter`) and the training loss
        exploded from 88 thousand to 566 trillion in 200 epochs
        (embedding_std from 1250 to 252 million) -- probable cause: a scale
        Degeneracy in which, as alpha shrinks, goal_net can grow its output
        scale without bound to compensate (the variance penalty imposes
        Only a lower bound, there is no upper bound). If `fixed_alpha` is
        given, alpha is no longer learned -- this degree of freedom
        disappears entirely. If `None` (default) the old learnable behaviour
        is kept (for comparison).
        """
        super().__init__()
        self.goal_net = _mlp(action_dim, hidden_dim, embedding_dim)
        self.fixed_alpha = fixed_alpha
        if fixed_alpha is None:
            self.alpha_logit = nn.Parameter(torch.zeros(1))  # sigmoid(0)=0.5 initial value

    def _alpha(self) -> torch.Tensor:
        if self.fixed_alpha is not None:
            return torch.tensor(self.fixed_alpha)
        return torch.sigmoid(self.alpha_logit)

    def forward(self, embedding: torch.Tensor, embedding_baseline: torch.Tensor,
                action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        goal_embedding = embedding_baseline + self.goal_net(action)
        alpha = self._alpha()
        next_embedding = (1 - alpha) * embedding + alpha * goal_embedding
        return next_embedding, goal_embedding


class StateAlphaGoalPredictor(nn.Module):
    """
    C0 (30 August 2026) -- a strict generalization of
    `GoalConditionedPredictor`: the relaxation rate alpha is no longer A
    Fixed scalar, it depends on the current state and action.

        alpha_t          = sigmoid(alpha_net([embedding_t, action_t]))
        goal_embedding_t = embedding_baseline + goal_net(action_t)
        embedding_{t+1}  = (1 - alpha_t) * embedding_t + alpha_t * goal_embedding_t

    Why (measured, on this data):
      * A fixed alpha imposes a time constant locked to the frame interval:
        tau = -dt / ln(1 - alpha). When the frame interval went from 150 s
        to 10 s, the time constant of alpha=0.7 dropped from 125 s to 8.3 s
        and became unable to represent the 40 s effect-compartment delay put
        into the data. Measured result: val_loss 3.3-5.9e6 with alpha=0.7
        (untrainable), 0.0017-0.0022 with alpha=0.221.
      * So a correct value of alpha exists and matters; but a single global
        scalar cannot carry a relaxation rate that varies from patient to
        patient and over time. The effect-compartment delay itself is
        exactly such a relaxation.

    Stability: because the convex sum (1-alpha) + alpha = 1 is preserved,
    embedding_{t+1} is still on the line segment between embedding_t and
    goal_embedding_t -- there is no risk of the free-form delta's
    compounding growth over 16 steps.

    Known risk: a learnable alpha previously led to scale degeneracy (as
    alpha shrank, goal_net grew its output without bound; the loss went
    from 88 thousand to 566 trillion). There are two safeguards here: (1)
    the alpha_net bias is initialized at the physically correct value
    (`alpha_init`), (2) a covariance term and a low learning rate are used
    in training. Divergence must still be monitored.

    Parameter cost: 1,073 parameters with alpha_hidden=16 (1% of the
    current total of 102,917).
    """

    def __init__(self, embedding_dim: int = DEFAULT_EMBEDDING_DIM, action_dim: int = ACTION_DIM,
                 hidden_dim: int = DEFAULT_HIDDEN_DIM, alpha_hidden: int = 16,
                 alpha_init: float = 0.221):
        """
        alpha_init: initial relaxation rate. The default 0.221 is the value
            Computed with `1 - exp(-dt/tau)` for `dt=10 s` and `tau=40 s`
            (not made up); it must be recomputed for data that uses a
            different frame interval.
        """
        super().__init__()
        self.goal_net = _mlp(action_dim, hidden_dim, embedding_dim)
        self.alpha_net = nn.Sequential(
            nn.Linear(embedding_dim + action_dim, alpha_hidden),
            nn.ReLU(),
            nn.Linear(alpha_hidden, 1),
        )
        # Set the bias of the last layer so that sigmoid(bias) = alpha_init;
        # zero the weights so that at the start the model mimics the fixed
        # alpha behaviour exactly (a clean starting point for the ablation).
        with torch.no_grad():
            self.alpha_net[-1].weight.zero_()
            a0 = min(max(float(alpha_init), 1e-6), 1 - 1e-6)
            self.alpha_net[-1].bias.fill_(float(np.log(a0 / (1 - a0))))
        self.alpha_init = alpha_init

    def forward(self, embedding: torch.Tensor, embedding_baseline: torch.Tensor,
                action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        goal_embedding = embedding_baseline + self.goal_net(action)
        alpha = torch.sigmoid(self.alpha_net(torch.cat([embedding, action], dim=-1)))
        next_embedding = (1 - alpha) * embedding + alpha * goal_embedding
        return next_embedding, goal_embedding

    @torch.no_grad()
    def alpha_of(self, embedding: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """For diagnostics: the learned alpha value at the given state/action."""
        return torch.sigmoid(self.alpha_net(torch.cat([embedding, action], dim=-1)))


class RecurrentGoalPredictor(nn.Module):
    """
    B' (30 August 2026) -- a real recurrent state that is DECOUPLED from the
    Observation.

    Why it is needed (measured, 4 conditions x 3 seeds): the fixed point of
    the existing goal-conditioned architecture is
    `emb_baseline + goal_net(a_t)` -- i.e. a function of the current action
    Only. By definition this is memoryless. Three separate interventions
    were tried and none could rescue it, because none changed this form:
      * pulling alpha to the correct value (0.7 -> 0.221)  : EF 209% -> 191%
      * learning alpha as a function of state (C0)         : rejected, 203%
      * multi-step latent target (C, K=8)                  : 202%, does not pass the threshold
    All stayed within the same family: C0 changed the relaxation rate and C
    the target; the form stayed the same.

    This class makes the goal itself depend on the past:

        h_{t+1}  = minGRU(h_t, [emb_t, a_t])
        goal_t   = emb_baseline + goal_net([a_t, h_t])
        alpha_t  = sigmoid(alpha_net([emb_t, a_t, h_t]))
        emb_{t+1}= (1 - alpha_t) * emb_t + alpha_t * goal_t

    Because the fixed point now depends on h, the system can really carry
    the past; because the convex combination is preserved there is no risk
    of unbounded growth (the known failure of the free-form delta).

    minGRU (Feng, Tung, Ahmed, Bengio, Hajimirsadeghi, "Were RNNs All We
    Needed?", arXiv:2410.01201): the minimal form of the classic GRU with
    the PREVIOUS-STATE dependence removed from its gates --
        z_t = sigmoid(W_z x_t),  h~_t = W_h x_t
        h_t = (1 - z_t) * h_{t-1} + z_t * h~_t
    Because the gates look only at x_t, there are far fewer parameters and
    training is more stable; for the scale of this project (103K
    parameters, CPU) the complexity brought by a full RSSM (stochastic state
    + KL balancing + posterior/prior) would be disproportionate.

    Important: this class is meaningful only when trained with
    `rollout_k > 1`. In single-step training h starts from zero for every
    pair, so it has no past to carry and the class would effectively
    collapse to fixed alpha.
    """

    def __init__(self, embedding_dim: int = DEFAULT_EMBEDDING_DIM, action_dim: int = ACTION_DIM,
                 hidden_dim: int = DEFAULT_HIDDEN_DIM, state_dim: int = 32,
                 alpha_hidden: int = 16, alpha_init: float = 0.221):
        super().__init__()
        self.state_dim = state_dim
        girdi = embedding_dim + action_dim
        # minGRU: the gate and the candidate look only at the input (not at the previous state)
        self.gate = nn.Linear(girdi, state_dim)
        self.cand = nn.Linear(girdi, state_dim)
        self.goal_net = _mlp(action_dim + state_dim, hidden_dim, embedding_dim)
        self.alpha_net = nn.Sequential(
            nn.Linear(embedding_dim + action_dim + state_dim, alpha_hidden),
            nn.ReLU(),
            nn.Linear(alpha_hidden, 1),
        )
        with torch.no_grad():
            self.alpha_net[-1].weight.zero_()
            a0 = min(max(float(alpha_init), 1e-6), 1 - 1e-6)
            self.alpha_net[-1].bias.fill_(float(np.log(a0 / (1 - a0))))
        self.alpha_init = alpha_init

    def initial_hidden(self, batch_size: int, device=None) -> torch.Tensor:
        """In the pre-drug state there is no past to carry -- zero."""
        return torch.zeros(batch_size, self.state_dim,
                           device=device if device is not None else torch.device("cpu"))

    def forward(self, embedding: torch.Tensor, embedding_baseline: torch.Tensor,
                action: torch.Tensor, hidden: torch.Tensor | None = None):
        """Returns: (next_embedding, goal_embedding, next_hidden)."""
        if hidden is None:
            hidden = self.initial_hidden(embedding.shape[0], embedding.device)
        x = torch.cat([embedding, action], dim=-1)
        z = torch.sigmoid(self.gate(x))
        h_yeni = (1 - z) * hidden + z * self.cand(x)

        goal_embedding = embedding_baseline + self.goal_net(torch.cat([action, hidden], dim=-1))
        alpha = torch.sigmoid(self.alpha_net(torch.cat([embedding, action, hidden], dim=-1)))
        next_embedding = (1 - alpha) * embedding + alpha * goal_embedding
        return next_embedding, goal_embedding, h_yeni


class DecoderHead(nn.Module):
    """embedding -> [EF, CO, HR, EDV, ESV] (normalized; the order is exactly
    the same as SCALAR_TARGET_FIELDS -- see train_decoder.py)."""

    def __init__(self, embedding_dim: int = DEFAULT_EMBEDDING_DIM, hidden_dim: int = DEFAULT_HIDDEN_DIM):
        super().__init__()
        self.net = _mlp(embedding_dim, hidden_dim, len(SCALAR_TARGET_FIELDS))

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        return self.net(embedding)


@torch.no_grad()
def update_target_encoder(target_encoder: Encoder, online_encoder: Encoder, momentum: float) -> None:
    """
    target_weight <- momentum * target_weight + (1 - momentum) * online_weight

    momentum is typically close to 1 (e.g. 0.99) -- the target encoder
    follows the online encoder slowly; this slowness is a second safeguard
    against collapse (the target does not change at the same time as what
    is being predicted).
    """
    for target_param, online_param in zip(target_encoder.parameters(), online_encoder.parameters()):
        target_param.data.mul_(momentum).add_(online_param.data, alpha=1 - momentum)


def get_device() -> torch.device:
    """Uses the GPU if there is one, otherwise keeps running on the CPU --
    a GPU is not required anywhere (see the plan Context: the hardware is a
    desktop, GPU status uncertain)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
