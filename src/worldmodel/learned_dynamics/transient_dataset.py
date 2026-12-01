"""
PyTorch Dataset -- Over-Time (Transient) Trajectories (Phase 4)
===================================================================

Reads the `data/transient_dataset/dataset.npz` produced by
`scripts/generate_transient_dataset.py` (ROW=frame) and flattens the
Consecutive frame pairs of each trajectory into
`(state_t, action_t, next_state_t)` triples.

It provides the same external interface as `DynamicsDataset` (the
single-step MVP, `dataset.py`) (the `__getitem__` dict keys, the
`.norm_stats` attribute) -- thanks to this, `train_jepa.py`/
`train_decoder.py` can use this class too without any change, simply via
the `dataset_cls=TransientDynamicsDataset` parameter.
"""

import numpy as np
import torch
from torch.utils.data import Dataset

from worldmodel.learned_dynamics.state_repr import (
    build_patient_covariate_vector, build_state_vector, NormStats, PATIENT_COVARIATE_DIM,
)

_PATIENT_FIELD_NAMES = [
    "age", "weight_kg", "height_cm", "baseline_hr", "baseline_sbp", "baseline_dbp",
    "baseline_spo2", "renal_function", "hepatic_function", "potassium_mEqL", "calcium_mgdL",
]


class TransientDynamicsDataset(Dataset):
    def __init__(self, npz_path: str, split: str, norm_stats: NormStats | None = None,
                 rollout_k: int = 1):
        """
        rollout_k: for C (multi-step latent target), also prepares the
            actions and the target states of the K steps that follow each
            pair. Default 1 -- in that case the extra fields are still
            produced but are single-step, and the existing training path
            does not use them at all, so the behaviour is preserved exactly.

            Why it is needed (measured, 30 August 2026): a model trained
            with a single-step target stays below persistence in a 240-step
            rollout (EF 209%, EDV 395%). The source of the error is not
            memory but accumulation: the rising/falling limb ratio is 1.1x,
            i.e. the model does not use memory at all, it just drifts step
            by step. No pressure of the form "be right K steps later too"
            was ever applied to the latent.

            Precedent: V-JEPA 2-AC (Assran, Bardes et al., arXiv:2506.09985)
            trains its action-conditioned world model using a single-step
            teacher-forcing loss together with a multi-step rollout loss;
            the stated rationale is explicitly "to reduce the accumulation
            of error over time".
        """
        data = np.load(npz_path, allow_pickle=True)
        # NpzFile is lazy/zip-backed -- data[key] re-reads and unpickles the
        # whole array on every call. We materialize the fields we need once
        # (No data[...] access inside the loop) -- on the 26K-row data,
        # setup takes ~55 min without this fix and ~1 min with it.
        needed_fields = _PATIENT_FIELD_NAMES + [
            "comorbidity", "traj_p", "traj_v", "current_hr", "ef", "co", "edv", "esv",
            "conc_mg_L", "trajectory_id", "frame_idx", "split",
        ]
        arrays = {f: data[f] for f in needed_fields}

        mask = arrays["split"] == split
        if not mask.any():
            raise ValueError(f"no samples in the '{split}' split -- {npz_path}")

        row_indices = np.where(mask)[0]
        n = len(row_indices)

        patient_covariates = np.zeros((n, PATIENT_COVARIATE_DIM), dtype=np.float32)
        for local_i, row_idx in enumerate(row_indices):
            row = {f: arrays[f][row_idx] for f in _PATIENT_FIELD_NAMES}
            row["comorbidity"] = str(arrays["comorbidity"][row_idx])
            patient_covariates[local_i] = build_patient_covariate_vector(row)

        states = np.stack([
            build_state_vector(arrays["traj_p"][row_idx], arrays["traj_v"][row_idx],
                                patient_covariates[local_i], current_hr=float(arrays["current_hr"][row_idx]))
            for local_i, row_idx in enumerate(row_indices)
        ])
        scalars = {
            "ef": arrays["ef"][row_indices], "co": arrays["co"][row_indices],
            "hr": arrays["current_hr"][row_indices],
            "edv": arrays["edv"][row_indices], "esv": arrays["esv"][row_indices],
        }
        actions_raw = arrays["conc_mg_L"][row_indices]
        trajectory_ids = arrays["trajectory_id"][row_indices]
        frame_idxs = arrays["frame_idx"][row_indices]

        # --- Group by trajectory, sort within each group by frame_idx, then
        # extract the consecutive frame pairs (i, i+1). Truncated
        # trajectories automatically produce fewer pairs -- no fixed length
        # is assumed.
        pair_state_idx, pair_next_idx, pair_baseline_idx = [], [], []
        future_next_idx, future_mask = [], []          # C: multi-step targets
        self.rollout_k = int(max(1, rollout_k))
        order = np.lexsort((frame_idxs, trajectory_ids))  # first trajectory_id, then frame_idx
        sorted_traj_ids = trajectory_ids[order]
        boundaries = np.where(np.diff(sorted_traj_ids) != 0)[0] + 1
        groups = np.split(order, boundaries)
        for group in groups:
            # group is already sorted by frame_idx (lexsort guarantee) --
            # group[0] is always the frame_idx=0 (pre-drug baseline) frame of
            # that trajectory (run_transient_trajectory always appends
            # frame_idx=0 first, see transient_integration.py).
            for j in range(len(group) - 1):
                pair_state_idx.append(group[j])
                pair_next_idx.append(group[j + 1])
                pair_baseline_idx.append(group[0])
                # --- C: targets of the next K steps. Those that run past
                # the end of the trajectory are pinned to the last valid
                # step and excluded from the loss by the mask (no made-up
                # target is produced).
                gelecek, maske = [], []
                for k in range(rollout_k):
                    ileri = j + 1 + k
                    if ileri < len(group):
                        gelecek.append(group[ileri])
                        maske.append(1.0)
                    else:
                        gelecek.append(group[-1])
                        maske.append(0.0)
                future_next_idx.append(gelecek)
                future_mask.append(maske)

        pair_state_idx = np.array(pair_state_idx, dtype=np.int64)
        pair_next_idx = np.array(pair_next_idx, dtype=np.int64)
        pair_baseline_idx = np.array(pair_baseline_idx, dtype=np.int64)
        if len(pair_state_idx) == 0:
            raise ValueError(f"no consecutive frame pairs could be produced in the '{split}' split (does every trajectory have a single frame?)")

        self.state = states[pair_state_idx]
        self.next_state = states[pair_next_idx]
        # For the "goal-state" experiment -- the real pre-drug baseline frame
        # of the trajectory that each pair belongs to (see model.py >
        # GoalConditionedPredictor). The old (delta-based) training path
        # does not use this field at all -- it is just an extra field and
        # does not break backward compatibility.
        self.baseline_state = states[pair_baseline_idx]
        # The action is the concentration of the target frame (of next_state)
        # -- this is the action that produces that transition (see
        # transient_integration.py: the conc_mg_L of frame_idx=i+1 was used
        # to move the model from frame_idx=i to i+1).
        self.action = actions_raw[pair_next_idx].reshape(-1, 1).astype(np.float32)

        # --- C: future action/target indices of shape (N, K)
        future_next_idx = np.array(future_next_idx, dtype=np.int64)
        self.future_mask = np.array(future_mask, dtype=np.float32)
        self._future_next_idx = future_next_idx
        self.future_action = actions_raw[future_next_idx][..., None].astype(np.float32)

        self.base_scalars = {k: v[pair_state_idx] for k, v in scalars.items()}
        self.drug_scalars = {k: v[pair_next_idx] for k, v in scalars.items()}
        # For the delta DECODER: the PRE-DRUG (frame 0) scalars of the
        # trajectory. Measured (30 August): the encoder+decoder preserve the
        # dynamics almost perfectly (correlation 0.91-0.98) but carry a
        # Constant per-patient offset. Training the decoder on the change
        # relative to baseline instead of the absolute value removes that
        # offset from the problem entirely.
        self.baseline_scalars = {k: v[pair_baseline_idx] for k, v in scalars.items()}

        if norm_stats is None:
            if split != "train":
                raise ValueError("norm_stats can be computed automatically only when split='train'")
            combined_scalars = {k: np.concatenate([self.base_scalars[k], self.drug_scalars[k]])
                                 for k in self.base_scalars}
            norm_stats = NormStats.compute(
                state_matrix=np.concatenate([self.state, self.next_state], axis=0),
                action_matrix=self.action,
                scalar_targets=combined_scalars,
            )
        self.norm_stats = norm_stats

        self.state_norm = norm_stats.normalize_state(self.state).astype(np.float32)
        self.next_state_norm = norm_stats.normalize_state(self.next_state).astype(np.float32)
        self.baseline_state_norm = norm_stats.normalize_state(self.baseline_state).astype(np.float32)
        self.action_norm = norm_stats.normalize_action(self.action).astype(np.float32)

        # C: future steps. The target states are not materialized --
        # (N, K, 215) float32 would take ~2 GB at K=8 and exhaust memory
        # with 6 parallel runs. Instead the normalized form of all rows is
        # stored once and indexed in __getitem__ (N_rows x 215, independent
        # of K).
        n, k = self._future_next_idx.shape
        self.future_action_norm = norm_stats.normalize_action(
            self.future_action.reshape(-1, 1)).astype(np.float32).reshape(n, k, 1)
        self._all_states_norm = norm_stats.normalize_state(states).astype(np.float32)

    @property
    def future_next_state_norm(self) -> np.ndarray:
        """(N, K, D) future targets -- for TESTING/DIAGNOSTICS; the training
        path does not use this, `__getitem__` indexes row by row."""
        return self._all_states_norm[self._future_next_idx]

    def __len__(self):
        return self.state.shape[0]

    def __getitem__(self, idx):
        return {
            "state": torch.from_numpy(self.state_norm[idx]),
            "action": torch.from_numpy(self.action_norm[idx]),
            "next_state": torch.from_numpy(self.next_state_norm[idx]),
            "baseline_state": torch.from_numpy(self.baseline_state_norm[idx]),
            "base_scalars": {k: float(v[idx]) for k, v in self.base_scalars.items()},
            "drug_scalars": {k: float(v[idx]) for k, v in self.drug_scalars.items()},
            "baseline_scalars": {k: float(v[idx]) for k, v in self.baseline_scalars.items()},
            # C: multi-step targets -- single-element when rollout_k=1, and
            # the existing training path does not use them.
            "future_action": torch.from_numpy(self.future_action_norm[idx]),
            # (K, D) -- gathered at indexing time, not stored in advance.
            "future_next_state": torch.from_numpy(self._all_states_norm[self._future_next_idx[idx]]),
            "future_mask": torch.from_numpy(self.future_mask[idx]),
        }
