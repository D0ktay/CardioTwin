"""
State/Action Representation and Normalization (Phase 2)
=================================================

Converts the raw CircAdapt data produced by
scripts/generate_dynamics_dataset.py (pressure/volume curves + patient
covariates) into the fixed-size, normalized vectors that the JEPA model
(see model.py) expects.

State vector = [resampled LV (left ventricle -- the main chamber of the
heart that pumps blood to the body) pressure curve (100 points)] +
[resampled LV volume curve (100 points)] +
[patient covariates (11 continuous + 3 categorical one-hot = 14)] = 214 dimensions.

Action vector (a single drug in the MVP -- esmolol) = [normalized dose] = 1 dimension.
"""

import json
from dataclasses import dataclass, field

import numpy as np

TRAJECTORY_N_POINTS = 100

CONTINUOUS_PATIENT_FIELDS = [
    "age", "weight_kg", "height_cm",
    "baseline_hr", "baseline_sbp", "baseline_dbp", "baseline_spo2",
    "renal_function", "hepatic_function", "potassium_mEqL", "calcium_mgdL",
]
COMORBIDITY_CATEGORIES = ["none", "heart_failure", "hypertension"]

PATIENT_COVARIATE_DIM = len(CONTINUOUS_PATIENT_FIELDS) + len(COMORBIDITY_CATEGORIES)  # 14
STATE_DIM = 2 * TRAJECTORY_N_POINTS + PATIENT_COVARIATE_DIM  # 214
# state_dim of the transient (over-time, beat-by-beat) pipeline -- see the
# current_hr parameter of build_state_vector(). STATE_DIM itself does not
# change (the single-step MVP stays backward compatible); this is only the
# size of the vector produced when current_hr is given.
TRANSIENT_STATE_DIM = STATE_DIM + 1  # 215
ACTION_DIM = 1

# The interpretable physiological numbers that the decoder (see
# train_decoder.py) converts back from the embedding -- EF (ejection
# fraction), CO (cardiac output), HR (heart rate), EDV/ESV
# (end-diastolic/end-systolic volume). See worldmodel/clinical_metrics.py.
SCALAR_TARGET_FIELDS = ["ef", "co", "hr", "edv", "esv"]


def comorbidity_one_hot(comorbidity: str) -> np.ndarray:
    vec = np.zeros(len(COMORBIDITY_CATEGORIES), dtype=np.float32)
    idx = COMORBIDITY_CATEGORIES.index(comorbidity if comorbidity in COMORBIDITY_CATEGORIES else "none")
    vec[idx] = 1.0
    return vec


def build_patient_covariate_vector(row: dict) -> np.ndarray:
    """row: the fields of a record read from dataset.npz (dict-like, e.g. a
    pandas Series or a dict indexed from the npz columns)."""
    continuous = np.array([float(row[f]) for f in CONTINUOUS_PATIENT_FIELDS], dtype=np.float32)
    return np.concatenate([continuous, comorbidity_one_hot(row["comorbidity"])])


def build_state_vector(traj_p: np.ndarray, traj_v: np.ndarray, patient_covariates: np.ndarray,
                        current_hr: float | None = None) -> np.ndarray:
    """
    current_hr: the current (FRAME-SPECIFIC) heart rate, used only by the
    transient (over-time) pipeline -- different from the static
    `baseline_hr` covariate. Because `resample_trajectory()` normalizes the
    time axis to a fraction of its own cycle, the absolute magnitude of the
    cycle duration (and hence of the heart rate) is lost from the shape of
    the curve -- that was not a problem in the single-step MVP (heart rate
    was constant and was given to the decoder as a separate target), but in
    the transient case the heart rate changes in every frame.

    `None` (default, the behaviour of the single-step `DynamicsDataset`):
    produces a vector of size STATE_DIM (214); behaviour does not change at
    All. If a numeric value is given (`TransientDynamicsDataset`): produces
    a vector of size TRANSIENT_STATE_DIM (215).
    """
    parts = [
        np.asarray(traj_p, dtype=np.float32),
        np.asarray(traj_v, dtype=np.float32),
        np.asarray(patient_covariates, dtype=np.float32),
    ]
    if current_hr is not None:
        parts.append(np.array([current_hr], dtype=np.float32))
    return np.concatenate(parts)


@dataclass
class NormStats:
    """
    z-score (mean/std) normalization parameters computed from the statistics
    of the training set (the train split only -- so that nothing leaks into
    val/test). Separately for every dimension of the state/action vector.

    Why it is needed: trajectory values (mmHg, mL) and patient covariates
    (age, kg, mEq/L) are on completely different scales -- if they are fed
    to the neural network without normalization, the large-scale dimensions
    (e.g. volume in mL) dominate training.
    """
    state_mean: list = field(default_factory=list)
    state_std: list = field(default_factory=list)
    action_mean: list = field(default_factory=list)
    action_std: list = field(default_factory=list)
    scalar_target_mean: dict = field(default_factory=dict)
    scalar_target_std: dict = field(default_factory=dict)

    @staticmethod
    def compute(state_matrix: np.ndarray, action_matrix: np.ndarray,
                scalar_targets: dict) -> "NormStats":
        # The one-hot comorbidity dimensions (the last 3 dimensions) are
        # already 0/1 -- because std may be 0 (if a category was never
        # seen), it is floored at 1e-6, otherwise a division by 0 occurs.
        state_std = state_matrix.std(axis=0)
        state_std = np.where(state_std < 1e-6, 1.0, state_std)
        action_std = action_matrix.std(axis=0)
        action_std = np.where(action_std < 1e-6, 1.0, action_std)

        scalar_mean, scalar_std = {}, {}
        for name, values in scalar_targets.items():
            std = float(values.std())
            scalar_mean[name] = float(values.mean())
            scalar_std[name] = std if std > 1e-6 else 1.0

        return NormStats(
            state_mean=state_matrix.mean(axis=0).tolist(),
            state_std=state_std.tolist(),
            action_mean=action_matrix.mean(axis=0).tolist(),
            action_std=action_std.tolist(),
            scalar_target_mean=scalar_mean,
            scalar_target_std=scalar_std,
        )

    def normalize_state(self, state: np.ndarray) -> np.ndarray:
        return (state - np.asarray(self.state_mean)) / np.asarray(self.state_std)

    def normalize_action(self, action: np.ndarray) -> np.ndarray:
        return (action - np.asarray(self.action_mean)) / np.asarray(self.action_std)

    def normalize_scalar(self, name: str, value):
        return (value - self.scalar_target_mean[name]) / self.scalar_target_std[name]

    def denormalize_scalar(self, name: str, value):
        return value * self.scalar_target_std[name] + self.scalar_target_mean[name]

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.__dict__, f, indent=2)

    @staticmethod
    def load(path: str) -> "NormStats":
        with open(path, "r", encoding="utf-8") as f:
            return NormStats(**json.load(f))
