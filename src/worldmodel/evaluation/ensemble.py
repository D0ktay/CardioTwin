"""
Deep Ensemble and Out-of-Distribution (OOD) Indicator (phase 1.5)
===========================================================

Trains the same architecture with different random initializations (seeds)
and runs all of them together at prediction time. How much the models
Disagree with each other is a cheap indicator, well established in the
literature, of how confident the model is on that input ("deep ensemble").

Why it is needed: The application currently has a single out-of-distribution
warning, and it is triggered only if the **plasma concentration** leaves
the training range (`streamlit_app.py::JEPA_TRAIN_CONC_MIN/MAX`). That is a
single, known axis. But the model may also be unsure for other reasons: an
unusual patient profile, an uncommon comorbidity-electrolyte combination,
or uncertainty accumulating in the late steps of the rollout. Ensemble
disagreement gathers all of these axes into a single number and does not
require knowing in advance which axis will cause trouble.

It does not replace the existing red warning, it is added alongside it: the
concentration check is an exact, explainable rule, whereas ensemble
disagreement is a statistical signal. The two catch different things.

Calibration: the threshold is not made up -- with
`calibrate_disagreement_threshold()` it is set as a percentile (default
95%) of the disagreement distribution on IN-distribution data. That is, it
means "more disagreement than is seen in 95% of in-distribution cases".
"""

from dataclasses import dataclass

import numpy as np

# Which percentile of the in-distribution disagreement counts as the threshold.
DEFAULT_CALIBRATION_PERCENTILE = 95.0

# Recommended minimum number of models for the ensemble. 5 is the number
# commonly used in the deep ensemble literature, with a good benefit/cost
# balance; 2-3 models estimate the disagreement very noisily.
RECOMMENDED_ENSEMBLE_SIZE = 5
MINIMUM_ENSEMBLE_SIZE = 2


@dataclass
class EnsemblePrediction:
    """Ensemble output for one frame."""
    mean: dict           # {field: mean prediction}
    std: dict            # {field: standard deviation across models}
    disagreement: float  # normalized total disagreement (a single number)


def ensemble_statistics(per_model_predictions: list, normalizers: dict = None):
    """
    Computes the mean, the standard deviation and a single-number
    disagreement score from the predictions the models produce for the same
    frame.

    per_model_predictions: [{field: value}, ...] -- one dict per model
    normalizers: {field: scale} -- to make the disagreement independent of
        units. If not given, the fields' own means are used.
        Necessary because the units of the fields differ greatly: cardiac
        output is ~5 L/min while left ventricular volume is ~130 mL; summing
        the raw standard deviations would let the volume dominate the score.

    Returns: EnsemblePrediction
    """
    if len(per_model_predictions) < MINIMUM_ENSEMBLE_SIZE:
        raise ValueError(f"an ensemble needs at least {MINIMUM_ENSEMBLE_SIZE} models, "
                         f"{len(per_model_predictions)} given")

    fields = list(per_model_predictions[0].keys())
    mean, std, rel = {}, {}, []
    for f in fields:
        vals = np.array([p[f] for p in per_model_predictions], dtype=float)
        m = float(np.mean(vals))
        s = float(np.std(vals))
        mean[f] = m
        std[f] = s
        # unit-independent (relative) disagreement
        scale = (normalizers or {}).get(f)
        if scale is None or not np.isfinite(scale) or abs(scale) < 1e-12:
            scale = max(abs(m), 1e-9)
        rel.append(s / abs(scale))

    return EnsemblePrediction(mean=mean, std=std,
                               disagreement=float(np.mean(rel)))


def calibrate_disagreement_threshold(in_distribution_disagreements,
                                      percentile: float = DEFAULT_CALIBRATION_PERCENTILE) -> float:
    """
    Determines the threshold from the disagreement distribution of the
    IN-DISTRIBUTION data.

    The threshold is not made up: the `percentile` percentile of the
    disagreement observed on in-distribution cases is taken. Default 95% ->
    5% of in-distribution cases raise a false alarm (the accepted
    false-positive rate).
    """
    d = np.asarray(in_distribution_disagreements, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return float("nan")
    return float(np.percentile(d, percentile))


def disagreement_level(disagreement: float, threshold: float) -> str:
    """
    Splits the disagreement into three levels -- for choosing a colour in
    the UI. (The returned values are lookup keys and are kept as they are.)

    "normal"  : below the threshold
    "yuksek" (high)  : 1-2 times the threshold  -> orange warning
    "cok_yuksek" (very high): more than 2 times the threshold -> orange + emphasized
    "bilinmiyor" (unknown): could not be computed
    """
    if not np.isfinite(disagreement) or not np.isfinite(threshold) or threshold <= 0:
        return "bilinmiyor"
    oran = disagreement / threshold
    if oran <= 1.0:
        return "normal"
    if oran <= 2.0:
        return "yuksek"
    return "cok_yuksek"


def format_disagreement_message(disagreement: float, threshold: float) -> str:
    """A single, actionable sentence to show in the UI."""
    seviye = disagreement_level(disagreement, threshold)
    if seviye == "bilinmiyor":
        return "The ensemble disagreement could not be computed."
    oran = disagreement / threshold
    if seviye == "normal":
        return (f"The models agree with each other (disagreement {disagreement:.3f}, "
                f"threshold {threshold:.3f}). This input resembles what was seen in training.")
    nitel = "markedly " if seviye == "cok_yuksek" else ""
    return (f"**The models {nitel}disagree** (disagreement {disagreement:.3f}, "
            f"{oran:.1f} times the threshold). Different training runs of the same architecture "
            f"give different results on this input -- treat the prediction with caution.")
