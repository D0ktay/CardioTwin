"""
Drug Coverage Check — for which drug the model is reliable
================================================================

Safety gap found (29 August, measured): the JEPA model is trained only on
the pharmacodynamics of esmolol (a beta-blocker). The action vector
carries only `[plasma concentration]` — **the identity of the drug and its
pharmacological parameters are absent**. The model learns the
"concentration → effect" mapping with esmolol's EC50 (the concentration at
which half of the effect is reached); for another drug the same
concentration produces a completely different effect.

Result measured on real patients (new-physics data, 3 seeds, 6 patients):

    drug           EC50 ratio   PD mismatch      EF MAE    Heart rate MAE
    beta_bloker    1.0          0.000            0.214     0.432
    dobutamine     14.7x        0.547            0.739     3.187   (7.4x worse)
    digoxin        921x         0.552            1.826     6.038   (14x worse)

The error grows with the drug's pharmacological distance from the training
drug.

**Why this check is needed:** The existing warning in the application only
looks at the concentration range. After the dose range was widened, digoxin
moved inside the distribution in terms of concentration (z = −0.68) — so
that warning is no longer triggered. Dobutamine never triggered it in the
first place. Result: the user was getting heart rate predictions 7-14 times
worse **without seeing any warning**.

Criterion: not an arbitrary threshold; it is derived from the
pharmacodynamic model itself. `pd.emax_effect` computes the effect as
`c / (c + EC50)`. The model learned this with the EC50 of the training
drug; the LARGEST difference between it and the true curve of the target
drug is a direct measure of how wrong the model will be for that drug.

The real solution (not implemented): adding the drug's pharmacodynamic
parameters to the action vector — `[concentration, ec50, emax_hr, emax_sbp]`.
The model then learns the mapping conditioned on the drug's pharmacology.
This changes `ACTION_DIM` from 1 to 4 and invalidates all checkpoints.
"""

from dataclasses import dataclass

import numpy as np

# EC50 of the drug the model was trained on (configs/drugs_verified.yaml > esmolol).
# Data generation in `generate_transient_dataset.py` uses only this drug; if
# that changes, this must be updated too.
TRAINING_DRUG_NAME = "esmolol (beta-blocker)"
TRAINING_DRUG_EC50 = 0.737

# Effect-curve difference thresholds. Because the output of `emax_effect`
# is in the range [0, 1], these differences directly mean "how many points
# of deviation in the effect fraction". 0.10 = the effect being predicted
# 10 percentage points differently from the training drug; the measured
# harm starts here (dobutamine, at 0.547, is 7.4 times worse in heart rate).
PD_MISMATCH_WARN = 0.10       # warn above this value
PD_MISMATCH_SEVERE = 0.35     # warn severely above this value


@dataclass
class DrugCoverage:
    """Whether a drug is within the model's coverage."""
    drug_name: str
    ec50: float
    ec50_ratio: float          # ratio to the training drug
    pd_mismatch: float         # largest difference in the effect fraction
    level: str                 # "egitim_ilaci" (training drug) | "uyari" (warning) | "ciddi" (severe)
    message: str

    @property
    def is_training_drug(self) -> bool:
        return self.level == "egitim_ilaci"


def pd_mismatch(concentrations, drug_ec50: float,
                 training_ec50: float = TRAINING_DRUG_EC50) -> float:
    """
    The largest difference between the effect curve the model learned and
    the drug's true curve.

    `emax_effect` computes the effect as `c / (c + EC50)`:
      - model (with the training drug's EC50):  c / (c + training_ec50)
      - true (with the drug's own EC50):        c / (c + drug_ec50)

    Returns: the largest absolute difference, in the range [0, 1].
    """
    c = np.asarray(concentrations, dtype=float)
    c = c[np.isfinite(c) & (c >= 0)]
    if c.size == 0:
        return 0.0
    model_eff = c / (c + max(training_ec50, 1e-12))
    true_eff = c / (c + max(drug_ec50, 1e-12))
    return float(np.max(np.abs(true_eff - model_eff)))


def assess_drug(drug_name: str, drug_ec50: float, concentrations,
                 training_ec50: float = TRAINING_DRUG_EC50) -> DrugCoverage:
    """Assesses the model coverage of a drug/dose combination."""
    mismatch = pd_mismatch(concentrations, drug_ec50, training_ec50)
    ratio = training_ec50 / max(drug_ec50, 1e-12)

    if mismatch < PD_MISMATCH_WARN:
        level = "egitim_ilaci"
        msg = (f"**{drug_name}** is pharmacologically compatible with the drug "
               f"the model was trained on ({TRAINING_DRUG_NAME}) "
               f"(effect-curve difference {mismatch:.3f}). Predictions are "
               "within the valid range for this drug.")
    elif mismatch < PD_MISMATCH_SEVERE:
        level = "uyari"
        msg = (f"**{drug_name} is not the drug the model was trained on.** The model was "
               f"trained only on {TRAINING_DRUG_NAME} data and learned the concentration→effect "
               f"mapping according to that drug's pharmacology. The effect curve of this "
               f"drug differs by {mismatch:.3f} points — predictions may be "
               "systematically off.")
    else:
        level = "ciddi"
        msg = (f"**Predictions for {drug_name} are not reliable.** The model was trained "
               f"only on {TRAINING_DRUG_NAME}; the potency threshold (EC50) of this drug "
               f"differs {ratio:.0f}-fold and its effect curve deviates by {mismatch:.3f} "
               "points. Measured: for drugs in this situation the heart rate error "
               "is 7-14 times that of the training drug. The charts are intended only "
               "for comparison with the CircAdapt (ground-truth) curve.")

    return DrugCoverage(drug_name=drug_name, ec50=drug_ec50, ec50_ratio=ratio,
                         pd_mismatch=mismatch, level=level, message=msg)
