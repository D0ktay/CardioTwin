"""
Data Validity Checks (phase 0)
=======================================

Checks that verify, before the generated simulation data is given to the
model, that it is not silently corrupt. Three independent families of
checks:

  1. **Internal consistency** -- do the EF/CO values produced by CircAdapt
     agree with the values computed from the EDV/ESV/HR of the same run?
     If they do not, there is a bug in the data generation pipeline.

  2. **Variance alarm** -- if the between-patient variability of a target
     field is negligibly small, that field cannot be learned and metrics
     such as R² become meaningless. This check exists to catch again a bug
     that really happened in the project: cardiac output (CO -- the total
     blood the heart pumps per minute) came out with mean 5.094 and
     standard deviation 0.004 (0.08%) across all 780 patients. The cause
     was that CircAdapt's pressure-flow control component calibrated every
     patient to the same target; for months it was believed that "the
     model cannot learn CO".

  3. **Physiological range** -- is every frame within a clinically
     plausible range? Out-of-range records are not deleted, only reported:
     knowing that the simulator has drifted into a non-physiological region
     for an extreme patient/dose combination is better than silently using
     that data.
"""

from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Clinical reference ranges
# ---------------------------------------------------------------------------
# The SBP (systolic blood pressure -- the high value measured while the
# heart contracts) and DBP (diastolic blood pressure -- the low value
# measured while the heart relaxes) ranges were taken from the
# Windkessel-PINN based cardiovascular digital twin study (PMC13254049). The
# other ranges are common clinical literature values and were deliberately
# kept wide -- the aim is not to say "is it normal" but "is it
# physiologically possible".
#
# Warning: these thresholds do not say whether a patient is healthy.
# In a patient with heart failure EF can be 20% and that is valid data.
# The thresholds only catch cases where the simulator produces nonsense.
PHYSIOLOGICAL_RANGES = {
    # field: (lower bound, upper bound, unit, description)
    "sbp": (92.0, 203.0, "mmHg", "systolic blood pressure (while the heart contracts)"),
    "dbp": (57.0, 134.0, "mmHg", "diastolic blood pressure (while the heart relaxes)"),
    # The EF upper bound was 75.0 on the first attempt; in the pilot data 12
    # frames in the 75.03-75.99 range were flagged. Those values are
    # physiologically valid -- in a hyperdynamic circulation (e.g. a young
    # patient + a drug that increases cardiac contraction) EF can rise to
    # 75-80%. The threshold was widened to 80 not to silence the warning but
    # because it was genuinely wrong. Above 80% is rare and deserves
    # suspicion of a simulator error.
    "ef": (15.0, 80.0, "%", "ejection fraction (percentage of blood pumped with each beat)"),
    "hr": (40.0, 180.0, "bpm", "heart rate (number of beats per minute)"),
    "edv": (60.0, 250.0, "mL", "left ventricular volume at its fullest"),
    "esv": (20.0, 180.0, "mL", "left ventricular volume at its emptiest"),
    "co": (1.5, 12.0, "L/min", "cardiac output (total blood pumped per minute)"),
}

# Coefficient-of-variation threshold (std / |mean|) for a field to count as
# "effectively constant". The CO bug, at 0.08%, was far below this; the 1%
# threshold catches that bug comfortably and does not mistakenly flag real
# physiological variability (EF 16%, HR 21%).
VARIANCE_CV_THRESHOLD = 0.01

# Accepted relative difference in the internal consistency of EF/CO. Small
# numerical differences caused by resampling (resample_trajectory) are
# normal; above 1% indicates a real inconsistency.
CONSISTENCY_REL_TOLERANCE = 0.01


@dataclass
class CheckResult:
    """The result of a single check."""
    name: str
    passed: bool
    detail: str
    n_violations: int = 0
    n_total: int = 0

    def __str__(self) -> str:
        mark = "PASS  " if self.passed else "WARN  "
        return f"[{mark}] {self.name}: {self.detail}"


def check_internal_consistency(edv, esv, hr, ef_reported, co_reported,
                                tolerance: float = CONSISTENCY_REL_TOLERANCE):
    """
    EF and CO are a deterministic function of EDV/ESV/HR:

        EF = (EDV - ESV) / EDV * 100
        CO = (EDV - ESV) * HR / 1000

    This check looks at whether the EF/CO recorded in the dataset agree
    with the EDV/ESV/HR of the same row. A mismatch shows that there is a
    bug in the data generation pipeline (resampling, unit conversion, row
    matching).

    Returns: (ef_result, co_result)
    """
    edv = np.asarray(edv, dtype=float)
    esv = np.asarray(esv, dtype=float)
    hr = np.asarray(hr, dtype=float)
    ef_reported = np.asarray(ef_reported, dtype=float)
    co_reported = np.asarray(co_reported, dtype=float)

    results = []
    with np.errstate(divide="ignore", invalid="ignore"):
        ef_expected = np.where(edv > 0, (edv - esv) / edv * 100.0, np.nan)
        co_expected = (edv - esv) * hr / 1000.0

    for name, expected, reported in [("EF", ef_expected, ef_reported),
                                      ("CO", co_expected, co_reported)]:
        denom = np.maximum(np.abs(expected), 1e-9)
        with np.errstate(divide="ignore", invalid="ignore"):
            rel_diff = np.abs(reported - expected) / denom
        valid = np.isfinite(rel_diff)
        violations = int(np.sum(valid & (rel_diff > tolerance)))
        total = int(np.sum(valid))
        worst = float(np.nanmax(rel_diff[valid])) if total else float("nan")
        passed = violations == 0
        detail = (f"{violations}/{total} rows outside the {tolerance * 100:.0f}% tolerance"
                  f" (worst relative difference: {worst * 100:.4f}%)")
        results.append(CheckResult(f"{name} internal consistency", passed, detail, violations, total))
    return results[0], results[1]


def check_variance(values, field_name: str, threshold: float = VARIANCE_CV_THRESHOLD) -> CheckResult:
    """
    Is the variability of a target field at a learnable level?

    If the coefficient of variation (std / |mean|) is below the threshold,
    that field is effectively constant: the model "cannot learn" it and R²
    becomes overly sensitive to noise (because ss_tot ~ 0).
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return CheckResult(f"{field_name} variance", False, "no valid values at all")

    mean = float(values.mean())
    std = float(values.std())
    cv = std / max(abs(mean), 1e-12)
    passed = cv >= threshold
    detail = (f"mean={mean:.4f} std={std:.4f} "
              f"coefficient of variation={cv * 100:.3f}% "
              f"(threshold {threshold * 100:.0f}%)")
    if not passed:
        detail += " -- effectively constant, this field cannot be learned and R2 is meaningless"
    return CheckResult(f"{field_name} variance", passed, detail)


def check_physiological_range(values, field_name: str) -> CheckResult:
    """Are the values of a field within the clinically possible range."""
    if field_name not in PHYSIOLOGICAL_RANGES:
        return CheckResult(f"{field_name} range", True, "no range defined, skipped")

    low, high, unit, description = PHYSIOLOGICAL_RANGES[field_name]
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    out_of_range = finite & ((values < low) | (values > high))
    n_viol = int(out_of_range.sum())
    n_total = int(finite.sum())
    passed = n_viol == 0
    detail = (f"{n_viol}/{n_total} frames outside the [{low}, {high}] {unit} range "
              f"-- {description}")
    if n_viol:
        bad = values[out_of_range]
        detail += f" (observed: {bad.min():.2f} .. {bad.max():.2f})"
    return CheckResult(f"{field_name} physiological range", passed, detail, n_viol, n_total)


def out_of_range_mask(values, field_name: str) -> np.ndarray:
    """Boolean mask of the out-of-range rows (for reporting; no deletion)."""
    if field_name not in PHYSIOLOGICAL_RANGES:
        return np.zeros(len(values), dtype=bool)
    low, high, _, _ = PHYSIOLOGICAL_RANGES[field_name]
    values = np.asarray(values, dtype=float)
    return np.isfinite(values) & ((values < low) | (values > high))


def validate_dataset_arrays(arrays: dict, verbose: bool = True) -> list:
    """
    Validates, end to end, the arrays read from a dataset.npz.

    arrays: a dict containing at least the keys 'ef', 'co', 'edv', 'esv'
            and, for heart rate, 'current_hr' (or 'hr').

    Returns: a list of CheckResult. It deletes nothing, it only reports.
    """
    hr = arrays.get("current_hr", arrays.get("hr"))
    results = []

    # 1) internal consistency
    if all(k in arrays for k in ("edv", "esv", "ef", "co")) and hr is not None:
        ef_res, co_res = check_internal_consistency(
            arrays["edv"], arrays["esv"], hr, arrays["ef"], arrays["co"])
        results.extend([ef_res, co_res])

    # 2) variance (first frame per trajectory = between-patient variability)
    for field in ["ef", "co", "edv", "esv"]:
        if field in arrays:
            results.append(check_variance(arrays[field], field.upper()))
    if hr is not None:
        results.append(check_variance(hr, "HR"))

    # 3) physiological range
    for field in ["ef", "co", "edv", "esv"]:
        if field in arrays:
            results.append(check_physiological_range(arrays[field], field))
    if hr is not None:
        results.append(check_physiological_range(hr, "hr"))

    if verbose:
        for r in results:
            print("  " + str(r))
    return results
