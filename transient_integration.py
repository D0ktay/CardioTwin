"""
Transient (Over-Time) CircAdapt Driver
===========================================

Unlike the one-shot (baseline→on-drug jump) integration of
`integrate_drug_with_circadapt.py`, here the same CircAdapt model object
is kept alive and advanced beat by beat (frame by frame) while the drug
concentration changes over time -- the real time-series data that produces
the heart's ongoing, moment-to-moment motion comes from this module.

Critical design decision -- "absolute target" (`apply_drug_effect_to_circadapt()`
is never used): That function updates the parameter MULTIPLICATIVELY/
Relatively (e.g. `c_tau_av1[0] = c_tau_av1[0] / hr_fraction` -- it divides
the current value), which is correct for a one-shot jump. If it were called
again here every 2.5 minutes, the effects would erroneously compound (the
second call would again shrink the value the first one had already shrunk).
Instead, the reference values immediately before the drug is applied
(`baseline_t_cycle`, `baseline_sf_act`, `baseline_c_tau_av1`) are stored
Once, and in every frame the absolute target value of the current effect is
recalculated from these fixed references and assigned directly -- the value
of the previous frame is never read.

This relies on two CircAdapt behaviours verified with an isolated Python
script: (1) calling `model.run(n_beats=k, stable=False)` repeatedly on the
same `model` object really does continue from the previous physical state
(when called over and over on a stable model, EDV -- end-diastolic volume,
the heart's volume at its fullest moment -- stays constant), (2)
`model["Solver"]["t"]` is reset to a local window [0, t_cycle] on every
call -- we have to count the total elapsed time (elapsed_min) ourselves on
the Python side.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np

from circadapt.error import CircAdaptException

from integrate_drug_with_circadapt import (
    run_baseline, lv_pressure_volume, VENTRICLE_WALL_INDICES,
    APPLY_BSA_Q0_FIX,
)
from worldmodel.pk import plasma_concentration
from worldmodel.pd import emax_effect, apply_effect_to_vitals

DEFAULT_WINDOW_MIN = 75.0
DEFAULT_FRAME_INTERVAL_MIN = 2.5

# This module currently supports only the mechanism of these two drug
# classes (contractility + AV conduction delay, see the documentation of
# apply_drug_effect_to_circadapt()) -- the "vasodilator" class (which acts
# through vascular resistance) is deliberately out of scope (the MVP is
# specific to esmolol). An unsupported class raises NotImplementedError
# instead of silently misbehaving.
SUPPORTED_DRUG_CLASSES = ("beta_blocker", "positive_inotrope")

# Temporary switch (2026-08-25) -- whether PFC (PressureFlowControl,
# CircAdapt's "pressure-flow regulator" component) should be disabled
# throughout the drug window.
#
# The problem found: on every `model.run()` call, PFC "fits" the circulation
# back to its own fixed target flow (q0). `apply_drug_effect_to_circadapt`
# turned this off only for the vasodilator class; it stayed on for the
# beta-blocker/positive inotrope. The result: even when the drug changed
# heart rate/contractility, PFC instantly compensated through stroke volume
# and kept cardiac output (CO -- the total amount of blood the heart pumps
# per minute) constant. Measured (scripts/pfc_transient_smoketest.py, real
# esmolol dose, real run_transient_trajectory mechanism):
#   Patient A: CO change 0.22% (PFC on) -> 3.60% (PFC off)  [~16x]
#   Patient B: CO change 0.27% (PFC on) -> 2.05% (PFC off)  [~8x]
# The direction is physiologically correct (a beta-blocker acutely lowers
# CO), and the model did not break down numerically at either extreme.
#
# Default False -- because `data/transient_dataset_large` (the data JEPA was
# trained on) was generated with PFC on. If the flag is set to True without
# regenerating the data, the live CircAdapt comparison becomes inconsistent
# with the physics JEPA learned (we fell into the same trap once with the
# BSA/q0 fix, see integrate_drug_with_circadapt.APPLY_BSA_Q0_FIX).
#
# Read from an environment variable -- for the rationale see
# `integrate_drug_with_circadapt.APPLY_BSA_Q0_FIX` (in parallel data
# generation the worker processes import the modules from scratch, so a
# Python-side assignment does not propagate to the workers).
DISABLE_PFC_DURING_DRUG = os.environ.get("VIVAX_DISABLE_PFC_DURING_DRUG", "0") == "1"

# --- EFFECT-COMPARTMENT lag (effect compartment, Sheiner et al. 1979) ------
#
# Why it was added (measured, 2026-08-29): the existing dataset is
# Structurally memoryless. A value on the rising limb of the concentration
# curve and the same value on the falling limb produce indistinguishable CO
# (3120 points, median difference 0.000000 L/min). For an autoregressive
# world model to have something to learn, the system must depend on its
# Past.
#
# Alternatives ruled out (`scripts/faz3_hafiza_pilotu.py`, measured):
#   * fine sampling alone        -> memory 0.0% (dt=1 s, a single beat per
#     frame was tried; CircAdapt settles to equilibrium within one beat)
#   * turning on PFC (baroreflex) -> memory 3.8%, but 92% of the CO movement
#     disappears (0.206 -> 0.017). A bad trade-off.
#   * effect-compartment lag     -> memory 19.7% (tau=60 s), CO movement
#     is preserved (0.205). The only mechanism that works.
#
# First-order lag: the drug's plasma concentration and its effect in the
# Tissue do not peak at the same time; the effect approaches its target
# with the time constant tau. This makes the system depend on the entire
# concentration history.
#
# Tau value (⚠️ illustrative -- no published esmolol ke0 value was found):
# The literature search (StatPearls NBK518965; FDA label, DailyMed) gives no
# numeric ke0 for esmolol. Only qualitative statements are available:
# "onset of effect within 60 seconds" and "marked recovery from beta
# blockade 10-20 minutes after the infusion is stopped". The statement
# "onset within 60 seconds" places tau roughly in the 20-60 s range for a
# first-order lag. The default is 0 (lag off) -- the existing behaviour and
# all golden-snapshot tests remain unchanged.
#
# Read from an environment variable; for the rationale see
# DISABLE_PFC_DURING_DRUG (in Windows spawn mode the worker processes import
# the module from scratch).
EFFECT_LAG_TAU_S = float(os.environ.get("VIVAX_EFFECT_LAG_TAU_S", "0") or 0.0)


def apply_effect_lag(effect_target: float, effect_prev: float,
                     dt_s: float, tau_s: float) -> float:
    """
    Applies a first-order lag to the effect fraction (pure function).

        eff_t = eff_{t-1} + (target - eff_{t-1}) * (1 - exp(-dt/tau))

    If tau_s <= 0 there is no lag and the target is returned as is -- this
    guarantees that the behaviour is bit-for-bit unchanged while the lag
    feature is off.
    """
    if not tau_s or tau_s <= 0.0 or dt_s <= 0.0:
        return effect_target
    alpha = 1.0 - math.exp(-dt_s / tau_s)
    return effect_prev + (effect_target - effect_prev) * alpha


def compute_absolute_targets(baseline_t_cycle: float, baseline_sf_act: np.ndarray,
                              baseline_c_tau_av1: float, hr_fraction: float,
                              sbp_fraction: float) -> tuple[float, np.ndarray, float]:
    """
    The pure (side-effect-free, never touching CircAdapt) form of the
    "absolute target" formula -- separated out of the main loop of
    `run_transient_trajectory()` for testability. It always computes from
    the `baseline_*` parameters and never takes the result of a previous
    call as input -- this signature shape (only `baseline_*` + the current
    fractions) guarantees that compounding is structurally impossible: the
    function does not even take a parameter through which its own previous
    output could be fed into the next call.

    Returns: (new_t_cycle, new_sf_act, new_c_tau_av1)
    """
    new_t_cycle = baseline_t_cycle / hr_fraction
    new_sf_act = baseline_sf_act * sbp_fraction
    new_c_tau_av1 = baseline_c_tau_av1 / hr_fraction
    return new_t_cycle, new_sf_act, new_c_tau_av1


class TransientTrajectoryResult:
    """Return value of `run_transient_trajectory()` -- list of frames + truncation flag."""

    def __init__(self, frames: list[dict], truncated: bool):
        self.frames = frames
        self.truncated = truncated


def run_transient_trajectory(patient, drug, window_min: float = DEFAULT_WINDOW_MIN,
                              frame_interval_min: float = DEFAULT_FRAME_INTERVAL_MIN,
                              apply_bsa_q0_fix=None, disable_pfc_during_drug=None,
                              effect_lag_tau_s=None) -> TransientTrajectoryResult:
    """
    Physics options (if all three are None the module constants are used
    -- the behaviour does not change):

      apply_bsa_q0_fix       scales the PFC flow target by the patient's
                             body surface area (163x between-patient CO difference)
      disable_pfc_during_drug  turns the pressure-flow regulator off during
                             the drug window (19x CO movement over time)
      effect_lag_tau_s       the lag between the drug's concentration in the
                             blood and its effect in the tissue, in seconds (0 = off)

    Why A parameter (JEPA 2.1): the application now has models trained
    with different physics side by side. v1/v2/v3 were trained with the old
    physics, JEPA 2.1 with the new physics. Flipping the flags globally
    would silently break the three old models -- the model would be produced
    with one physics and the CircAdapt curve it is compared against with
    another. The physics is now selected per model.
    """
    bsa_fix = APPLY_BSA_Q0_FIX if apply_bsa_q0_fix is None else bool(apply_bsa_q0_fix)
    pfc_kapat = (DISABLE_PFC_DURING_DRUG if disable_pfc_during_drug is None
                 else bool(disable_pfc_during_drug))
    tau_s = EFFECT_LAG_TAU_S if effect_lag_tau_s is None else float(effect_lag_tau_s)
    if drug.drug_class not in SUPPORTED_DRUG_CLASSES:
        raise NotImplementedError(
            f"run_transient_trajectory: drug_class={drug.drug_class!r} is not supported "
            f"(only {SUPPORTED_DRUG_CLASSES}) -- 'vasodilator' is outside the MVP scope."
        )

    n_frames = round(window_min / frame_interval_min)

    # --- Step 0: start not from an empty model but from the already
    # converged model produced by run_baseline() -- this is the patient's
    # Real resting state (electrolytes/comorbidity adjusted, converged with
    # stable=True). Otherwise the "baseline" references would be taken from
    # an arbitrary initial state in which CircAdapt has not yet converged.
    model = run_baseline(patient, apply_bsa_q0_fix=bsa_fix)

    # --- Turn PFC off (if requested) before the drug window starts -- the
    # baseline (frame_idx=0) is still taken from the real resting state
    # regulated by PFC; only the post-drug dynamics are released. See
    # DISABLE_PFC_DURING_DRUG.
    if pfc_kapat:
        model["PFC"]["is_active"] = False

    # --- Step 1: explicitly copy the reference (pre-drug) values. The
    # `float()`/`np.array()` wrapping is deliberate -- whether CircAdapt's
    # Parameter objects return a view or a copy is undocumented, and we do not
    # rely on the ambiguity.
    baseline_t_cycle = float(model["General"]["t_cycle"])
    baseline_sf_act = np.array(model["Patch"]["Sf_act"][VENTRICLE_WALL_INDICES])
    baseline_c_tau_av1 = float(model["Timings"]["c_tau_av1"][0])

    frames = []
    t0, p0, v0 = lv_pressure_volume(model)
    frames.append({
        "frame_idx": 0,
        "elapsed_min": 0.0,
        "conc_mg_L": 0.0,
        "current_hr": 60.0 / baseline_t_cycle,
        "t": t0, "p": p0, "v": v0,
    })

    # --- Step 2: precompute the esmolol concentration curve (vectorised,
    # single call) -- sensitivity=1.0 is fixed (not to be confused with the
    # random sampling in simulation.py::run_monte_carlo; a deliberate
    # simplification here).
    frame_times_min = np.arange(1, n_frames + 1) * frame_interval_min
    conc_curve = plasma_concentration(
        frame_times_min / 60.0, drug.dose_mg, drug.ka, drug.ke_mean,
        patient.weight_kg, drug.vd_per_kg, dose_mg_per_kg=drug.dose_mg_per_kg,
    )

    truncated = False
    # Effect-compartment state: the pre-drug effect is zero. While
    # EFFECT_LAG_TAU_S=0 (default) this variable changes nothing, because
    # apply_effect_lag() returns the target as is.
    dt_s = frame_interval_min * 60.0
    effect_lagged = 0.0

    for i in range(n_frames):
        frame_idx = i + 1
        conc_t = float(conc_curve[i])

        effect_target = float(emax_effect(np.array([conc_t]), drug.ec50, sensitivity=1.0)[0])
        # The single point at which dependence on the past enters (see EFFECT_LAG_TAU_S).
        effect_lagged = apply_effect_lag(effect_target, effect_lagged, dt_s, tau_s)
        effect_fraction = np.array([effect_lagged])
        hr_target, sbp_target = apply_effect_to_vitals(
            patient.baseline_hr, patient.baseline_sbp, effect_fraction,
            drug.emax_hr, drug.emax_sbp,
        )
        hr_fraction = float(hr_target[0]) / patient.baseline_hr
        sbp_fraction = float(sbp_target[0]) / patient.baseline_sbp

        # --- Assign the absolute target -- always from the baseline_*
        # references, not from the value of the previous frame (no compounding,
        # see the compute_absolute_targets() docstring).
        new_t_cycle, new_sf_act, new_c_tau_av1 = compute_absolute_targets(
            baseline_t_cycle, baseline_sf_act, baseline_c_tau_av1, hr_fraction, sbp_fraction,
        )
        model["General"]["t_cycle"] = new_t_cycle
        sf_act = model["Patch"]["Sf_act"]
        sf_act[VENTRICLE_WALL_INDICES] = new_sf_act
        c_tau_av1 = model["Timings"]["c_tau_av1"]
        c_tau_av1[0] = new_c_tau_av1

        n_beats = max(1, round((frame_interval_min * 60.0) / model["General"]["t_cycle"]))

        try:
            model.run(n_beats=n_beats, stable=False)
        except CircAdaptException:
            truncated = True
            break

        t, p, v = lv_pressure_volume(model)
        frames.append({
            "frame_idx": frame_idx,
            "elapsed_min": frame_idx * frame_interval_min,
            "conc_mg_L": conc_t,
            "current_hr": 60.0 / float(model["General"]["t_cycle"]),
            "t": t, "p": p, "v": v,
        })

    return TransientTrajectoryResult(frames=frames, truncated=truncated)
