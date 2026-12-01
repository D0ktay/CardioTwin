"""
Pharmacodynamics (PD / see Glossary) module — "How much effect does this
concentration produce in the body?"

We use the Emax model: as the concentration rises, the effect increases
while saturating towards a ceiling (Emax -- the magnitude of the maximum
effect the drug can produce). This is closer to real receptor biology --
a linear "effect grows in proportion to dose" assumption would be wrong in
real life (receptors saturate).
"""

import numpy as np


def emax_effect(conc: np.ndarray, ec50: float, sensitivity: float = 1.0) -> np.ndarray:
    """
    conc: plasma concentration (comes from pk.py)
    ec50: concentration required for half-maximal effect
    sensitivity: individual sensitivity multiplier (randomly sampled in Monte Carlo)

    Returns: an "effect fraction" between 0 and 1 (0 = no effect, 1 = maximum effect)
    """
    effect_fraction = sensitivity * conc / (ec50 + conc)
    return np.clip(effect_fraction, 0, 1.3)


def apply_effect_to_vitals(baseline_hr: float, baseline_sbp: float,
                            effect_fraction_hr: np.ndarray,
                            emax_hr: float, emax_sbp: float,
                            effect_fraction_sbp: np.ndarray | None = None
                            ) -> tuple[np.ndarray, np.ndarray]:
    """
    Converts the effect fraction into real vital signs (heart rate, blood
    pressure).

    If effect_fraction_sbp is not given it is taken to be the same as
    effect_fraction_hr (backward compatibility -- the old behaviour in which
    heart rate and blood pressure share the same, undelayed effect curve).
    When a separate effect_fraction_sbp is given (see
    effect_compartment_concentration), heart rate and blood pressure can be
    affected with different timings -- in reality the different effects of a
    drug do not appear at the same moment.
    """
    if effect_fraction_sbp is None:
        effect_fraction_sbp = effect_fraction_hr
    hr = baseline_hr - emax_hr * effect_fraction_hr
    sbp = baseline_sbp - emax_sbp * effect_fraction_sbp
    return hr, sbp


def effect_compartment_concentration(conc: np.ndarray, keo: float,
                                      t_hours: np.ndarray) -> np.ndarray:
    """
    Computes the "effect-site" concentration from the plasma concentration
    (conc) -- the discrete-time (zero-order-hold) closed-form solution of the
    model dCe/dt = keo * (Cp - Ce):

        Ce[i+1] = Cp[i] + (Ce[i] - Cp[i]) * exp(-keo * dt)

    This is a delay filter: even when the plasma concentration changes, the
    effect does not reach it instantly but by "catching up" at rate keo. The
    larger keo, the smaller the delay (the effect catches up with plasma
    quickly); the smaller keo, the larger the delay. In the PK/PD literature
    this is called the "Keo model" or the "effect-compartment model".

    conc: plasma concentration array (from pk.py)
    keo: effect-site equilibration rate constant (1/hour)
    t_hours: time array of the same length as conc (hours)

    Returns: effect-site concentration (in the same unit as conc)
    """
    ce = np.zeros_like(conc)
    for i in range(1, len(t_hours)):
        dt = t_hours[i] - t_hours[i - 1]
        decay = np.exp(-keo * dt)
        ce[i] = conc[i - 1] + (ce[i - 1] - conc[i - 1]) * decay
    return ce


def loewe_combined_effect(concentrations: list[np.ndarray], ec50s: list[float],
                           emaxes: list[float], n_iterations: int = 40) -> np.ndarray:
    """
    Computes the effect that several drugs produce together using the Loewe
    additivity (dose equivalence) principle -- unlike the "sum/multiply the
    fractions" approach used by pd.py > emax_effect(), this is a method
    regarded as standard in the pharmacology literature (Tallarida,
    "Quantitative Methods for Assessing Drug Synergism").

    Why it is needed: if the ceiling effects (Emax) of two drugs differ (e.g.
    esmolol emax_hr=25, digoxin emax_hr=15), directly summing/multiplying
    their effects can be misleading -- the "curved isobole" problem (see
    Tallarida). This function inverts each drug's own Emax/Hill-1 curve (the
    same mathematical model as emax_effect(): e_i(C) = emax_i * C / (ec50_i + C))
    (C_i(e) = ec50_i * e / (emax_i - e) -- the concentration required to
    produce a given effect) and finds the combined effect `e` that satisfies
    the following implicit equation (the generalization of Grabovsky &
    Tallarida 2004 to N drugs):

        Σ_i  C_i / C_i(e)  =  1
        ⟺
        Σ_i  C_i * (emax_i - e) / (ec50_i * e)  =  1

    This equation has no closed-form solution for `e` (except N=1), but the
    left-hand side is a monotonically decreasing function of `e` (+∞ as e→0,
    smaller as e→min(emax_i)) -- so it can be solved safely by bisection
    (interval halving), and vectorized with numpy over the time points.

    Known scope limit: this formula bounds the combined effect by
    min(emax_i) -- a high-ceiling drug, when combined with its low-ceiling
    partner, mathematically cannot exceed that low ceiling. The
    full-agonist/partial-agonist distinction of Grabovsky-Tallarida (the
    curved isobole) does not remove this limit -- it only corrects the shape
    of the additive isobole (curved instead of straight) when the potency
    ratio is not constant; the reachable ceiling still stays at min(emax_i)
    (see RESEARCH_N_DRUG.md §1.1, ADR-5 -- in the literature there is no
    method that removes this ceiling in a principled way (except MuSyC,
    which in turn is not applicable to this project for lack of calibration
    data, see ADR-1)). As N grows (N≥3) this constraint becomes binding more
    Often -- the single drug with the lowest Emax sets the ceiling of the
    whole combination, however many drugs are added. Decision: it is not
    removed; instead the user is shown explicitly (streamlit_app.py, step 6)
    which drug sets the ceiling.

    concentrations: the time series of each drug (same length) -- for HR the
        output of effect_compartment_concentration(..., keo_hr, ...), for SBP
        the keo_sbp output (the two must be called separately because they
        use different Emax/keo values, see run_polypharmacy_simulation_loewe).
    ec50s, emaxes: per-drug EC50/Emax, in the same order as concentrations.

    Returns: the time series of the combined effect in physiological units
    (e.g. directly the drop in bpm) -- not the 0-1 fraction returned by
    emax_effect(), because the Emax values differ between drugs and a common
    fraction scale is meaningless.

    Important constraint: the Emax of all drugs must point in the same
    Direction (all lowering or all raising, see drugs.yaml -- emax_hr>0
    lowers, <0 raises). The Loewe additivity concept of dose equivalence is
    meaningful only for drugs acting in the same direction -- an
    opposite-direction combination (e.g. a beta-blocker + the reflex
    tachycardia (abnormally fast heart rate) of a vasodilator) does not fit
    the isobole model; in that case the additive model of
    run_polypharmacy_simulation() must be used.
    """
    if any((e >= 0) != (emaxes[0] >= 0) for e in emaxes):
        raise ValueError(
            "loewe_combined_effect: all emax values must point in the same "
            "direction (all >=0 or all <0) -- Loewe additivity is not meaningful "
            "for opposite-direction drug combinations; use the additive model."
        )
    sign = 1.0 if emaxes[0] >= 0 else -1.0
    emaxes_abs = [abs(e) for e in emaxes]

    lo = np.zeros_like(concentrations[0])
    hi = np.full_like(concentrations[0], min(emaxes_abs) * (1 - 1e-6))

    for _ in range(n_iterations):
        mid = (lo + hi) / 2
        mid_safe = np.maximum(mid, 1e-12)
        f_mid = sum(
            conc * (emax - mid) / (ec50 * mid_safe)
            for conc, ec50, emax in zip(concentrations, ec50s, emaxes_abs)
        ) - 1.0
        lo = np.where(f_mid > 0, mid, lo)
        hi = np.where(f_mid > 0, hi, mid)

    return sign * (lo + hi) / 2


def mechanistic_fraction_combined_effect(concentrations: list[np.ndarray], ec50s: list[float],
                                          emaxes: list[float], baseline: float) -> np.ndarray:
    """
    Combines opposite-direction drug combinations (one drug lowers, one
    raises) with exactly the same mechanism that
    integrate_drug_with_circadapt.py > cumulative_parameter_multipliers()
    uses for `General.t_cycle` (RESEARCH_N_DRUG.md ADR-7 -- it replaced the
    "grouping+difference" decision of ADR-4).

    Why this is better: on the CircAdapt side heart rate is computed not by
    "summing bpm deltas" but by letting each drug's own isolated
    `hr_fraction` (new_hr/baseline_hr) accumulate multiplicatively on the
    cardiac cycle duration (t_cycle): `t_cycle_multiplier /= hr_fraction`
    (for each drug in turn). Since HR = 60/t_cycle, this means the combined
    HR is `baseline * Π(hr_fraction_i)` -- this formula is independent of
    direction (whether the fraction is above or below 1), so it needs no
    special grouping/sign separation for opposite-direction drugs, and,
    unlike Loewe, there is no "same direction" requirement either. That this
    formula is order-independent was verified by measurement in
    N_DRUG_AUDIT.md (24/24 permutations bit-identical).

    For HR this is an exact mirror of CircAdapt's own canonical formula --
    the two engines now really share the same mathematics (the same pattern
    as in the AV-block fix (ADR-3)). For SBP there is no direct counterpart
    in CircAdapt (there SBP emerges from the PV-loop simulation driven by
    Sf_act/ArtVen.p0; there is no closed "SBP fraction" formula) -- here the
    same multiplicative-fraction approach is applied for the sake of
    Consistency with HR and predictability (no arbitrary sign grouping);
    this part is ⚠️ not a mirror of CircAdapt, it is an engineering
    generalization made for consistency.

    concentrations/ec50s/emaxes: same meaning as in loewe_combined_effect() --
    each drug's effect-site concentration, its EC50 and its (signed) Emax.
    baseline: the patient's baseline HR/SBP (needed to convert the delta to
    a fraction and back -- unlike loewe_combined_effect(), this formula is
    Defined relative to baseline, because the reference mechanism in
    CircAdapt is too).

    Returns: the signed net delta in the same unit as loewe_combined_effect()
    (physiological, e.g. bpm) -- i.e. `baseline - return_value` = combined HR/SBP.
    """
    cumulative_fraction = np.ones_like(concentrations[0])
    for conc, ec50, emax in zip(concentrations, ec50s, emaxes):
        isolated_value = baseline - emax_effect(conc, ec50, sensitivity=1.0) * emax
        hr_fraction = np.maximum(isolated_value / baseline, 1e-6)
        cumulative_fraction = cumulative_fraction * hr_fraction
    return baseline - baseline * cumulative_fraction


def grouped_loewe_combined_effect(concentrations: list[np.ndarray], ec50s: list[float],
                                   emaxes: list[float], baseline: float,
                                   n_iterations: int = 40) -> np.ndarray:
    """
    The version of loewe_combined_effect() that also accepts
    OPPOSITE-DIRECTION drug combinations (N_DRUG_AUDIT.md Suspicion D,
    RESEARCH_N_DRUG.md ADR-4/ADR-7).

    In the SINGLE-GROUP case (all drugs in the same direction) this function
    returns exactly the same numbers as loewe_combined_effect() -- i.e. the
    behaviour does not change in the existing same-direction N=1/N=2
    scenarios (tests/test_no_regression_n_drug.py). When an
    opposite-direction combination is given, it no longer uses the
    "grouping+difference" decision of ADR-4 but
    mechanistic_fraction_combined_effect() (ADR-7 -- the mirror of
    CircAdapt's own canonical t_cycle formula) -- see that function's
    docstring.

    baseline: the patient's baseline HR/SBP -- used only in the
    opposite-direction branch (mechanistic_fraction_combined_effect); it is
    not touched at all in the same-direction branch (loewe_combined_effect).

    Returns: the signed net delta in the same unit as loewe_combined_effect()
    (physiological, e.g. bpm).
    """
    all_same_sign = all((e >= 0) == (emaxes[0] >= 0) for e in emaxes)
    if all_same_sign:
        return loewe_combined_effect(concentrations, ec50s, emaxes, n_iterations=n_iterations)
    return mechanistic_fraction_combined_effect(concentrations, ec50s, emaxes, baseline)


# Drug classes -- consistent with the same distinction in the CircAdapt
# integration (integrate_drug_with_circadapt.py >
# apply_drug_effect_to_circadapt): these two classes act through ventricular
# contractility/AV conduction, while "vasodilator" acts through vascular
# resistance -- electrolyte sensitivity is applied only to the first two
# (see electrolyte_adjusted_emax_hr/sbp).
AV_NODE_SENSITIVE_DRUG_CLASSES = ("beta_blocker", "positive_inotrope")


def electrolyte_adjusted_emax_hr(emax_hr: float, drug_class: str | None,
                                  potassium_mEqL: float) -> float:
    """
    Closes a consistency gap found during the Phase 4 validation:
    potassium_av_conduction_factor() was previously used only on the
    CircAdapt side (apply_patient_electrolytes_to_circadapt) -- the
    statistical Monte Carlo engine (run_monte_carlo/run_polypharmacy_simulation*)
    ran completely independently of the patient's potassium level. Real case
    report evidence (see CALIBRATION_REPORT.md §5 -- a digoxin+beta-blocker
    combination causing complete AV block in an 82-year-old, mildly
    hyperkalaemic [K=4.90] patient) showed that this gap matters: a
    hyperkalaemic (high blood potassium) patient should be more sensitive to
    drugs that target the AV node (beta-blocker, positive inotrope) -- not to
    a vasodilator (which acts through vascular resistance, independently of
    the AV node).

    Returns: an emax_hr that is amplified in hyperkalaemia (K>5.0) and
    Unchanged at normal levels (K<=5.0, multiplier=1.0) -- a NO-OP for
    patients with normal electrolytes; it does not break the existing tests.
    """
    if drug_class not in AV_NODE_SENSITIVE_DRUG_CLASSES:
        return emax_hr
    return emax_hr * potassium_av_conduction_factor(potassium_mEqL)


def electrolyte_adjusted_emax_sbp(emax_sbp: float, drug_class: str | None,
                                   calcium_mgdL: float) -> float:
    """
    The calcium/contractility counterpart of electrolyte_adjusted_emax_hr()
    -- same rationale, same drug class restriction
    (AV_NODE_SENSITIVE_DRUG_CLASSES). A NO-OP at normal calcium (9.5 mg/dL,
    multiplier=1.0).
    """
    if drug_class not in AV_NODE_SENSITIVE_DRUG_CLASSES:
        return emax_sbp
    return emax_sbp * calcium_contractility_factor(calcium_mgdL)


def av_conduction_cumulative_multiplier(av_sensitive_hr_fractions: list, potassium_mEqL: float):
    """
    The statistical-engine counterpart of the cumulative multiplier that the
    CircAdapt side accumulates on `Timings.c_tau_av1` (see
    integrate_drug_with_circadapt.py >
    cumulative_av_conduction_multiplier() -- the canonical/reference
    formula) -- used for the threshold check of discrete_av_block_mask().

    Fix (N_DRUG_AUDIT.md Suspicion E, RESEARCH_N_DRUG.md ADR-3): this
    function previously (see the git history) divided a single, combined
    hr_fraction of all drugs (already summed via additive/Loewe), together
    with an "is there an AV-sensitive drug" flag, into k_factor in one go --
    that was only an approximation and it diverged quickly from CircAdapt's
    true per-drug multiplicative accumulation as N grew (isolated
    measurement: 1.7% difference at N=2, 52% at N=5). It now applies
    Exactly the same mathematics as integrate_drug_with_circadapt.py >
    cumulative_av_conduction_multiplier(): start from k_factor and, for each
    AV-sensitive drug separately, divide multiplicatively in turn -- the two
    engines now share the same formula; the deviation was eliminated rather
    than measured and documented.

    av_sensitive_hr_fractions: the own isolated hr_fraction of each drug in
        AV_NODE_SENSITIVE_DRUG_CLASSES (new_heart_rate/baseline_heart_rate,
        what would happen if that drug were given alone) -- the order in the
        list must be the same as the order in which the caller applies the
        drugs (for consistency with integrate_drug_with_circadapt.py >
        run_with_multiple_drugs, though the mathematical result is
        independent of order because multiplication is commutative -- see
        N_DRUG_AUDIT.md Suspicion G, verified at run time).
        AV-insensitive drugs are not included in this list. Empty list = no
        AV-sensitive drug in the regimen (the same as the "k_factor only"
        case in CircAdapt).

    Returns: the cumulative multiplier with the same shape as the list
    elements (np.ndarray or float); the scalar k_factor if the list is empty.
    """
    multiplier = potassium_av_conduction_factor(potassium_mEqL)
    for hr_fraction in av_sensitive_hr_fractions:
        safe_fraction = np.clip(hr_fraction, 1e-6, None)
        multiplier = multiplier / safe_fraction
    return multiplier


def discrete_av_block_mask(hr: np.ndarray, baseline_hr: float, av_sensitive_hr_fractions: list,
                            potassium_mEqL: float, threshold_multiplier: float) -> np.ndarray:
    """
    Returns a boolean mask over the hr time series that is True from the
    First point at which av_conduction_cumulative_multiplier() exceeds
    threshold_multiplier onward (including all points after it -- "latch"
    behaviour, not a mask that flickers point by point).

    Rationale for the latch behaviour: AV block is not a state that
    instantly "opens and closes" as the concentration falls -- clinically it
    is a serious conduction disturbance that is triggered once and recovers
    Gradually as the drug effect wanes, but modelling the gradual recovery
    separately (such as Wenckebach-type periodicity) in this simple/lumped
    model is beyond the current level of abstraction -- see the
    CALIBRATION_REPORT.md Gap #3 note.

    av_sensitive_hr_fractions: see av_conduction_cumulative_multiplier().

    The caller replaces the hr values at the True indices with
    AV_BLOCK_ESCAPE_RHYTHM_HR (this function does not modify hr, it only
    produces the mask).
    """
    multiplier = av_conduction_cumulative_multiplier(av_sensitive_hr_fractions, potassium_mEqL)
    multiplier = np.broadcast_to(np.asarray(multiplier, dtype=float), hr.shape)
    crossed = multiplier >= threshold_multiplier
    mask = np.zeros_like(crossed, dtype=bool)
    if crossed.any():
        first_idx = int(np.argmax(crossed))
        mask[first_idx:] = True
    return mask


# Discrete (all-or-nothing) AV block -- Gap #3. When the continuous c_tau_av1
# multiplier (potassium_av_conduction_factor + drug effect) exceeds a certain
# threshold, CircAdapt itself crashes numerically (verified with an isolated
# experiment -- ModelCrashed at 5.0x, stable in the 3.0x-5.0x range and
# below) -- i.e. in reality "a delay that keeps growing" is not
# physiologically meaningful; beyond a certain point conduction is cut off
# Completely (clinically: complete/third-degree AV block, the ventricles
# beating with their own -- much slower -- escape rhythm).
#
# THRESHOLD_MULTIPLIER=3.0: a safety margin below the LOWEST crash limit
# (5.0x) observed in the isolated CircAdapt experiment -- because of
# between-patient variability, "just below the crash" (e.g. 4.9x) was not
# considered safe. This is in the same category as the existing "arbitrary
# but documented" scan/threshold constants such as dose_min_mg/scale_min --
# it makes no claim of clinical certainty.
AV_BLOCK_THRESHOLD_MULTIPLIER = 3.0

# ESCAPE_RHYTHM_HR=35.0: idioventricular escape rhythm -- when the AV node
# is completely blocked, the ventricles (because they receive no stimulus
# from above) beat using their own natural, much slower ability to generate
# impulses. In the standard cardiology literature this rhythm is taken to be
# in the 20-40 bpm range; 35 is the representative midpoint of that range.
# ⚠️ illustrative constant -- it does not come from a patient/case-specific
# measurement; it has the same confidence level as the ⚠️ illustrative
# category used for the esmolol/nicardipine EC50 values.
AV_BLOCK_ESCAPE_RHYTHM_HR = 35.0


def potassium_av_conduction_factor(potassium_mEqL: float) -> float:
    """
    Hyperkalaemia (high blood potassium) slows the cardiac conduction system
    (especially the AV node/His-Purkinje) -- because of the reduced resting
    membrane potential and the reduced availability of fast Na+ channels
    (real, well-known physiology; seen clinically on the ECG as PR
    prolongation / QRS widening). No effect in the normal range (3.5-5.0
    mEq/L); hypokalaemia (low blood potassium) does not change conduction
    velocity in this simple model (its main risk is repolarization/ectopic
    arrhythmia, which is not modelled separately in this scope -- see
    Patient.has_abnormal_electrolytes and the recommend_dose() warning).

    Returns: the AV conduction delay multiplier (1.0 = normal, >1.0 = slowed
    conduction). In CircAdapt it is applied to Timings.c_tau_av1 (see
    integrate_drug_with_circadapt.py > apply_patient_electrolytes_to_circadapt).
    The slope (0.3) is illustrative -- its direction/existence is real
    physiology, its exact value was not calibrated from a dose-response study.
    """
    return 1.0 + 0.3 * max(0.0, potassium_mEqL - 5.0)


def calcium_contractility_factor(calcium_mgdL: float) -> float:
    """
    Calcium is directly proportional to myocardial contractility -- it plays
    a direct role in excitation-contraction coupling (real, well-known
    physiology). It is scaled relative to the midpoint (9.5) of the normal
    range (8.5-10.5 mg/dL).

    Returns: the contractility multiplier (1.0 = normal midpoint, <1.0 =
    hypocalcaemia/reduced contractility, >1.0 = hypercalcaemia/increased
    contractility). In CircAdapt it is applied to Patch.Sf_act. The slope
    (0.08) is illustrative -- its direction is real physiology, its exact
    value was not calibrated.
    """
    return 1.0 + 0.08 * (calcium_mgdL - 9.5)
