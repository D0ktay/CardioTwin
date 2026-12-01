"""
Simulation engine — runs a single patient+drug combination hundreds of
times (Monte Carlo), randomly sampling the individual variation on each
run, to produce a realistic distribution of outcomes.

This file is the "conductor" layer that brings patient.py + pk.py + pd.py
together -- not the logic itself, but the flow that runs the logic.
"""

from dataclasses import dataclass, replace
import numpy as np

from .patient import Patient, Drug
from .pk import (
    plasma_concentration, plasma_concentration_two_compartment, organ_function_adjusted_ke,
    pk_interaction_adjusted_ke, plasma_concentration_infusion,
)
from .pd import (
    emax_effect, apply_effect_to_vitals, effect_compartment_concentration, loewe_combined_effect,
    grouped_loewe_combined_effect,
    electrolyte_adjusted_emax_hr, electrolyte_adjusted_emax_sbp,
    AV_NODE_SENSITIVE_DRUG_CLASSES, discrete_av_block_mask,
    AV_BLOCK_THRESHOLD_MULTIPLIER, AV_BLOCK_ESCAPE_RHYTHM_HR,
)


@dataclass
class SimulationResult:
    t: np.ndarray
    hr_runs: np.ndarray    # shape: (n_realizations, n_timepoints)
    sbp_runs: np.ndarray
    conc_runs: np.ndarray
    # The ke (elimination rate) and sensitivity (individual sensitivity)
    # values randomly sampled in each Monte Carlo realization -- normally
    # only the final result (hr_runs/sbp_runs) is visible and these two stay
    # "behind the scenes". They are stored so that individual realizations
    # can be inspected on the "Observe the World Model" page.
    # run_polypharmacy_simulation samples several ke/sensitivity values for
    # several drugs, so they are left as None there (a single "this
    # realization" value is not meaningful).
    ke_values: np.ndarray | None = None
    sensitivity_values: np.ndarray | None = None
    # N_DRUG_AUDIT.md Suspicion H: conc_runs (above) carries only the first
    # drug's concentration (left unchanged for backward compatibility --
    # existing consumers, if any, keep reading it as is).
    # all_conc_runs is a new, additional field filled by
    # run_polypharmacy_simulation()/run_polypharmacy_simulation_loewe() -- its
    # shape is (n_drugs, n_realizations, n_timepoints) and it carries the
    # concentration of every drug separately. It stays None in the single-drug
    # functions (run_monte_carlo etc.).
    all_conc_runs: np.ndarray | None = None


def get_plasma_concentration(drug: Drug, t: np.ndarray, weight_kg: float, ke: float) -> np.ndarray:
    """
    Central entry point that computes the plasma concentration for
    one-compartment drugs (two-compartment is separate; the
    `pk_model="two_compartment"` branch in run_monte_carlo/
    run_reference_trace does not use this) -- it branches between the
    dose_mg/dose_mg_per_kg/ka bolus path (plasma_concentration()) and the
    infusion_rate_mcg_per_kg_min continuous infusion path
    (plasma_concentration_infusion(), see pk.py).

    If drug.infusion_rate_mcg_per_kg_min is set (drugs that are given only
    by infusion in clinical practice, such as dobutamine/nitroprusside) the
    infusion formula is used -- dose_mg/dose_mg_per_kg/ka are not used in
    that case. If it is None (the default -- all other drugs) the existing
    bolus formula is used and behaviour does not change.

    ke: the final elimination rate that the caller has already adjusted
        (for patient organ function + PK-level drug interaction + individual
        variation) -- this function does not adjust ke itself, it only uses it.
    """
    if drug.infusion_rate_mcg_per_kg_min is not None:
        infusion_rate_mg_hr = drug.infusion_rate_mcg_per_kg_min * weight_kg * 60.0 / 1000.0
        return plasma_concentration_infusion(
            t, infusion_rate_mg_hr, ke, drug.vd_per_kg, weight_kg,
            infusion_duration_hr=drug.infusion_duration_hr,
        )
    return plasma_concentration(
        t, drug.dose_mg, drug.ka, ke, weight_kg, drug.vd_per_kg,
        dose_mg_per_kg=drug.dose_mg_per_kg,
    )


def apply_discrete_av_block(hr: np.ndarray, patient: Patient, av_sensitive_hr_fractions: list) -> np.ndarray:
    """
    Discrete (all-or-nothing) AV block -- Gap #3 (see pd.py > discrete_av_block_mask,
    AV_BLOCK_THRESHOLD_MULTIPLIER, AV_BLOCK_ESCAPE_RHYTHM_HR).

    Two separate triggers, both of which pin hr to AV_BLOCK_ESCAPE_RHYTHM_HR:
      1. patient.known_av_block_degree == "third" -- the patient's already
         Known, diagnosed complete AV block. Without entering any threshold
         calculation, it pins the whole trace to the escape rhythm from t=0
         Onward (this is a permanent patient condition, independent of
         drugs/electrolytes).
      2. Otherwise: from the point where the cumulative multiplier
         (multiplicative per drug, see pd.py >
         av_conduction_cumulative_multiplier) of
         potassium_av_conduction_factor + the effect of the AV-sensitive
         drug(s) (if any) exceeds AV_BLOCK_THRESHOLD_MULTIPLIER, the trace
         switches to the escape rhythm (a latch -- see the
         discrete_av_block_mask docstring).

    av_sensitive_hr_fractions: see pd.py > av_conduction_cumulative_multiplier
        -- the isolated hr_fraction of each AV-sensitive drug (a list). Empty
        list = no AV-sensitive drug in the regimen.

    In normal patients (known_av_block_degree None/"none", normal K+,
    non-AV-sensitive drugs or no drug) nothing changes -- the threshold
    (3.0x) is so high that it can never be exceeded with normal parameters,
    so no separate "is the feature on" flag is needed; the behaviour is
    backward compatible by itself.
    """
    if patient.known_av_block_degree == "third":
        return np.full_like(hr, AV_BLOCK_ESCAPE_RHYTHM_HR)

    mask = discrete_av_block_mask(
        hr, patient.baseline_hr, av_sensitive_hr_fractions,
        patient.potassium_mEqL, AV_BLOCK_THRESHOLD_MULTIPLIER,
    )
    if mask.any():
        hr = hr.copy()
        hr[mask] = AV_BLOCK_ESCAPE_RHYTHM_HR
    return hr


def run_monte_carlo(patient: Patient, drug: Drug,
                     n_realizations: int = 300,
                     hours: float = 8.0,
                     n_timepoints: int = 200,
                     ke_variation_sigma: float = 0.25,
                     sensitivity_variation_sigma: float = 0.30,
                     measurement_noise_hr: float = 1.2,
                     measurement_noise_sbp: float = 1.5,
                     seed: int = 42,
                     pk_model: str = "one_compartment") -> SimulationResult:
    """
    Simulates the same patient+drug combination n_realizations times.
    In each realization:
      - the elimination rate is sampled from a log-normal distribution
      - the individual sensitivity is sampled from a log-normal distribution
      - measurement noise is added (real monitors are not perfect either)

    pk_model: "one_compartment" (default, uses ka/ke_mean/vd_per_kg)
        or "two_compartment" (uses k10/k12/k21/vd_central_per_kg --
        raises ValueError for drugs that do not define these fields).
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0, hours, n_timepoints)

    hr_runs = np.zeros((n_realizations, n_timepoints))
    sbp_runs = np.zeros((n_realizations, n_timepoints))
    conc_runs = np.zeros((n_realizations, n_timepoints))
    ke_values = np.zeros(n_realizations)
    sensitivity_values = np.zeros(n_realizations)

    if pk_model == "two_compartment" and drug.k10 is None:
        raise ValueError(
            f"Two-compartment PK parameters (k10/k12/k21/vd_central_per_kg) "
            f"are not defined for {drug.display_name!r}."
        )

    # Effect of impaired renal (kidney) / hepatic (liver) function on
    # elimination -- for drugs whose drug-specific
    # renal_clearance_fraction/hepatic_clearance_fraction is 0.0 (e.g.
    # esmolol) this is a NO-OP and ke_mean/k10 stay unchanged.
    adjusted_ke_mean = organ_function_adjusted_ke(
        drug.ke_mean, patient.renal_function, patient.hepatic_function,
        drug.renal_clearance_fraction, drug.hepatic_clearance_fraction,
    )
    adjusted_k10 = (
        organ_function_adjusted_ke(
            drug.k10, patient.renal_function, patient.hepatic_function,
            drug.renal_clearance_fraction, drug.hepatic_clearance_fraction,
        ) if drug.k10 is not None else None
    )

    # The patient's electrolyte status (potassium/calcium) amplifying the
    # drug effect -- the statistical-engine counterpart of the mechanism that
    # already exists on the CircAdapt side (see pd.py >
    # electrolyte_adjusted_emax_hr/sbp). A NO-OP for patients with normal
    # electrolytes (K<=5.0, Ca=9.5).
    adjusted_emax_hr = electrolyte_adjusted_emax_hr(drug.emax_hr, drug.drug_class, patient.potassium_mEqL)
    adjusted_emax_sbp = electrolyte_adjusted_emax_sbp(drug.emax_sbp, drug.drug_class, patient.calcium_mgdL)

    for i in range(n_realizations):
        sensitivity = rng.lognormal(mean=0, sigma=sensitivity_variation_sigma)
        sensitivity_values[i] = sensitivity

        if pk_model == "two_compartment":
            # Individual variation is applied to the elimination rate (k10),
            # as in the one-compartment model -- consistent, for comparability.
            k10 = adjusted_k10 * rng.lognormal(mean=0, sigma=ke_variation_sigma)
            ke_values[i] = k10
            conc = plasma_concentration_two_compartment(
                t, drug.dose_mg, k10, drug.k12, drug.k21, drug.vd_central_per_kg,
                dose_mg_per_kg=drug.dose_mg_per_kg, weight_kg=patient.weight_kg,
            )
        else:
            ke = adjusted_ke_mean * rng.lognormal(mean=0, sigma=ke_variation_sigma)
            ke_values[i] = ke
            conc = get_plasma_concentration(drug, t, patient.weight_kg, ke)
        # When keo_hr/keo_sbp are defined, the heart rate and blood pressure
        # effects are computed with different effect-site (effect-compartment)
        # delays -- in reality two different effects of one drug do not peak
        # at the same moment. If they are not defined (None) the old
        # behaviour applies: a single effect curve taken directly from the
        # plasma concentration, with no delay.
        ce_hr = effect_compartment_concentration(conc, drug.keo_hr, t) if drug.keo_hr is not None else conc
        ce_sbp = effect_compartment_concentration(conc, drug.keo_sbp, t) if drug.keo_sbp is not None else conc

        effect_hr = emax_effect(ce_hr, drug.ec50, sensitivity)
        effect_sbp = emax_effect(ce_sbp, drug.ec50, sensitivity)
        hr, sbp = apply_effect_to_vitals(
            patient.baseline_hr, patient.baseline_sbp, effect_hr,
            adjusted_emax_hr, adjusted_emax_sbp, effect_fraction_sbp=effect_sbp,
        )

        # If AV-sensitive, capture the isolated hr_fraction (=hr/baseline)
        # Before the measurement noise is added -- consistent with
        # run_polypharmacy_simulation() (Suspicion E / ADR-3): the decision to
        # trigger AV block must come from the drug's real pharmacological
        # effect, not from an artefact such as simulated monitor noise (the
        # CircAdapt side has no notion of noise either).
        av_sensitive_hr_fractions = [hr / patient.baseline_hr] if drug.drug_class in AV_NODE_SENSITIVE_DRUG_CLASSES else []

        hr += rng.normal(0, measurement_noise_hr, size=t.shape)
        sbp += rng.normal(0, measurement_noise_sbp, size=t.shape)

        hr = apply_discrete_av_block(hr, patient, av_sensitive_hr_fractions)

        hr_runs[i] = hr
        sbp_runs[i] = sbp
        conc_runs[i] = conc

    return SimulationResult(t=t, hr_runs=hr_runs, sbp_runs=sbp_runs, conc_runs=conc_runs,
                             ke_values=ke_values, sensitivity_values=sensitivity_values)


def run_reference_trace(patient: Patient, drug: Drug, hours: float = 8.0,
                         n_timepoints: int = 200, pk_model: str = "one_compartment") -> dict:
    """
    Produces a single, noise-free and non-randomly-sampled reference trace
    for the "Observe the World Model" page (ke=mean, sensitivity=1.0, no
    measurement noise). While run_monte_carlo produces the distribution of
    hundreds of random realizations, this function gives a single readable,
    reproducible example of the "state + action -> new state" chain -- it is
    meant to show transparently which intermediate values each step passes
    through; it is not a statistical result.

    Returns: {"t", "conc", "effect_hr", "effect_sbp", "hr", "sbp"} -- each a
    numpy array of length n_timepoints.
    """
    t = np.linspace(0, hours, n_timepoints)

    adjusted_ke_mean = organ_function_adjusted_ke(
        drug.ke_mean, patient.renal_function, patient.hepatic_function,
        drug.renal_clearance_fraction, drug.hepatic_clearance_fraction,
    )

    if pk_model == "two_compartment":
        if drug.k10 is None:
            raise ValueError(
                f"Two-compartment PK parameters are not defined for {drug.display_name!r}."
            )
        adjusted_k10 = organ_function_adjusted_ke(
            drug.k10, patient.renal_function, patient.hepatic_function,
            drug.renal_clearance_fraction, drug.hepatic_clearance_fraction,
        )
        conc = plasma_concentration_two_compartment(
            t, drug.dose_mg, adjusted_k10, drug.k12, drug.k21, drug.vd_central_per_kg,
            dose_mg_per_kg=drug.dose_mg_per_kg, weight_kg=patient.weight_kg,
        )
    else:
        conc = plasma_concentration(
            t, drug.dose_mg, drug.ka, adjusted_ke_mean, patient.weight_kg, drug.vd_per_kg,
            dose_mg_per_kg=drug.dose_mg_per_kg,
        )

    ce_hr = effect_compartment_concentration(conc, drug.keo_hr, t) if drug.keo_hr is not None else conc
    ce_sbp = effect_compartment_concentration(conc, drug.keo_sbp, t) if drug.keo_sbp is not None else conc

    effect_hr = emax_effect(ce_hr, drug.ec50, sensitivity=1.0)
    effect_sbp = emax_effect(ce_sbp, drug.ec50, sensitivity=1.0)

    # see run_monte_carlo -- the patient's electrolyte status amplifies the
    # effect for drug classes that target the AV node/contractility.
    adjusted_emax_hr = electrolyte_adjusted_emax_hr(drug.emax_hr, drug.drug_class, patient.potassium_mEqL)
    adjusted_emax_sbp = electrolyte_adjusted_emax_sbp(drug.emax_sbp, drug.drug_class, patient.calcium_mgdL)

    hr, sbp = apply_effect_to_vitals(
        patient.baseline_hr, patient.baseline_sbp, effect_hr,
        adjusted_emax_hr, adjusted_emax_sbp, effect_fraction_sbp=effect_sbp,
    )

    return {"t": t, "conc": conc, "effect_hr": effect_hr, "effect_sbp": effect_sbp,
            "hr": hr, "sbp": sbp}


def run_polypharmacy_simulation(patient: Patient, drugs: list[Drug],
                                 n_realizations: int = 300, hours: float = 8.0,
                                 n_timepoints: int = 200,
                                 ke_variation_sigma: float = 0.25,
                                 sensitivity_variation_sigma: float = 0.30,
                                 measurement_noise_hr: float = 1.2,
                                 measurement_noise_sbp: float = 1.5,
                                 seed: int = 42,
                                 interaction_matrix: dict[tuple[int, int], float] | None = None,
                                 drug_keys: list[str] | None = None,
                                 pk_interaction_matrix: dict[tuple[str, str], float] | None = None,
                                 symmetric_interaction_terms: bool = False,
                                 ) -> SimulationResult:
    """
    Simulates a scenario in which several drugs are given at the same time
    (polypharmacy).

    Combination logic: each drug's effect on heart rate/blood pressure
    (emax * effect_fraction) is summed over all drugs and subtracted from
    the baseline value. In our delta-based model this is mathematically the
    same thing as "additive combination of drugs with the same mechanism" --
    two beta-blockers, or a beta-blocker + a vasodilator, are combined with
    the same summation rule. The real difference between them appears in the
    CircAdapt integration: because each `drug_class` targets a different
    mechanical parameter (see integrate_drug_with_circadapt.py >
    run_polypharmacy_with_circadapt), several CircAdapt parameters (e.g. both
    contractility and vascular resistance) can change at the same time.

    interaction_matrix: {(i, j): factor} -- applies an extra
        synergy/antagonism term between the i-th and j-th drug of the drugs
        list (effect_i * effect_j * factor, separately to both HR and SBP).
        Default None = purely additive (no extra synergy). E.g. {(0, 1): 0.3}
        -- an illustrative supra-additive interaction between drug 0 and
        drug 1 (to model a clinically documented situation such as the
        combined effect of a beta-blocker + digoxin on the AV node; the exact
        factor was not taken from a study, it is illustrative).

    drug_keys / pk_interaction_matrix: a PK-level (clearance/AUC) drug-drug
        interaction, separate from the PD-level interaction_matrix -- see
        pk.py > pk_interaction_adjusted_ke(), configs/drug_pk_interactions.yaml.
        drug_keys must carry the config keys in the same order as the `drugs`
        list (e.g. ["beta_bloker", "digoxin"]) -- needed to find by name
        which config record each drug corresponds to (unlike the index-based
        approach of interaction_matrix, a PK interaction depends on the
        Identity of the drug, not on its index). pk_interaction_matrix is the
        {(perpetrator, victim): auc_ratio} dict produced by
        build_pk_interaction_matrix(). If both are None (default) no PK
        interaction is applied -- the existing behaviour does not change (no
        regression). The table currently holds a single verified record:
        esmolol (beta_bloker) -> digoxin, Kessler et al. 1987 (see
        CALIBRATION_REPORT.md).

    Physiological bound: however large the total effect, heart rate/blood
    pressure cannot fall below 0 (guaranteed with np.clip) -- although
    additive effects can grow without bound mathematically, the result stays
    in a physiologically meaningful range.

    symmetric_interaction_terms (N_DRUG_AUDIT.md Suspicion B,
    RESEARCH_N_DRUG.md ADR-6): before the fix (and still, while the default
    is `False`) the interaction term has the form
    `factor * emax[a] * effect[a] * effect[b]` -- it uses only `emax[a]` and
    Ignores `emax[b]`. This is an undocumented source of asymmetry that
    depends on the `drug_a`/`drug_b` order in the YAML record (see the audit
    -- in the N=6 worst-case experiment the same two drugs produced a term of
    different magnitude when the order was swapped). When `True` the term is
    made symmetric:
    `factor * ((emax[a]+emax[b])/2) * effect[a] * effect[b]` -- the roles of
    the two drugs are now interchangeable (the a,b order does not affect the
    result).

    The default `False` was kept (the N=1/N=2 golden-snapshot behaviour does
    Not change, see tests/test_no_regression_n_drug.py) -- although this is a
    mathematical fix, the single existing PD-interaction record
    (beta_bloker->digoxin) is already used at N=2, so symmetrizing would
    change the numerical output of that scenario. The caller
    (streamlit_app.py) uses the corrected formula by passing `True` for
    combinations of N≥3 drugs -- per absolute rule #1, new behaviour only
    takes effect through an optional parameter / at N≥3.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0, hours, n_timepoints)

    hr_runs = np.zeros((n_realizations, n_timepoints))
    sbp_runs = np.zeros((n_realizations, n_timepoints))
    conc_runs = np.zeros((n_realizations, n_timepoints))  # concentration of the first drug (for reference/display)
    all_conc_runs = np.zeros((len(drugs), n_realizations, n_timepoints))  # see SimulationResult.all_conc_runs

    # see run_monte_carlo -- the patient's electrolyte status amplifies the
    # effect for drug classes that target the AV node/contractility. Computed
    # once per drug, outside the realization loop, because the patient is
    # fixed.
    adjusted_emax_hr = [electrolyte_adjusted_emax_hr(d.emax_hr, d.drug_class, patient.potassium_mEqL) for d in drugs]
    adjusted_emax_sbp = [electrolyte_adjusted_emax_sbp(d.emax_sbp, d.drug_class, patient.calcium_mgdL) for d in drugs]

    for i in range(n_realizations):
        total_hr_delta = np.zeros(n_timepoints)
        total_sbp_delta = np.zeros(n_timepoints)
        effect_hr_list = []
        effect_sbp_list = []

        for d_idx, drug in enumerate(drugs):
            sensitivity = rng.lognormal(mean=0, sigma=sensitivity_variation_sigma)
            ke = organ_function_adjusted_ke(
                drug.ke_mean, patient.renal_function, patient.hepatic_function,
                drug.renal_clearance_fraction, drug.hepatic_clearance_fraction,
            )
            # PK-level drug-drug interaction (see pk.py >
            # pk_interaction_adjusted_ke) -- applied on top of the ke already
            # adjusted for the patient's organ function. If
            # drug_keys/pk_interaction_matrix are not given (default None)
            # nothing changes.
            if drug_keys is not None and pk_interaction_matrix:
                active_perpetrators = [key for i, key in enumerate(drug_keys) if i != d_idx]
                ke = pk_interaction_adjusted_ke(ke, drug_keys[d_idx], active_perpetrators, pk_interaction_matrix)
            ke = ke * rng.lognormal(mean=0, sigma=ke_variation_sigma)

            conc = get_plasma_concentration(drug, t, patient.weight_kg, ke)
            ce_hr = effect_compartment_concentration(conc, drug.keo_hr, t) if drug.keo_hr is not None else conc
            ce_sbp = effect_compartment_concentration(conc, drug.keo_sbp, t) if drug.keo_sbp is not None else conc

            effect_hr = emax_effect(ce_hr, drug.ec50, sensitivity)
            effect_sbp = emax_effect(ce_sbp, drug.ec50, sensitivity)

            total_hr_delta = total_hr_delta + adjusted_emax_hr[d_idx] * effect_hr
            total_sbp_delta = total_sbp_delta + adjusted_emax_sbp[d_idx] * effect_sbp

            effect_hr_list.append(effect_hr)
            effect_sbp_list.append(effect_sbp)

            all_conc_runs[d_idx, i] = conc
            if d_idx == 0:
                conc_runs[i] = conc

        if interaction_matrix:
            for (a, b), factor in interaction_matrix.items():
                if symmetric_interaction_terms:
                    hr_weight = (adjusted_emax_hr[a] + adjusted_emax_hr[b]) / 2.0
                    sbp_weight = (adjusted_emax_sbp[a] + adjusted_emax_sbp[b]) / 2.0
                else:
                    hr_weight = adjusted_emax_hr[a]
                    sbp_weight = adjusted_emax_sbp[a]
                total_hr_delta = total_hr_delta + factor * hr_weight * effect_hr_list[a] * effect_hr_list[b]
                total_sbp_delta = total_sbp_delta + factor * sbp_weight * effect_sbp_list[a] * effect_sbp_list[b]

        hr = patient.baseline_hr - total_hr_delta
        sbp = patient.baseline_sbp - total_sbp_delta

        hr += rng.normal(0, measurement_noise_hr, size=t.shape)
        sbp += rng.normal(0, measurement_noise_sbp, size=t.shape)

        hr = np.clip(hr, 0, None)
        # Suspicion E / ADR-3 fix: the isolated hr_fraction of each
        # AV-sensitive drug (what would happen if that drug were given
        # Alone) -- the same per-drug multiplicative logic as in
        # integrate_drug_with_circadapt.py >
        # cumulative_av_conduction_multiplier(), now in the statistical
        # engine too.
        av_sensitive_hr_fractions = [
            (patient.baseline_hr - adjusted_emax_hr[d_idx] * effect_hr_list[d_idx]) / patient.baseline_hr
            for d_idx, drug in enumerate(drugs)
            if drug.drug_class in AV_NODE_SENSITIVE_DRUG_CLASSES
        ]
        hr = apply_discrete_av_block(hr, patient, av_sensitive_hr_fractions)

        hr_runs[i] = hr
        sbp_runs[i] = np.clip(sbp, 0, None)

    return SimulationResult(t=t, hr_runs=hr_runs, sbp_runs=sbp_runs, conc_runs=conc_runs,
                             all_conc_runs=all_conc_runs)


def run_polypharmacy_simulation_loewe(patient: Patient, drugs: list[Drug],
                                       n_realizations: int = 300, hours: float = 8.0,
                                       n_timepoints: int = 200,
                                       ke_variation_sigma: float = 0.25,
                                       sensitivity_variation_sigma: float = 0.30,
                                       measurement_noise_hr: float = 1.2,
                                       measurement_noise_sbp: float = 1.5,
                                       seed: int = 42,
                                       drug_keys: list[str] | None = None,
                                       pk_interaction_matrix: dict[tuple[str, str], float] | None = None,
                                       ) -> SimulationResult:
    """
    The Loewe additivity version of run_polypharmacy_simulation() -- the
    Monte Carlo loop (ke/sensitivity sampling, organ function adjustment,
    effect-compartment/Keo delay) is the same, only the combination step is
    Different: instead of additive summation, pd.py > loewe_combined_effect()
    is used (see that function's docstring -- why plain summation can be
    misleading when the two drugs have different Emax values, Tallarida's
    "curved isobole" warning).

    There is no interaction_matrix parameter (unlike
    run_polypharmacy_simulation) -- because Loewe additivity already
    accounts for dose equivalence, a separate manual synergy factor is
    neither needed nor meaningful. That is a PD-level (effect magnitude)
    decision -- but the PK-level (clearance/AUC) drug-drug interaction is a
    Separate mechanism and must be applied on the Loewe path too (see just
    below).

    Fix (N_DRUG_AUDIT.md Suspicion A -- ADR-2, RESEARCH_N_DRUG.md): this
    function previously had no drug_keys/pk_interaction_matrix parameters,
    i.e. the exact counterpart of the PK-DDI block of
    run_polypharmacy_simulation() (the additive path; see the
    pk_interaction_adjusted_ke call) was missing here -- which meant that the
    dose recommendation for N≥3 drugs (recommend_polypharmacy_dose_scale,
    which calls only this Loewe function) silently ignored a known PK
    interaction (e.g. esmolol->digoxin, Kessler 1987) -- the same interaction
    that is applied correctly on the additive path at N=2 was lost on moving
    to N≥3 (the Loewe path); that was a bug. It has now been fixed with
    Exactly the same logic as the additive path (simulation.py >
    run_polypharmacy_simulation). If drug_keys/pk_interaction_matrix are the
    default None (all existing call sites still are) behaviour does not
    Change -- no regression (see tests/test_no_regression_n_drug.py).

    Individual sensitivity is applied by scaling the DRUG'S own EC50
    (ec50_effective = ec50 / sensitivity) instead of multiplying the effect
    and then clipping as emax_effect() does -- because the Loewe mathematics
    assumes a valid Hill curve that never exceeds Emax; multiply-then-clip
    would break that assumption (clipping to the 0-1.3 range invalidates the
    monotonicity guarantee of the isobole equation).

    Drugs acting in opposite directions (Suspicion D / ADR-4 -> ADR-7):
    previously the emax_hr of all drugs (and, separately, their emax_sbp)
    Had to point in the same direction, otherwise loewe_combined_effect()
    raised ValueError. Now pd.py > grouped_loewe_combined_effect() is used --
    this function does not do partial grouping, it is a binary
    (all-or-nothing) switch: if the Emax sign of all drugs is the same, they
    are all combined together with loewe_combined_effect(); otherwise (if
    even a single drug points the opposite way) all drugs (including those
    pointing the same way) are combined with
    mechanistic_fraction_combined_effect() -- there is no intermediate step
    of the form "same-direction subgroup with Loewe, net effect as the sum
    across groups" (see the pd.py > grouped_loewe_combined_effect()
    docstring, ADR-7). This is not A literature method but the project's own
    engineering decision -- ValueError now occurs only when no drug is given
    or when another error comes up from the lower-level functions.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0, hours, n_timepoints)

    hr_runs = np.zeros((n_realizations, n_timepoints))
    sbp_runs = np.zeros((n_realizations, n_timepoints))
    conc_runs = np.zeros((n_realizations, n_timepoints))
    all_conc_runs = np.zeros((len(drugs), n_realizations, n_timepoints))  # see SimulationResult.all_conc_runs

    for i in range(n_realizations):
        ce_hr_list, ce_sbp_list, ec50_list, emax_hr_list, emax_sbp_list = [], [], [], [], []

        for d_idx, drug in enumerate(drugs):
            sensitivity = rng.lognormal(mean=0, sigma=sensitivity_variation_sigma)
            ke = organ_function_adjusted_ke(
                drug.ke_mean, patient.renal_function, patient.hepatic_function,
                drug.renal_clearance_fraction, drug.hepatic_clearance_fraction,
            )
            # PK-level drug-drug interaction -- exactly the same block as in
            # run_polypharmacy_simulation() (see pk.py > pk_interaction_adjusted_ke).
            # If drug_keys/pk_interaction_matrix are not given (default None) nothing changes.
            if drug_keys is not None and pk_interaction_matrix:
                active_perpetrators = [key for i, key in enumerate(drug_keys) if i != d_idx]
                ke = pk_interaction_adjusted_ke(ke, drug_keys[d_idx], active_perpetrators, pk_interaction_matrix)
            ke = ke * rng.lognormal(mean=0, sigma=ke_variation_sigma)

            conc = get_plasma_concentration(drug, t, patient.weight_kg, ke)
            ce_hr = effect_compartment_concentration(conc, drug.keo_hr, t) if drug.keo_hr is not None else conc
            ce_sbp = effect_compartment_concentration(conc, drug.keo_sbp, t) if drug.keo_sbp is not None else conc

            ce_hr_list.append(ce_hr)
            ce_sbp_list.append(ce_sbp)
            ec50_list.append(drug.ec50 / sensitivity)
            # see run_monte_carlo -- the patient's electrolyte status
            # amplifies the ceiling effect (Emax) for drug classes that
            # target the AV node/contractility.
            emax_hr_list.append(electrolyte_adjusted_emax_hr(drug.emax_hr, drug.drug_class, patient.potassium_mEqL))
            emax_sbp_list.append(electrolyte_adjusted_emax_sbp(drug.emax_sbp, drug.drug_class, patient.calcium_mgdL))

            all_conc_runs[d_idx, i] = conc
            if d_idx == 0:
                conc_runs[i] = conc

        # see pd.py > grouped_loewe_combined_effect (Suspicion D / ADR-4/ADR-7) --
        # for same-direction drugs it is numerically identical to
        # loewe_combined_effect() (a single group); for opposite-direction
        # combinations it now produces a defined result, instead of a
        # ValueError, via the mechanistic fraction product (ADR-7) that
        # mirrors CircAdapt's canonical formula.
        hr_delta = grouped_loewe_combined_effect(ce_hr_list, ec50_list, emax_hr_list, patient.baseline_hr)
        sbp_delta = grouped_loewe_combined_effect(ce_sbp_list, ec50_list, emax_sbp_list, patient.baseline_sbp)

        hr = patient.baseline_hr - hr_delta
        sbp = patient.baseline_sbp - sbp_delta

        hr += rng.normal(0, measurement_noise_hr, size=t.shape)
        sbp += rng.normal(0, measurement_noise_sbp, size=t.shape)

        hr = np.clip(hr, 0, None)
        # Suspicion E / ADR-3 fix: the isolated hr_fraction of each
        # AV-sensitive drug -- because the Loewe combination cannot be
        # decomposed per drug (the bisection is solved jointly), the
        # isolation is recomputed with emax_effect() itself
        # (sensitivity=1.0 -- ec50_list[d] is already scaled by
        # sensitivity/EC50) -- consistent with the single-drug isolation
        # logic of integrate_drug_with_circadapt.py > compute_drug_effect().
        av_sensitive_hr_fractions = [
            (patient.baseline_hr - emax_hr_list[d_idx] * emax_effect(ce_hr_list[d_idx], ec50_list[d_idx], sensitivity=1.0))
            / patient.baseline_hr
            for d_idx, drug in enumerate(drugs)
            if drug.drug_class in AV_NODE_SENSITIVE_DRUG_CLASSES
        ]
        hr = apply_discrete_av_block(hr, patient, av_sensitive_hr_fractions)

        hr_runs[i] = hr
        sbp_runs[i] = np.clip(sbp, 0, None)

    return SimulationResult(t=t, hr_runs=hr_runs, sbp_runs=sbp_runs, conc_runs=conc_runs,
                             all_conc_runs=all_conc_runs)


def build_interaction_matrix(drug_keys: list[str], interactions: list[dict]
                              ) -> dict[tuple[int, int], float]:
    """
    Converts the raw record list read from configs/drug_interactions.yaml
    with load_drug_interactions() into the {(i, j): factor} index-pair dict
    that run_polypharmacy_simulation() expects.

    drug_keys: the drug keys in the order the user selected them (e.g.
        ["digoxin", "beta_bloker"]) -- regardless of the order in which
        drug_a/drug_b are written in the interaction record, they are mapped
        correctly to their own indices as long as both are present in
        drug_keys. If no match is found (e.g. there is no record yet for the
        pair, or one of those drugs was not selected) that record is
        silently skipped -- the result may be an empty dict, which makes
        run_polypharmacy_simulation() fall back to its purely additive
        behaviour (the existing default, no regression).
    """
    key_to_index = {key: i for i, key in enumerate(drug_keys)}
    matrix: dict[tuple[int, int], float] = {}
    for record in interactions:
        a, b = record["drug_a"], record["drug_b"]
        if a in key_to_index and b in key_to_index:
            matrix[(key_to_index[a], key_to_index[b])] = record["factor"]
    return matrix


def build_pk_interaction_matrix(drug_keys: list[str], pk_interactions: list[dict]
                                 ) -> dict[tuple[str, str], float]:
    """
    Converts the raw record list read from configs/drug_pk_interactions.yaml
    with load_drug_pk_interactions() into the
    {(perpetrator_drug, victim_drug): auc_ratio} dict that
    run_polypharmacy_simulation() expects.

    It has two key differences from build_interaction_matrix() (PD level):
    1. Directional -- the (perpetrator, victim) order matters, it is not
       symmetric (esmolol affects digoxin; the reverse is not modelled).
    2. It uses the drug key (a string) instead of an index -- because
       pk_interaction_adjusted_ke() adjusts a drug's ke by looking at the
       list of "which perpetrators are active in the regimen", a name-based
       lookup is more direct than an index.

    drug_keys: the drug keys selected by the user -- unless both
        perpetrator_drug and victim_drug are present in drug_keys (e.g. if
        one of those drugs was not selected) that record is silently
        skipped; the result may be an empty dict (no PK interaction is
        applied, the existing behaviour).
    """
    key_set = set(drug_keys)
    matrix: dict[tuple[str, str], float] = {}
    for record in pk_interactions:
        perpetrator, victim = record["perpetrator_drug"], record["victim_drug"]
        if perpetrator in key_set and victim in key_set:
            matrix[(perpetrator, victim)] = record["auc_ratio"]
    return matrix


def summarize(result: SimulationResult) -> dict:
    """Extracts a meaningful clinical summary from hundreds of realizations."""
    min_hr_per_run = result.hr_runs.min(axis=1)
    return {
        "mean_min_hr": float(min_hr_per_run.mean()),
        "p5_min_hr": float(np.percentile(min_hr_per_run, 5)),
        "p95_min_hr": float(np.percentile(min_hr_per_run, 95)),
        "pct_bradycardia_risk": float((min_hr_per_run < 50).mean() * 100),
    }


def recommend_dose(patient: Patient, drug: Drug,
                    dose_min_mg: float = 1.0, dose_max_mg: float = 20.0,
                    n_candidates: int = 20, n_realizations: int = 200,
                    max_bradycardia_risk_pct: float = 5.0,
                    circadapt_results: dict | None = None,
                    max_lvedv_increase_pct: float = 20.0,
                    conservative_dose_factor: float = 0.7,
                    polypharmacy_result: SimulationResult | None = None,
                    polypharmacy_description: str = "the other drug(s)",
                    polypharmacy_risk_multiplier: float = 1.5,
                    **monte_carlo_kwargs) -> dict:
    """
    Scans different doses of the same drug and recommends the highest dose
    that keeps the bradycardia (abnormally slow heart rate) risk within the
    safe limit (default 5%) -- i.e. the logic of "the most therapeutic
    effect within the safe limit". If no dose is safe, the dose with the
    lowest risk is recommended.

    If circadapt_results is given (the dict returned by run_comparison() in
    integrate_drug_with_circadapt.py -- containing "v_base"/"v_drug"), the
    statistical risk is additionally combined with the mechanical risk
    produced by CircAdapt (LVEDV rising by more than max_lvedv_increase_pct
    relative to baseline -- the risk of excessive preload, see the
    Frank-Starling mechanism). circadapt_results must be a CircAdapt result
    that the caller (e.g. Streamlit) has already run with the dose selected
    At that moment -- this function does not run CircAdapt again in its own
    scan (because it is slow); it only evaluates the single result supplied
    from outside. If a mechanical risk is found, the statistically
    recommended dose is reduced by conservative_dose_factor and the
    rationale is returned as human-readable text.

    If polypharmacy_result is given (a SimulationResult returned by
    run_polypharmacy_simulation() -- the scenario in which this drug is given
    Together with other drug(s) the patient already takes), a "dangerous
    combination" warning is added when the bradycardia risk of that
    combination is more than polypharmacy_risk_multiplier times (default
    1.5x) the risk of this drug alone. This does not change the dose
    Automatically (which drug's dose to lower is a clinical decision, outside
    the scope of this function) -- it only adds an informative warning to the
    rationale.
    """
    candidate_doses = np.linspace(dose_min_mg, dose_max_mg, n_candidates)

    candidates = []
    for dose in candidate_doses:
        # dose_mg_per_kg=None: guarantees that the scanned absolute mg value
        # is really used -- otherwise, for a drug dosed by body weight,
        # dose_mg_per_kg would always take precedence and the dose_mg we
        # change here would be silently ignored.
        candidate_drug = replace(drug, dose_mg=float(dose), dose_mg_per_kg=None)
        result = run_monte_carlo(patient, candidate_drug, n_realizations=n_realizations,
                                  **monte_carlo_kwargs)
        candidates.append((float(dose), summarize(result)))

    safe = [c for c in candidates if c[1]["pct_bradycardia_risk"] <= max_bradycardia_risk_pct]
    if safe:
        best_dose, best_stats = max(safe, key=lambda c: c[0])
        is_safe = True
    else:
        best_dose, best_stats = min(candidates, key=lambda c: c[1]["pct_bradycardia_risk"])
        is_safe = False

    reasoning_parts = []
    # Note (translation): the Turkish sentences that remain in this function
    # and in recommend_polypharmacy_dose_scale() -- the "safe" statement, the
    # combination statements ("TEHLİKELİ KOMBİNASYON UYARISI" = dangerous
    # combination warning) and the lab warning ("LAB UYARISI") -- are compared
    # verbatim against tests/golden/n1_n2_golden_scalars.json by
    # tests/test_no_regression_n_drug.py. They must be translated together
    # with that golden file, not on their own.
    if is_safe:
        reasoning_parts.append(
            f"The statistical PK/PD model finds {best_dose:.1f} mg safe "
            f"(bradycardia risk {best_stats['pct_bradycardia_risk']:.1f}%, "
            f"threshold {max_bradycardia_risk_pct:.0f}%)."
        )
    else:
        reasoning_parts.append(
            f"None of the scanned doses falls below the {max_bradycardia_risk_pct:.0f}% "
            f"bradycardia risk threshold; the lowest-risk dose, {best_dose:.1f} mg "
            f"(risk {best_stats['pct_bradycardia_risk']:.1f}%), is recommended."
        )

    mechanical_risk = False
    lvedv_increase_pct = None
    final_dose = best_dose

    if circadapt_results is not None:
        lvedv_base = float(np.max(circadapt_results["v_base"]))
        lvedv_drug = float(np.max(circadapt_results["v_drug"]))
        lvedv_increase_pct = (lvedv_drug - lvedv_base) / lvedv_base * 100.0
        mechanical_risk = lvedv_increase_pct > max_lvedv_increase_pct

        if mechanical_risk:
            final_dose = best_dose * conservative_dose_factor
            reasoning_parts.append(
                f"WARNING: The CircAdapt simulation shows that this drug raises the "
                f"end-diastolic volume (LVEDV) by {lvedv_increase_pct:.0f}% relative to "
                f"baseline (threshold {max_lvedv_increase_pct:.0f}%) -- a risk of excessive "
                f"preload. For this reason a more cautious dose of "
                f"{final_dose:.1f} mg is recommended instead of the statistical recommendation."
            )
        else:
            reasoning_parts.append(
                f"The CircAdapt simulation shows no mechanical risk (LVEDV increase "
                f"{lvedv_increase_pct:.0f}%, threshold {max_lvedv_increase_pct:.0f}%)."
            )

    polypharmacy_risk = False
    polypharmacy_bradycardia_risk_pct = None

    if polypharmacy_result is not None:
        poly_stats = summarize(polypharmacy_result)
        polypharmacy_bradycardia_risk_pct = poly_stats["pct_bradycardia_risk"]
        solo_risk = max(best_stats["pct_bradycardia_risk"], 1e-6)  # avoid division by zero
        polypharmacy_risk = polypharmacy_bradycardia_risk_pct > solo_risk * polypharmacy_risk_multiplier

        if polypharmacy_risk:
            reasoning_parts.append(
                f"DANGEROUS COMBINATION WARNING: when given together with {polypharmacy_description}, "
                f"the bradycardia risk rises from {best_stats['pct_bradycardia_risk']:.1f}% "
                f"to {polypharmacy_bradycardia_risk_pct:.1f}% -- reducing the dose of this drug or "
                f"of the other one, or close monitoring, may be required."
            )
        else:
            reasoning_parts.append(
                f"When given together with {polypharmacy_description}, the bradycardia "
                f"risk does not increase meaningfully ({polypharmacy_bradycardia_risk_pct:.1f}%)."
            )

    # If the patient's own electrolyte status is outside the normal range
    # (independent of the drug, based only on the patient's laboratory
    # values) -- we do not compute a risk specific to this drug class, we
    # only add a general warning that informs the clinician.
    electrolyte_warning = patient.has_abnormal_electrolytes
    if electrolyte_warning:
        abnormal_notes = []
        if not (3.5 <= patient.potassium_mEqL <= 5.0):
            abnormal_notes.append(f"potassium {patient.potassium_mEqL:.1f} mEq/L (normal 3.5-5.0)")
        if not (8.5 <= patient.calcium_mgdL <= 10.5):
            abnormal_notes.append(f"calcium {patient.calcium_mgdL:.1f} mg/dL (normal 8.5-10.5)")
        reasoning_parts.append(
            f"LAB WARNING: The patient's electrolyte values are outside the normal range "
            f"({', '.join(abnormal_notes)}) -- this can independently affect the heart's conduction "
            f"velocity and/or contractility (see the CircAdapt results) and may interact "
            f"with the effect of this drug. Consider close ECG/lab monitoring."
        )

    return {
        "dose_mg": final_dose,
        "statistical_dose_mg": best_dose,
        "stats": best_stats,
        "is_safe": is_safe,
        "max_bradycardia_risk_pct": max_bradycardia_risk_pct,
        "mechanical_risk": mechanical_risk,
        "lvedv_increase_pct": lvedv_increase_pct,
        "polypharmacy_risk": polypharmacy_risk,
        "polypharmacy_bradycardia_risk_pct": polypharmacy_bradycardia_risk_pct,
        "electrolyte_warning": electrolyte_warning,
        "reasoning": " ".join(reasoning_parts),
        "candidates": candidates,
    }


def recommend_polypharmacy_dose_scale(patient: Patient, drugs: list[Drug],
                                       scale_min: float = 0.1, scale_max: float = 3.0,
                                       n_candidates: int = 20, n_realizations: int = 200,
                                       max_bradycardia_risk_pct: float = 5.0,
                                       drug_keys: list[str] | None = None,
                                       pk_interaction_matrix: dict[tuple[str, str], float] | None = None,
                                       **monte_carlo_kwargs) -> dict:
    """
    Dose recommendation for a combination of 3+ drugs -- the N-drug
    counterpart of recommend_dose(). Instead of the dose of a single drug,
    it scales the doses of all selected drugs by the same common factor
    (`scale`) and, preserving the dose ratio the user chose on the sliders,
    answers the question "by how many times can I multiply this ratio and
    still stay within the safe limit".

    Why A single common factor (the (a) vs (b) decision discussed in the
    project chat): which drug's dose stays fixed and which one changes is a
    clinical choice -- this function does not make that decision
    Automatically. The user already has a separate dose slider for each drug
    (streamlit_app.py > tab_drug); the `scale` produced by this function is
    shown as an information note above the sliders and does not change the
    Values automatically -- if they wish, the user can already produce their
    own (b) scenario by adjusting just one drug by hand.

    Method: the same pattern as recommend_dose() -- a grid scan, not
    bisection. Rationale: although the risk-scale relationship is monotonic
    in theory, the noise of Monte Carlo sampling (especially at small
    n_realizations) can break the strict monotonicity assumption that
    bisection requires -- a grid scan + choosing "the highest safe
    candidate" is more robust against this.

    Honesty about the scale_min/scale_max bounds: both of these, like
    dose_min_mg=1.0/dose_max_mg=20.0 in recommend_dose(), are arbitrary scan
    ranges that rest on no numerical or clinical justification -- they have
    no purpose other than opening a reasonable scan window between "0x" (no
    drug, trivial) and excessively large/meaningless factors. They do not
    Claim to be a clinical dose ceiling/floor.

    drug_keys / pk_interaction_matrix: passed as is to
        run_polypharmacy_simulation_loewe() (see ADR-2, N_DRUG_AUDIT.md
        Suspicion A) -- if not given (default None) the PK-level drug
        interaction is not taken into account in this dose scan (the existing
        behaviour, no regression).

    Returns: {"scale": ..., "adjusted_doses": {drug.display_name: mg, ...},
    "stats": ..., "is_safe": ..., "reasoning": ..., "candidates": [...]}
    -- for each candidate the adjusted dose of all drugs is stored in candidates.
    """
    candidate_scales = np.linspace(scale_min, scale_max, n_candidates)

    candidates = []
    for scale in candidate_scales:
        scaled_drugs = [
            replace(
                drug,
                dose_mg=float(drug.dose_mg * scale) if drug.dose_mg_per_kg is None else drug.dose_mg,
                dose_mg_per_kg=(drug.dose_mg_per_kg * scale) if drug.dose_mg_per_kg is not None else None,
            )
            for drug in drugs
        ]
        result = run_polypharmacy_simulation_loewe(patient, scaled_drugs, n_realizations=n_realizations,
                                                     drug_keys=drug_keys, pk_interaction_matrix=pk_interaction_matrix,
                                                     **monte_carlo_kwargs)
        candidates.append((float(scale), scaled_drugs, summarize(result)))

    safe = [c for c in candidates if c[2]["pct_bradycardia_risk"] <= max_bradycardia_risk_pct]
    if safe:
        best_scale, best_drugs, best_stats = max(safe, key=lambda c: c[0])
        is_safe = True
        reasoning = (
            f"The statistical Loewe additivity model finds that scaling up to "
            f"{best_scale:.2f}x while preserving the current dose ratio is safe "
            f"(bradycardia risk {best_stats['pct_bradycardia_risk']:.1f}%, threshold "
            f"{max_bradycardia_risk_pct:.0f}%)."
        )
    else:
        best_scale, best_drugs, best_stats = min(candidates, key=lambda c: c[2]["pct_bradycardia_risk"])
        is_safe = False
        reasoning = (
            f"None of the scanned dose scales (x{scale_min:.1f}-x{scale_max:.1f}) "
            f"falls below the {max_bradycardia_risk_pct:.0f}% bradycardia risk threshold; "
            f"the lowest-risk scale, x{best_scale:.2f} (risk {best_stats['pct_bradycardia_risk']:.1f}%), is recommended."
        )

    adjusted_doses = {
        drug.display_name: (drug.dose_mg_per_kg * patient.weight_kg if drug.dose_mg_per_kg is not None else drug.dose_mg)
        for drug in best_drugs
    }

    return {
        "scale": best_scale,
        "adjusted_doses": adjusted_doses,
        "stats": best_stats,
        "is_safe": is_safe,
        "max_bradycardia_risk_pct": max_bradycardia_risk_pct,
        "reasoning": reasoning,
        "candidates": candidates,
    }
