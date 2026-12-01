"""
Pharmacokinetics (PK / see Glossary) module — "How is the drug distributed
in the body and cleared from it?"

We use a one-compartment model with a closed-form solution:
The drug is absorbed (at rate ka -- the absorption/distribution rate
constant, a measure of how fast the drug mixes into the blood) -> mixes into
the blood -> is removed by elimination (at rate ke -- the elimination rate
constant, a measure of how fast the drug is removed from the body).

The patient's weight comes into play here: the volume of distribution (Vd --
a measure of how widely the drug spreads in the body) scales with weight, so
the same dose produces different concentrations in patients of different
weight. This is a real physical relationship rather than an if-else.
"""

import numpy as np


def plasma_concentration(t_hours: np.ndarray, dose_mg: float, ka: float,
                          ke: float, weight_kg: float, vd_per_kg: float,
                          dose_mg_per_kg: float | None = None) -> np.ndarray:
    """
    t_hours: time array (hours)
    dose_mg: administered dose (fixed mg) -- used if dose_mg_per_kg is not given
    ka: absorption rate constant
    ke: elimination rate constant (sampled with individual variation)
    weight_kg: the patient's weight -> determines the volume of distribution
    vd_per_kg: drug-specific volume of distribution coefficient
    dose_mg_per_kg: weight-based dose (if given, its product with
        weight_kg is used instead of dose_mg -- real clinical dosing is
        usually in mg/kg, not fixed mg)

    Returns: plasma concentration over time (mg/L)
    """
    effective_dose_mg = dose_mg_per_kg * weight_kg if dose_mg_per_kg is not None else dose_mg
    vd = vd_per_kg * weight_kg
    conc = (effective_dose_mg / vd) * (ka / (ka - ke)) * (
        np.exp(-ke * t_hours) - np.exp(-ka * t_hours)
    )
    return np.clip(conc, 0, None)


def plasma_concentration_two_compartment(t_hours: np.ndarray, dose_mg: float,
                                          k10: float, k12: float, k21: float,
                                          vd_central: float,
                                          dose_mg_per_kg: float | None = None,
                                          weight_kg: float | None = None) -> np.ndarray:
    """
    Standard two-compartment IV bolus PK solution (biexponential).

    The difference from plasma_concentration above: the drug is injected
    directly into the central compartment (the blood) -- there is no
    oral/absorption phase (ka); instead there is transfer between the
    central compartment <-> peripheral tissue (k12, k21) and elimination
    from the central compartment (k10). That is why the concentration at
    t=0 is not zero but directly dose/vd_central -- this is the physiological
    behaviour of a real IV bolus (see README.md > "Data Sources").

    t_hours: time array (hours)
    dose_mg: administered dose (fixed mg) -- used if dose_mg_per_kg is not given
    k10: elimination rate constant from the central compartment (1/hour)
    k12: transfer rate constant from the central to the peripheral compartment (1/hour)
    k21: return rate constant from the peripheral to the central compartment (1/hour)
    vd_central: central compartment volume of distribution (L) -- if
        weight_kg is given, vd_central is instead treated as an "L/kg"
        coefficient and multiplied by weight_kg (for consistency with
        vd_per_kg in plasma_concentration)
    dose_mg_per_kg: weight-based dose (if given, used instead of dose_mg)
    weight_kg: if given, vd_central is interpreted as an L/kg coefficient

    Returns: central (plasma) concentration over time (mg/L)
    """
    effective_dose_mg = dose_mg_per_kg * weight_kg if dose_mg_per_kg is not None else dose_mg
    vc = vd_central * weight_kg if weight_kg is not None else vd_central

    sum_k = k10 + k12 + k21
    disc = sum_k ** 2 - 4 * k10 * k21
    alpha = (sum_k + np.sqrt(disc)) / 2
    beta = (sum_k - np.sqrt(disc)) / 2

    c0 = effective_dose_mg / vc
    a_coef = c0 * (alpha - k21) / (alpha - beta)
    b_coef = c0 * (k21 - beta) / (alpha - beta)

    conc = a_coef * np.exp(-alpha * t_hours) + b_coef * np.exp(-beta * t_hours)
    return np.clip(conc, 0, None)


def plasma_concentration_infusion(t_hours: np.ndarray, infusion_rate_mg_hr: float,
                                   ke: float, vd_per_kg: float, weight_kg: float,
                                   infusion_duration_hr: float | None = None) -> np.ndarray:
    """
    Standard continuous IV infusion PK model -- zero-order (constant-rate)
    input + first-order (proportional to ke) elimination. The closed-form
    solution is the standard clinical pharmacokinetics textbook formula (see
    Rowland & Tozer, *Clinical Pharmacokinetics and Pharmacodynamics*; also
    Winter, *Basic Clinical Pharmacokinetics*) -- it is not an
    invented/approximate equation.

    For drugs that are given only by continuous infusion in clinical
    practice (with no real bolus dose), such as dobutamine/nitroprusside, it
    is used instead of `plasma_concentration()` (the Bateman/bolus equation
    -- starting from C=0 at t=0, peaking and then falling): during the
    infusion the concentration rises towards steady state (a plateau)
    without peaking, and after the infusion is stopped it falls with normal
    exponential elimination.

    Formula:
        Cl = ke * (vd_per_kg * weight_kg)                       (clearance)
        t <= infusion_duration_hr:  C(t) = (R/Cl) * (1 - e^(-ke*t))
        t >  infusion_duration_hr:  C(t) = C(infusion_duration_hr) * e^(-ke*(t - infusion_duration_hr))

    infusion_duration_hr=None: infinite infusion (never stopped) -- only the
    first branch is used and the second branch is never triggered (there is
    No separate code path; it is a natural limiting case of the same
    formula). As t grows, C(t) converges to the steady-state value Css=R/Cl
    (1 - e^(-ke*t) -> 1).

    Continuity (the formula does not jump at t=infusion_duration_hr): both
    branches give the same value at that point
    (Css_partial = (R/Cl)*(1-e^(-ke*T_inf))) -- this is a mathematical
    guarantee (the second branch starts from the value of the first branch
    at that moment) and it is tested.

    t_hours: time array (hours)
    infusion_rate_mg_hr: infusion rate (mg/hour) -- R
    ke: elimination rate constant (1/hour)
    vd_per_kg: drug-specific volume of distribution coefficient (L/kg)
    weight_kg: the patient's weight
    infusion_duration_hr: time at which the infusion is stopped (hours) --
        if None, infinite/continuous infusion (never stopped)

    Returns: plasma concentration over time (mg/L)
    """
    vd = vd_per_kg * weight_kg
    cl = ke * vd

    if infusion_duration_hr is None:
        return (infusion_rate_mg_hr / cl) * (1 - np.exp(-ke * t_hours))

    conc = np.where(
        t_hours <= infusion_duration_hr,
        (infusion_rate_mg_hr / cl) * (1 - np.exp(-ke * t_hours)),
        (infusion_rate_mg_hr / cl) * (1 - np.exp(-ke * infusion_duration_hr))
        * np.exp(-ke * (t_hours - infusion_duration_hr)),
    )
    return conc


def organ_function_adjusted_ke(ke_mean: float, renal_function: float = 1.0,
                                hepatic_function: float = 1.0,
                                renal_clearance_fraction: float = 0.0,
                                hepatic_clearance_fraction: float = 0.0) -> float:
    """
    Computes the effect of impaired renal (kidney) / hepatic (liver)
    function on the elimination rate (ke). Logic: only a DRUG-SPECIFIC part
    of total elimination goes through the kidneys/liver
    (renal_clearance_fraction + hepatic_clearance_fraction; the rest goes by
    other routes -- e.g. esmolol is metabolized by erythrocyte esterases
    found in the blood [enzymes inside red blood cells that break the drug
    down], independently of the kidneys/liver).
    Only that part decreases in proportion to the loss of function of the
    organ concerned; the remaining elimination route is not affected.

    renal_function/hepatic_function: 1.0 = normal, 0.0 = complete failure.
    renal_clearance_fraction/hepatic_clearance_fraction: 0.0 = the drug is
        not eliminated through this organ at all (no effect) -- e.g. both
        are 0.0 for esmolol.

    Returns: the adjusted ke (1/hour). For a drug with
        renal_clearance_fraction=hepatic_clearance_fraction=0.0, ke does not
        Change whatever renal_function/hepatic_function are (this is the
        real behaviour of esmolol -- see README.md > Data Sources).
    """
    non_renal_hepatic_fraction = 1.0 - renal_clearance_fraction - hepatic_clearance_fraction
    remaining_fraction = (
        non_renal_hepatic_fraction
        + renal_clearance_fraction * renal_function
        + hepatic_clearance_fraction * hepatic_function
    )
    return ke_mean * remaining_fraction


def pk_interaction_adjusted_ke(ke: float, victim_drug: str,
                                active_perpetrators: list[str],
                                pk_interaction_table: dict[tuple[str, str], float]) -> float:
    """
    Applies the effect that the presence of another drug has on the
    elimination rate (ke) of this drug (victim_drug) -- a PK-level
    (clearance/AUC) drug-drug interaction. It is designed to be applied on
    top of the output of `organ_function_adjusted_ke()` (the patient's
    renal/hepatic capacity first, how much the drug interaction blocks that
    capacity afterwards -- see simulation.py > run_polypharmacy_simulation).

    Mathematics: AUC (area under the curve -- total drug exposure) ∝ 1/ke
    (with the volume of distribution Vd held constant). If a "perpetrator"
    drug multiplies the AUC of victim_drug by `auc_ratio` (e.g. in Kessler
    1987 esmolol raises the digoxin AUC ~1.11-fold -- through inhibition of
    P-glycoprotein [an efflux transporter protein in the cell membrane]),
    this is mathematically equivalent to reducing ke by the same ratio:

        ke_final = ke / auc_ratio

    MULTI-PERPETRATOR skeleton (not exercised at present because the table
    holds a single record, but the architecture is not closed to it): each
    drug in active_perpetrators that has a record in pk_interaction_table
    affecting victim_drug is applied in turn (multiplicatively) with its own
    auc_ratio. This is a simple assumption of the form "if there are several
    perpetrators their effects multiply" -- real multi-drug PK interactions
    can involve non-linear effects such as saturation/competitive
    inhibition, but with the current single-record table this assumption is
    never tested/activated; it was written this way only so that it can be
    extended later without a code change.

    If victim_drug is not affected by any perpetrator in the table (or if
    active_perpetrators is empty/none of them matches), ke is returned
    Unchanged.

    pk_interaction_table: {(perpetrator_drug, victim_drug): auc_ratio} --
        see simulation.py > build_pk_interaction_matrix().
    """
    adjusted_ke = ke
    for perpetrator in active_perpetrators:
        auc_ratio = pk_interaction_table.get((perpetrator, victim_drug))
        if auc_ratio is not None:
            adjusted_ke = adjusted_ke / auc_ratio
    return adjusted_ke
