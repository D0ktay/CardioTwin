# CardioTwin

CardioTwin is a small "clinical world model": a virtual-patient simulator that
takes a patient's **state** (heart rate, blood pressure, heart mechanics),
applies an **action** (giving a drug) and computes the resulting **new state**.
It couples a PK/PD Monte Carlo simulation (PK / pharmacokinetics: how a drug is
distributed in and removed from the body; PD / pharmacodynamics: how much effect
a given drug concentration produces; Monte Carlo: repeating the calculation many
times with randomly varied inputs) with CircAdapt, an independent academic
heart-and-circulation mechanics engine, and adds an experimental neural network
(JEPA) trained to imitate CircAdapt.

**This is a research and education proof of concept. It is NOT a medical
device, it has not been clinically validated, it is not connected to real
patient data or to an EHR (electronic health record), and it must not be used
to make clinical decisions.**

The simulation is not built from if-else chains: it uses real pharmacology
equations and a real heart mechanics engine.

## Contents

- [Quick start](#quick-start)
- [Datasets and model checkpoints](#datasets-and-model-checkpoints)
- [Overview](#overview)
- [Architecture map](#architecture-map)
- [Engine 1: PK/PD](#engine-1-pkpd)
- [Monte Carlo and dose recommendation](#monte-carlo-and-dose-recommendation)
- [Engine 2: CircAdapt](#engine-2-circadapt)
- [Engineering bugs found](#engineering-bugs-found)
- [Patient and drug data](#patient-and-drug-data)
- [User interface](#user-interface)
- [Observing the world model](#observing-the-world-model)
- [Honesty and traceability](#honesty-and-traceability)
- [Tests](#tests)
- [Limitations: what it does NOT do](#limitations-what-it-does-not-do)
- [All formulas: reference](#all-formulas-reference)
- [Project layout](#project-layout)
- [N-drug (polypharmacy) generalization](#n-drug-polypharmacy-generalization)
- [JEPA: the learned world model](#jepa-the-learned-world-model)
- [Detailed reports (still in Turkish)](#detailed-reports-still-in-turkish)

---

## Quick start

CircAdapt is a compiled library whose distributor publishes wheels **only for
Linux (x86_64) and Windows**; `requirements.txt` installs it only on those two
platforms. The Streamlit app imports CircAdapt at start-up, so on macOS the app
has to run in Docker. Details and other workarounds are in
[MACOS_SETUP.md](MACOS_SETUP.md).

### macOS (Docker)

```bash
docker build -t cardiotwin .
docker run --rm -p 8501:8501 cardiotwin
```

Then open http://localhost:8501. On Apple Silicon add `--platform linux/amd64`
to both commands (the Linux CircAdapt wheel is x86_64 only; it runs under
emulation, which is slow but functional):

```bash
docker build --platform linux/amd64 -t cardiotwin .
docker run --rm --platform linux/amd64 -p 8501:8501 cardiotwin
```

The image is built from `python:3.11-slim`, installs Tesseract OCR and Poppler,
and starts `streamlit run streamlit_app.py` on port 8501. `.dockerignore` keeps
`data/`, `outputs/` and `logs/` out of the image.

### Linux / Windows

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

### Command line

```bash
python app.py --patient hasta_a --drug beta_bloker
```

`hasta_a` and `beta_bloker` are real keys in `configs/patients.yaml` and
`configs/drugs.yaml`; these identifiers are Turkish and are kept as they are
(`hasta_a` = "patient A", `beta_bloker` = the esmolol beta-blocker profile).

Optional arguments: `--n` (number of Monte Carlo trials, default 300),
`--hours` (follow-up time, default 8), several keys after `--drug` for a
multi-drug run, and `--interaction-model additive|loewe`. The command prints a
summary and writes a plot to `outputs/`. This path uses only the PK/PD engine
and does not import CircAdapt, so it also runs on macOS without Docker. Inside
the Docker image the `outputs/` directory does not exist (it is excluded by
`.dockerignore`), so create it first:

```bash
docker run --rm cardiotwin sh -c "mkdir -p outputs && python app.py --patient hasta_a --drug beta_bloker"
```

### Tests

```bash
python -m pytest tests/ -v
python -m pytest patient_profile/tests/ -v
```

Tests that run CircAdapt need a platform where CircAdapt is installed (Linux,
Windows, or the Docker image).

### Optional: patient-record extraction

The `patient_profile/` module can extract patient parameters from uploaded
documents with the Gemini API; set the `GEMINI_API_KEY` environment variable to
use it. The `pytesseract` / `pdf2image` Python packages are installed by
`requirements.txt`, but they are only needed for the OCR **fallback** path (not
the default, see `patient_profile/file_ingestion.py`). To use that fallback,
the system-level **Tesseract OCR** and **Poppler** binaries must also be
installed and on the PATH. They do not come with pip; if they are missing, the
OCR call fails at run time (for Windows see
[Tesseract installation](https://github.com/UB-Mannheim/tesseract/wiki) and
[Poppler for Windows](https://github.com/oschwartz10612/poppler-windows/releases)).
The Docker image already installs both.

## Datasets and model checkpoints

**Datasets.** The large training datasets (`data/*/dataset.npz`) are not in
git: GitHub has a hard limit of 100 MB per file and the largest dataset is
246 MB. They were published as GitHub Release assets of the **original**
repository, `D0ktay/Klinik-PKPD-World-Model-Base` (release tag
`veri-2026-08-31`), and `scripts/veri_indir.sh` downloads them from there. No
separate CardioTwin release exists.

```bash
bash scripts/veri_indir.sh              # all three (~281 MB)
bash scripts/veri_indir.sh v3_lag       # only the one used by the current model (246 MB)
```

| File | Size | Used by |
|---|---|---|
| `transient_dataset_v3_lag.npz` | 246 MB | JEPA v4 (formerly "JEPA 2.1") |
| `transient_dataset_v2_newphys.npz` | 17 MB | intermediate experiments |
| `transient_dataset_large.npz` | 17 MB | v1 / v2 / v3 |

The script uses the `gh` CLI if it is installed and otherwise falls back to a
direct `curl` download, which only works while that repository is public. Each
file is saved as `data/<name>/dataset.npz`. The data is fully synthetic
(generated with `sample_synthetic_patient`); it contains no names, dates or
file names, and `patient_id` is only an integer index. The datasets are needed
for training and for the evaluation scripts, not for running the app.

**Model checkpoints.** The JEPA tab of the app loads the checkpoints of every
selectable model version together, from these directories under `models/`:
`dynamics_jepa_goal_a0.7_l2_1e-3_seed0`,
`dynamics_jepa_transient_1560run_1560data_seed0`, `dynamics_jepa2_joint_seed0`,
`dynamics_jepa3_goal_joint_seed0`, `jepa21`,
`dynamics_jepa4_dual_stream_newphys_seed0`, and
`faz23_v5/A_temel_seed{0,1,2}` plus `faz23_v5/M_paylasilan_govde_seed{0,1,2}`.
All of them must be present; if one is missing, the JEPA tab raises an error
when a prediction is requested. The other tabs do not depend on these files.

## Overview

CardioTwin connects two different simulation engines:

- **The PK/PD engine** (written for this project) computes mathematically how
  a drug is distributed in and eliminated from the body (pharmacokinetics) and
  how strongly that affects heart rate and blood pressure (pharmacodynamics).
  It is fast, pure mathematics.
- **CircAdapt** (an independent, academic engine) simulates the actual
  mechanical behaviour of the heart with physics equations: contraction,
  valves, and the pressure-volume relationship. It is slow, but it is a real
  model of the cardiovascular system (the heart and blood vessels).

The two are connected by passing the "drug effect" number produced by PK/PD to
the corresponding CircAdapt mechanical parameter: contractility (how forcefully
the heart muscle contracts) or vascular resistance (how strongly the blood
vessels oppose blood flow). The result is an answer to "what will the heart
rate be if esmolol (a short-acting beta blocker, a drug that slows the heart)
is given" that is both statistical (hundreds of virtual-patient trials) and
mechanical (real heart physics).

## Architecture map

```
Patient / Drug (configs/patients.yaml, drugs.yaml)
        |
        +-- pk.py            concentration(t): one / two compartment
        +-- pd.py            Emax effect, Keo delay, electrolyte multipliers
        |
        +-- simulation.py                    Monte Carlo (300x), recommend_dose, run_reference_trace
        +-- integrate_drug_with_circadapt.py maps the effect onto CircAdapt (VanOsta2024) parameters
                |
                +-- clinical_metrics.py   EF / CO calculation + green/yellow/red classification
                +-- report.py             PDF report
                +-- streamlit_app.py      tabbed browser interface
```

Both engines are fed from the **same** inputs (patient, drug) but run
independently of each other: PK/PD answers in under a second, CircAdapt in a
few seconds. This speed difference drives most of the interface design
decisions (CircAdapt is always behind a button and is never triggered
automatically).

## Engine 1: PK/PD

### Pharmacokinetics (PK): how the drug is distributed and eliminated

The body is treated as a single well-mixed "bucket" (a compartment) for the
drug. There are two processes, and both follow **first-order kinetics**: the
amount that changes per unit time is proportional to the amount present at
that moment.

```
dA_depot/dt = -ka · A_depot           (amount at the absorption site decreases)
dA_body/dt  =  ka·A_depot - ke·A_body (amount in the blood: in minus out)
```

The closed-form solution of these two differential equations is:

```
C(t) = (Dose / Vd) × [ka / (ka − ke)] × (e^(−ke·t) − e^(−ka·t))
```

So the formula is not an arbitrarily chosen curve; it is the **difference of
two exponential processes**: one "coming in" (absorption, the drug entering
the bloodstream, at rate `ka`) and one "going out" (elimination, the drug being
removed from the body, at rate `ke`). Why exponential? Processes such as
filtration by the kidneys or breakdown by liver enzymes generally do not
saturate at clinical doses: the amount removed is proportional to the amount of
drug in the blood at that moment, which leads directly to exponential decay.

Because some drugs (such as esmolol) are given as an IV bolus (a single rapid
injection into a vein), a **two-compartment** model is also supported. There is
no absorption phase; instead there is transfer from the central compartment
(blood) to peripheral tissue (`k12` / `k21`) and elimination from the central
compartment (`k10`). This is a coupled 2×2 system of equations whose solution
is not one exponential but the sum of **two** (biexponential: a fast
distribution phase plus a slow elimination phase).

Renal or hepatic impairment (reduced kidney or liver function) slows the
elimination only of drugs that are cleared by that organ:
`organ_function_adjusted_ke()` lowers `ke` in proportion to the drug's
`renal_clearance_fraction` / `hepatic_clearance_fraction`. Esmolol has both set
to 0.0 because it is broken down by erythrocyte esterases (enzymes in red blood
cells) and is completely independent of kidney and liver function. This is a
deliberate modelling decision, not a forgotten field.

### Pharmacodynamics (PD): how much effect a concentration produces

The Emax formula (Emax: the maximum effect a drug can produce) is not
arbitrary. It comes from the **equilibrium kinetics of drug-receptor binding**
(mathematically the same equation as Michaelis-Menten enzyme kinetics). The
drug binds to receptors (the molecules on the cell surface that the drug
attaches to); the effect is proportional to the percentage of receptors
occupied at that moment:

```
effect_fraction = sensitivity × C / (EC50 + C)      [clipped to 0 – 1.3]
heart_rate      = baseline_heart_rate − Emax_hr  × effect_fraction_hr
blood_pressure  = baseline_pressure   − Emax_sbp × effect_fraction_sbp
```

Here `sbp` is SBP / systolic blood pressure (the pressure in the arteries at
the moment the heart contracts and pumps blood). Why does the effect flatten
towards a ceiling (`Emax`)? The number of receptors is limited: once all are
occupied, adding more drug cannot increase the effect (saturation). `EC50` is
the concentration at which half of the receptors are occupied; a low EC50 means
the receptors hold on to the drug strongly even at small amounts.

The heart-rate and blood-pressure effects can peak at **different times**. For
this there is an "effect compartment" (`Keo`) delay model: drug in the blood
does not reach the site of action (for example heart tissue) instantly, but by
diffusion.

```
Ce[i+1] = Cp[i] + (Ce[i] − Cp[i]) × e^(−keo·Δt)
```

Electrolytes (minerals dissolved in the blood, such as potassium and calcium)
also enter PD: hyperkalemia (high blood potassium) slows AV conduction (the
passing of the electrical signal from the upper to the lower chambers of the
heart), and abnormal calcium changes contractility. These two multipliers are
also passed on to the CircAdapt side.

## Monte Carlo and dose recommendation

Real patients do not respond to the same drug at the same rate. Instead of a
single "exact" number, the same patient + drug combination is run **300
times**, each time re-sampling two values at random, to produce a realistic
distribution of outcomes:

- **ke** (elimination rate): from a log-normal distribution with σ=0.25
- **sensitivity** (individual sensitivity): from a log-normal distribution
  with σ=0.30; 1.0 = the average patient

Measurement noise is added on top. The clinical summary that results: mean
lowest heart rate, the 5th–95th percentile range, and **bradycardia risk**
(bradycardia: an abnormally slow heartbeat; the percentage of trials in which
the heart rate fell below 50 bpm).

`recommend_dose()` scans 20 candidate doses in the 1–20 mg range and recommends
the **highest** dose that keeps bradycardia risk under the 5% threshold. Two
more layers are added:

- **Mechanical risk**: if a CircAdapt result is available and LVEDV (left
  ventricular end-diastolic volume, the volume of blood in the heart's main
  pumping chamber when it is fully filled) rises by more than 20% relative to
  baseline, there is a risk of "excessive preload" (preload: how much the heart
  is stretched by the blood filling it before it contracts), and the
  statistical recommendation is pulled down by ×0.7.
- **Polypharmacy and electrolyte warning**: if the patient is taking another
  drug (polypharmacy: using several drugs at the same time), or lab values are
  outside the normal range, a text warning is added as well (it does not change
  the dose automatically).

## Engine 2: CircAdapt

CircAdapt (the VanOsta2024 model) is the **independent, academic** simulation
engine used in this project. It solves contraction, valve opening and closing,
and the pressure-volume relationship with real physics equations. It models
**the whole circulation loop, not only the heart**: the 4 heart chambers
(Cavity), the systemic and pulmonary vascular beds (ArtVen; systemic: the
vessels supplying the body, pulmonary: the vessels supplying the lungs), the
valves (Valve), the timing of the cardiac cycle (Timings), and an automatic
pressure/volume balancing mechanism (PressureFlowControl / PFC, a rough analogy
of the baroreceptor reflex, the body's automatic blood-pressure regulation).
Although this project focuses on the **LV / left ventricle** (the main chamber
that pumps blood to the body), the chamber most closely watched in cardiology,
the engine itself computes the whole system.

### A different mechanism per drug class

| Drug class | Targeted CircAdapt parameter | Physiological meaning |
|---|---|---|
| `beta_blocker` | `General.t_cycle` + `Patch.Sf_act` + `Timings.c_tau_av1` | heart rate slows + contractility falls + AV conduction delay increases |
| `positive_inotrope` | `General.t_cycle` + `Patch.Sf_act` + `Timings.c_tau_av1` | heart rate changes + contractility rises + AV conduction changes in the same direction |
| `vasodilator` | `General.t_cycle` + `ArtVen.p0[0]` | heart rate changes + systemic resistance falls (contractility and AV conduction are not touched) |

A positive inotrope is a drug that makes the heart contract more forcefully; a
vasodilator is a drug that widens the blood vessels.

**Phase 5 note (`Timings.c_tau_av1`):** this parameter is the SAME channel
through which the patient's OWN electrolyte state (potassium, see
`apply_patient_electrolytes_to_circadapt`) affects conduction through the AV
node (the relay point that passes the electrical signal from the upper to the
lower heart chambers). A drug of the beta-blocker / positive-inotrope class and
hyperkalemia now really do accumulate along the same physical path; previously
(Phases 1-4) the drug effect was applied ONLY through `t_cycle`, a channel
completely independent of the patient's electrolyte state. **Honest limitation
(measured, not estimated):** CircAdapt is a 0D / lumped circulation model and
does not model the physiology of a real AV BLOCK (dropped beats, where the
signal fails to reach the lower chambers). In an isolated test, making
`c_tau_av1` 2x larger did NOT produce a visible difference in EDV; at 5x a REAL
difference was measured (EDV 120.26→135.59 mL); at 10x the model crashed
numerically. The mechanism works, but at the default patient / drug magnitudes
the change it produces stays below this visibility threshold (see
`CALIBRATION_REPORT.md` §5).

### Baseline heart rate calibration

An important real finding: for a long time CircAdapt's baseline heart rate did
not reflect the patient's **own** `baseline_hr` at all. It always started from
CircAdapt's own generic default (~70.6 bpm), and only the drug's *fractional*
effect was applied on top of that. So two patients with different baseline
heart rates started from the same baseline in CircAdapt, a silently wrong
result. The fix: `calibrate_circadapt_to_patient(model, patient)` assigns
`General.t_cycle = 60/baseline_hr` at the start of every CircAdapt run,
**before** drug, electrolyte and comorbidity effects (comorbidity: another
disease the patient has in addition).

### Clinical metrics: EF and CO

Instead of raw pressure / volume numbers, the two standard metrics that
cardiology actually uses are computed and classified as green / yellow / red:

```
EF (%)     = (EDV − ESV) / EDV × 100     normal ≥55, mildly reduced 40–54, low <40
CO (L/min) = (EDV − ESV) × HR / 1000     normal range 4–8 L/min
```

EF / ejection fraction is the percentage of blood the heart pumps out with each
beat; CO / cardiac output is the total amount of blood the heart pumps per
minute; HR is heart rate. EDV / ESV are the end-diastolic / end-systolic volume
(the highest / lowest volume, at the moment the heart has filled / emptied;
diastole is the phase in which the heart relaxes and fills, systole the phase
in which it contracts and pumps). When tested with the heart failure
comorbidity (heart failure: the heart cannot pump enough blood), EF really does
come out low (~41–44%, yellow) compared with the healthy patient (~57%, green).

## Engineering bugs found

Undocumented behaviours of CircAdapt were discovered with isolated test
scripts. All of them produced wrong results *silently* (without raising an
error).

**Parameter assignment silently reverts.** For some parameters (`Patch.Sf_act`,
`ArtVen.p0`, `Timings.c_tau_av1`), the assignment
`model[component][parameter] = array` reverted to the old value AFTER the
reassignment, without an error. Fix: only in-place mutation persists;
reassignment must not be used.

**PFC neutralizes manual changes to vascular resistance.** During
`model.run(stable=True)`, `PressureFlowControl` automatically re-adjusts the
`ArtVen` resistance to its own fixed target pressure, invisibly cancelling a
manual change to `ArtVen.p0`. Fix: `PFC.is_active = False` for acute effects;
for chronic conditions (hypertension, chronically high blood pressure) also
change `PFC.p0` proportionally (it represents a new "adapted equilibrium").

**The AV delay cannot be assigned directly.** `Timings.tau_av` is recomputed at
every step from the formula `c_tau_av0 + c_tau_av1 × t_cycle` (a "law"); a
direct assignment was silently ignored. Fix: mutate the coefficient `c_tau_av1`
instead of `tau_av` itself.

**Lesson:** never guess CircAdapt parameters; always verify them with an
isolated script (see `CLAUDE.md`).

## Patient and drug data

### Patient profiles (`configs/patients.yaml`)

| Profile | Config key | Baseline heart rate | Distinguishing feature |
|---|---|---|---|
| Patient A | `hasta_a` | 78 bpm | healthy reference patient |
| Patient B | `hasta_b` | 85 bpm | elderly, low body weight |
| Patient C | `hasta_c_hiperkalemi` | 78 bpm | hyperkalemic (kidney failure) |
| Patient D | `hasta_d_hipokalsemi` | 78 bpm | hypocalcemic (low blood calcium) |
| Patient E | `hasta_e_kalp_yetmezligi` | 88 bpm | systolic heart failure, reduced EF; the high baseline heart rate represents compensatory tachycardia (a fast heartbeat that tries to make up for the weak pumping) |
| Patient F | `hasta_f_hipertansif` | 76 bpm | chronic hypertensive heart |

### Drug profiles (`configs/drugs.yaml`)

| Drug | Config key | Class | Reference dose | Source |
|---|---|---|---|---|
| Esmolol | `beta_bloker` | beta_blocker | 0.5 mg/kg bolus | literature: FDA prescribing info |
| Nicardipine | `nicardipine` | vasodilator | 0.03 mg/kg (30 mcg/kg IV) | literature: Drugs.com / DailyMed |
| Dobutamine | `dobutamine` | positive_inotrope | 0.037 mg/kg | approximation: calibrated to a peak concentration of ~100 ng/mL |
| Digoxin | `digoxin` | positive_inotrope | 0.012 mg/kg | literature: sensitive to kidney function |
| Example Vasodilator | `vazodilator` | vasodilator | 10 mg fixed | generic example |

`configs/drugs.yaml` also contains a `sodium_nitroprusside` (vasodilator)
profile, labelled there as a bolus-equivalent approximation.

## User interface

The Streamlit interface is organized in tabs:

1. **Patient registry**: select a saved patient or create a new one, either by
   automatic extraction from uploaded documents or by entering values by hand:
   age, weight, height, baseline heart rate / blood pressure; in the advanced
   panel, kidney / liver function, electrolytes, comorbidity.
2. **Drug selection**: drug, dose (the slider range adjusts automatically to
   the weight-based reference), number of Monte Carlo trials, EC50.
3. **Simulation**: the PK/PD Monte Carlo result (heart rate / blood pressure
   distribution plot), dose recommendation, clinical summary metrics.
4. **CircAdapt results**: the real heart simulation: LV pressure, PV loop (the
   pressure-volume curve traced by the ventricle over one heartbeat), EF / CO
   assessment, data-source traceability.
5. **Observe the world model**: the page that opens up the black box, described
   below.
6. **JEPA world model (experimental)**: the learned model's prediction shown
   next to the CircAdapt result for the same trajectory, see
   [JEPA: the learned world model](#jepa-the-learned-world-model).
7. **Download report**: a PDF with a patient / drug / simulation summary and a
   fixed clinical-use warning.

## Observing the world model

The other tabs only show the RESULT; this page shows EVERY link of the
"state + action → new state" chain, without hiding anything.

```
[INPUT: patient state]  →  [PROCESSING: PK/PD (+CircAdapt)]  →  [OUTPUT: new state]
 heart rate, pressure      concentration + effect fraction     new heart rate / pressure
 weight, height            calculation                         optional EF / CO
```

4 components:

- **State table**: a sortable table showing the concentration, effect fraction,
  heart rate and blood pressure at EVERY time point of a single noise-free
  PK/PD trace produced by `run_reference_trace()`.
- **Inspect a single step**: a slider; when a time point is selected, the
  INPUT / ACTION / CALCULATION / OUTPUT chain for that moment is shown as plain
  text.
- **Inspect a Monte Carlo trial**: when one of the 300 trials is selected, it
  shows the `ke` / `sensitivity` values randomly sampled in that trial and
  their deviation from the population mean.
- **Show with the real heart model**: an optional button; it runs CircAdapt for
  only TWO reference moments (no drug / moment of peak effect) and shows an
  EDV / ESV / EF comparison. Running CircAdapt at EACH of the 200 PK/PD points
  would take minutes, so the page works with the fast PK/PD engine **by
  default** and CircAdapt is optional.

## Honesty and traceability

The source of every parameter is assigned to one of three categories and is
shown in the interface and in the PDF report:

- **Literature**: based on a published source (FDA prescribing info, DailyMed,
  RxNorm RxCUI).
- **Assumption**: the direction is based on real physiology, but the exact
  number needs calibration (for example the electrolyte slopes).
- **Patient data**: the value entered for this patient in the interface.

This classification is detailed in `CALIBRATION_REPORT.md`. Every page of every
PDF report carries a warning that cannot be removed, stating that the content
is a simulation result for education / research purposes and cannot be used for
clinical decision-making.

## Tests

```bash
python -m pytest tests/ -v
```

Coverage: correctness of the PK/PD formulas, organ-function adjustment, the
two-compartment model, Keo timing separation, the dose recommendation logic
(statistical + mechanical + polypharmacy + electrolyte), RxNorm / openFDA
verified drugs, CircAdapt baseline calibration, the EF / CO clinical metrics,
and that `run_reference_trace` is deterministic.

## Limitations: what it does NOT do

- It cannot be used for clinical decisions. It is an education / research proof
  of concept and is not integrated with real patient data or an EHR.
- The magnitudes of the electrolyte and comorbidity slopes (for example how
  much hyperkalemia slows AV conduction) are **representative**: the direction
  is real physiology, the exact number was not calibrated from a dose-response
  study.
- CircAdapt is run for only TWO reference moments, not at each of the 200 PK/PD
  time points; this is not a continuous, time-resolved heart simulation.
- The polypharmacy model rests on an additive assumption; real drug-drug
  interactions can be far more complex.
- Some drugs, such as "Example Vasodilator", are generic / for teaching and do
  not represent the calibration of a real drug.
- The model represents single-dose / bolus scenarios, not continuous infusion
  therapy (a drug dripped into a vein steadily over time). The
  "bolus-equivalent" doses used for drugs that have a maintenance infusion
  (dobutamine, nitroprusside) are approximations.

## All formulas: reference

**PK: concentration** (`pk.py > plasma_concentration`)

```
C(t) = (Dose / Vd) × [ka / (ka − ke)] × (e^(−ke·t) − e^(−ka·t))
```

**PK: two-compartment, IV bolus** (`pk.py > plasma_concentration_two_compartment`)

```
sum_k = k10 + k12 + k21
disc  = sum_k² − 4·k10·k21
α = (sum_k + √disc) / 2          β = (sum_k − √disc) / 2
C0 = Dose / Vc
A = C0·(α − k21)/(α − β)         B = C0·(k21 − β)/(α − β)

C(t) = A·e^(−α·t) + B·e^(−β·t)
```

**PK: organ-function adjustment** (`pk.py > organ_function_adjusted_ke`)

```
other_route_share = 1 − renal_share − hepatic_share
ke_adjusted = ke × (other_route_share + renal_share·kidney_function + hepatic_share·liver_function)
```

**PD: Emax/Hill model** (`pd.py > emax_effect`)

```
effect_fraction = sensitivity × C / (EC50 + C)         [clipped to 0 – 1.3]
```

**PD: from effect to vitals** (`pd.py > apply_effect_to_vitals`)

```
heart_rate     = baseline_heart_rate − Emax_hr  × effect_fraction_hr
blood_pressure = baseline_pressure   − Emax_sbp × effect_fraction_sbp
```

**PD: Keo delay filter** (`pd.py > effect_compartment_concentration`)

```
Ce[i+1] = Cp[i] + (Ce[i] − Cp[i]) × e^(−keo·Δt)
```

**PD: electrolyte multipliers** (`pd.py`)

```
AV_conduction_multiplier = 1.0 + 0.3 × max(0, K⁺ − 5.0)
contractility_multiplier = 1.0 + 0.08 × (Ca²⁺ − 9.5)
```

**Monte Carlo: random sampling** (`simulation.py > run_monte_carlo`)

```
ke          = ke_adjusted × lognormal(μ=0, σ=0.25)
sensitivity =               lognormal(μ=0, σ=0.30)
bradycardia_risk (%) = mean[ min(heart_rate_trace) < 50 bpm ] × 100
```

**Dose recommendation** (`simulation.py > recommend_dose`)

```
choose: the HIGHEST dose among the doses with risk(dose) ≤ 5%
if LVEDV_increase > 20% (mechanical risk):
    final_dose = chosen_dose × 0.7
```

**CircAdapt calibration** (`integrate_drug_with_circadapt.py > calibrate_circadapt_to_patient`)

```
General.t_cycle = 60 / patient_baseline_heart_rate
```

**CircAdapt comorbidity** (`apply_comorbidity_to_circadapt`)

```
heart_failure:   Patch.Sf_act ×= 0.6
hypertension:    ArtVen.p0[0] ×= 1.3   AND   PFC.p0 ×= 1.3
```

**Clinical metrics** (`clinical_metrics.py`)

```
EF (%)     = (EDV − ESV) / EDV × 100
CO (L/min) = (EDV − ESV) × heart_rate / 1000
```

## Project layout

```
CardioTwin/
├── app.py                             # CLI entry point
├── streamlit_app.py                   # interactive browser interface
├── Dockerfile                         # container image that runs the Streamlit app
├── test_circadapt_installation.py     # CircAdapt installation check
├── integrate_drug_with_circadapt.py   # PK/PD -> CircAdapt integration
├── transient_integration.py           # time-resolved CircAdapt trajectories (run_transient_trajectory)
├── compare_drug_classes_circadapt.py  # compares the 3 drug classes in CircAdapt
├── compare_pk_models.py               # one- vs two-compartment PK model comparison
├── plot_keo_effect_separation.py      # HR vs SBP effect timing (Keo) visualization
├── drug_lookup.py                     # fetches real drug data from RxNorm / openFDA
├── compare_polypharmacy.py            # dangerous drug combination demonstration
├── compare_n_drug_polypharmacy.py     # N-drug combination demonstration
├── compare_electrolyte_effects.py     # effect of electrolyte state on the heart
├── compare_comorbidity_effects.py     # same dose, different patient / disease profile
├── CALIBRATION_REPORT.md              # which parameter is real, which is an assumption
├── CLAUDE.md                          # project rules
├── MACOS_SETUP.md                     # macOS setup and the CircAdapt platform limitation
├── requirements.txt
├── configs/
│   ├── patients.yaml              # patient profiles
│   ├── drugs.yaml                 # drug profiles (PK/PD parameters, drug_class)
│   ├── drugs_verified.yaml        # real drugs with source traceability (RxCUI / source_url)
│   ├── drug_interactions.yaml     # known pairwise (PD-level) drug interactions
│   └── drug_pk_interactions.yaml  # PK-level (clearance / AUC) drug-drug interactions
├── src/worldmodel/
│   ├── patient.py           # Patient / Drug data models
│   ├── pk.py                # pharmacokinetics: concentration calculation
│   ├── pd.py                # pharmacodynamics: concentration -> effect
│   ├── simulation.py        # Monte Carlo engine + dose recommendation + polypharmacy
│   ├── clinical_metrics.py  # EF / CO calculation + classification
│   ├── provenance.py        # data-source traceability / audit trail
│   ├── report.py            # PDF clinical report output
│   ├── viz.py               # plot generation
│   ├── evaluation/          # ensemble, drug-coverage and paired-statistics helpers
│   └── learned_dynamics/    # JEPA: models, datasets, training and evaluation code
├── patient_profile/         # patient-record ingestion, extraction, validation, registry
├── scripts/                 # dataset generation, benchmarks and experiment scripts
├── tests/                   # unit tests, clinical-validation comparison, golden snapshots
├── models/                  # JEPA checkpoints
├── data/                    # datasets (dataset.npz files are downloaded, see above)
├── logs/                    # experiment results
└── outputs/                 # generated plots are saved here
```

In the PK-level interaction file, clearance is the rate at which the body
removes a drug and AUC (area under the curve) is the total drug exposure over
time.

---

## N-drug (polypharmacy) generalization

Initially the project worked reliably only for N=1 / N=2 drugs. Below is a
summary of the generalization work for N=1..8 drugs. The full audit
(`N_DRUG_AUDIT.md`), the literature research + architecture decision
(`RESEARCH_N_DRUG.md`, ADR-1..6) and the final report (`N_DRUG_REPORT.md`) are
in separate files.

### Chosen combination method

- **Statistical engine (HR / SBP magnitude):** Loewe additivity (dose
  equivalence, `pd.py > loewe_combined_effect`), the method in the literature
  that generalizes best to N drugs at the lowest computational cost. The
  `min(Emax)` ceiling (the SINGLE drug with the lowest ceiling determines the
  upper limit of the combination) was **not removed**: no literature method
  (MuSyC included) removes it in a way that is applicable to this project
  (lack of calibration data). Instead, the user is shown explicitly (in
  Streamlit) which drug sets the ceiling.
- **Parameter multipliers applied to CircAdapt (t_cycle / Sf_act / ArtVen.p0 /
  c_tau_av1):** per-drug, sequential multiplicative accumulation (an approach
  that matches the "product of remaining fractions" formulation of Bliss
  independence and is consistent with QSP cardiovascular practice). With N=4
  drugs it was verified at run time that all 24 permutations are completely
  order-independent.
- **Drugs acting in opposite directions** (one lowers heart rate, one raises
  it): there is no standard method in the literature. The project applies its
  own engineering decision (`pd.py > grouped_loewe_combined_effect`): drugs are
  grouped by the sign of Emax, each group is combined internally with Loewe,
  and the net result is the (signed) sum across groups. This is **not a method
  from the literature** and is labelled as such in the code and the interface.

### Critical bugs fixed

- **AV-block formula divergence** (52% measured at N=5): the AV-conduction
  multiplier of the statistical engine was aligned with CircAdapt's actual
  per-drug multiplicative formula (see the CircAdapt section,
  `av_conduction_cumulative_multiplier`).
- **Loss of PK-DDI at N≥3** (PK-DDI: a drug-drug interaction in which one drug
  changes how fast another is eliminated): the missing `drug_keys` /
  `pk_interaction_matrix` parameters were added to
  `run_polypharmacy_simulation_loewe()`.
- **t_cycle was never checked**: a generalized pre-check was added for
  CircAdapt's most fragile parameter (it crashes at 3.0x, far lower than 100x
  for `Sf_act` and 500x+ for `ArtVen.p0`)
  (`cumulative_parameter_multipliers` / `circadapt_instability_risk`).
- **Asymmetry of the PD interaction term**: symmetrized for N≥3 (the N=1/2
  behaviour is preserved by the default `symmetric_interaction_terms=False`).

### Known limitations (honestly)

- The `min(Emax)` ceiling becomes binding more often as N grows. It was not
  removed, only made visible.
- The rule for combining opposite-direction drugs does not come from the
  literature.
- The Monte Carlo (randomly sampled) path of the statistical engine uses a
  shared RNG stream, so it is NOT bit-level independent of the ORDER in which
  drugs are selected (statistically the same distribution, but not the same
  sequence). The CircAdapt side (no RNG) is fully order-independent.
- For `ArtVen.p0[0]` no crash was observed in the tested range (0.01x-500x).
  This does not mean "infinitely safe", only safe in the measured range.

For details: `N_DRUG_AUDIT.md` (audit), `RESEARCH_N_DRUG.md` (literature +
ADR), `CALIBRATION_REPORT.md` §10 (CircAdapt thresholds), `N_DRUG_REPORT.md`
(final summary).

## JEPA: the learned world model

CircAdapt is reliable but slow. **JEPA** (Joint Embedding Predictive
Architecture) is a neural network that learns from 1560 simulations produced by
CircAdapt (different patient profile × drug dose, each 40 minutes / 16 frames)
and, without knowing any physics, predicts the heart's next moment **in
embedding space** (a compact learned numerical representation, not pixel / raw
data space). It is the "JEPA world model (experimental)" tab in Streamlit. 26
trajectories were never used in training and were set aside only for testing.

Architecture: **Encoder** (state → 64-dimensional embedding), **Target
Encoder** (EMA, a slow copy that receives no gradient; the second line of
defence against collapse, the first being the variance penalty), **Predictor**
(prediction in embedding space), and a separately, supervised-trained
**Decoder** (embedding → EF, CO, heart rate, LVEDV, LVESV; LVESV is the left
ventricular end-systolic volume, the blood left in the main pumping chamber
after it has contracted). Evaluation is done by **autoregressive rollout** on
the 26 trajectories never seen in training: the model feeds its own prediction
in as the input of the next step, real data never intervenes, and MAE / R² are
measured after 16 steps (40 minutes).

### From delta prediction to a goal-conditioned architecture

The first (delta-based) `Predictor` added an unbounded "difference" with the
formula `embeddingₜ₊₁ = embeddingₜ + Predictor(embeddingₜ, actionₜ)`. For weak
/ slow actions the safest solution was to converge to delta≈0, which led to
compounding error in the autoregressive rollout: the first movement was
predicted correctly, and as the horizon grew the model drifted away from the
true curve.

At the user's suggestion (`worldmodel/learned_dynamics/model.py >
GoalConditionedPredictor`), the embedding-space counterpart of the logic that
`transient_integration.py` already uses on the CircAdapt side ("recompute the
absolute target fresh at every step, no memory of the previous step") was
implemented:

```
goalₜ = embedding_baseline + goal_net(actionₜ)
embeddingₜ₊₁ = (1-α)·embeddingₜ + α·goalₜ         (α = 0.7, fixed)
```

`embedding_baseline` is the embedding of the trajectory's pre-drug (t=0) frame
and is constant throughout the rollout. The loss function is
`MSE(predicted, TargetEnc(stateₜ₊₁)) + 0.05·mean(ReLU(1.0 - std(e)))`
(`train_jepa.py > variance_regularization`).

### Experiment log (`scripts/train_goal_jepa_experiment.py`)

1. **α + gradient clipping sweep** (α ∈ {0.3, 0.5, 0.7}): α=0.7 was best on
   final-step accuracy.
2. **Weight decay + embedding L2 penalty**: the variance penalty only set a
   LOWER bound (std≥1) and there was no upper bound; L2=1e-3 (without weight
   decay) was the best combination.
3. **Low learning rate + strong L2**: only delayed the training divergence
   (epoch 9→17), did not prevent it.
4. **Stable (EMA) target reference hypothesis** (computing
   `embedding_baseline` from the Target Encoder instead of the fast-changing
   online Encoder): REFUTED, it diverged earlier.
5. **Champion setting (α=0.7, L2=1e-3) × 3 seeds**: to confirm that the result
   was not a coincidence.

In all variants tried, training "diverges" (the loss explodes) around epoch
9-17. The root cause has not yet been fully resolved; the checkpoint at the
best val_loss is used (~10% of the 200 epochs, undertrained).

### 3-seed result (R² at minute 40, old live model vs new)

| Metric | Old | New (3-seed mean) | Note |
|---|---|---|---|
| EF | 0.990 | 0.995 | an early-peak lag was found in a real scenario |
| Heart rate | 0.977 | 0.991 | consistent, a gain in 3/3 seeds |
| LVEDV | 0.943 | 0.986 | consistent, a gain in 3/3 seeds |
| LVESV | 0.985 | 0.996 | consistent, MAE is small too |
| CO | 0.209 | -0.48 … +0.21 | varies by seed, unreliable |

### The hybrid model (v1)

When tested in a real scenario (esmolol + the default patient), two problems
hidden by the pooled R² were found: at the drug's early peak (0-5 min) **EF**
moved in the OPPOSITE direction to the true curve (the lag / overshoot effect
created by the α-blending), and **CO** was inconsistent across seeds (in 1/3
seeds it collapsed to R²=-0.475). For this reason `streamlit_app.py` **runs two
models in parallel** and merges them per field (`JEPA_FIELD_SOURCE`): **heart
rate + LVEDV + LVESV** → the new (goal-conditioned) model, **EF + CO** → the
old (delta) model (`models/dynamics_jepa_transient_1560run_1560data_seed0`).

### JEPA v3 (formerly "JEPA 3.0", 2026-08-25): goal-conditioned + joint

The hybrid solution above was a compromise that arose because two SEPARATE
gains had never been combined.
`worldmodel/learned_dynamics/train_jepa3_goal_joint.py` combines them:

1. **Goal-conditioned predictor**: the prediction is produced not by adding a
   free difference but by moving towards a target defined relative to the
   patient's OWN pre-drug state. This provides **generalization**.
2. **End-to-end (joint) decoder training**: the decoder is not trained in a
   separate phase on top of a frozen encoder; it is trained AT THE SAME TIME as
   the encoder / predictor with a single shared loss, so the scalar accuracy
   signal flows back into the encoder. This provides **scalar accuracy**.

The two turned out to be orthogonal: when combined, both gains are preserved.
`decoder_loss_weight` is critical: 1.0 is too aggressive (LVESV degrades over
the long horizon), **0.5** is best (0.3 / 0.5 / 1.0 / 2.0 were swept).

On the synthetic test set it is the **first** model to beat the "persistence"
baseline (predict nothing, copy t=0) on 5 of 5 fields and in 3 of 3 seeds.

#### Why a new benchmark was needed

The test set of `rollout_evaluate.py` comes from the SAME synthetic patient
sampler that produced the training data. This was measured to be
**misleading**: the intermediate model trained only end-to-end (JEPA v2) won on
this test set while losing on heart rate for 5 of the 6 real patients in
`configs/patients.yaml`. `scripts/real_patient_benchmark.py` was written in
response: all real patients × all supported drugs × all model variants.
**Model selection should now look at this.** Mean MAE on in-distribution drugs
(12 combinations):

| Field | v1 hybrid | v2 (joint only) | **v3 (goal+joint)** |
|---|---|---|---|
| EF | 1.142 | 0.935 | **0.819** |
| CO | 0.0031 | 0.0037 | **0.0031** |
| Heart rate | 2.012 | 2.729 | **2.007** |
| LVEDV | 2.213 | 2.198 | **1.790** |
| LVESV | 1.248 | 0.971 | **0.570** |

#### The out-of-distribution (extrapolation) trap

Peak plasma concentrations (the highest drug level reached in the blood) in the
training data lie in the range [0.0325, 0.3251] mg/L. **The peak for digoxin at
its default dose is 0.0010 mg/L, 32 times below the training minimum.** On
those combinations the error is 2-3 times that of the in-distribution drugs;
when they were mixed into the combined mean they led to the WRONG model
selection (v1 appeared to win on heart rate). The benchmark now reports the two
subsets separately, and Streamlit shows a red extrapolation warning if the
selected drug / dose is outside this range.

### Root cause of CO staying constant

The reason CO came out unreliable in every architecture is not the model but
the **data**: in the training data CO has a mean of 5.094 and a standard
deviation of 0.004 across all 780 patients, so it is effectively constant. Two
separate mechanisms, both required:

- `integrate_drug_with_circadapt.APPLY_BSA_Q0_FIX`: the target flow `q0` of
  CircAdapt's PFC (pressure-flow regulator) component was never changed, so
  every patient was calibrated to the same flow regardless of body size.
  Scaling it by the patient's BSA / body surface area (an estimate of body size
  computed from height and weight) opens up variability **between patients**.
- `transient_integration.DISABLE_PFC_DURING_DRUG`: PFC stayed ON for the
  beta-blocker / positive-inotrope classes (it was switched off only for
  vasodilators), so at every frame it pulled the flow back to its target and
  cancelled the drug's effect. Switching it off during the drug window opens up
  variability **over time**.

In a small-scale validation the two together increased the between-patient
standard deviation of CO by a factor of **28**, and CO became correlated with
body weight.

**The module-level defaults of both flags are read from ENVIRONMENT VARIABLES**
(`VIVAX_APPLY_BSA_Q0_FIX`, `VIVAX_DISABLE_PFC_DURING_DRUG`), not set as Python
constants. Reason: data generation is spread over 6 parallel workers, and
because on Windows the workers import the modules from scratch, an assignment
made in the main process does NOT reach them (this trap was fallen into once:
the generated data came out identical to the old data even with the flag
"on").

**The default is OFF**, because the JEPA models that were live at the time
(v1 / v2 / v3) were trained on data produced with the old physics. Turning a flag on without regenerating the
data makes the app compare a "ground truth" curve with NEW physics against a
model trained with OLD physics (this also happened once and the model looked
broken; it was not broken, the comparison was inconsistent). For the same
reason the physics options are also call parameters of
`run_transient_trajectory(..., apply_bsa_q0_fix=, disable_pfc_during_drug=,
effect_lag_tau_s=)`; the default (`None`) uses the module constants and
reproduces the old behaviour, and each newer model version passes its own
physics explicitly.

### JEPA v4 (formerly "JEPA 2.1", 31 August 2026): difference embedding + corrected physics

This section summarizes the comments in `streamlit_app.py` and
`JEPA_SYSTEM_REPORT.md` §18.21. v4 differs from the earlier versions in two
ways:

1. **Corrected physics.** Its training data was generated with both flags above
   plus a 40-second lag between the drug's concentration in the blood and its
   effect in tissue, and with a frame interval of 10 s instead of 150 s (241
   frames instead of 17). Measured: the between-patient difference in CO is 163
   times larger, the movement of CO over time is 19 times larger, and at the
   same CircAdapt cost (49 s vs 50 s) the movement of CO goes from 0.0113 to
   0.2046. **The 40-second lag is a REPRESENTATIVE value**: no published
   effect-compartment constant for esmolol was found.
2. **Difference embedding (D-JEPA).** The working representation is not the
   absolute embedding but the CHANGE relative to the pre-drug frame:
   `z_t = enc(s_t) − enc(s_0)`, `z_{t+1} = (1−α)·z_t + α·goal_net(a_t)`.

It is described as the first model to beat the persistence baseline on 5 of 5
fields, with LVEDV below the threshold for the first time. The report also
states that the project's own adoption threshold had **not yet been passed** at
that point: the gain is large on average, but the threshold requires
|Cliff's δ|≥0.33 in each seed separately and the weakest seed stays at 0.121 on
heart rate.

This physics is used ONLY for v4 (and v6, below). v1 / v2 / v3 were trained
with the old physics and are run with their own physics.

### JEPA v5 (formerly "JEPA 4.0", 2026-09-03): dual-stream encoder

While keeping v3's SAME predictor / decoder recipe (goal-conditioned +
end-to-end), it isolates a SINGLE variable: instead of the `Encoder` processing
the state vector (curve + patient information) in ONE MLP, `DualStreamEncoder`
(`worldmodel/learned_dynamics/model.py`) splits it into TWO SEPARATE small
networks:

1. **patient stream**: covariates that are CONSTANT throughout the trajectory,
   such as age / weight / height / baseline values (14 dimensions).
2. **dynamic stream**: the LV (left ventricle) pressure + volume curves and the
   heart rate of that frame, i.e. the part that CHANGES FROM FRAME TO FRAME
   UNDER THE DRUG'S EFFECT (200-201 dimensions).

The two streams produce separate embeddings and are merged by a single layer.
Rationale: a single MLP mixes the low-dimensional 14-dimension patient signal
with the 200+ dimension curve signal in the SAME first layer, and the
low-dimensional signal may be lost.

**Training note:** with v3's default recipe (VICReg covariance term OFF) it
diverged at epoch 2 in 3 of 3 seeds (best checkpoint at epoch 1, seriously
undertrained). Turning on the covariance term (weight 0.04, the SAME value that
was independently validated in this project for
`dynamics_jepa4_cov0.04_seed0`) removes the divergence. For this reason both v5
and the v3 baseline it is compared with were trained with the SAME covariance
weight, so that the SINGLE variable (the encoder architecture) stays isolated.

**Result (26 test trajectories, 240-step autoregressive rollout, delta
decoding, 3-seed mean±std, `scripts/faz4_jepa_rollout_eval.py`):**

| Field | v3 (+covariance, fair comparison) | **v5 (dual-stream, +covariance)** | Difference |
|---|---|---|---|
| EF | 0.2161±0.1173 | **0.2019±0.0645** | 6.6% better |
| CO | 0.0043±0.0000 | 0.0043±0.0000 | equal (data problem, see below) |
| HR | 0.4088±0.0962 | **0.3178±0.0644** | 22.3% better |
| EDV | 0.8882±0.3034 | 0.8871±0.2498 | ~equal (0.1%) |
| ESV | 0.4779±0.1117 | **0.4366±0.1093** | 8.6% better |

A clear improvement on 3 of the 5 fields, practical equality on 2, and NO
regression on any field. In addition, the across-seed std of v5 is NOTICEABLY
LOWER than v3's on EF and HR (e.g. HR 0.096 → 0.064), so dual-stream is better
not only on average but also in seed consistency. CO staying constant in both
is not an architectural problem; see "Root cause of CO staying constant" (CO is
almost constant in the training data).

#### v5 with the corrected CO / LVESV physics (2026-09-03, addendum)

At the user's request, the TWO flags of JEPA v4 that correct cardiac output /
LVESV (`apply_bsa_q0_fix`, `disable_pfc_during_drug`) were also added to v5.
Both v3 and v5 (both with covariance=0.04, 3 seeds) were retrained on
`data/transient_dataset_v2_newphys` (generated with these two flags, but
WITHOUT JEPA v4's THIRD flag, the 40 s effect lag, and without the 10 s frame
interval: still at the old 150 s frame interval; this dataset had been prepared
for v3 in `YENI_FIZIGE_GECIS.md` but had never gone live).

**Result (156 test trajectories, same protocol):**

| Field | v3 (new physics, +covariance) | **v5 (new physics, dual-stream, +covariance)** | Difference |
|---|---|---|---|
| EF | 0.0485±0.0038 | **0.0436±0.0019** | 10.1% better |
| CO | 0.0138±0.0021 | **0.0134±0.0011** | 2.9% better |
| HR | 0.1197±0.0219 | 0.1188±0.0322 | ~equal (0.8%) |
| EDV | 0.1590±0.0153 | **0.1474±0.0093** | 7.3% better |
| ESV | 0.1075±0.0061 | **0.0945±0.0091** | 12.1% better |

UNLIKE the old-physics comparison (above), here **CO improves too** (with the
old physics it could not be distinguished because the data held CO almost
constant): a clear gain on 4 of the 5 fields, practical equality on 1 (HR), and
**no regression on any field**. The v5 option in Streamlit uses THIS model
(`dynamics_jepa4_dual_stream_newphys_seed0`) and generates its own separate
CircAdapt reference (`JEPA4_APPLY_BSA_Q0_FIX` /
`JEPA4_DISABLE_PFC_DURING_DRUG`); the reference can be shared NEITHER with that
of v1 / v2 / v3 (old physics) NOR with that of JEPA v4 (full new physics + 10 s
frames).

**Name collision note:** EARLIER in this project a SEPARATE "v4" attempt had
been made (`dynamics_jepa4_cov0.04_seed0`: v3 + the covariance term, with the
SAME `Encoder` architecture, single-stream only; see `JEPA_SYSTEM_REPORT.md`
§10 and `"v4_cov"` in `scripts/real_patient_benchmark.py`), but that model was
never added to Streamlit. The dual-stream model is NOT THE SAME as that one; to
keep them apart it is labelled "v4_dual_stream" in the code (this is the
internal name; the name shown to the user is "JEPA v5").

### JEPA v6 (9 September 2026): seed ensemble + field-selective readout

This section summarizes the comments and interface text in `streamlit_app.py`.
v6 does not introduce a new architecture. It uses 6 independently trained
checkpoints with the SAME physics and the SAME difference-embedding recipe as
JEPA v4: 3 trainings of the v4 model itself (group "A") and 3 trainings of a
variant that differs only in giving the EDV / ESV output a small extra
correction from the patient's constant information (age / weight / baseline
values; group "M"). The predictions are averaged in physical units (not in
embedding space); EDV / ESV are read from group M and EF / CO / heart rate from
group A. Measured on the 6 real patients with a beta blocker (run with
CircAdapt in Docker): the ESV error fell from 72% to 48% of the persistence
error and the EDV error from 32% to 25%; EF / CO / heart rate show NO change.
v6 is the first option in the app's model selector and is marked as
recommended there.

### Version names

The version names shown to the user were renumbered on 2026-09-04. Only the
displayed names changed; internal variable names, dispatch keys and checkpoint
directory names keep the old numbering.

| Displayed name | Earlier name | Internal key / checkpoint directory |
|---|---|---|
| Hybrid (v1) | v1 | `v1_hibrit`; `dynamics_jepa_goal_a0.7_l2_1e-3_seed0` + `dynamics_jepa_transient_1560run_1560data_seed0` |
| JEPA v2 | JEPA 2.0 | `v2_joint`; `dynamics_jepa2_joint_seed0` |
| JEPA v3 | JEPA 3.0 | `v3_goal_joint`; `dynamics_jepa3_goal_joint_seed0` |
| JEPA v4 | JEPA 2.1 | `jepa21`; `models/jepa21` |
| JEPA v5 | JEPA 4.0 (dual-stream) | `v4_dual_stream`; `dynamics_jepa4_dual_stream_newphys_seed0` |
| JEPA v6 | (new) | `v6`; `models/faz23_v5/` |

### Known limitations (honestly)

- Training of JEPA v3 diverges around epoch 9-12. Gradient clipping (it only
  postponed the divergence by 3 epochs) and a lower learning rate (it both
  diverged and made the results worse) were TRIED; neither solved it. Because
  the model has already converged in the first ~8 epochs and the best
  checkpoint is saved before the divergence, early stopping solves this in
  practice.
- Until the data is regenerated, CO prediction is not reliable in any
  architecture (see the root cause section above; this applies to the models
  trained on the old-physics data).
- In single-trajectory tests R² can be misleading when the variance of the true
  values is low (for example a drug effect that decays quickly); MAE should be
  looked at as well (see the warning box in the Streamlit JEPA tab).
- The models were trained only with drugs of the **beta-blocker** and
  **positive-inotrope** classes; digoxin, although it is in this class, is
  effectively out of distribution because of its dose range.
- The JEPA models are for research / demonstration only and are not intended
  for production or decision support.

Detailed experiment results: `logs/SUMMARY_1560.md`,
`logs/real_patient_benchmark.json`, `proje_detayli_anlatim.html` section 8.

## Detailed reports (still in Turkish)

The following documents have not been translated yet.

| File | Content |
|---|---|
| `CALIBRATION_REPORT.md` | Which parameters come from the literature and which are assumptions; clinical validation results; CircAdapt crash thresholds |
| `JEPA_SYSTEM_REPORT.md` | Full system report of the JEPA world model: data pipeline, architecture, losses, evaluation protocols, refuted ideas |
| `VALIDATION_LOG.md` | Measured result of each item of the validation plan (data validity, statistical evaluation, regeneration with new physics) |
| `YENI_FIZIGE_GECIS.md` | Checklist and measured effects of switching to the new physics |
| `V5_GELISTIRME_RAPORU.md` | Development research and plan for v5 (the dual-stream encoder) |
| `N_DRUG_AUDIT.md` | Audit of the behaviour with N≥3 drugs |
| `RESEARCH_N_DRUG.md` | Literature research and architecture decision record for the N-drug combination method |
| `N_DRUG_REPORT.md` | Final report of the N-drug generalization |
| `DEVIR_RAPORU.md` | Handover report between working sessions: measurements, refuted ideas, pitfalls |
| `PROJE_TARIHCESI.md` | Chronological history of the whole project |
| `logs/SUMMARY_1560.md` | Summary of the 1560-trajectory retraining experiments |
| `proje_detayli_anlatim.html` | Detailed illustrated walkthrough of the project |
