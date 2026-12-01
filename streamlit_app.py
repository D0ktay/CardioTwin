"""
Interactive demo -- for showing live in an interview.

Run:
    streamlit run streamlit_app.py

Change the weight, dose and number of trials with the sliders and show the
plot changing instantly -- this is the most effective way to prove live
that "the patient's weight really does change the result".

The page is not one long flow; it is split into 6 tabs (Patient Record / Drug
Selection / Simulation / CircAdapt Results / Observe the World Model / Download
Report) -- each tab's widgets return ordinary Python variables, so the data
flow between tabs (patient/drug/sim) is unchanged.

The "Patient Record" tab combines both selecting a patient (reloading a patient
previously saved to disk -- patient_records/saved_patients.json) and creating a
new patient (automatic extraction from a PDF AND/OR manual slider entry) in a
single place -- there used to be a separate "Patient Entry" tab, which was
removed at the user's request (see patient_registry.py).
"""

import sys
import os
import tempfile
from dataclasses import replace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "scripts"))

import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import torch

# patient_profile/llm_extraction.py reads the Gemini client key only from
# os.environ ("GEMINI_API_KEY") -- values entered in Streamlit Cloud's "Secrets"
# panel land in st.secrets first; top-level (section-less) keys are usually
# mirrored into os.environ automatically, but that is not guaranteed in every
# version/configuration. We bridge it explicitly here so it works however it
# is defined in secrets.toml (top-level or under a [section]).
if "GEMINI_API_KEY" not in os.environ:
    try:
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass

from worldmodel.patient import Patient, load_drugs, load_drug_interactions, load_drug_pk_interactions
from worldmodel.simulation import (
    run_monte_carlo, run_polypharmacy_simulation, run_polypharmacy_simulation_loewe,
    build_interaction_matrix, build_pk_interaction_matrix, summarize, recommend_dose, run_reference_trace,
    recommend_polypharmacy_dose_scale,
)
from worldmodel.viz import plot_results
from worldmodel.provenance import provenance_report, SOURCE_TYPE_LABEL
from worldmodel.report import export_report
from worldmodel.clinical_metrics import ejection_fraction, cardiac_output, classify_cardiac_function
from worldmodel.evaluation.ensemble import (
    ensemble_statistics, disagreement_level, format_disagreement_message,
)
from worldmodel.evaluation.drug_coverage import assess_drug
from integrate_drug_with_circadapt import (
    run_comparison, run_polypharmacy_comparison, build_comparison_figure,
    run_baseline, lv_pressure_volume,
)
from circadapt.error import CircAdaptException
from patient_profile.file_ingestion import ingest_files, FileIngestionError
from patient_profile.llm_extraction import (
    extract_patient_profile_from_text, extract_patient_profile_from_pdf_bytes, LLMExtractionError,
)
from patient_profile.temporal_merge import merge_profiles
from patient_profile.review_data import build_review_screen, confirm_and_apply, REQUIRED_FIELD_NAMES
from patient_profile.schema import PatientCoreParameters, PatientProfile, ExtractedField
from patient_profile.ui_support import (
    widget_kind_for_field, select_options_with_unknown, select_index_for_value,
    hash_uploaded_files, build_confirmed_patient_params, resolve_conflicts_overridden_by_edits, UNKNOWN_OPTION,
)
from patient_profile.patient_registry import load_saved_patients, save_patient_record, delete_patient_record
from generate_dynamics_dataset import resample_trajectory
from transient_integration import (
    run_transient_trajectory, TransientTrajectoryResult, SUPPORTED_DRUG_CLASSES,
)
from worldmodel.learned_dynamics.model import (
    Encoder, Predictor, GoalConditionedPredictor, DecoderHead, predict_next_embedding, get_device,
    DualStreamEncoder,
)
from worldmodel.learned_dynamics.model_v5 import SharedTrunkCovariateDecoderHead
from worldmodel.pk import plasma_concentration
from worldmodel.learned_dynamics.state_repr import (
    build_patient_covariate_vector, build_state_vector, NormStats, SCALAR_TARGET_FIELDS,
    PATIENT_COVARIATE_DIM,
)

st.set_page_config(page_title="CardioTwin", layout="wide")


# Step 6 -- caching the expensive N-drug CircAdapt calls. It was verified at
# Run time that CircAdapt's per-drug multiplicative accumulation is order
# Independent (N_DRUG_AUDIT.md Suspicion G, tests/test_n_drug_circadapt.py) --
# i.e. "same set of drugs, different selection order" must produce the same
# result and use the same cache entry. The order the user selected is not used
# Directly as the cache key -- the drugs are sorted by a deterministic key and
# computed in that order (the result is the same anyway), then `drug_effects`
# is mapped back to the caller's original order.
def _drug_sort_key(d):
    return (d.display_name, round(d.dose_mg, 6), round(d.ec50, 8))


@st.cache_data(show_spinner=False)
def _cached_polypharmacy_comparison_sorted(patient, drugs_sorted):
    return run_polypharmacy_comparison(patient, list(drugs_sorted))


def cached_run_polypharmacy_comparison(patient, drugs):
    order = sorted(range(len(drugs)), key=lambda i: _drug_sort_key(drugs[i]))
    drugs_sorted = tuple(drugs[i] for i in order)
    result = dict(_cached_polypharmacy_comparison_sorted(patient, drugs_sorted))
    inverse = [0] * len(order)
    for sorted_pos, original_idx in enumerate(order):
        inverse[original_idx] = sorted_pos
    result["drug_effects"] = [result["drug_effects"][inverse[i]] for i in range(len(drugs))]
    return result


@st.cache_data(show_spinner=False)
def cached_run_comparison(patient, drug):
    return run_comparison(patient, drug)

st.markdown("""
<style>
/* Clinical look: flat surfaces, one accent colour, readable line lengths. */
.block-container { padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1280px; }
header[data-testid="stHeader"] { background: transparent; }

.ct-banner {
    display: flex; align-items: center; gap: 0.9rem;
    padding: 0.2rem 0 1.1rem 0; margin-bottom: 0.6rem;
    border-bottom: 1px solid #DCE4E6;
}
.ct-banner .mark {
    width: 38px; height: 38px; flex-shrink: 0; border-radius: 9px;
    background: #0E6E73; color: #FFFFFF; display: flex; align-items: center;
    justify-content: center; font-size: 0.92rem; font-weight: 700; letter-spacing: 0.03em;
}
.ct-banner h1 {
    font-size: 1.3rem; line-height: 1.2; margin: 0; padding: 0;
    font-weight: 650; letter-spacing: -0.01em; color: #10282D;
}
.ct-banner p { margin: 0.1rem 0 0 0; font-size: 0.86rem; color: #5A6E75; }
.ct-tag {
    margin-left: auto; font-size: 0.74rem; font-weight: 600; color: #0E6E73;
    background: #E6F1F1; border: 1px solid #CBE1E2;
    padding: 0.28rem 0.7rem; border-radius: 999px; white-space: nowrap;
}

/* Tabs */
div[data-testid="stTabs"] [data-baseweb="tab-list"] { gap: 0.35rem; }
div[data-testid="stTabs"] [data-testid="stTab"] { padding: 0.55rem 0.7rem; }
div[data-testid="stTabs"] [data-testid="stTab"] p { font-size: 0.93rem; font-weight: 500; }
div[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] p { font-weight: 650; }

/* Headings and body text */
h2, h3 { color: #10282D; font-weight: 650; letter-spacing: -0.01em; }
h3 { font-size: 1.3rem; padding-top: 0.6rem; }
div[data-testid="stCaptionContainer"] p { max-width: 120ch; line-height: 1.55; color: #5A6E75; }
hr { margin: 1.6rem 0 1.2rem 0; border-color: #E3EAEC; }

/* Cards: metrics, bordered containers, expanders, alerts */
div[data-testid="stMetric"] {
    background: #FFFFFF; border: 1px solid #DCE4E6; border-radius: 10px;
    padding: 0.8rem 1rem;
}
div[data-testid="stMetricLabel"] p { font-size: 0.8rem; color: #5A6E75; }
div[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; color: #10282D; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 10px; }
div[data-testid="stExpander"] details { border-radius: 10px; border-color: #DCE4E6; }
div[data-testid="stExpander"] summary p { font-weight: 600; }
div[data-testid="stAlert"] { border-radius: 10px; }
div[data-testid="stDataFrame"] { border-radius: 10px; }

/* Controls */
div[data-testid="stButton"] button, div[data-testid="stDownloadButton"] button {
    border-radius: 8px; font-weight: 600;
}
div[data-testid="stFileUploaderDropzone"] { border-radius: 10px; }
label[data-testid="stWidgetLabel"] p { font-weight: 500; }

@media (max-width: 760px) {
    .ct-banner { flex-wrap: wrap; }
    .ct-tag { margin-left: 0; white-space: normal; }
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="ct-banner">
    <div class="mark">CT</div>
    <div>
        <h1>CardioTwin</h1>
        <p>Virtual patient drug simulation: PK/PD, CircAdapt cardiovascular mechanics, and a learned world model</p>
    </div>
    <div class="ct-tag">Research and education only &middot; not a medical device</div>
</div>
""", unsafe_allow_html=True)

base_dir = os.path.dirname(__file__)
all_drugs = load_drugs(os.path.join(base_dir, "configs", "drugs.yaml"))
all_drug_interactions = load_drug_interactions(os.path.join(base_dir, "configs", "drug_interactions.yaml"))
all_pk_drug_interactions = load_drug_pk_interactions(os.path.join(base_dir, "configs", "drug_pk_interactions.yaml"))

DRUG_CLASS_LABELS = {
    "beta_blocker": "Beta-blocker",
    "vasodilator": "Vasodilator",
    "positive_inotrope": "Positive inotrope",
}
COMORBIDITY_OPTIONS = {
    "None (healthy)": None,
    "Systolic heart failure": "heart_failure",
    "Chronic hypertension": "hypertension",
}

# On the review screen, a short display name for some fields instead of the
# (long, parenthetically explained) description in schema.py -- the explanation
# is still shown in full in the widget's help= text, it is not lost.
FIELD_DISPLAY_LABELS = {
    "sex": "Sex",
    "known_av_block_degree": "Known AV Block Degree",
}

# Exactly the same values as the existing (unchanged) fixed defaults of the
# sliders in the "Patient Record" tab -- this is the fallback when neither a
# PDF confirmation nor a saved patient is selected. The "no patient data"
# fallback (base_pk_params) inside AdjustedPatientParams'
# apply_patient_covariates() uses the same numbers too -- a single source, so
# there is no risk of inconsistent defaults in two separate places.
DEFAULT_BASE_PK_PARAMS = {
    "weight_kg": 76.0, "renal_function": 1.0, "hepatic_function": 1.0,
    "baseline_hr": 78.0, "baseline_sbp": 125.0, "baseline_dbp": 80.0,
    "potassium_mEqL": 4.25, "calcium_mgdL": 9.5,
}

# JEPA -- hybrid model selection. The "goal-state" (goal-conditioned)
# architecture (see the GoalConditionedPredictor docstring in
# worldmodel/learned_dynamics/model.py) consistently beats the old (delta-
# Predictor) model on HR/LVEDV/LVESV across 3 seeds -- but on EF, at
# early-peak moments (e.g. the first ~5 minutes of Esmolol), it moves in the
# Opposite direction to the true curve (the lag/overshoot effect created by
# the fixed α=0.7 blend) and CO is inconsistent across seeds -- so for EF and
# CO the old (delta-based) model is still used; only HR/LVEDV/LVESV are taken
# from the new model. This per-field split is controlled by JEPA_FIELD_SOURCE.
JEPA_MODEL_DIR_GOAL = os.path.join(base_dir, "models", "dynamics_jepa_goal_a0.7_l2_1e-3_seed0")
JEPA_MODEL_DIR_DELTA = os.path.join(base_dir, "models", "dynamics_jepa_transient_1560run_1560data_seed0")
JEPA_FIELD_SOURCE = {"ef": "delta", "co": "delta", "hr": "goal", "edv": "goal", "esv": "goal"}

# Version naming (2026-09-04): the JEPA version names shown to the user were
# renumbered JEPA 2.0/3.0/2.1/4.0(dual-stream) -> JEPA v2/v3/v4/v5 (v1 stayed
# the same). In the comments/UI below, "v4" now refers to the old JEPA 2.1
# (jepa21) and "v5" to the old JEPA 4.0/dual-stream. This is only the display
# name -- internal variable names (JEPA_MODEL_DIR_V21, JEPA_MODEL_DIR_V4,
# dispatch keys such as "jepa21", "v4_dual_stream") and checkpoint folder
# names (e.g. models/jepa21) keep the old numbering; this is here as a
# reminder in case it gets confusing when reading the code.

# JEPA v2 (2026-08-25) -- a single model, an "end-to-end" (joint) architecture
# in which encoder+predictor+decoder are trained with one shared loss
# (embedding-MSE + decoder scalar-MSE together, see the docstring of
# worldmodel/learned_dynamics/train_jepa2_joint.py) instead of two separate
# phases. Measured on 3 seeds: on HR/LVEDV it always beats the persistence
# baseline (predicting nothing and just copying t=0) by a clear margin, and on
# EF it does so on 2/3 seeds -- a threshold the hybrid (v1) model could not
# reach on any field. CO is still weak -- this is not a training-recipe
# problem; it comes from CO being almost constant across all 780 patients in
# `data/transient_dataset_large/dataset.npz` (CircAdapt's PFC component
# calibrates every patient to the same flow target) -- this data problem has
# not yet been fixed and the data regenerated, and JEPA v2 was still trained
# on that old data. See project memory.
JEPA_MODEL_DIR_V2 = os.path.join(base_dir, "models", "dynamics_jepa2_joint_seed0")

# JEPA v3 (2026-08-25) -- the best measured model, the application default.
# It combines v1's "goal-state" (goal-conditioned) predictor with v2's
# end-to-end (joint) decoder training -- see the docstring of
# worldmodel/learned_dynamics/train_jepa3_goal_joint.py.
# The first model to beat the persistence baseline on 5 of 5 fields, on 3 of 3
# seeds, on the synthetic test set; on the real-patient benchmark (6 patients
# x 3 drugs, scripts/real_patient_benchmark.py) it is by far the best on
# EF/EDV/ESV, tied-best on CO, and practically equal to v1 on heart rate --
# i.e. v2's heart-rate regression disappears while the scalar-accuracy gain is kept.
JEPA_MODEL_DIR_V3 = os.path.join(base_dir, "models", "dynamics_jepa3_goal_joint_seed0")

# JEPA v5 -- DUAL-STREAM ENCODER (2026-09-03). The same training loop as v3
# (goal-state predictor + end-to-end decoder), with a single changed
# variable: `DualStreamEncoder`, which processes the state vector in two
# Separate streams instead of one MLP (see worldmodel/learned_dynamics/model.py).
# One stream handles only the patient covariates (age/weight/baseline values --
# Constant throughout the trajectory), the other only the trajectory/heart-rate
# dynamics (LV pressure + volume curves + that frame's heart rate -- changing
# From frame to frame under the DRUG'S effect); they are then merged by a
# single layer. Rationale: a single MLP mixes the 14-dimensional patient signal
# with the 200+-dimensional curve signal in the same first layer -- the
# low-dimensional patient information can get lost in the high-dimensional
# curve noise.
#
# Training note: with v3's default recipe (covariance term off) it diverged at
# epoch 2 on 3 of 3 seeds (best checkpoint at epoch 1 -- severely
# under-trained). With the fix documented by `train_jepa3_goal_joint.py`
# Itself (the VICReg covariance term, weight 0.04 -- the same value already
# validated in this project for `dynamics_jepa4_cov0.04_seed0`) the divergence
# disappeared and the best checkpoint moved from epoch 1 to epoch 5+. So this
# model was trained with the covariance term on -- in this respect it differs
# from v3's default configuration in Streamlit (covariance off); keep that in
# mind when interpreting the comparison.
#
# Name collision warning: a separate "v4" experiment had been run EARLIER in
# this project (`dynamics_jepa4_cov0.04_seed0` -- v3 + covariance term, with
# the same encoder architecture; see JEPA_SYSTEM_REPORT.md §10) but it was
# never added to Streamlit. To avoid confusion with that model, this model is
# labelled "v4_dual_stream" here and in model_config.json (internal name; its
# display name is now JEPA v5).
#
# New physics (2026-09-03, added at the user's request): v5 (dual-stream) was
# trained on the `transient_dataset_v2_newphys` data generated with the two
# flags of JEPA v4 (difference embedding, formerly JEPA 2.1) that fix cardiac
# output/LVESV (`apply_bsa_q0_fix`, `disable_pfc_during_drug` -- see the
# comment above JEPA_MODEL_DIR_V21, "PFC flow target q0 scaled to the patient's
# body surface area" and "PFC off during the drug window") -- but it does not
# have JEPA v4's third flag (the 40 s effect-compartment lag,
# `effect_lag_tau_s`) or the frame-interval change (150 s -> 10 s) -- v5 is
# still on the same 150 s frame interval as v1/v2/v3, in the same data regime
# as the `dynamics_jepa3_v2newphys_*` migration prepared in
# `YENI_FIZIGE_GECIS.md` (but never taken live). Therefore v5's CircAdapt
# reference cannot be shared with that of v1/v2/v3 (the physics differs) and
# Cannot be shared with JEPA v4's either (the frame interval differs) -- it
# generates its own separate reference (see the dispatch inside tab_jepa,
# `JEPA4_APPLY_BSA_Q0_FIX`).
JEPA_MODEL_DIR_V4 = os.path.join(base_dir, "models", "dynamics_jepa4_dual_stream_newphys_seed0")
JEPA4_APPLY_BSA_Q0_FIX = True
JEPA4_DISABLE_PFC_DURING_DRUG = True

# --- JEPA v4 (formerly: JEPA 2.1, 31 August 2026) ----------------------
# What sets this version apart from the EARLIER ones is not just the weights
# but the physics it was generated with. Three fixes were measured together:
#   * BSA/q0     : the PFC flow target is scaled to the patient's body
#                  surface area (previously a fixed 5.10 L/min for all
#                  patients). Between-patient CO difference 163x.
#   * PFC off    : the pressure-flow regulator is off during the drug window
#                  (when on, it cancelled out the drug's effect). CO movement
#                  over time 19x.
#   * effect lag : a 40 s lag between the drug's concentration in the blood
#                  and its effect in the tissue (illustrative value).
# In addition the frame interval went 150 s -> 10 s (17 frames -> 241 frames).
# Measured: the same CircAdapt cost (49 s vs 50 s) but CO movement 0.0113 -> 0.2046.
#
# Important: this physics is used only for JEPA v4. v1/v2/v3 were trained with
# the old physics and are run with their own physics -- flipping the flags
# globally would silently break those three models (the model would be
# produced with one physics and the CircAdapt curve it is compared against
# with another).
JEPA_MODEL_DIR_V21 = os.path.join(base_dir, "models", "jepa21")
JEPA21_WINDOW_MIN = 40.0
JEPA21_FRAME_INTERVAL_MIN = 10.0 / 60.0     # 10 seconds
JEPA21_EFFECT_LAG_TAU_S = 40.0
JEPA_WINDOW_MIN = 40.0

# JEPA v6 (9 September 2026) -- seed ensemble (using the predictions of several
# independent training runs together) + FIELD-SELECTIVE readout. It uses 6
# independent checkpoints trained with the same physics and the same D-JEPA
# (difference-embedding) recipe as JEPA v4 -- neither invents a new
# architecture; they are 3 independent training runs each of JEPA v4 itself
# (group "A") and of a variant (group "M") that differs from it in one thing
# only: it feeds the patient's fixed information such as age/weight/baseline
# values (covariates) into the EDV/ESV output as a small extra correction.
#
# Why two separate groups, why average: models trained 3 times with the same
# recipe come out close to each other but not exactly identical (because of
# the randomness in training); averaging the predictions of these 3 models in
# Physical units (not in embedding space) is more accurate than a single model
# because the errors partly cancel each other out (measured, see DEVIR_RAPORU
# Appendix 5). Group "M", in turn, adds patient information only to the
# EDV/ESV output (the left ventricle's end-of-filling/end-of-emptying volumes,
# mL) -- it was measured that this information does not help on EF/CO/heart
# rate; added there it only contributes noise.
#
# REAL-PATIENT result (6 patients, beta-blocker, measured with Docker/CircAdapt):
# the ESV error fell from 72% to 48% of persistence (of predicting nothing),
# EDV from 32% to 25%; no change at all on EF/CO/heart rate (those fields are
# still read from group "A", so the damage "M" does there never comes into play).
#
# JEPA v6 runs with the same physics and frame interval as JEPA v4 -- it does
# Not invent a separate physics regime; it uses the JEPA21_* constants.
JEPA_V6_A_DIRS = [os.path.join(base_dir, "models", "faz23_v5", f"A_temel_seed{i}") for i in range(3)]
JEPA_V6_M_DIRS = [os.path.join(base_dir, "models", "faz23_v5", f"M_paylasilan_govde_seed{i}")
                  for i in range(3)]
JEPA_V6_M_FIELDS = ("edv", "esv")   # fields read from group M; the rest from A

# The range of the action (plasma concentration, mg/L) in JEPA's training
# data -- measured from `data/transient_dataset_large`: trajectory peak
# concentrations [0.0325, 0.3251]. For a drug/dose that falls outside this
# range the model extrapolates (produces a prediction in an input regime it
# has never seen) and its output is unreliable. Measured: digoxin's peak
# concentration at the default dose is 0.0010 mg/L -- 32 times below the
# training minimum; on the real-patient benchmark
# (scripts/real_patient_benchmark.py) the error of digoxin combinations is
# 2-3 times that of in-distribution drugs. The user is warned explicitly in
# the UI so that they do not, unknowingly, conclude "the model is bad" or,
# worse, "the prediction is correct".
JEPA_TRAIN_CONC_MIN = 0.0325
JEPA_TRAIN_CONC_MAX = 0.3251
JEPA_FRAME_INTERVAL_MIN = 2.5
JEPA_SCALAR_LABELS = {
    "ef": ("Ejection Fraction", "%"), "co": ("Cardiac Output", "L/min"),
    "hr": ("Heart Rate", "bpm"), "edv": ("LVEDV", "mL"), "esv": ("LVESV", "mL"),
}


@st.cache_resource
def load_jepa_bundle():
    """Loads both JEPA checkpoint sets -- the old (delta-Predictor) and the new
    (goal-conditioned) one -- once and keeps them in memory for the lifetime
    of the Streamlit process -- it does not re-read them from disk on every
    button click. Which field comes from which model is in JEPA_FIELD_SOURCE."""
    device = get_device()

    with open(os.path.join(JEPA_MODEL_DIR_GOAL, "model_config.json"), "r", encoding="utf-8") as f:
        cfg_goal = json.load(f)
    encoder_goal = Encoder(state_dim=cfg_goal["state_dim"], hidden_dim=cfg_goal["hidden_dim"],
                            embedding_dim=cfg_goal["embedding_dim"]).to(device)
    goal_predictor = GoalConditionedPredictor(embedding_dim=cfg_goal["embedding_dim"],
                                               hidden_dim=cfg_goal["hidden_dim"],
                                               fixed_alpha=cfg_goal.get("fixed_alpha")).to(device)
    decoder_goal = DecoderHead(embedding_dim=cfg_goal["embedding_dim"], hidden_dim=cfg_goal["hidden_dim"]).to(device)
    encoder_goal.load_state_dict(torch.load(os.path.join(JEPA_MODEL_DIR_GOAL, "encoder.pt"), map_location=device))
    goal_predictor.load_state_dict(
        torch.load(os.path.join(JEPA_MODEL_DIR_GOAL, "goal_predictor.pt"), map_location=device))
    decoder_goal.load_state_dict(torch.load(os.path.join(JEPA_MODEL_DIR_GOAL, "decoder.pt"), map_location=device))
    encoder_goal.eval(); goal_predictor.eval(); decoder_goal.eval()
    norm_stats_goal = NormStats.load(os.path.join(JEPA_MODEL_DIR_GOAL, "norm_stats.json"))

    with open(os.path.join(JEPA_MODEL_DIR_DELTA, "model_config.json"), "r", encoding="utf-8") as f:
        cfg_delta = json.load(f)
    encoder_delta = Encoder(state_dim=cfg_delta["state_dim"], hidden_dim=cfg_delta["hidden_dim"],
                             embedding_dim=cfg_delta["embedding_dim"]).to(device)
    predictor_delta = Predictor(embedding_dim=cfg_delta["embedding_dim"],
                                 hidden_dim=cfg_delta["hidden_dim"]).to(device)
    decoder_delta = DecoderHead(embedding_dim=cfg_delta["embedding_dim"],
                                 hidden_dim=cfg_delta["hidden_dim"]).to(device)
    encoder_delta.load_state_dict(torch.load(os.path.join(JEPA_MODEL_DIR_DELTA, "encoder.pt"), map_location=device))
    predictor_delta.load_state_dict(
        torch.load(os.path.join(JEPA_MODEL_DIR_DELTA, "predictor.pt"), map_location=device))
    decoder_delta.load_state_dict(torch.load(os.path.join(JEPA_MODEL_DIR_DELTA, "decoder.pt"), map_location=device))
    encoder_delta.eval(); predictor_delta.eval(); decoder_delta.eval()
    norm_stats_delta = NormStats.load(os.path.join(JEPA_MODEL_DIR_DELTA, "norm_stats.json"))

    with open(os.path.join(JEPA_MODEL_DIR_V2, "model_config.json"), "r", encoding="utf-8") as f:
        cfg_v2 = json.load(f)
    encoder_v2 = Encoder(state_dim=cfg_v2["state_dim"], hidden_dim=cfg_v2["hidden_dim"],
                          embedding_dim=cfg_v2["embedding_dim"]).to(device)
    predictor_v2 = Predictor(embedding_dim=cfg_v2["embedding_dim"], hidden_dim=cfg_v2["hidden_dim"]).to(device)
    decoder_v2 = DecoderHead(embedding_dim=cfg_v2["embedding_dim"], hidden_dim=cfg_v2["hidden_dim"]).to(device)
    encoder_v2.load_state_dict(torch.load(os.path.join(JEPA_MODEL_DIR_V2, "encoder.pt"), map_location=device))
    predictor_v2.load_state_dict(torch.load(os.path.join(JEPA_MODEL_DIR_V2, "predictor.pt"), map_location=device))
    decoder_v2.load_state_dict(torch.load(os.path.join(JEPA_MODEL_DIR_V2, "decoder.pt"), map_location=device))
    encoder_v2.eval(); predictor_v2.eval(); decoder_v2.eval()
    norm_stats_v2 = NormStats.load(os.path.join(JEPA_MODEL_DIR_V2, "norm_stats.json"))

    with open(os.path.join(JEPA_MODEL_DIR_V3, "model_config.json"), "r", encoding="utf-8") as f:
        cfg_v3 = json.load(f)
    encoder_v3 = Encoder(state_dim=cfg_v3["state_dim"], hidden_dim=cfg_v3["hidden_dim"],
                          embedding_dim=cfg_v3["embedding_dim"]).to(device)
    goal_predictor_v3 = GoalConditionedPredictor(embedding_dim=cfg_v3["embedding_dim"],
                                                  hidden_dim=cfg_v3["hidden_dim"],
                                                  fixed_alpha=cfg_v3.get("fixed_alpha")).to(device)
    decoder_v3 = DecoderHead(embedding_dim=cfg_v3["embedding_dim"], hidden_dim=cfg_v3["hidden_dim"]).to(device)
    encoder_v3.load_state_dict(torch.load(os.path.join(JEPA_MODEL_DIR_V3, "encoder.pt"), map_location=device))
    goal_predictor_v3.load_state_dict(
        torch.load(os.path.join(JEPA_MODEL_DIR_V3, "goal_predictor.pt"), map_location=device))
    decoder_v3.load_state_dict(torch.load(os.path.join(JEPA_MODEL_DIR_V3, "decoder.pt"), map_location=device))
    encoder_v3.eval(); goal_predictor_v3.eval(); decoder_v3.eval()
    norm_stats_v3 = NormStats.load(os.path.join(JEPA_MODEL_DIR_V3, "norm_stats.json"))

    with open(os.path.join(JEPA_MODEL_DIR_V21, "model_config.json"), "r", encoding="utf-8") as f:
        cfg_v21 = json.load(f)
    encoder_v21 = Encoder(state_dim=cfg_v21["state_dim"], hidden_dim=cfg_v21["hidden_dim"],
                          embedding_dim=cfg_v21["embedding_dim"]).to(device)
    goal_predictor_v21 = GoalConditionedPredictor(embedding_dim=cfg_v21["embedding_dim"],
                                                  hidden_dim=cfg_v21["hidden_dim"],
                                                  fixed_alpha=cfg_v21.get("fixed_alpha")).to(device)
    decoder_v21 = DecoderHead(embedding_dim=cfg_v21["embedding_dim"],
                              hidden_dim=cfg_v21["hidden_dim"]).to(device)
    encoder_v21.load_state_dict(torch.load(os.path.join(JEPA_MODEL_DIR_V21, "encoder.pt"), map_location=device))
    goal_predictor_v21.load_state_dict(
        torch.load(os.path.join(JEPA_MODEL_DIR_V21, "goal_predictor.pt"), map_location=device))
    decoder_v21.load_state_dict(torch.load(os.path.join(JEPA_MODEL_DIR_V21, "decoder.pt"), map_location=device))
    encoder_v21.eval(); goal_predictor_v21.eval(); decoder_v21.eval()
    norm_stats_v21 = NormStats.load(os.path.join(JEPA_MODEL_DIR_V21, "norm_stats.json"))

    # JEPA v6 -- 3 "A" (exactly the same architecture as JEPA v4) + 3 "M" (with
    # a patient-covariate correction added to the EDV/ESV output only) checkpoints.
    # All in the same pattern: (encoder, goal_predictor, decoder, norm_stats).
    def _load_v6_uye(model_dir, kovaryatli):
        with open(os.path.join(model_dir, "model_config.json"), "r", encoding="utf-8") as f:
            cfg = json.load(f)
        enc = Encoder(state_dim=cfg["state_dim"], hidden_dim=cfg["hidden_dim"],
                      embedding_dim=cfg["embedding_dim"]).to(device)
        gp = GoalConditionedPredictor(embedding_dim=cfg["embedding_dim"], hidden_dim=cfg["hidden_dim"],
                                      fixed_alpha=cfg["fixed_alpha"]).to(device)
        dec_cls = SharedTrunkCovariateDecoderHead if kovaryatli else DecoderHead
        dec = dec_cls(embedding_dim=cfg["embedding_dim"], hidden_dim=cfg["hidden_dim"]).to(device)
        enc.load_state_dict(torch.load(os.path.join(model_dir, "encoder.pt"), map_location=device))
        gp.load_state_dict(torch.load(os.path.join(model_dir, "goal_predictor.pt"), map_location=device))
        dec.load_state_dict(torch.load(os.path.join(model_dir, "decoder.pt"), map_location=device))
        enc.eval(); gp.eval(); dec.eval()
        ns = NormStats.load(os.path.join(model_dir, "norm_stats.json"))
        return (enc, gp, dec, ns)

    v6_a_uyeler = [_load_v6_uye(d, kovaryatli=False) for d in JEPA_V6_A_DIRS]
    v6_m_uyeler = [_load_v6_uye(d, kovaryatli=True) for d in JEPA_V6_M_DIRS]

    with open(os.path.join(JEPA_MODEL_DIR_V4, "model_config.json"), "r", encoding="utf-8") as f:
        cfg_v4 = json.load(f)
    encoder_v4 = DualStreamEncoder(state_dim=cfg_v4["state_dim"], hidden_dim=cfg_v4["hidden_dim"],
                                    embedding_dim=cfg_v4["embedding_dim"],
                                    covariate_dim=cfg_v4.get("covariate_dim", 14),
                                    patient_hidden_dim=cfg_v4.get("patient_hidden_dim", 32)).to(device)
    goal_predictor_v4 = GoalConditionedPredictor(embedding_dim=cfg_v4["embedding_dim"],
                                                  hidden_dim=cfg_v4["hidden_dim"],
                                                  fixed_alpha=cfg_v4.get("fixed_alpha")).to(device)
    decoder_v4 = DecoderHead(embedding_dim=cfg_v4["embedding_dim"], hidden_dim=cfg_v4["hidden_dim"]).to(device)
    encoder_v4.load_state_dict(torch.load(os.path.join(JEPA_MODEL_DIR_V4, "encoder.pt"), map_location=device))
    goal_predictor_v4.load_state_dict(
        torch.load(os.path.join(JEPA_MODEL_DIR_V4, "goal_predictor.pt"), map_location=device))
    decoder_v4.load_state_dict(torch.load(os.path.join(JEPA_MODEL_DIR_V4, "decoder.pt"), map_location=device))
    encoder_v4.eval(); goal_predictor_v4.eval(); decoder_v4.eval()
    norm_stats_v4 = NormStats.load(os.path.join(JEPA_MODEL_DIR_V4, "norm_stats.json"))

    return {
        "v21": (encoder_v21, goal_predictor_v21, decoder_v21, norm_stats_v21),
        "goal": (encoder_goal, goal_predictor, decoder_goal, norm_stats_goal),
        "delta": (encoder_delta, predictor_delta, decoder_delta, norm_stats_delta),
        "v2": (encoder_v2, predictor_v2, decoder_v2, norm_stats_v2),
        "v3": (encoder_v3, goal_predictor_v3, decoder_v3, norm_stats_v3),
        "v4": (encoder_v4, goal_predictor_v4, decoder_v4, norm_stats_v4),
        "v6_a": v6_a_uyeler,
        "v6_m": v6_m_uyeler,
        "device": device,
    }


def run_jepa_rollout(frames: list[dict], patient) -> pd.DataFrame:
    """Converts the real frames produced by CircAdapt (the output of
    transient_integration.py :: run_transient_trajectory) into JEPA's state
    representation, runs an autoregressive rollout starting from the real
    embedding of frame 0 -- exactly the same protocol as rollout_evaluate.py
    (real data is never mixed in, the model feeds on its own prediction) --
    and returns the true/predicted values in a single DataFrame.

    Hybrid: the goal-conditioned and delta models are run in parallel (each
    with its own encoder/norm_stats, without mixing), and in the end each
    field is picked from one of the two according to JEPA_FIELD_SOURCE."""
    bundle = load_jepa_bundle()
    encoder_goal, goal_predictor, decoder_goal, norm_stats_goal = bundle["goal"]
    encoder_delta, predictor_delta, decoder_delta, norm_stats_delta = bundle["delta"]
    device = bundle["device"]

    covariate_row = {
        "age": patient.age, "weight_kg": patient.weight_kg, "height_cm": patient.height_cm,
        "baseline_hr": patient.baseline_hr, "baseline_sbp": patient.baseline_sbp,
        "baseline_dbp": patient.baseline_dbp, "baseline_spo2": patient.baseline_spo2,
        "renal_function": patient.renal_function, "hepatic_function": patient.hepatic_function,
        "potassium_mEqL": patient.potassium_mEqL, "calcium_mgdL": patient.calcium_mgdL,
        "comorbidity": patient.comorbidity,
    }
    covariates = build_patient_covariate_vector(covariate_row)

    rows = []
    with torch.no_grad():
        embedding_goal = None
        embedding_baseline_goal = None
        embedding_delta = None
        for frame in frames:
            p_r = resample_trajectory(frame["t"], frame["p"])
            v_r = resample_trajectory(frame["t"], frame["v"])
            edv_true, esv_true = float(v_r.max()), float(v_r.min())
            ef_true = ejection_fraction(edv_true, esv_true)
            co_true = cardiac_output(edv_true, esv_true, frame["current_hr"])
            true_vals = {"ef": ef_true, "co": co_true, "hr": frame["current_hr"],
                         "edv": edv_true, "esv": esv_true}

            if embedding_goal is None:
                # frame_idx=0: the rollout starts from the real embedding (same as
                # rollout_evaluate.py) -- in this first frame the "prediction" is the true value itself.
                # embedding_baseline_goal: the pre-drug reference point of the "goal-state"
                # (goal-conditioned) architecture -- frame 0 of this trajectory,
                # it stays constant throughout the rollout (see GoalConditionedPredictor).
                state = build_state_vector(p_r, v_r, covariates, current_hr=frame["current_hr"])

                state_norm_goal = norm_stats_goal.normalize_state(state).astype(np.float32)
                embedding_goal = encoder_goal(torch.from_numpy(state_norm_goal).unsqueeze(0).to(device))
                embedding_baseline_goal = embedding_goal

                state_norm_delta = norm_stats_delta.normalize_state(state).astype(np.float32)
                embedding_delta = encoder_delta(torch.from_numpy(state_norm_delta).unsqueeze(0).to(device))

                pred_vals = dict(true_vals)
            else:
                action_raw = np.array([[frame["conc_mg_L"]]], dtype=np.float32)

                action_norm_goal = norm_stats_goal.normalize_action(action_raw).astype(np.float32)
                action_t_goal = torch.from_numpy(action_norm_goal).to(device)
                embedding_goal, _ = goal_predictor(embedding_goal, embedding_baseline_goal, action_t_goal)
                decoded_norm_goal = decoder_goal(embedding_goal).cpu().numpy()[0]
                pred_vals_goal = {
                    field: float(norm_stats_goal.denormalize_scalar(field, decoded_norm_goal[i]))
                    for i, field in enumerate(SCALAR_TARGET_FIELDS)
                }

                action_norm_delta = norm_stats_delta.normalize_action(action_raw).astype(np.float32)
                action_t_delta = torch.from_numpy(action_norm_delta).to(device)
                embedding_delta = predict_next_embedding(predictor_delta, embedding_delta, action_t_delta)
                decoded_norm_delta = decoder_delta(embedding_delta).cpu().numpy()[0]
                pred_vals_delta = {
                    field: float(norm_stats_delta.denormalize_scalar(field, decoded_norm_delta[i]))
                    for i, field in enumerate(SCALAR_TARGET_FIELDS)
                }

                pred_vals = {
                    field: (pred_vals_goal if JEPA_FIELD_SOURCE[field] == "goal" else pred_vals_delta)[field]
                    for field in SCALAR_TARGET_FIELDS
                }

            row = {"frame_idx": frame["frame_idx"], "elapsed_min": frame["elapsed_min"],
                   "conc_mg_L": frame["conc_mg_L"]}
            for field in SCALAR_TARGET_FIELDS:
                row[f"{field}_true"] = true_vals[field]
                row[f"{field}_pred"] = pred_vals[field]
            rows.append(row)

    return pd.DataFrame(rows)


@st.cache_resource
def load_ensemble_bundle():
    """
    5-seed deep ensemble + calibrated disagreement threshold.

    Returns None if the checkpoints are missing -- the indicator is optional,
    it does not block the app (see scripts/faz15_train_ensemble.py, which produces them).
    """
    calib_path = os.path.join(base_dir, "models", "ensemble_calibration.json")
    if not os.path.exists(calib_path):
        return None
    with open(calib_path, "r", encoding="utf-8") as f:
        calib = json.load(f)

    device = get_device()
    members = []
    for seed in calib["seeds"]:
        d = os.path.join(base_dir, "models", f"dynamics_jepa3_ensemble_seed{seed}")
        cfg_path = os.path.join(d, "model_config.json")
        if not os.path.exists(cfg_path):
            continue
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        enc = Encoder(state_dim=cfg["state_dim"], hidden_dim=cfg["hidden_dim"],
                       embedding_dim=cfg["embedding_dim"]).to(device)
        gp = GoalConditionedPredictor(embedding_dim=cfg["embedding_dim"],
                                       hidden_dim=cfg["hidden_dim"],
                                       fixed_alpha=cfg.get("fixed_alpha")).to(device)
        dec = DecoderHead(embedding_dim=cfg["embedding_dim"], hidden_dim=cfg["hidden_dim"]).to(device)
        enc.load_state_dict(torch.load(os.path.join(d, "encoder.pt"), map_location=device))
        gp.load_state_dict(torch.load(os.path.join(d, "goal_predictor.pt"), map_location=device))
        dec.load_state_dict(torch.load(os.path.join(d, "decoder.pt"), map_location=device))
        enc.eval(); gp.eval(); dec.eval()
        members.append({"enc": enc, "gp": gp, "dec": dec,
                         "ns": NormStats.load(os.path.join(d, "norm_stats.json"))})

    if len(members) < 2:
        return None
    return {"members": members, "calibration": calib, "device": device}


def compute_ensemble_disagreement(frames: list[dict], patient):
    """
    Runs the same trajectory with all members of the ensemble and measures the
    disagreement step by step. Returns: {"disagreement", "threshold", "level",
    "message", "n_members", "per_step"} or None.
    """
    bundle = load_ensemble_bundle()
    if bundle is None:
        return None

    members = bundle["members"]
    device = bundle["device"]
    calib = bundle["calibration"]
    ns0 = members[0]["ns"]
    normalizers = {f: float(ns0.scalar_target_std[f]) for f in SCALAR_TARGET_FIELDS}

    covariate_row = {
        "age": patient.age, "weight_kg": patient.weight_kg, "height_cm": patient.height_cm,
        "baseline_hr": patient.baseline_hr, "baseline_sbp": patient.baseline_sbp,
        "baseline_dbp": patient.baseline_dbp, "baseline_spo2": patient.baseline_spo2,
        "renal_function": patient.renal_function, "hepatic_function": patient.hepatic_function,
        "potassium_mEqL": patient.potassium_mEqL, "calcium_mgdL": patient.calcium_mgdL,
        "comorbidity": patient.comorbidity,
    }
    covariates = build_patient_covariate_vector(covariate_row)

    per_step = []
    with torch.no_grad():
        embs, bases = [], []
        for i, frame in enumerate(frames):
            p_r = resample_trajectory(frame["t"], frame["p"])
            v_r = resample_trajectory(frame["t"], frame["v"])
            if i == 0:
                state = build_state_vector(p_r, v_r, covariates, current_hr=frame["current_hr"])
                for m in members:
                    v = torch.from_numpy(
                        m["ns"].normalize_state(state).astype(np.float32)).unsqueeze(0).to(device)
                    e = m["enc"](v)
                    embs.append(e)
                    bases.append(e)
                continue
            preds = []
            action_raw = np.array([[frame["conc_mg_L"]]], dtype=np.float32)
            for j, m in enumerate(members):
                a = m["ns"].normalize_action(action_raw).astype(np.float32)
                embs[j], _ = m["gp"](embs[j], bases[j], torch.from_numpy(a).to(device))
                dn = m["dec"](embs[j]).cpu().numpy()[0]
                preds.append({f: float(m["ns"].denormalize_scalar(f, dn[k]))
                               for k, f in enumerate(SCALAR_TARGET_FIELDS)})
            per_step.append(ensemble_statistics(preds, normalizers=normalizers).disagreement)

    if not per_step:
        return None
    ortalama = float(np.mean(per_step))
    esik = float(calib["threshold_trajectory"])
    return {
        "disagreement": ortalama,
        "threshold": esik,
        "level": disagreement_level(ortalama, esik),
        "message": format_disagreement_message(ortalama, esik),
        "n_members": len(members),
        "per_step": per_step,
    }


def run_jepa3_rollout(frames: list[dict], patient, delta_decode: bool = True) -> pd.DataFrame:
    """JEPA v3 (goal-state + end-to-end) -- a single model, all 5 fields from
    the same checkpoint. Because the predictor is goal-conditioned, unlike v2
    the `embedding_baseline` (the frame 0 embedding of this trajectory) is
    carried through the rollout as a fixed anchor.

    delta_decode: uses the decoder's output not as an absolute value but as a
        Change relative to the pre-drug (frame 0) decode:

            prediction = true_baseline + (dec(emb_t) − dec(emb_0))

        Why on by default (measured on 30 August 2026): the encoder+decoder
        preserve the drug-induced movement almost perfectly (correlation
        between the true change and the decoded change 0.91-0.98) but carry a
        Constant per-patient offset. In absolute decoding that offset drowned out the signal.

        This is the first change to pass the project's adoption threshold
        (p<0.05, |Cliff δ|>=0.33, same direction on 3/3 seeds) **on all 5 of
        5 fields** -- p=0.0001, Cliff δ = −0.58..−0.72. The gain measured on
        `dynamics_jepa3_v2newphys` with the same weights, without retraining:
            EF   191% -> 40%  (as a percentage of persistence)
            CO   136% -> 45%
            heart rate 96% -> 26%
            ESV  (below persistence) -> 69%
        EDV is the only exception (122%): that field's within-trajectory
        movement is only 1.5% of the between-patient difference -- the signal is drowned out most there.
    """
    bundle = load_jepa_bundle()
    encoder_v3, goal_predictor_v3, decoder_v3, norm_stats_v3 = bundle["v3"]
    device = bundle["device"]

    covariate_row = {
        "age": patient.age, "weight_kg": patient.weight_kg, "height_cm": patient.height_cm,
        "baseline_hr": patient.baseline_hr, "baseline_sbp": patient.baseline_sbp,
        "baseline_dbp": patient.baseline_dbp, "baseline_spo2": patient.baseline_spo2,
        "renal_function": patient.renal_function, "hepatic_function": patient.hepatic_function,
        "potassium_mEqL": patient.potassium_mEqL, "calcium_mgdL": patient.calcium_mgdL,
        "comorbidity": patient.comorbidity,
    }
    covariates = build_patient_covariate_vector(covariate_row)

    rows = []
    with torch.no_grad():
        embedding = None
        embedding_baseline = None
        for frame in frames:
            p_r = resample_trajectory(frame["t"], frame["p"])
            v_r = resample_trajectory(frame["t"], frame["v"])
            edv_true, esv_true = float(v_r.max()), float(v_r.min())
            true_vals = {"ef": ejection_fraction(edv_true, esv_true),
                         "co": cardiac_output(edv_true, esv_true, frame["current_hr"]),
                         "hr": frame["current_hr"], "edv": edv_true, "esv": esv_true}

            if embedding is None:
                state = build_state_vector(p_r, v_r, covariates, current_hr=frame["current_hr"])
                state_norm = norm_stats_v3.normalize_state(state).astype(np.float32)
                embedding = encoder_v3(torch.from_numpy(state_norm).unsqueeze(0).to(device))
                embedding_baseline = embedding
                # Two anchors for delta decoding: the pre-drug true values and
                # the same frame as decoded by the model. The difference between
                # the two carries the constant per-patient offset and cancels out in every frame.
                baseline_true = dict(true_vals)
                _b_norm = decoder_v3(embedding).cpu().numpy()[0]
                baseline_decoded = {
                    field: float(norm_stats_v3.denormalize_scalar(field, _b_norm[i]))
                    for i, field in enumerate(SCALAR_TARGET_FIELDS)
                }
                pred_vals = dict(true_vals)
            else:
                action_raw = np.array([[frame["conc_mg_L"]]], dtype=np.float32)
                action_norm = norm_stats_v3.normalize_action(action_raw).astype(np.float32)
                action_t = torch.from_numpy(action_norm).to(device)
                embedding, _ = goal_predictor_v3(embedding, embedding_baseline, action_t)
                decoded_norm = decoder_v3(embedding).cpu().numpy()[0]
                if delta_decode:
                    pred_vals = {
                        field: (baseline_true[field]
                                + float(norm_stats_v3.denormalize_scalar(field, decoded_norm[i]))
                                - baseline_decoded[field])
                        for i, field in enumerate(SCALAR_TARGET_FIELDS)
                    }
                else:
                    pred_vals = {
                        field: float(norm_stats_v3.denormalize_scalar(field, decoded_norm[i]))
                        for i, field in enumerate(SCALAR_TARGET_FIELDS)
                }

            row = {"frame_idx": frame["frame_idx"], "elapsed_min": frame["elapsed_min"],
                   "conc_mg_L": frame["conc_mg_L"]}
            for field in SCALAR_TARGET_FIELDS:
                row[f"{field}_true"] = true_vals[field]
                row[f"{field}_pred"] = pred_vals[field]
            rows.append(row)

    return pd.DataFrame(rows)


def run_jepa4_rollout(frames: list[dict], patient, delta_decode: bool = True) -> pd.DataFrame:
    """JEPA v5 (dual-stream encoder) -- exactly the same protocol as
    `run_jepa3_rollout` (goal-state predictor, delta decoding), with one
    difference: the encoder is `DualStreamEncoder` (see the model.py docstring) --
    the patient covariates and the trajectory/heart-rate dynamics pass through
    Two separate small networks and are then merged. Because the
    `DualStreamEncoder.forward(state)` interface is the same as `Encoder`'s (it
    takes a single flat tensor), the rest of the logic could be copied unchanged."""
    bundle = load_jepa_bundle()
    encoder_v4, goal_predictor_v4, decoder_v4, norm_stats_v4 = bundle["v4"]
    device = bundle["device"]

    covariate_row = {
        "age": patient.age, "weight_kg": patient.weight_kg, "height_cm": patient.height_cm,
        "baseline_hr": patient.baseline_hr, "baseline_sbp": patient.baseline_sbp,
        "baseline_dbp": patient.baseline_dbp, "baseline_spo2": patient.baseline_spo2,
        "renal_function": patient.renal_function, "hepatic_function": patient.hepatic_function,
        "potassium_mEqL": patient.potassium_mEqL, "calcium_mgdL": patient.calcium_mgdL,
        "comorbidity": patient.comorbidity,
    }
    covariates = build_patient_covariate_vector(covariate_row)

    rows = []
    with torch.no_grad():
        embedding = None
        embedding_baseline = None
        for frame in frames:
            p_r = resample_trajectory(frame["t"], frame["p"])
            v_r = resample_trajectory(frame["t"], frame["v"])
            edv_true, esv_true = float(v_r.max()), float(v_r.min())
            true_vals = {"ef": ejection_fraction(edv_true, esv_true),
                         "co": cardiac_output(edv_true, esv_true, frame["current_hr"]),
                         "hr": frame["current_hr"], "edv": edv_true, "esv": esv_true}

            if embedding is None:
                state = build_state_vector(p_r, v_r, covariates, current_hr=frame["current_hr"])
                state_norm = norm_stats_v4.normalize_state(state).astype(np.float32)
                embedding = encoder_v4(torch.from_numpy(state_norm).unsqueeze(0).to(device))
                embedding_baseline = embedding
                baseline_true = dict(true_vals)
                _b_norm = decoder_v4(embedding).cpu().numpy()[0]
                baseline_decoded = {
                    field: float(norm_stats_v4.denormalize_scalar(field, _b_norm[i]))
                    for i, field in enumerate(SCALAR_TARGET_FIELDS)
                }
                pred_vals = dict(true_vals)
            else:
                action_raw = np.array([[frame["conc_mg_L"]]], dtype=np.float32)
                action_norm = norm_stats_v4.normalize_action(action_raw).astype(np.float32)
                action_t = torch.from_numpy(action_norm).to(device)
                embedding, _ = goal_predictor_v4(embedding, embedding_baseline, action_t)
                decoded_norm = decoder_v4(embedding).cpu().numpy()[0]
                if delta_decode:
                    pred_vals = {
                        field: (baseline_true[field]
                                + float(norm_stats_v4.denormalize_scalar(field, decoded_norm[i]))
                                - baseline_decoded[field])
                        for i, field in enumerate(SCALAR_TARGET_FIELDS)
                }
                else:
                    pred_vals = {
                        field: float(norm_stats_v4.denormalize_scalar(field, decoded_norm[i]))
                        for i, field in enumerate(SCALAR_TARGET_FIELDS)
                }

            row = {"frame_idx": frame["frame_idx"], "elapsed_min": frame["elapsed_min"],
                   "conc_mg_L": frame["conc_mg_L"]}
            for field in SCALAR_TARGET_FIELDS:
                row[f"{field}_true"] = true_vals[field]
                row[f"{field}_pred"] = pred_vals[field]
            rows.append(row)

    return pd.DataFrame(rows)


def run_jepa21_rollout(frames: list[dict], patient) -> pd.DataFrame:
    """
    JEPA v4 (formerly: JEPA 2.1) -- difference EMBEDDING (D-JEPA). The working representation is not the absolute
    embedding but the change relative to the pre-drug state:

        z_t = enc(s_t) − enc(s_0)          (z_0 = 0)
        z_{t+1} = (1−α)·z_t + α·goal_net(a_t)
        prediction = true_baseline + decoder(z_t)·σ

    Why (measured): the drug-induced movement is only 2.4% of the absolute
    embedding's dynamic range; the between-patient spread is 9.748 versus a
    within-trajectory change of 0.2379. The encoder was spending its capacity
    on patient identity, and because the VICReg variance/covariance terms were
    also applied to that absolute embedding they regularised the patient spread
    rather than the movement. In difference space this goes away: embedding signal 0.19 → 0.92 (5x).

    Measured result (240-step rollout, percentage of persistence): EF 36%,
    CO 47%, heart rate 10%, EDV 87%, ESV 83% -- the first model to beat
    persistence on all five fields. EDV is below the threshold for the first time.

    The decoder produces a delta (`delta_decoder`), i.e. the inverse transform
    of the normalised difference is just ×σ -- the mean is not added.
    """
    bundle = load_jepa_bundle()
    encoder, goal_predictor, decoder, norm_stats = bundle["v21"]
    device = bundle["device"]

    covariate_row = {
        "age": patient.age, "weight_kg": patient.weight_kg, "height_cm": patient.height_cm,
        "baseline_hr": patient.baseline_hr, "baseline_sbp": patient.baseline_sbp,
        "baseline_dbp": patient.baseline_dbp, "baseline_spo2": patient.baseline_spo2,
        "renal_function": patient.renal_function, "hepatic_function": patient.hepatic_function,
        "potassium_mEqL": patient.potassium_mEqL, "calcium_mgdL": patient.calcium_mgdL,
        "comorbidity": patient.comorbidity,
    }
    covariates = build_patient_covariate_vector(covariate_row)

    rows = []
    with torch.no_grad():
        z = None
        z_anchor = None
        baseline_true = None
        for frame in frames:
            p_r = resample_trajectory(frame["t"], frame["p"])
            v_r = resample_trajectory(frame["t"], frame["v"])
            edv_true, esv_true = float(v_r.max()), float(v_r.min())
            true_vals = {"ef": ejection_fraction(edv_true, esv_true),
                         "co": cardiac_output(edv_true, esv_true, frame["current_hr"]),
                         "hr": frame["current_hr"], "edv": edv_true, "esv": esv_true}

            if z is None:
                # z_0 = enc(s_0) − enc(s_0) = 0. The anchor is zero too: goal_net
                # directly produces the target difference.
                state = build_state_vector(p_r, v_r, covariates, current_hr=frame["current_hr"])
                state_norm = norm_stats.normalize_state(state).astype(np.float32)
                e0 = encoder(torch.from_numpy(state_norm).unsqueeze(0).to(device))
                z = torch.zeros_like(e0)
                z_anchor = torch.zeros_like(e0)
                baseline_true = dict(true_vals)
                pred_vals = dict(true_vals)
            else:
                action_raw = np.array([[frame["conc_mg_L"]]], dtype=np.float32)
                action_norm = norm_stats.normalize_action(action_raw).astype(np.float32)
                action_t = torch.from_numpy(action_norm).to(device)
                z, _ = goal_predictor(z, z_anchor, action_t)
                decoded = decoder(z).cpu().numpy()[0]
                pred_vals = {
                    field: (baseline_true[field]
                            + float(decoded[i]) * norm_stats.scalar_target_std[field])
                    for i, field in enumerate(SCALAR_TARGET_FIELDS)
                }

            row = {"frame_idx": frame["frame_idx"], "elapsed_min": frame["elapsed_min"],
                   "conc_mg_L": frame["conc_mg_L"]}
            for field in SCALAR_TARGET_FIELDS:
                row[f"{field}_true"] = true_vals[field]
                row[f"{field}_pred"] = pred_vals[field]
            rows.append(row)

    return pd.DataFrame(rows)


_JEPA_V6_COVARIATE_OFFSET = 200   # state = [traj_p(100), traj_v(100), covariates(14), heart rate] -- see state_repr.build_state_vector


def run_jepa_v6_rollout(frames: list[dict], patient) -> pd.DataFrame:
    """
    JEPA v6 -- seed ensemble + FIELD-SELECTIVE readout. Runs exactly the same
    D-JEPA (difference-embedding) recipe as JEPA v4 (v21) with 6 independent
    checkpoints (3 "A", 3 "M") together:

        z_t = enc(s_t) − enc(s_0)          (each member with its own encoder)
        z_{t+1} = (1−α)·z_t + α·goal_net(a_t)
        field_prediction = MEAN(members of the group that reads that field)

    EF / CO / heart rate <- mean of the 3 members of group "A" (JEPA v4 architecture)
    EDV / ESV            <- mean of the 3 members of group "M" (+ patient-covariate
                            correction)

    Why they are read from different groups: it was measured (DEVIR_RAPORU
    Appendix 5) that "M" only helps on EDV/ESV and is harmful on EF/CO/heart
    rate. Because we read the fields independently (the decoder's 5 outputs are
    separate from one another) it is possible to take each field from the best
    source -- a gain on EDV/ESV with no regression on any field.

    The mean is taken in physical units (each member does its own rollout in
    Full, and the EF/CO/heart rate/EDV/ESV numbers are averaged) -- not in
    embedding space, because the embedding spaces of different members are not aligned.
    """
    bundle = load_jepa_bundle()
    a_uyeler, m_uyeler = bundle["v6_a"], bundle["v6_m"]
    device = bundle["device"]

    covariate_row = {
        "age": patient.age, "weight_kg": patient.weight_kg, "height_cm": patient.height_cm,
        "baseline_hr": patient.baseline_hr, "baseline_sbp": patient.baseline_sbp,
        "baseline_dbp": patient.baseline_dbp, "baseline_spo2": patient.baseline_spo2,
        "renal_function": patient.renal_function, "hepatic_function": patient.hepatic_function,
        "potassium_mEqL": patient.potassium_mEqL, "calcium_mgdL": patient.calcium_mgdL,
        "comorbidity": patient.comorbidity,
    }
    covariates_raw = build_patient_covariate_vector(covariate_row)

    rows = []
    with torch.no_grad():
        # Separate state for each member (z, z_anchor, baseline_true, covariate slice)
        a_state = [None] * len(a_uyeler)
        m_state = [None] * len(m_uyeler)

        for frame in frames:
            p_r = resample_trajectory(frame["t"], frame["p"])
            v_r = resample_trajectory(frame["t"], frame["v"])
            edv_true, esv_true = float(v_r.max()), float(v_r.min())
            true_vals = {"ef": ejection_fraction(edv_true, esv_true),
                         "co": cardiac_output(edv_true, esv_true, frame["current_hr"]),
                         "hr": frame["current_hr"], "edv": edv_true, "esv": esv_true}

            def _uye_adimla(uye, durum, kovaryatli):
                encoder, goal_predictor, decoder, norm_stats = uye
                if durum is None:
                    state = build_state_vector(p_r, v_r, covariates_raw, current_hr=frame["current_hr"])
                    state_norm = norm_stats.normalize_state(state).astype(np.float32)
                    e0 = encoder(torch.from_numpy(state_norm).unsqueeze(0).to(device))
                    z = torch.zeros_like(e0)
                    z_anchor = torch.zeros_like(e0)
                    kov_t = torch.from_numpy(
                        state_norm[_JEPA_V6_COVARIATE_OFFSET:
                                   _JEPA_V6_COVARIATE_OFFSET + PATIENT_COVARIATE_DIM]
                    ).unsqueeze(0).to(device) if kovaryatli else None
                    return (z, z_anchor, dict(true_vals), kov_t, norm_stats), dict(true_vals)
                z, z_anchor, baseline_true, kov_t, norm_stats = durum
                action_raw = np.array([[frame["conc_mg_L"]]], dtype=np.float32)
                action_norm = norm_stats.normalize_action(action_raw).astype(np.float32)
                action_t = torch.from_numpy(action_norm).to(device)
                z, _ = goal_predictor(z, z_anchor, action_t)
                decoded = (decoder(z, kov_t) if kovaryatli else decoder(z)).cpu().numpy()[0]
                vals = {field: (baseline_true[field]
                                + float(decoded[i]) * norm_stats.scalar_target_std[field])
                       for i, field in enumerate(SCALAR_TARGET_FIELDS)}
                return (z, z_anchor, baseline_true, kov_t, norm_stats), vals

            a_vals = []
            for i, uye in enumerate(a_uyeler):
                a_state[i], vals = _uye_adimla(uye, a_state[i], kovaryatli=False)
                a_vals.append(vals)
            m_vals = []
            for i, uye in enumerate(m_uyeler):
                m_state[i], vals = _uye_adimla(uye, m_state[i], kovaryatli=True)
                m_vals.append(vals)

            pred_vals = {}
            for field in SCALAR_TARGET_FIELDS:
                kaynak = m_vals if field in JEPA_V6_M_FIELDS else a_vals
                pred_vals[field] = float(np.mean([v[field] for v in kaynak]))

            row = {"frame_idx": frame["frame_idx"], "elapsed_min": frame["elapsed_min"],
                   "conc_mg_L": frame["conc_mg_L"]}
            for field in SCALAR_TARGET_FIELDS:
                row[f"{field}_true"] = true_vals[field]
                row[f"{field}_pred"] = pred_vals[field]
            rows.append(row)

    return pd.DataFrame(rows)


# --- MODEL-ONLY (CircAdapt-free) run -----------------------------------
#
# Why it is possible: JEPA v4 and v6 use the difference embedding as their
# working representation (z_0 = enc(s_0) − enc(s_0) = 0). The first frame's
# pressure-volume curve passes through the encoder but its result is zeroed
# Immediately -- the only things that determine the rollout are the action
# Sequence (plasma concentration) and the BASELINE scalars (LVEDV / LVESV /
# heart rate). This was verified at bit level: zeroing the first 200
# dimensions (the curves) of the 215-dimensional state vector, or filling
# them with random noise, does not change the v4/v6 output.
#
# The concentration curve is analytic anyway (the Bateman absorption/
# elimination equation, `worldmodel.pk`) and does not need CircAdapt. The
# baseline scalars, in turn, are values that are already measured in the
# clinic: LVEDV/LVESV from echocardiography (ultrasound of the heart), heart
# rate from the monitor. A prediction can therefore be produced without ever
# calling CircAdapt.
#
# for v4/v6 only. v1/v2/v3/v5 use the absolute embedding -- there the first
# frame's real P-V curve directly affects the prediction; running them with a
# synthetic curve silently gives wrong results. That is why the checkbox is
# shown only when v4/v6 is selected.
JEPA_SADECE_MODEL_SURUMLERI = ("v6", "jepa21")


def build_model_only_frames(patient, drug, edv0: float, esv0: float, hr0: float,
                            window_min: float, frame_interval_min: float) -> list[dict]:
    """
    Produces the list of frames the JEPA v4/v6 rollout needs without ever
    Calling CircAdapt. The same frame timing and the same concentration curve
    (the same `plasma_concentration` call, the same `sensitivity=1.0`
    simplification) as `run_transient_trajectory` are used -- the only
    difference is that the cardiac mechanics are not simulated at all.

    The P-V curves are synthetic: just a curve constructed so that
    `v.max() == edv0` and `v.min() == esv0`. Its shape is irrelevant because
    in the difference embedding the encoder output is zeroed (see the note
    above). These synthetic curves are not shown as "real" in the plot.
    """
    n_frames = round(window_min / frame_interval_min)
    conc = plasma_concentration(
        (np.arange(1, n_frames + 1) * frame_interval_min) / 60.0,
        drug.dose_mg, drug.ka, drug.ke_mean, patient.weight_kg, drug.vd_per_kg,
        dose_mg_per_kg=drug.dose_mg_per_kg,
    )
    # 100 points = TRAJECTORY_N_POINTS; this coincides exactly with the grid of
    # `resample_trajectory`, so the min/max are preserved exactly.
    t_syn = np.linspace(0.0, 60.0 / max(float(hr0), 1e-6), 100)
    faz = np.linspace(0.0, 2.0 * np.pi, 100, endpoint=False)
    v_syn = float(esv0) + (float(edv0) - float(esv0)) * 0.5 * (1.0 - np.cos(faz))
    p_syn = np.zeros_like(v_syn)
    return [
        {"frame_idx": i,
         "elapsed_min": i * frame_interval_min,
         "conc_mg_L": 0.0 if i == 0 else float(conc[i - 1]),
         "current_hr": float(hr0),
         "t": t_syn, "p": p_syn, "v": v_syn}
        for i in range(n_frames + 1)
    ]


def run_jepa2_rollout(frames: list[dict], patient) -> pd.DataFrame:
    """JEPA v2 (end-to-end/joint) -- unlike the hybrid, a single model (one
    encoder/predictor/decoder); all 5 fields come from the same checkpoint.
    The protocol is the same as run_jepa_rollout (an autoregressive rollout
    starting from the real embedding of frame 0, real data is never mixed in)."""
    bundle = load_jepa_bundle()
    encoder_v2, predictor_v2, decoder_v2, norm_stats_v2 = bundle["v2"]
    device = bundle["device"]

    covariate_row = {
        "age": patient.age, "weight_kg": patient.weight_kg, "height_cm": patient.height_cm,
        "baseline_hr": patient.baseline_hr, "baseline_sbp": patient.baseline_sbp,
        "baseline_dbp": patient.baseline_dbp, "baseline_spo2": patient.baseline_spo2,
        "renal_function": patient.renal_function, "hepatic_function": patient.hepatic_function,
        "potassium_mEqL": patient.potassium_mEqL, "calcium_mgdL": patient.calcium_mgdL,
        "comorbidity": patient.comorbidity,
    }
    covariates = build_patient_covariate_vector(covariate_row)

    rows = []
    with torch.no_grad():
        embedding = None
        for frame in frames:
            p_r = resample_trajectory(frame["t"], frame["p"])
            v_r = resample_trajectory(frame["t"], frame["v"])
            edv_true, esv_true = float(v_r.max()), float(v_r.min())
            ef_true = ejection_fraction(edv_true, esv_true)
            co_true = cardiac_output(edv_true, esv_true, frame["current_hr"])
            true_vals = {"ef": ef_true, "co": co_true, "hr": frame["current_hr"],
                         "edv": edv_true, "esv": esv_true}

            if embedding is None:
                state = build_state_vector(p_r, v_r, covariates, current_hr=frame["current_hr"])
                state_norm = norm_stats_v2.normalize_state(state).astype(np.float32)
                embedding = encoder_v2(torch.from_numpy(state_norm).unsqueeze(0).to(device))
                pred_vals = dict(true_vals)
            else:
                action_raw = np.array([[frame["conc_mg_L"]]], dtype=np.float32)
                action_norm = norm_stats_v2.normalize_action(action_raw).astype(np.float32)
                action_t = torch.from_numpy(action_norm).to(device)
                embedding = predict_next_embedding(predictor_v2, embedding, action_t)
                decoded_norm = decoder_v2(embedding).cpu().numpy()[0]
                pred_vals = {
                    field: float(norm_stats_v2.denormalize_scalar(field, decoded_norm[i]))
                    for i, field in enumerate(SCALAR_TARGET_FIELDS)
                }

            row = {"frame_idx": frame["frame_idx"], "elapsed_min": frame["elapsed_min"],
                   "conc_mg_L": frame["conc_mg_L"]}
            for field in SCALAR_TARGET_FIELDS:
                row[f"{field}_true"] = true_vals[field]
                row[f"{field}_pred"] = pred_vals[field]
            rows.append(row)

    return pd.DataFrame(rows)


tab_registration, tab_drug, tab_sim, tab_heart, tab_observe, tab_jepa, tab_report = st.tabs([
    "Patient Record", "Drug Selection", "Simulation",
    "CircAdapt Results", "Observe the World Model", "JEPA World Model (Experimental)", "Download Report",
])

# --- Tab 0: Patient Record ---
# Combines selecting a patient (persisted on disk -- patient_profile/patient_registry.py)
# and creating a patient (automatic extraction from a PDF AND/OR manual slider entry)
# in a single tab. There used to be a separate "Patient Entry" tab --
# it was removed at the user's request and the sliders were moved here.
NEW_PATIENT_OPTION = "+ New Patient"

with tab_registration:
    st.subheader("Patient Registration")

    # Streamlit does not allow a widget's session_state key to be modified
    # After that widget has already been created in the same run -- so if
    # there is a pending selection from a previous rerun (after a save/delete),
    # it is applied here, before the "patient_selector" widget is
    # Created.
    pending_selection = st.session_state.pop("_pending_patient_selection", None)
    if pending_selection is not None:
        st.session_state["patient_selector"] = pending_selection

    saved_patients = load_saved_patients()
    patient_options = [NEW_PATIENT_OPTION] + sorted(saved_patients.keys())

    sel_col, del_col = st.columns([4, 1])
    with sel_col:
        selected_patient_name = st.selectbox(
            "Patient", patient_options, key="patient_selector",
            help="'+ New Patient' — create a patient from scratch. A name in "
                 "the list — loads all the information (age, weight, "
                 "electrolytes, comorbidity, etc.) of that previously saved patient.",
        )
    with del_col:
        st.markdown("<div style='height:1.8rem'></div>", unsafe_allow_html=True)
        delete_clicked = st.button(
            "Delete Selected Patient", disabled=(selected_patient_name == NEW_PATIENT_OPTION),
        )
    if delete_clicked and selected_patient_name != NEW_PATIENT_OPTION:
        delete_patient_record(selected_patient_name)
        st.session_state["_pending_patient_selection"] = NEW_PATIENT_OPTION
        st.success(f"'{selected_patient_name}' was deleted.")
        st.rerun()

    # If the selection has changed relative to the previous rerun, any
    # (not yet saved) PDF-confirmation override left over from that old
    # selection is cleared -- otherwise, on switching to a different patient,
    # the old patient's freshly confirmed data would accidentally leak into
    # the newly selected patient.
    if st.session_state.get("_last_patient_selector_value") != selected_patient_name:
        st.session_state.pop("active_patient_override", None)
        st.session_state["_last_patient_selector_value"] = selected_patient_name

    if selected_patient_name != NEW_PATIENT_OPTION:
        active_saved_record = saved_patients[selected_patient_name]
        active_token = f"saved::{selected_patient_name}"
        source_label = "PDF extraction" if active_saved_record.get("source") == "pdf_extraction" else "Manual entry"
        st.caption(
            f"Source: {source_label} — saved at: {active_saved_record.get('saved_at_utc', '?')}"
        )
    else:
        active_saved_record = None
        active_token = f"new::{st.session_state.get('new_patient_generation', 0)}"

    st.divider()
    st.markdown("#### PDF Patient Intake")

    uploaded_files = st.file_uploader(
        "Patient report (PDF)", type=["pdf"], accept_multiple_files=True,
        help="If more than one report belonging to the same patient is uploaded (e.g. "
             "laboratory results from different dates), the most recently dated value is "
             "used for each field — values that conflict to a physiologically meaningful "
             "degree are additionally flagged.",
    )

    if not uploaded_files:
        st.info(
            "No report uploaded — this step is optional; you can fill in the "
            "'Basic Information' fields below directly by hand and save the patient."
        )
    else:
        file_contents = [f.getvalue() for f in uploaded_files]
        current_hash = hash_uploaded_files(file_contents)
        cached = st.session_state.get("patient_profile_raw")

        if cached is None or cached["hash"] != current_hash:
            try:
                with st.spinner("Processing report(s) (text extraction + LLM analysis)..."):
                    with tempfile.TemporaryDirectory() as tmp_dir:
                        tmp_paths = []
                        for f in uploaded_files:
                            tmp_path = os.path.join(tmp_dir, f.name)
                            with open(tmp_path, "wb") as out:
                                out.write(f.getvalue())
                            tmp_paths.append(tmp_path)
                        ingested_docs = ingest_files(tmp_paths)

                        profiles = []
                        for doc in ingested_docs:
                            if doc.text is not None:
                                profiles.append(extract_patient_profile_from_text(doc.text, doc.filename))
                            else:
                                profiles.append(extract_patient_profile_from_pdf_bytes(doc.raw_bytes, doc.filename))

                    if len(profiles) > 1:
                        merged_profile, merge_conflicts = merge_profiles(profiles)
                    else:
                        merged_profile, merge_conflicts = profiles[0], []

                st.session_state["patient_profile_raw"] = {
                    "hash": current_hash,
                    "profile": merged_profile,
                    "conflicts": merge_conflicts,
                    "filenames": [f.name for f in uploaded_files],
                }
                # A new set of files -- the manual corrections from the previous
                # upload may not belong to this new patient, so they are reset.
                st.session_state["patient_profile_edits"] = {}
            except (FileIngestionError, LLMExtractionError) as e:
                st.error(f"The report could not be processed: {e}")

        raw = st.session_state.get("patient_profile_raw")
        if raw is not None and raw["hash"] == current_hash:
            edits = st.session_state.get("patient_profile_edits", {})

            # The fields the user corrected by hand are applied on A copy of
            # the raw profile -- the data that goes to covariate_mapping is the
            # Final data that has passed the user's review (see the
            # review_data.py docstring: unconfirmed data must never reach
            # covariate_mapping).
            base_core = raw["profile"].core_parameters
            edited_core_fields = {}
            for field_name in PatientCoreParameters.model_fields:
                ef = getattr(base_core, field_name)
                if field_name in edits:
                    edited_core_fields[field_name] = ExtractedField(
                        value=edits[field_name], source_quote=ef.source_quote,
                        source_document=ef.source_document, source_date=ef.source_date,
                        confidence=ef.confidence,
                    )
                else:
                    edited_core_fields[field_name] = ef
            edited_profile = PatientProfile(
                core_parameters=PatientCoreParameters(**edited_core_fields),
                flags=raw["profile"].flags,
                extraction_metadata=raw["profile"].extraction_metadata,
            )

            active_conflicts = resolve_conflicts_overridden_by_edits(raw["conflicts"], edits)
            review_screen = build_review_screen("canli_demo_hastasi", edited_profile, active_conflicts)

            st.caption(f"Uploaded files: {', '.join(raw['filenames'])}")

            if review_screen.conflicts:
                with st.container(border=True):
                    st.warning("Unresolved conflict(s) were found between the sources:")
                    for c in review_screen.conflicts:
                        st.markdown(f"- **{c.get('field', c.get('rule', '?'))}**: {c.get('detail', '')}")
                        for cand in c.get("candidates", []):
                            st.caption(
                                f"    {cand.get('value')} — {cand.get('source_document')} "
                                f"({cand.get('source_date') or 'no date'})"
                            )

            st.markdown("#### Extracted Data (Review / Correct)")
            new_edits = dict(edits)
            for item in review_screen.items:
                field_info = PatientCoreParameters.model_fields[item.field_name]
                label = FIELD_DISPLAY_LABELS.get(item.field_name, field_info.description or item.field_name)
                kind = widget_kind_for_field(item.field_name)
                widget_key = f"profile_field_{current_hash}_{item.field_name}"
                col_widget, col_status = st.columns([3, 1])
                with col_widget:
                    if kind == "select":
                        options = select_options_with_unknown(item.field_name)
                        index = select_index_for_value(item.field_name, item.value)
                        selected = st.selectbox(label, options, index=index, key=widget_key,
                                                 help=field_info.description)
                        new_edits[item.field_name] = None if selected == UNKNOWN_OPTION else selected
                    elif kind == "checkbox":
                        checked = st.checkbox(
                            label, value=bool(item.value) if item.value is not None else False,
                            key=widget_key, help=field_info.description,
                        )
                        st.caption("If left empty/unchecked, it is treated as 'absent'.")
                        new_edits[item.field_name] = checked
                    else:
                        default_val = float(item.value) if isinstance(item.value, (int, float)) else 0.0
                        entered = st.number_input(label, value=default_val, key=widget_key,
                                                   help=field_info.description)
                        # number_input always returns a numeric value -- it
                        # cannot represent None. If item.value is already None
                        # (the report does not contain this field at all) and
                        # the user has not changed the widget at all (it is
                        # still at the 0.0 seed default), we do not confuse
                        # this with "the user entered 0" and leave the field
                        # missing -- otherwise every empty field would silently
                        # become 0.0 (this was a real bug that caused
                        # Cockcroft-Gault to crash with an invalid value such
                        # as serum_creatinine=0). Deliberate limitation: if a
                        # user wants to intentionally enter exactly 0 into a
                        # field that is genuinely missing (e.g.
                        # hepatic_encephalopathy_grade=0), this cannot be
                        # distinguished from "untouched" -- the field still
                        # stays missing (a safer side to err on than accepting
                        # a false 0).
                        if item.value is not None or entered != default_val:
                            new_edits[item.field_name] = entered
                    if item.source_quote:
                        st.caption(f"Source: \"{item.source_quote}\" ({item.source_document or 'unknown'})")
                with col_status:
                    if item.validation_status == "ok":
                        if item.value is not None:
                            st.success("Validated")
                    elif item.validation_status == "out_of_range":
                        st.warning("Outside physiological range")
                    elif item.validation_status == "conflict":
                        st.warning("Conflict between sources")
                    else:
                        st.caption("Not found")
            st.session_state["patient_profile_edits"] = new_edits

            missing_required = [
                name for name in REQUIRED_FIELD_NAMES
                if getattr(edited_profile.core_parameters, name).value is None
            ]
            if not review_screen.ready_to_confirm:
                reasons = []
                if missing_required:
                    reasons.append(f"missing required field(s): {', '.join(missing_required)}")
                if review_screen.conflicts:
                    reasons.append("there are unresolved conflict(s)")
                st.caption(f"Before you can confirm: {'; '.join(reasons)}.")

            confirm_clicked = st.button(
                "Confirm", type="primary", disabled=not review_screen.ready_to_confirm,
                key="confirm_patient_profile_button",
            )
            if confirm_clicked:
                adjusted = confirm_and_apply(
                    review_screen, edited_profile, DEFAULT_BASE_PK_PARAMS, user_confirmed=True,
                )
                # active_patient_override: the single source for the "Basic
                # Information" sliders below -- whichever patient identity is
                # selected (a new or a saved patient), this confirmation
                # Temporarily (until saved) overrides that identity's slider defaults.
                st.session_state["active_patient_override"] = build_confirmed_patient_params(
                    adjusted, edited_profile.core_parameters,
                )
                if selected_patient_name == NEW_PATIENT_OPTION:
                    # The generation counter is incremented so that fresh slider
                    # widgets are produced for a new patient identity (see active_token).
                    st.session_state["new_patient_generation"] = (
                        st.session_state.get("new_patient_generation", 0) + 1
                    )
                st.success(
                    "Patient data confirmed — the 'Basic Information' fields below now "
                    "start from these values (they can still be fine-tuned by hand, and "
                    "this will not be permanent unless you save this patient under a name)."
                )
                st.rerun()

    # If there is an active_patient_override (from a PDF confirmation, not yet
    # Saved), it takes priority for the slider defaults below; otherwise the
    # on-disk values of the selected saved patient (if any) are used; and if
    # there is none of those either, we fall back to the existing (unchanged)
    # fixed defaults -- no slider was removed, only the source of value=
    # became conditional.
    override = st.session_state.get("active_patient_override")
    if override is not None:
        effective_defaults = override
        effective_adjustment_log = override.get("adjustment_log", [])
    elif active_saved_record is not None:
        effective_defaults = active_saved_record
        effective_adjustment_log = (active_saved_record.get("extra_metadata") or {}).get("adjustment_log", [])
    else:
        effective_defaults = None
        effective_adjustment_log = []

    if effective_adjustment_log:
        with st.expander("Applied Adjustments (from PDF extraction)"):
            for line in effective_adjustment_log:
                st.caption(line)

    def _patient_default(field_name, default, lo, hi, cast=float):
        if effective_defaults is None:
            return default
        val = effective_defaults.get(field_name)
        if val is None:
            return default
        return cast(max(lo, min(hi, val)))

    st.divider()
    st.markdown("#### Basic Information")
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.slider("Age", 18, 95, _patient_default("age", 45, 18, 95, cast=int),
                         key=f"age_{active_token}",
                         help="The patient's age — it is reflected in the report and the clinical "
                              "summary information; advanced age is a factor that must be taken "
                              "into account when interpreting the dose-response.")
        weight = st.slider("Weight (kg)", 40, 150, _patient_default("weight_kg", 76, 40, 150, cast=int),
                            key=f"weight_{active_token}",
                            help="The patient's weight — it determines the drug's volume of "
                                 "distribution (Vd), which is why the same dose produces a different "
                                 "concentration in patients of different weights.")
    with c2:
        height = st.slider("Height (cm)", 140, 210, _patient_default("height_cm", 175, 140, 210, cast=int),
                            key=f"height_{active_token}",
                            help="The patient's height — used in the body surface area calculation.")
        baseline_hr = st.slider("Baseline heart rate (bpm)", 50, 110, _patient_default("baseline_hr", 78, 50, 110, cast=int),
                                 key=f"baseline_hr_{active_token}",
                                 help="Heart rate: how many times the heart beats per minute (bpm = beats "
                                      "per minute). This is the patient's drug-free/resting value "
                                      "-- the CircAdapt simulation is also calibrated to this value.")
    with c3:
        baseline_sbp = st.slider("Baseline systolic blood pressure (mmHg)", 90, 180,
                                  _patient_default("baseline_sbp", 125, 90, 180, cast=int),
                                  key=f"baseline_sbp_{active_token}",
                                  help="Systolic blood pressure (SBP): the higher blood pressure value, "
                                       "measured at the moment the heart contracts and pumps blood (systole).")

    with st.expander("Advanced: Renal/Hepatic Function, Electrolytes, Comorbidity"):
        st.caption(
            "If these fields are left at their default (normal) values they have no "
            "effect at all — they only come into play when an abnormal value is entered."
        )
        e1, e2 = st.columns(2)
        with e1:
            renal_function = st.slider(
                "Renal (kidney) function (1.0=normal, 0=complete failure)", 0.0, 1.0,
                _patient_default("renal_function", 1.0, 0.0, 1.0), step=0.05,
                key=f"renal_function_{active_token}",
                help="When kidney function is impaired, the elimination of only the drugs "
                     "excreted by the kidneys (e.g. digoxin) slows down — drugs that are "
                     "independent of the kidneys (e.g. esmolol) are not affected.")
            potassium = st.slider(
                "Potassium (mEq/L, normal 3.5-5.0)", 2.0, 8.0,
                _patient_default("potassium_mEqL", 4.25, 2.0, 8.0), step=0.05,
                key=f"potassium_{active_token}",
                help="The potassium level in the blood. Hyperkalemia (>5.0, potassium being "
                     "higher than normal) slows the heart's electrical conduction (the AV node "
                     "-- the signal conduction between the upper and lower heart chambers).")
        with e2:
            hepatic_function = st.slider(
                "Hepatic (liver) function (1.0=normal, 0=complete failure)", 0.0, 1.0,
                _patient_default("hepatic_function", 1.0, 0.0, 1.0), step=0.05,
                key=f"hepatic_function_{active_token}",
                help="When liver function is impaired, the elimination of only the drugs "
                     "metabolized by the liver slows down.")
            calcium = st.slider(
                "Calcium (mg/dL, normal 8.5-10.5)", 5.0, 13.0,
                _patient_default("calcium_mgdL", 9.5, 5.0, 13.0), step=0.05,
                key=f"calcium_{active_token}",
                help="The calcium level in the blood. Calcium is directly proportional to "
                     "contractility (how strongly the heart muscle contracts) — hypocalcemia "
                     "(low calcium) reduces contractility.")
        comorbidity_options_list = list(COMORBIDITY_OPTIONS.keys())
        default_comorbidity_value = effective_defaults.get("comorbidity") if effective_defaults else None
        default_comorbidity_label = next(
            (label for label, val in COMORBIDITY_OPTIONS.items() if val == default_comorbidity_value),
            comorbidity_options_list[0],
        )
        comorbidity_label = st.selectbox(
            "Comorbidity", comorbidity_options_list,
            index=comorbidity_options_list.index(default_comorbidity_label),
            key=f"comorbidity_{active_token}",
            help="Comorbidity: a chronic heart disease the patient already has, independently "
                 "of this simulation. Heart failure = reduced contractility "
                 "(low EF / ejection fraction — the percentage of blood the heart pumps out "
                 "with each beat). Hypertension = chronically high vascular resistance/pressure.")
        comorbidity = COMORBIDITY_OPTIONS[comorbidity_label]

    # known_av_block_degree: there is no slider/widget for this field (see the
    # Step 0 review note) -- it is carried over directly (without going through
    # a widget) from the selected source (PDF confirmation or saved patient);
    # if there is neither, it stays None.
    active_known_av_block_degree = (
        effective_defaults.get("known_av_block_degree") if effective_defaults else None
    )

    st.divider()
    st.markdown("#### Save This Patient")
    save_name_default = selected_patient_name if selected_patient_name != NEW_PATIENT_OPTION else ""
    save_col1, save_col2 = st.columns([3, 1])
    with save_col1:
        patient_name_input = st.text_input(
            "Patient name/label", value=save_name_default, key=f"patient_name_input_{active_token}",
        )
    with save_col2:
        st.markdown("<div style='height:1.8rem'></div>", unsafe_allow_html=True)
        save_clicked = st.button("Save", key=f"save_patient_button_{active_token}", type="primary")
    if save_clicked:
        if not patient_name_input.strip():
            st.warning("Enter a patient name in order to save.")
        else:
            fields = {
                "age": age, "weight_kg": weight, "height_cm": height,
                "baseline_hr": baseline_hr, "baseline_sbp": baseline_sbp,
                "renal_function": renal_function, "hepatic_function": hepatic_function,
                "potassium_mEqL": potassium, "calcium_mgdL": calcium,
                "comorbidity": comorbidity, "known_av_block_degree": active_known_av_block_degree,
            }
            came_from_pdf = override is not None or (active_saved_record or {}).get("source") == "pdf_extraction"
            save_patient_record(
                patient_name_input.strip(), fields,
                source="pdf_extraction" if came_from_pdf else "manual",
                extra_metadata={"adjustment_log": effective_adjustment_log} if effective_adjustment_log else None,
            )
            st.session_state["_pending_patient_selection"] = patient_name_input.strip()
            st.session_state.pop("active_patient_override", None)
            st.success(f"'{patient_name_input.strip()}' was saved.")
            st.rerun()

# --- Tab 2: Drug Selection ---
with tab_drug:
    st.subheader("Drug & Simulation Settings")
    MAX_DRUGS = 8
    drug_keys = st.multiselect(
        "Drug(s)",
        options=list(all_drugs.keys()),
        format_func=lambda k: (
            f"{all_drugs[k].display_name} "
            f"[{DRUG_CLASS_LABELS.get(all_drugs[k].drug_class, all_drugs[k].drug_class)}]"
        ),
        default=[list(all_drugs.keys())[0]],
        max_selections=MAX_DRUGS,
        help="Beta-blocker: lowers heart rate/contractility. Vasodilator: lowers vascular "
             "resistance (does not touch contractility). Positive inotrope: increases contractility. "
             "If more than one drug is selected, polypharmacy mode runs — the combined effect "
             "of the drugs is computed on both the statistical side and the CircAdapt side. "
             f"At most {MAX_DRUGS} drugs — more than that is both clinically rare and "
             "significantly lengthens the computation time (especially in the dose sweep panel).",
    )
    if not drug_keys:
        st.warning("Select at least one drug to continue.")
        st.stop()
    if len(drug_keys) >= 5:
        st.info(
            f"{len(drug_keys)} drugs selected — as N grows, (i) the duration of the dose sweep "
            "panel increases roughly linearly (see CALIBRATION_REPORT.md, ~25 seconds at N=5), "
            "(ii) the probability of reaching Loewe additivity's `min(Emax)` ceiling (the upper "
            "limit set by the single drug with the lowest ceiling) increases — see the warnings "
            "in the results panel below."
        )

    n_runs = st.slider("Number of Monte Carlo trials", 50, 1000, 300, step=50,
                        help="How many times the same patient+drug combination will be "
                             "simulated (with individual variation randomly sampled each "
                             "time) — more trials give more stable statistics.")

    # Each selected drug has its own dose/EC50 settings -- when 2+ drugs are
    # selected each one is shown in its own expander, while for a single drug
    # they are shown directly (the same look as before).
    drugs: list = []
    for drug_key in drug_keys:
        base_drug = all_drugs[drug_key]
        container = st.expander(base_drug.display_name, expanded=(len(drug_keys) == 1)) \
            if len(drug_keys) > 1 else st.container()
        with container:
            # Each drug's real reference dose is very different (esmolol ~38mg,
            # nicardipine ~2.3mg) -- we adjust the slider range dynamically
            # according to the selected drug's own reference dose.
            ref_dose = base_drug.dose_mg_per_kg * weight if base_drug.dose_mg_per_kg else base_drug.dose_mg
            dose = st.slider("Dose (mg)", round(ref_dose * 0.2, 2), round(ref_dose * 3.0, 2),
                              round(ref_dose, 2), key=f"dose_{drug_key}",
                              help="The amount of drug administered. The default value is set according "
                                   "to the selected drug's own reference dose (usually in mg/kg, scaled "
                                   "by the patient's weight).")
            # EC50 can be very small depending on the drug (nicardipine: 0.0015 mg/L) --
            # a fixed "%.2f" format would show "0.00" in that case and hide the value.
            ec50_min, ec50_max = float(base_drug.ec50 * 0.2), float(base_drug.ec50 * 5)
            ec50_step = (ec50_max - ec50_min) / 100
            ec50 = st.slider("EC50 (effect threshold, mg/L)", ec50_min, ec50_max, float(base_drug.ec50),
                              step=ec50_step, format="%.5f", key=f"ec50_{drug_key}",
                              help="EC50: the concentration required for the drug to produce its "
                                   "HALF-MAXIMAL effect. A low EC50 means the drug is effective even "
                                   "in small amounts (potent/sensitive).")
        # dose_mg_per_kg=None: guarantees that the absolute mg value on the
        # slider is actually used -- otherwise, for drugs dosed by weight,
        # dose_mg_per_kg would always take priority and the slider would be
        # silently ignored.
        drugs.append(replace(base_drug, dose_mg=dose, dose_mg_per_kg=None, ec50=ec50))

    if len(drug_keys) > 1:
        interaction_matrix = build_interaction_matrix(drug_keys, all_drug_interactions)
        pk_interaction_matrix = build_pk_interaction_matrix(drug_keys, all_pk_drug_interactions)

        # Since there can be O(N²) pairs with N drugs (step 6), only the
        # Defined pairs (those with a record in the config) are shown as a
        # table, with direction information -- a view that scales with N
        # instead of the single-line message at N=2.
        interaction_rows = []
        for (a, b), factor in interaction_matrix.items():
            interaction_rows.append({
                "Type": "PD (effect magnitude)",
                "Drug 1": all_drugs[drug_keys[a]].display_name,
                "Drug 2": all_drugs[drug_keys[b]].display_name,
                "Direction": "symmetric (N≥3)" if len(drugs) >= 3 else "directional (Drug 1 dominant, frozen at N=2)",
                "Value": f"×{factor}",
                "Source": "configs/drug_interactions.yaml",
            })
        for (perpetrator, victim), auc_ratio in pk_interaction_matrix.items():
            record = next(
                r for r in all_pk_drug_interactions
                if r["perpetrator_drug"] == perpetrator and r["victim_drug"] == victim
            )
            interaction_rows.append({
                "Type": "PK (clearance/AUC)",
                "Drug 1": f"{all_drugs[perpetrator].display_name} (perpetrator)",
                "Drug 2": f"{all_drugs[victim].display_name} (victim)",
                "Direction": "directional (perpetrator → victim, not symmetric)",
                "Value": f"AUC ×{auc_ratio}",
                "Source": record["source"],
            })

        if interaction_rows:
            st.markdown("##### Known Drug Interactions")
            st.caption(
                "Only pairs that have a sourced record (configs/drug_*_interactions.yaml) "
                "are listed — undefined pairs are combined with the purely additive "
                "model; no extra synergy term is applied."
            )
            st.dataframe(pd.DataFrame(interaction_rows), use_container_width=True, hide_index=True)

        compare_with_loewe = st.checkbox(
            "Also compare with Loewe additivity (from the scientific literature, experimental)",
            value=False,
            help="Alongside the default (additive) model, this also runs a Loewe "
                 "additivity calculation (dose-equivalence based), which is "
                 "accepted as the standard in the pharmacology literature, and "
                 "compares the two results. The emax of the selected drugs (the "
                 "direction in which they lower/raise heart rate) must be the "
                 "same — otherwise this calculation is skipped.",
        )

        # Step 5 (N_DRUG_AUDIT.md/RESEARCH_N_DRUG.md): the question "which
        # drug's dose should be optimized" is the same clinical ambiguity at
        # N=2 and at N≥3 -- it used to be answered only at N=2 (under the
        # assumption that drugs[0] is fixed), and at N≥3 this panel was
        # Completely disabled. Now the user explicitly chooses which drug
        # they want to optimize, and all the other drugs stay fixed in the
        # role of "other drug(s) already in use" -- recommend_dose()'s
        # polypharmacy_result mechanism is already open to N drugs (see
        # simulation.py).
        target_drug_key = st.selectbox(
            "For which drug should the dose recommendation be calculated?",
            options=drug_keys,
            format_func=lambda k: all_drugs[k].display_name,
            help="The dose of the selected drug is optimized assuming the other "
                 "selected drug(s) are used as they are (fixed/current) — "
                 "it is not chosen automatically because 'which drug's dose "
                 "should be adjusted' is a clinical choice.",
        )
    else:
        interaction_matrix = None
        pk_interaction_matrix = None
        compare_with_loewe = False
        target_drug_key = drug_keys[0]

patient = Patient(
    name="Live Demo Patient", weight_kg=weight, height_cm=height,
    age=age, blood_type="A Rh+", baseline_hr=baseline_hr,
    baseline_sbp=baseline_sbp, baseline_dbp=80, baseline_spo2=97,
    renal_function=renal_function, hepatic_function=hepatic_function,
    potassium_mEqL=potassium, calcium_mgdL=calcium, comorbidity=comorbidity,
    known_av_block_degree=active_known_av_block_degree,
)

# When a single drug is selected, the existing (old) single-drug code path is
# preserved exactly -- in that case the `drug` variable is still a single Drug object.
drug = drugs[0]

# The "fingerprint" of the patient+drug inputs in effect at the moment the button
# was pressed -- used to warn the user, when results are shown, if the on-screen inputs differ from it.
current_inputs = (
    tuple(drug_keys), patient.age, patient.weight_kg, patient.height_cm, patient.baseline_hr,
    patient.baseline_sbp, patient.renal_function, patient.hepatic_function,
    patient.potassium_mEqL, patient.calcium_mgdL, patient.comorbidity,
    tuple((d.dose_mg, d.ec50) for d in drugs), n_runs, compare_with_loewe, target_drug_key,
)

# --- Tab 3: Simulation ---
with tab_sim:
    if st.button("Run Simulation", type="primary"):
        with st.spinner("Running the Monte Carlo (PK/PD) simulation..."):
            if len(drugs) == 1:
                mc_result = run_monte_carlo(patient, drug, n_realizations=n_runs)
            else:
                mc_result = run_polypharmacy_simulation(
                    patient, drugs, n_realizations=n_runs, interaction_matrix=interaction_matrix,
                    drug_keys=drug_keys, pk_interaction_matrix=pk_interaction_matrix,
                    # ADR-6 (N_DRUG_AUDIT.md Suspicion B): at N=2 the frozen
                    # (asymmetric, regression-locked) formula is preserved; at
                    # N≥3 we switch to the symmetrized (mean of emax[a]/emax[b])
                    # formula -- see the docstring of simulation.py >
                    # run_polypharmacy_simulation.
                    symmetric_interaction_terms=(len(drugs) >= 3),
                )
            mc_stats = summarize(mc_result)

            # Loewe additivity -- if the user ticked the checkbox, one more
            # calculation, based on true dose equivalence, is run alongside
            # the existing (additive) result (see pd.py > loewe_combined_effect).
            # It is only meaningful if the emax of all drugs points in the same
            # direction -- otherwise the ValueError is caught and shown gently to the user.
            loewe_stats = None
            loewe_error = None
            if len(drugs) > 1 and compare_with_loewe:
                try:
                    loewe_result = run_polypharmacy_simulation_loewe(patient, drugs, n_realizations=n_runs)
                    loewe_stats = summarize(loewe_result)
                except ValueError as e:
                    loewe_error = str(e)

        try:
            with st.spinner(
                "Running the CircAdapt heart simulation (baseline + with drug) — "
                "because it is a real cardiovascular mechanics model, this step can take "
                "from a few seconds to a few minutes, please wait..."
            ):
                if len(drugs) == 1:
                    heart_result = cached_run_comparison(patient, drug)
                else:
                    heart_result = cached_run_polypharmacy_comparison(patient, drugs)

            with st.spinner("Computing the best dose recommendation (statistical + mechanical risk)..."):
                if len(drugs) == 1:
                    dose_rec = recommend_dose(patient, drug, circadapt_results=heart_result)
                else:
                    # The general N≥2 case (step 5 -- previously only N=2 worked):
                    # the dose of the target drug chosen by the user is
                    # recommended assuming all the other selected drug(s) are
                    # used as they are (fixed/current) -- recommend_dose()
                    # already works on the logic of "this drug + the combined
                    # risk of the others" (polypharmacy_result=mc_result, the
                    # combined simulation of all N drugs -- at N=2 exactly the
                    # Same as the old behavior, except that "the other drug" is
                    # no longer a single name but the list of names of all the
                    # drugs other than the target).
                    target_idx = drug_keys.index(target_drug_key)
                    target_drug = drugs[target_idx]
                    other_names = ", ".join(
                        d.display_name for i, d in enumerate(drugs) if i != target_idx
                    )
                    dose_rec = recommend_dose(
                        patient, target_drug, circadapt_results=heart_result,
                        polypharmacy_result=mc_result, polypharmacy_description=other_names,
                    )

            polypharmacy_scale_rec = None
            polypharmacy_scale_error = None
            if len(drugs) >= 2:
                # Alongside the target-drug recommendation, a complementary
                # view that scales all doses by a common factor while
                # preserving the ratio the user chose (see simulation.py >
                # recommend_polypharmacy_dose_scale) -- a useful second
                # perspective at N=2 as well as at N≥3; it does not
                # automatically change the slider values.
                with st.spinner("Computing the N-drug dose scale recommendation (Loewe additivity)..."):
                    try:
                        polypharmacy_scale_rec = recommend_polypharmacy_dose_scale(
                            patient, drugs, n_realizations=150,
                            drug_keys=drug_keys, pk_interaction_matrix=pk_interaction_matrix,
                        )
                    except ValueError as e:
                        polypharmacy_scale_error = str(e)

            st.session_state["sim"] = {
                "dose_rec": dose_rec,
                "polypharmacy_scale_rec": polypharmacy_scale_rec,
                "polypharmacy_scale_error": polypharmacy_scale_error,
                "mc_result": mc_result,
                "mc_stats": mc_stats,
                "loewe_stats": loewe_stats,
                "loewe_error": loewe_error,
                "heart_result": heart_result,
                "drug_names": ", ".join(d.display_name for d in drugs),
                "drugs": drugs,
                "patient": patient,
                "inputs": current_inputs,
            }
        except CircAdaptException:
            st.error(
                "CircAdapt (the real cardiovascular mechanics engine) became "
                "numerically unstable for this patient/drug combination (a "
                "physically extreme scenario — e.g. a very high dose, an extreme "
                "comorbidity/electrolyte combination). This is a limit of "
                "CircAdapt's own solver — please change the dose, the patient or "
                "the drug and try again."
            )

    if "sim" not in st.session_state:
        st.info("Press the button above to see the results.")
    else:
        sim = st.session_state["sim"]

        if sim["inputs"] != current_inputs:
            st.warning(
                "You have changed the patient/drug inputs. The results below were still "
                "computed with the old inputs — press the button again to update them."
            )

        # --- Dose recommendation (statistical + CircAdapt mechanical risk combined) ---
        # Step 5: dose_rec is now always computed for N=1..8 drugs (for the target
        # drug chosen by the user, assuming the others are fixed) -- previously it
        # stayed None at N>2 and this panel was completely disabled.
        dose_rec = sim["dose_rec"]
        polypharmacy_scale_rec = sim.get("polypharmacy_scale_rec")
        polypharmacy_scale_error = sim.get("polypharmacy_scale_error")

        if dose_rec["mechanical_risk"]:
            st.error(f"**Recommended dose: {dose_rec['dose_mg']:.1f} mg**\n\n{dose_rec['reasoning']}")
        elif dose_rec["is_safe"]:
            st.success(f"**Recommended best dose: {dose_rec['dose_mg']:.1f} mg**\n\n{dose_rec['reasoning']}")
        else:
            st.warning(f"**Recommended dose: {dose_rec['dose_mg']:.1f} mg**\n\n{dose_rec['reasoning']}")

        # Common-scale view (N≥2) -- a complement to the target-drug
        # recommendation, not a separate/conflicting recommendation: it answers
        # the question "how safe is it if I scale all doses together by the
        # Same ratio".
        if polypharmacy_scale_rec is not None:
            adjusted_lines = "\n".join(
                f"- **{name}**: {mg:.2f} mg" for name, mg in polypharmacy_scale_rec["adjusted_doses"].items()
            )
            box = st.success if polypharmacy_scale_rec["is_safe"] else st.warning
            with st.expander("Alternative view: adjusting all drugs by a common scale", expanded=False):
                box(
                    f"**Recommended dose scale: x{polypharmacy_scale_rec['scale']:.2f} times the current ratio**\n\n"
                    f"{polypharmacy_scale_rec['reasoning']}\n\n"
                    f"Recommended doses accordingly (the sliders were not changed automatically; this is for information only):\n{adjusted_lines}"
                )
        elif polypharmacy_scale_error is not None:
            st.info(
                f"The common-scale dose recommendation could not be computed: {polypharmacy_scale_error} "
                "(probably the drugs' effect directions — the Emax signs — differ from one another, "
                "see pd.py > loewe_combined_effect / grouped_loewe_combined_effect)."
            )

        # --- PK/PD (Monte Carlo) results ---
        st.subheader("PK/PD Simulation — Heart Rate & Blood Pressure Distribution")
        fig_mc = plot_results(sim["mc_result"], patient, sim["drugs"][0], label=sim["drug_names"])
        st.pyplot(fig_mc)

        # Fix for N_DRUG_AUDIT.md Suspicion H: conc_runs used to carry only the
        # first drug's concentration and was not displayed anywhere (see the
        # audit) -- now, at N≥2, the concentration curve of all drugs is
        # plotted separately (SimulationResult.all_conc_runs, step 3.6).
        if len(sim["drugs"]) > 1 and getattr(sim["mc_result"], "all_conc_runs", None) is not None:
            st.markdown("##### Plasma Concentration per Drug (mean over N trials)")
            fig_conc, ax_conc = plt.subplots(figsize=(9, 3.2))
            all_conc = sim["mc_result"].all_conc_runs  # (n_drugs, n_realizations, n_timepoints)
            t = sim["mc_result"].t
            for d_idx, d in enumerate(sim["drugs"]):
                ax_conc.plot(t, all_conc[d_idx].mean(axis=0), label=d.display_name)
            ax_conc.set_xlabel("Time (hours)")
            ax_conc.set_ylabel("Concentration (mg/L)")
            ax_conc.legend()
            st.pyplot(fig_conc)

            # Contribution breakdown -- how much each drug contributes to the
            # combined heart rate/blood pressure change. heart_result["drug_effects"]
            # already carries each drug's isolated (what would happen if it were
            # given alone) PK/PD estimate (compute_drug_effect, without
            # CircAdapt) -- no extra computation is needed.
            st.markdown("##### Drug Contribution Breakdown (isolated PK/PD estimate)")
            st.caption(
                "The peak effect each drug could produce on its own (as if the others "
                "were not there) — the combined result in the combination is not the "
                "simple sum of these values (Loewe/additive combination, see the result "
                "above), but it gives a quick answer to the question 'which drug is "
                "driving this bradycardia (abnormally slow heartbeat) the most'."
            )
            contribution_rows = pd.DataFrame([
                {
                    "Drug": d.display_name,
                    "Isolated heart rate estimate (bpm)": eff["hr_drug"],
                    "Change from baseline (bpm)": eff["hr_drug"] - patient.baseline_hr,
                    "Isolated SBP estimate (mmHg)": eff["sbp_drug"],
                }
                for d, eff in zip(sim["drugs"], sim["heart_result"]["drug_effects"])
            ])
            st.dataframe(
                contribution_rows.style.format({
                    "Isolated heart rate estimate (bpm)": "{:.1f}", "Change from baseline (bpm)": "{:+.1f}",
                    "Isolated SBP estimate (mmHg)": "{:.1f}",
                }),
                use_container_width=True, hide_index=True,
            )

            # Mixed-direction combination warning (ADR-4) -- checked separately
            # for both HR and SBP (a drug's HR/SBP directions can be independent
            # of each other, see pd.py > grouped_loewe_combined_effect).
            hr_signs = {d.emax_hr >= 0 for d in sim["drugs"]}
            sbp_signs = {d.emax_sbp >= 0 for d in sim["drugs"]}
            if len(hr_signs) > 1 or len(sbp_signs) > 1:
                st.warning(
                    "**Mixed-direction combination:** some of the selected drugs lower heart "
                    "rate/blood pressure while others raise it. The mechanistic "
                    "fraction-product method used in this case (see pd.py > "
                    "mechanistic_fraction_combined_effect, RESEARCH_N_DRUG.md ADR-7) "
                    "is an exact mirror of the canonical formula of the heart "
                    "simulation in the CircAdapt tab (the multiplicative accumulation "
                    "of each drug's isolated heart rate fraction on the cardiac cycle "
                    "duration) — for HR the two engines now share the same "
                    "mathematics. On the SBP side, however, there is no direct "
                    "counterpart in CircAdapt itself (there, SBP emerges from the "
                    "PV-loop simulation), so the same approach is applied for the sake "
                    "of consistency with HR, but this part is **not a standard "
                    "method from the literature**; it is the project's own "
                    "engineering generalization. Keep this in mind when "
                    "interpreting the results."
                )

        st.subheader("Clinical Summary")
        summary_card = st.container(border=True)
        m1, m2, m3 = summary_card.columns(3)
        m1.metric("Mean lowest heart rate", f"{sim['mc_stats']['mean_min_hr']:.1f} bpm",
                   help="The mean of the LOWEST heart rate reached in each of the hundreds of "
                        "virtual trials — the heart rate at the moment the drug exerts its strongest effect.")
        m2.metric("5th-95th percentile range",
                   f"{sim['mc_stats']['p5_min_hr']:.0f} - {sim['mc_stats']['p95_min_hr']:.0f}",
                   help="The range within which the lowest heart rate falls in 90% of the trials — "
                        "a measure of the patient-to-patient uncertainty (arising from individual "
                        "variation).")
        m3.metric("Bradycardia risk (heart rate<50)", f"{sim['mc_stats']['pct_bradycardia_risk']:.1f}%",
                   help="Bradycardia: an abnormally slow heartbeat (a threshold of <50 bpm "
                        "is used). This percentage shows in what share of the trials the heart "
                        "rate dropped below this dangerous threshold.")

        # --- Loewe additivity comparison (optional, if the checkbox is ticked) ---
        if sim.get("loewe_error"):
            st.warning(
                f"Loewe additivity could not be computed: {sim['loewe_error']}"
            )
        elif sim.get("loewe_stats") is not None:
            st.subheader("Additive vs. Loewe Additivity Comparison")
            st.caption(
                "Two different scientific assumptions can produce two different results: the "
                "'Additive' model computes each drug's effect independently and adds/multiplies "
                "them (simple, the default). 'Loewe additivity', on the other hand, is a "
                "method that takes the dose equivalence of the drugs into account and is "
                "accepted as the standard in the pharmacology literature — especially when "
                "the drugs' ceiling effects (Emax) are far apart, the two models can give "
                "different results (see Tallarida, "
                "'Quantitative Methods for Assessing Drug Synergism')."
            )
            cmp_card = st.container(border=True)
            c1, c2 = cmp_card.columns(2)
            c1.metric("Additive model — mean lowest heart rate",
                      f"{sim['mc_stats']['mean_min_hr']:.1f} bpm")
            c2.metric("Loewe additivity — mean lowest heart rate",
                      f"{sim['loewe_stats']['mean_min_hr']:.1f} bpm",
                      delta=f"{sim['loewe_stats']['mean_min_hr'] - sim['mc_stats']['mean_min_hr']:+.1f} bpm")

            # ADR-5 (N_DRUG_AUDIT.md Suspicion C): Loewe's capping of the
            # combined effect at min(emax_i) becomes binding more often as N
            # grows -- which drug sets this ceiling is now shown explicitly
            # (see the scope-limitation note in pd.py > loewe_combined_effect).
            ceiling_drug = min(sim["drugs"], key=lambda d: abs(d.emax_hr))
            st.caption(
                f"ℹ️ The combined heart rate effect under Loewe additivity is capped by "
                f"**{ceiling_drug.display_name}**, the drug with the lowest ceiling (|Emax|) (|Emax_hr|="
                f"{abs(ceiling_drug.emax_hr):.0f} bpm) — "
                f"no matter how many drugs are added, the combination mathematically "
                f"cannot exceed this ceiling (see RESEARCH_N_DRUG.md ADR-5)."
            )

# --- Tab 4: CircAdapt Results ---
with tab_heart:
    if "sim" not in st.session_state:
        st.info("First run the simulation in the 'Simulation' tab.")
    else:
        sim = st.session_state["sim"]

        st.subheader("Real Heart Simulation with CircAdapt")
        st.caption(
            "Transfers the heart rate/blood pressure effect produced by the PK/PD chain to "
            "CircAdapt's real cardiovascular mechanics model — it is wired to a different "
            "mechanism depending on the drug class: beta-blocker/positive inotrope -> General.t_cycle + "
            "Patch.Sf_act (contractility); vasodilator -> General.t_cycle + ArtVen "
            "systemic resistance (contractility is not touched). It compares the "
            "left ventricular pressure without and with the drug."
        )

        heart = sim["heart_result"]

        # run_comparison() (single drug) returns "drug_effect" (singular),
        # run_polypharmacy_comparison() (N drugs) returns "drug_effects" (a list) --
        # we normalize both into a single list and display them the same way.
        drug_effects = [heart["drug_effect"]] if "drug_effect" in heart else heart["drug_effects"]
        for d, eff in zip(sim["drugs"], drug_effects):
            st.markdown(
                f"**{d.display_name} — peak effect:** t={eff['t_peak_hours']:.2f} hours, "
                f"concentration={eff['conc_peak']:.3f} mg/L, "
                f"effect fraction={eff['effect_fraction']:.2f}"
            )

        # Step 4.2: threshold exceedance is no longer only about AV block
        # (c_tau_av1) -- there is also a generalized pre-check for
        # t_cycle/Sf_act/ArtVen.p0 (see integrate_drug_with_circadapt.
        # cumulative_parameter_multipliers/circadapt_instability_risk). Both
        # leave p_drug/v_drug as np.nan -- .max()/.min() must not be called
        # here; instead, a message explaining which condition was triggered is shown.
        if heart.get("av_block_triggered", False):
            st.error(
                "**AV block triggered — no hemodynamic trace available "
                f"(HR={heart['hr_drug_model']:.0f} bpm, escape rhythm).** "
                "Because the cumulative AV conduction delay multiplier exceeded "
                "the threshold at which CircAdapt would numerically crash, a real "
                "pressure/volume simulation was not run — see "
                "CALIBRATION_REPORT.md §8."
            )
        elif heart.get("instability_triggered", False):
            unstable_param = heart.get("unstable_parameter")
            PARAM_EXPLANATIONS = {
                "t_cycle": "heart rate (cardiac cycle duration) — the selected drug(s) accumulate too strong/too "
                           "many negative or positive chronotropic (heart-rate-changing) effects",
                "Sf_act": "contractility (the heart's force of contraction) — the cumulative effect of the "
                          "beta-blocker/positive inotrope drugs is too large",
                "ArtVen.p0": "systemic vascular resistance — the cumulative effect of the vasodilator drugs is too large",
            }
            explanation = PARAM_EXPLANATIONS.get(unstable_param, unstable_param)
            st.error(
                f"**Numerical stability limit exceeded ({unstable_param}) — no hemodynamic trace "
                f"available.** This drug combination reaches a magnitude on {explanation} at which CircAdapt "
                "(the real heart mechanics engine) would numerically crash "
                "-- so the model was not run at all (it was detected in advance rather than "
                "waiting for it to crash and catching that). The heart rate estimate shown "
                f"(HR≈{heart['hr_drug_model']:.0f} bpm) is the estimate of the statistical "
                "PK/PD chain alone, without CircAdapt — see CALIBRATION_REPORT.md §10."
            )
        else:
            fig_heart = build_comparison_figure(
                heart["t_base"], heart["p_base"], heart["v_base"],
                heart["t_drug"], heart["p_drug"], heart["v_drug"],
                sim["drug_names"], heart["hr_base"], heart["hr_drug_model"],
            )
            st.pyplot(fig_heart)

            heart_metrics_card = st.container(border=True)
            h1, h2, h3, h4 = heart_metrics_card.columns(4)
            h1.metric(
                "Maximum LV pressure",
                f"{heart['p_drug'].max():.1f} mmHg",
                delta=f"{heart['p_drug'].max() - heart['p_base'].max():+.1f} mmHg",
                help="The highest value of the LV (left ventricle — the heart's main chamber "
                     "that pumps blood to the body) pressure during systole (the moment the "
                     "heart contracts and pumps blood).",
            )
            h2.metric(
                "LVEDV",
                f"{heart['v_drug'].max():.1f} mL",
                delta=f"{heart['v_drug'].max() - heart['v_base'].max():+.1f} mL",
                help="LVEDV / end-diastolic volume (the highest volume the heart reaches "
                     "in diastole — the phase in which it relaxes and fills with blood).",
            )
            h3.metric(
                "CircAdapt heart rate",
                f"{heart['hr_drug_model']:.0f} bpm",
                delta=f"{heart['hr_drug_model'] - heart['hr_base']:+.0f} bpm",
                help="Heart rate: how many times the heart beats per minute (bpm = beats per minute).",
            )
            if "tau_av_drug_ms" in heart and heart["tau_av_drug_ms"] is not None:
                h4.metric(
                    "AV delay (PR-interval-like)",
                    f"{heart['tau_av_drug_ms']:.0f} ms",
                    delta=f"{heart['tau_av_drug_ms'] - heart['tau_av_base_ms']:+.0f} ms",
                    help="The conduction delay of the AV node (the electrical signal "
                         "between the heart's upper/lower chambers) — in real clinical "
                         "practice it is seen on the ECG as the PR interval. "
                         "Beta-blocker/positive inotrope drugs and hyperkalemia target "
                         "this same parameter (Phase 5) — when the two are present "
                         "together, this value increases more than either produces on "
                         "its own. Excessive prolongation (clinically, >200ms is "
                         "generally accepted as the threshold for 1st-degree AV block) "
                         "is, in real life, an early warning sign of AV block risk "
                         "(see CALIBRATION_REPORT.md §5-6).",
                )

            # --- Clinically meaningful metrics: EF / CO ---
            st.subheader("Cardiac Function Assessment")
            st.caption(
                "Instead of raw pressure/volume numbers, the two standard metrics that "
                "cardiology actually uses: EF (ejection fraction — the percentage of the "
                "blood inside it that the heart pumps out with each beat) and CO (cardiac "
                "output — the total amount of blood the heart pumps per minute)."
            )

            edv_base, esv_base = heart["v_base"].max(), heart["v_base"].min()
            edv_drug, esv_drug = heart["v_drug"].max(), heart["v_drug"].min()

            ef_base = ejection_fraction(edv_base, esv_base)
            ef_drug = ejection_fraction(edv_drug, esv_drug)
            co_base = cardiac_output(edv_base, esv_base, heart["hr_base"])
            co_drug = cardiac_output(edv_drug, esv_drug, heart["hr_drug_model"])

            cls_base = classify_cardiac_function(ef_base, co_base)
            cls_drug = classify_cardiac_function(ef_drug, co_drug)

            ef_help = (
                "EF / ejection fraction (the percentage of the blood inside it that the "
                "heart pumps out with each beat). Normal: 55-70%. Mildly reduced: 40-54%. "
                "Low (a sign of heart failure): <40%."
            )
            co_help = (
                "CO / cardiac output — the total amount of blood the heart pumps "
                "per minute, in liters. Normal range: 4-8 L/min."
            )

            ef_co_card = st.container(border=True)
            col_base, col_drug = ef_co_card.columns(2)
            with col_base:
                st.markdown(f"**Baseline (no drug)** — {cls_base['summary']}")
                b1, b2 = st.columns(2)
                b1.metric("EF (baseline)", cls_base["ef_label"], help=ef_help)
                b2.metric("CO (baseline)", cls_base["co_label"], help=co_help)
            with col_drug:
                st.markdown(f"**With drug** — {cls_drug['summary']}")
                d1, d2 = st.columns(2)
                d1.metric("EF (with drug)", cls_drug["ef_label"],
                          delta=f"{ef_drug - ef_base:+.0f}", help=ef_help)
                d2.metric("CO (with drug)", cls_drug["co_label"],
                          delta=f"{co_drug - co_base:+.1f}", help=co_help)

            color_to_alert = {"green": st.success, "yellow": st.warning, "red": st.error}
            color_to_alert[cls_drug["overall_color"]](
                f"**Overall assessment (with drug):** {cls_drug['summary']} "
                f"({cls_drug['ef_label']}, {cls_drug['co_label']})"
            )

        # --- Data source traceability ---
        st.divider()
        with st.expander("What is this result based on?"):
            st.caption(
                "The source of every parameter used in this simulation — "
                "Literature (a published source) / Assumption (a representative "
                "value whose direction is grounded in real physiology but which "
                "requires calibration) / Patient data (the value entered for this "
                "patient). For full details and source references, see "
                "CALIBRATION_REPORT.md."
            )
            st.table([
                {
                    "Source Type": SOURCE_TYPE_LABEL.get(row["source_type"], "Unclassified"),
                    "Drug": d.display_name,
                    "Parameter": row["parameter"],
                    "Value": row["value"],
                    "Source": row["source_type"],
                    "Detail": row["detail"],
                }
                for d in sim["drugs"]
                for row in provenance_report(sim["patient"], d)
            ])

# --- Tab 5: Observe the World Model ---
# Meant to open up the simulation's "black box" and show every step in a
# readable way. It deliberately runs independently of CircAdapt (default
# engine: run_reference_trace, a noise-free/single PK/PD trace -- fast) --
# CircAdapt (slow) is run only if the "Show with Real Heart Model" button
# is pressed, and only for two reference moments (no drug / moment of peak
# effect); running CircAdapt at each of the 200 PK/PD time points would
# take minutes.
with tab_observe:
    st.subheader("Observe the World Model")
    st.caption(
        "This page opens up the simulation's 'black box' — it shows, without "
        "hiding anything, all the intermediate values computed at each time step "
        "(every link of the state + action -> new state chain)."
    )
    if len(drugs) > 1:
        observe_drug_key = st.selectbox(
            "Which drug should be examined step by step?",
            options=drug_keys,
            format_func=lambda k: all_drugs[k].display_name,
            key="observe_drug_key",
            help="This page (a step-by-step, single-trace view) shows the PK/PD "
                 "chain of a single drug — to see the combined result of the "
                 "combination, see the Simulation/CircAdapt tabs.",
        )
        observe_drug = drugs[drug_keys.index(observe_drug_key)]
        st.info(
            f"{len(drugs)} drugs are selected — this page (a step-by-step, single-trace view) "
            f"is running for the one you chose, **{observe_drug.display_name}**. "
            "To see the combined result of the combination, see the Simulation/CircAdapt "
            "tabs."
        )
    else:
        observe_drug = drug

    # --- Flow diagram ---
    flow1, flow_arrow1, flow2, flow_arrow2, flow3 = st.columns([4, 1, 4, 1, 4])
    with flow1:
        with st.container(border=True):
            st.markdown("**Input: Patient State**")
            st.caption("heart rate, blood pressure, weight, height")
    with flow_arrow1:
        st.markdown("<div style='text-align:center; padding-top:1.6rem; font-size:1.4rem;'>→</div>",
                     unsafe_allow_html=True)
    with flow2:
        with st.container(border=True):
            st.markdown("**Processing: PK/PD (+ CircAdapt)**")
            st.caption("concentration calculation, effect ratio calculation, (optional) real heart simulation")
    with flow_arrow2:
        st.markdown("<div style='text-align:center; padding-top:1.6rem; font-size:1.4rem;'>→</div>",
                     unsafe_allow_html=True)
    with flow3:
        with st.container(border=True):
            st.markdown("**Output: New State**")
            st.caption("new heart rate, new blood pressure, (optional) new EF/CO")

    st.caption(
        "These three boxes are a small-scale version of the 'input -> evolving patient "
        "state -> output' flow in Vivax's Acudx architecture — the table and "
        "controls below make every step of this flow concrete."
    )
    st.divider()

    # --- Reference trace: noise-free, single, reproducible (default/fast engine) ---
    ref = run_reference_trace(patient, observe_drug)
    n_points = len(ref["t"])

    st.markdown("#### State Table")
    st.caption(
        "Each row shows all the intermediate values the PK/PD engine computed "
        "at that time point — there is no noise/randomness as in Monte "
        "Carlo; it is a single, reproducible trace (ke=mean, "
        "individual sensitivity=1.0)."
    )
    state_table = pd.DataFrame({
        "Time (hours)": ref["t"],
        "Concentration (mg/L)": ref["conc"],
        "Drug Effect Ratio — Heart Rate (0-1)": ref["effect_hr"],
        "Drug Effect Ratio — Blood Pressure (0-1)": ref["effect_sbp"],
        "Heart Rate (bpm)": ref["hr"],
        "Systolic BP (mmHg)": ref["sbp"],
    })
    st.dataframe(
        state_table.style.format({
            "Time (hours)": "{:.2f}", "Concentration (mg/L)": "{:.4f}",
            "Drug Effect Ratio — Heart Rate (0-1)": "{:.2f}", "Drug Effect Ratio — Blood Pressure (0-1)": "{:.2f}",
            "Heart Rate (bpm)": "{:.1f}", "Systolic BP (mmHg)": "{:.1f}",
        }),
        use_container_width=True, height=280,
    )

    st.divider()

    # --- Inspect a Single Step ---
    st.markdown("#### Inspect a Single Step")
    st.caption(
        "Pick a time point — the entire INPUT/ACTION/COMPUTATION/OUTPUT "
        "chain for that moment will be shown explicitly."
    )
    step_idx = st.slider(
        "Select a time point", 0, n_points - 1, min(20, n_points - 1),
        help="Selects one of the 200 time points in the State Table — "
             "as you slide, the box below shows the state at exactly that moment.",
    )
    t_sel = ref["t"][step_idx]
    conc_sel = ref["conc"][step_idx]
    effect_sel = ref["effect_hr"][step_idx]
    hr_sel = ref["hr"][step_idx]
    sbp_sel = ref["sbp"][step_idx]
    hr_prev = ref["hr"][step_idx - 1] if step_idx > 0 else patient.baseline_hr
    sbp_prev = ref["sbp"][step_idx - 1] if step_idx > 0 else patient.baseline_sbp

    st.markdown(f"""
```
State at t = {t_sel:.2f} hours:

   Input (state entering this step): heart rate={hr_prev:.1f} bpm, blood pressure={sbp_prev:.1f} mmHg
   Action: {observe_drug.display_name} {observe_drug.dose_mg:.1f}mg (given at t=0, current concentration={conc_sel:.4f} mg/L)
   Computation: drug_effect_ratio = {effect_sel:.2f}  (Emax formula: sensitivity * conc / (EC50 + conc))
   Output (new state): heart rate={hr_sel:.1f} bpm, blood pressure={sbp_sel:.1f} mmHg
```
""")

    st.divider()

    # --- Monte Carlo's "hidden" values ---
    st.markdown("#### Inspect a Monte Carlo Trial")
    st.caption(
        "Why is the same patient+drug combination run hundreds of times? "
        "Because in each trial ke (the elimination rate) and the individual sensitivity "
        "are sampled at random — real patients do not all respond to a drug "
        "at the same rate either. Below you can pick a single trial and see the "
        "values sampled in that trial and its outcome.",
    )
    observe_n_runs = 300
    mc_for_observe = run_monte_carlo(patient, observe_drug, n_realizations=observe_n_runs)

    trial_idx = st.slider(
        "Select trial #", 0, observe_n_runs - 1, 0,
        help="Pick one of the 300 virtual Monte Carlo trials — each trial "
             "represents a different randomly sampled combination of ke and "
             "individual sensitivity for the same patient+drug.",
    )
    trial_ke = mc_for_observe.ke_values[trial_idx]
    trial_sens = mc_for_observe.sensitivity_values[trial_idx]
    trial_min_hr = float(mc_for_observe.hr_runs[trial_idx].min())
    population_mean_min_hr = float(mc_for_observe.hr_runs.min(axis=1).mean())

    tc1, tc2, tc3 = st.columns(3)
    tc1.metric("This trial's ke value", f"{trial_ke:.3f} /h",
               help="ke: a measure of how fast the drug is cleared from the body. "
                    "This is the specific value randomly sampled for this trial.")
    tc2.metric("This trial's sensitivity", f"{trial_sens:.2f}",
               help="Individual sensitivity: 1.0 = an average "
                    "patient. >1.0 = a patient who responds to the drug more strongly "
                    "than average, <1.0 = a weaker response.")
    tc3.metric("Lowest heart rate in this trial", f"{trial_min_hr:.1f} bpm",
               delta=f"{trial_min_hr - population_mean_min_hr:+.1f} bpm (vs. population mean)",
               help="The lowest heart rate reached in this single trial, compared with "
                    "the average of the 300 trials — the more 'extreme' the sampled "
                    "ke/sensitivity, the further the result deviates from "
                    "the average.")

    fig_trial, ax_trial = plt.subplots(figsize=(9, 3.2))
    ax_trial.plot(mc_for_observe.t, mc_for_observe.hr_runs.mean(axis=0),
                  color="gray", linewidth=1.5, linestyle="--", label="Population mean (300 trials)")
    ax_trial.plot(mc_for_observe.t, mc_for_observe.hr_runs[trial_idx],
                  color="#0E6E73", linewidth=2, label=f"Trial #{trial_idx}")
    ax_trial.set_xlabel("Time (hours)")
    ax_trial.set_ylabel("Heart rate (bpm)")
    ax_trial.legend()
    st.pyplot(fig_trial)

    st.divider()

    # --- Show with the Real Heart Model (optional, CircAdapt) ---
    st.markdown("#### Show with the Real Heart Model")
    st.caption(
        "CircAdapt (the real cardiovascular mechanics engine) is not run at "
        "every one of the 200 PK/PD points above — because each run takes a few "
        "seconds — but only for two reference moments: "
        "drug-free (baseline) and the moment of peak effect."
    )
    observe_inputs = current_inputs + (observe_drug.display_name,)
    if st.button("Show with the Real Heart Model"):
        try:
            with st.spinner("Running CircAdapt..."):
                st.session_state["observe_heart"] = {
                    "result": cached_run_comparison(patient, observe_drug),
                    "inputs": observe_inputs,
                }
        except CircAdaptException:
            st.error(
                "CircAdapt became numerically unstable for this patient/drug "
                "combination — please change the dose, the patient or the drug "
                "and try again."
            )

    if "observe_heart" in st.session_state:
        oh = st.session_state["observe_heart"]
        if oh["inputs"] != observe_inputs:
            st.warning("The inputs have changed — press the button again for an up-to-date result.")
        oh_heart = oh["result"]
        if oh_heart.get("av_block_triggered", False):
            st.error(
                "**AV block triggered — no hemodynamic trace is available "
                f"(HR={oh_heart['hr_drug_model']:.0f} bpm, escape rhythm).** "
                "A real pressure/volume simulation was not run for the moment of "
                "peak effect — see CALIBRATION_REPORT.md §8."
            )
        elif oh_heart.get("instability_triggered", False):
            st.error(
                f"**Numerical stability limit exceeded ({oh_heart.get('unstable_parameter')}) "
                "-- no hemodynamic trace is available.** This dose/patient combination reaches "
                "a magnitude at which CircAdapt would crash numerically — the model was never run, "
                f"and the heart rate shown (HR≈{oh_heart['hr_drug_model']:.0f} bpm) is only the PK/PD "
                "estimate. See CALIBRATION_REPORT.md §10."
            )
        else:
            edv_b, esv_b = oh_heart["v_base"].max(), oh_heart["v_base"].min()
            edv_d, esv_d = oh_heart["v_drug"].max(), oh_heart["v_drug"].min()
            rows = pd.DataFrame([
                {
                    "Reference Moment": "Drug-free (baseline)",
                    "Heart rate (bpm)": oh_heart["hr_base"],
                    "EDV (mL)": edv_b, "ESV (mL)": esv_b,
                    "EF (%)": ejection_fraction(edv_b, esv_b),
                },
                {
                    "Reference Moment": "Moment of peak effect",
                    "Heart rate (bpm)": oh_heart["hr_drug_model"],
                    "EDV (mL)": edv_d, "ESV (mL)": esv_d,
                    "EF (%)": ejection_fraction(edv_d, esv_d),
                },
            ])
            st.dataframe(
                rows.style.format({
                    "Heart rate (bpm)": "{:.0f}", "EDV (mL)": "{:.1f}",
                    "ESV (mL)": "{:.1f}", "EF (%)": "{:.1f}",
                }),
                use_container_width=True, hide_index=True,
            )

# --- Tab 5.5: JEPA World Model (Experimental) ---
# Deliberately separate from the "Observe the World Model" tab: that tab
# explains the mechanistic PK/PD flow, which is completely independent of
# CircAdapt (see the comment at the top of that tab). This tab, by contrast,
# compares the prediction of a genuinely learned neural network
# (JEPA -- see proje_detayli_anlatim.html Section 8) with CircAdapt's real
# result for the same trajectory -- it does not replace CircAdapt, it merely
# sits beside it, explicitly labelled "experimental".
with tab_jepa:
    st.subheader("Learned (JEPA) World Model — Experimental")
    st.caption(
        "A beat-by-beat autoregressive neural network (JEPA) trained on data "
        "generated by CircAdapt — it tries to predict the heart's next moment "
        "without knowing anything about the underlying physics, learning purely from the pattern. "
        "Below, this prediction is shown side by side with the value CircAdapt "
        "actually computed for the same trajectory."
    )
    st.warning(
        "**This model is not yet intended for production/decision support** — it is "
        "for research/demonstration purposes only. For detailed experiment results see "
        "proje_detayli_anlatim.html Section 8 and logs/SUMMARY_1560.md."
    )

    jepa_version = st.radio(
        "JEPA model",
        options=["v6", "jepa21", "v4_dual_stream", "v3_goal_joint", "v1_hibrit", "v2_joint"],
        format_func=lambda v: {
            "v6": "JEPA v6 (seed ensemble + field-selective) — recommended",
            "jepa21": "JEPA v4 (difference embedding + new physics)",
            "v4_dual_stream": "JEPA v5 (dual-stream encoder) — experimental",
            "v3_goal_joint": "JEPA v3 (goal-state + end-to-end)",
            "v1_hibrit": "Hybrid (v1)",
            "v2_joint": "JEPA v2 (end-to-end)",
        }[v],
        horizontal=True,
        key="jepa_version",
        help="JEPA v6 (9 September 2026, the new default): 6 independent models trained "
             "with the same physics and recipe as JEPA v4 are used "
             "together — 3 of them are identical to JEPA v4, and 3 add the patient's "
             "age/weight/baseline values as a small correction to the "
             "LVEDV/LVESV (end-diastolic/end-systolic volume, i.e. the volume at the end of filling/emptying) output only. "
             "Averaging the predictions of models trained with the same recipe turns out "
             "more accurate than a single model (the random training errors "
             "cancel each other out); LVEDV/LVESV are read only from the 3 patient-"
             "aware models among these 6, and EF/heart rate/cardiac output from the other 3. "
             "Measured (6 real patients, against CircAdapt): the LVESV error dropped "
             "from 72% to 48%, and LVEDV from 32% to 25%; there is no change at all in EF/heart rate/cardiac "
             "output. JEPA v4 (formerly JEPA 2.1): the working representation is not an absolute "
             "embedding but the change relative to the pre-drug state; it was also trained on data generated "
             "with corrected physics (the PFC flow target is scaled to the "
             "patient, the regulator is off during the drug window, a 40 s effect "
             "lag) and uses a 10-second frame interval. Measured: "
             "the movement in cardiac output rises from 0.011 to 0.205 (18x), "
             "at the same CircAdapt cost. v3/v1/v2 were trained with the old physics and "
             "are run with their own physics — so that the comparison stays fair. "
             "v5 (formerly JEPA 4.0): the same predictor/decoder recipe as v3 "
             "(except that the encoder processes the state vector in two separate streams, "
             "patient information/curve, instead of a single network), but it was trained on data "
             "generated with the two flags of JEPA v4 that fix cardiac "
             "output/LVESV (BSA/q0 scaling + PFC "
             "off during the drug window) — there is no effect "
             "lag and no 10 s frame interval, so it is run with its own (partially "
             "corrected) physics, which can be shared neither with that of v1/v2/v3 nor with that of "
             "JEPA v4. v3: v1's \"goal-state\" predictor + v2's "
             "end-to-end decoder training together — the best measured under the "
             "old physics. v1: a field-wise hybrid (heart rate/LVEDV/LVESV from the goal-state "
             "model, EF/CO from the delta model). v2: a single model, plain delta + "
             "end-to-end.",
    )
    with st.expander("About the selected model"):
        if jepa_version == "v6":
            st.caption(
                "**JEPA v6 — seed ensemble + field-selective readout.** "
                "Exactly the same physics and recipe as JEPA v4; instead of a single model, "
                "the predictions of 6 independent training runs are used together. If you "
                "train the same recipe more than once (with a different random initialization), "
                "you get models that are close to each other but not identical — "
                "averaging their predictions in physical units (the EF/cardiac-output/"
                "heart-rate/LVEDV/LVESV numbers, not the embedding space) "
                "makes each model's own idiosyncratic random errors "
                "cancel each other out. 3 models contribute to this average; "
                "the other 3 additionally add the patient's "
                "age/weight/baseline values as a small correction to the LVEDV/LVESV output only "
                "(this information is not given to EF/heart rate at all, because it does not help there). "
                "Measured (6 real patients, against CircAdapt, beta blocker): the LVESV "
                "error dropped from 72% of the naive baseline (making no prediction at all) to "
                "48%, and LVEDV from 32% to 25%; there is no change at all in "
                "EF/cardiac output/heart rate, because those are still read from only 3 members."
            )
        elif jepa_version == "jepa21":
            st.caption(
                "**JEPA v4 (formerly JEPA 2.1) — two changes together.** (1) **Corrected physics:** "
                "the flow target of the PFC (pressure-flow regulator) is now scaled to the patient's body "
                "surface area and is switched off during the drug window; "
                "in addition, a 40-second lag was placed between the drug's concentration in the blood and its effect in the "
                "tissue. Without these three, cardiac output (the total amount of blood "
                "the heart pumps per minute) barely moved at all. "
                "Measured: movement 0.011 → 0.205 L/min (18x), at the same computational "
                "cost. (2) **Difference embedding:** the model now represents not the patient's absolute "
                "state but the change relative to the pre-drug state — "
                "it spends its capacity on the drug's effect rather than on patient identity. "
                "The first model to beat the naive baseline (copy t=0) in 5 out of 5 "
                "fields; LVEDV is below the threshold for the first time. The frame interval is 10 seconds, "
                "so the plot has 241 points instead of 17. "
                "Note: the 40-second lag is a representative value — no published "
                "effect-compartment constant for esmolol could be found."
            )
        elif jepa_version == "v4_dual_stream":
            st.caption(
                "**v5 (formerly JEPA 4.0) — dual-stream encoder + corrected "
                "CO/LVESV physics, experimental.** The same predictor (goal-state) "
                "and the same end-to-end decoder training recipe as v3 — its encoder processes the state "
                "vector (curve + patient information) not with a single MLP but by passing the patient "
                "covariates (age/weight/baseline values) and the trajectory/heart-rate "
                "dynamics (the pressure/volume curves that change from frame to frame under the "
                "drug's effect) through two separate small networks and then merging them. "
                "In addition, it was trained on data generated with the two flags of JEPA v4 (formerly JEPA 2.1) that fix cardiac output/LVESV "
                "(the PFC's flow target scaled to the patient's body surface area + "
                "the regulator off during the drug window) — "
                "but it does not have JEPA v4's third flag (the 40 s effect lag) or the 10 s "
                "frame interval; it is still on the old 150 s frame interval. For this reason "
                "it generates its own separate CircAdapt reference (which can be shared neither with that of v1/v2/v3 nor "
                "with that of JEPA v4). "
                "Note: earlier in this project a separate \"v4\" experiment "
                "(v3 with covariance regularization, `dynamics_jepa4_cov0.04_seed0`, "
                "with the old physics) was carried out but never added to Streamlit — this "
                "model is not the same as that one; to avoid confusion it is labelled \"v5 (dual-"
                "stream)\" here."
            )
        elif jepa_version == "v3_goal_joint":
            st.caption(
                "**v3 (formerly JEPA 3.0) — the best model measured.** It combines two "
                "gains: the \"goal-state\" architecture (the prediction moves toward a goal "
                "defined relative to the patient's own pre-drug state; "
                "it markedly improves generalization to real patients) + end-to-end "
                "training (the decoder is trained not in a separate phase but at the same time as the "
                "encoder). The first model to beat the naive baseline (predict nothing, "
                "copy t=0) on the synthetic test set in 5 out of 5 fields and in 3 out of 3 training "
                "repeats. On the 6 real patients x 3 drugs "
                "benchmark it is the clear best in EF/LVEDV/LVESV, tied for best in CO, "
                "and practically equal to v1 in heart rate."
            )
        elif jepa_version == "v1_hibrit":
            st.caption(
                "**v1 (hybrid):** heart rate/LVEDV/LVESV from the \"goal-state\" architecture, "
                "**EF and CO from the old (delta-based) model** — a field-wise "
                "mix. It was the best configuration until v3 arrived; in heart rate it is still "
                "neck and neck with v3."
            )
        else:
            st.caption(
                "**v2 (formerly JEPA 2.0):** end-to-end training, but with a plain (no goal-state) "
                "predictor. It looked good on the synthetic test set, but "
                "it lost to v1 in heart rate in 5 of the 6 real patients — v3 was built precisely "
                "to close this gap. It is kept for comparison purposes."
            )
    st.caption(
        "**Note — CO (cardiac output) is weak in all three models:** this is not a training "
        "problem. Because CircAdapt's PFC (pressure-flow regulator) component "
        "calibrates every patient to the same output target, independent of body "
        "size, the CO in the training data is almost constant across all "
        "780 patients (mean 5.094, standard deviation 0.004). The root cause "
        "has been found and the fix is ready in the code (scaling to the patient's body surface "
        "area + disabling the PFC during the drug window); in a small-"
        "scale validation the between-patient variability of CO increased "
        "28-fold. The data has not yet been regenerated at full scale with this fix."
    )

    # Step 6: previously only the class of drugs[0] was checked -- when N drugs
    # were selected, even if the first drug was from an unsupported class (e.g.
    # a vasodilator), the whole tab was closed needlessly although the list held a
    # Supported drug (e.g. a beta blocker in 2nd position). Now the user can
    # choose among all selected drugs that are in a supported class.
    supported_drug_keys = [k for k in drug_keys if all_drugs[k].drug_class in SUPPORTED_DRUG_CLASSES]
    # The cache key is initialized in the outer scope -- the render block
    # below is outside this block and the key could otherwise be undefined.
    _cache_key = None
    if not supported_drug_keys:
        st.info(
            f"The JEPA model has so far been trained only on drugs of the **beta blocker** and **positive inotrope** "
            f"classes — none of the selected drug(s) "
            "(" + ", ".join(f"{all_drugs[k].display_name} [{DRUG_CLASS_LABELS.get(all_drugs[k].drug_class, all_drugs[k].drug_class)}]" for k in drug_keys) + ") "
            "is supported. Choose a suitable drug in the 'Drug Selection' tab."
        )
    else:
        if len(drug_keys) > 1:
            jepa_drug_key = st.selectbox(
                "Which drug should the JEPA prediction run for?",
                options=supported_drug_keys,
                format_func=lambda k: all_drugs[k].display_name,
                key="jepa_drug_key",
                help="The JEPA model was trained on SINGLE-drug trajectories — "
                     "it predicts not the combined effect of the combination but the isolated "
                     "effect of the single drug you choose.",
            )
            jepa_drug = drugs[drug_keys.index(jepa_drug_key)]
            if len(supported_drug_keys) < len(drug_keys):
                unsupported = [all_drugs[k].display_name for k in drug_keys if k not in supported_drug_keys]
                st.caption(
                    f"Note: {', '.join(unsupported)} is not among the options because it is "
                    "not supported by JEPA."
                )
        else:
            jepa_drug = drug

        # The delta decoding option is above the button -- since it is part of
        # the cache key, it must be readable on every rerun.
        if jepa_version in ("v3_goal_joint", "v4_dual_stream"):
            st.checkbox(
                "Delta decoding (recommended)", value=True, key="jepa_delta_cozme",
                help="Reads the decoder's output not as an absolute value but as the change "
                     "relative to the pre-drug frame. Measured: the EF error drops from 191% of the naive "
                     "baseline to 40%, and heart rate from 96% to 26%. "
                     "You can turn it off to compare.")

        # --- Model only (CircAdapt off) -----------------------------------
        # See the build_model_only_frames docstring: because v4/v6 use a
        # difference embedding, the P-V curve of the first frame is not needed;
        # the baseline scalars are already measured in the clinic (echo + monitor).
        sadece_model = False
        _taban_olcum = None
        if jepa_version in JEPA_SADECE_MODEL_SURUMLERI:
            sadece_model = st.checkbox(
                "Do not run CircAdapt — run the model only",
                value=False, key="jepa_sadece_model",
                help="Normally this tab first runs CircAdapt (the real heart mechanics "
                     "engine) to produce the comparison curve; that is the part "
                     "that actually eats up the time. While this box is ticked, CircAdapt "
                     "is never called — the model's true deployment "
                     "cost is measured. The reason this is possible: JEPA v4/v6 "
                     "represent not the patient's absolute state but the change "
                     "relative to the pre-drug state (difference embedding), so the "
                     "pressure-volume curve of the first frame does not affect the prediction at all — "
                     "verified at the bit level. The only inputs the model really "
                     "needs: the patient's data + the drug's "
                     "concentration curve (analytic, without CircAdapt) + "
                     "the BASELINE measurement. In the clinic the baseline measurement comes from echocardiography "
                     "(an ultrasound of the heart) and from the monitor; here it is "
                     "entered by hand. No comparison curve is produced — since the true "
                     "value is unknown, the error (MAE) cannot be computed.")
            if sadece_model:
                st.caption(
                    "**Baseline measurement** — the model's starting point. The model predicts not an "
                    "absolute value but the change relative to the pre-drug state; "
                    "for the statement \"−4 beats/min\" to mean anything, it has to know "
                    "what it is −4 from. In a real patient these three numbers "
                    "are already measured (the volumes from echocardiography / an ultrasound of the "
                    "heart, the heart rate from the monitor). The volumes of the registered patient here, "
                    "however, can only come from CircAdapt — the button below "
                    "is for that: instead of the full trajectory (241 frames, ~45 s) "
                    "it runs just a single baseline call (~1 s)."
                )
                # The defaults are put into session_state in advance: if `value=` and
                # `key=` are used together and the key is written afterwards,
                # Streamlit raises a warning. They are reset when the patient changes --
                # one patient's volumes must not carry over to another.
                if st.session_state.get("jepa_taban_hasta") != patient.name:
                    st.session_state["jepa_taban_hasta"] = patient.name
                    st.session_state["jepa_taban_edv"] = 120.0
                    st.session_state["jepa_taban_esv"] = 50.0
                    st.session_state["jepa_taban_hr"] = float(patient.baseline_hr)
                    st.session_state["jepa_taban_sure"] = None
                if st.button("Get the baseline for this patient from CircAdapt "
                             "(single call, ~1 s)", key="jepa_taban_circadapt"):
                    try:
                        _t_tb = time.perf_counter()
                        _m_tb = run_baseline(patient, apply_bsa_q0_fix=True)
                        _tt, _pp, _vv = lv_pressure_volume(_m_tb)
                        _sure_tb = time.perf_counter() - _t_tb
                        # We write the widget keys directly and rerun --
                        # writing to session_state after the widget has been created
                        # is an error in Streamlit, which is why the button is above the boxes.
                        st.session_state["jepa_taban_edv"] = float(np.max(_vv))
                        st.session_state["jepa_taban_esv"] = float(np.min(_vv))
                        st.session_state["jepa_taban_hr"] = float(
                            60.0 / float(_m_tb["General"]["t_cycle"]))
                        st.session_state["jepa_taban_sure"] = _sure_tb
                        st.rerun()
                    except CircAdaptException:
                        st.error("CircAdapt could not solve the baseline state for this "
                                 "patient — enter the values by hand.")
                if st.session_state.get("jepa_taban_sure") is not None:
                    st.caption(
                        f"Baseline obtained from CircAdapt "
                        f"({st.session_state['jepa_taban_sure']:.2f} s). This time is "
                        "not included in the speed-up calculation below — it is measured separately and "
                        "reported separately."
                    )
                _c1, _c2, _c3 = st.columns(3)
                with _c1:
                    _edv0 = st.number_input(
                        "LVEDV (mL)", min_value=30.0, max_value=350.0,
                        step=1.0, key="jepa_taban_edv",
                        help="End-diastolic volume (volume at the end of filling) — the amount of blood in the left ventricle (the heart's main chamber, which "
                             "pumps blood to the body) just before it "
                             "contracts. Typically 100-150 mL in an adult.")
                with _c2:
                    _esv0 = st.number_input(
                        "LVESV (mL)", min_value=10.0, max_value=300.0,
                        step=1.0, key="jepa_taban_esv",
                        help="End-systolic volume (volume at the end of emptying) — the blood left over in the left "
                             "ventricle after the contraction is finished. Typically 35-60 mL in an adult.")
                with _c3:
                    _hr0 = st.number_input(
                        "Heart rate (beats/min)", min_value=30.0, max_value=180.0,
                        step=1.0, key="jepa_taban_hr",
                        help="Resting heart rate before the drug is given. The default is "
                             "the baseline heart rate in the patient record.")
                if _esv0 >= _edv0:
                    st.error("LVESV must be smaller than LVEDV (with every beat the heart "
                             "empties part of its volume) — correct the values.")
                    sadece_model = False
                else:
                    _taban_olcum = (float(_edv0), float(_esv0), float(_hr0))
                    st.caption(
                        f"EF derived from this baseline (ejection fraction — the "
                        f"percentage of blood pumped out with each beat): "
                        f"**{ejection_fraction(_edv0, _esv0):.1f}%**, cardiac "
                        f"output (the total blood pumped per minute): "
                        f"**{cardiac_output(_edv0, _esv0, _hr0):.2f} L/min**."
                    )

        # --- Cache key ---------------------------------------------------
        # Everything that affects the result goes into the key. When the model is
        # changed and a new prediction is run, the previous result is not deleted;
        # on switching back to the old model that result is shown without being
        # Regenerated. (The CircAdapt reference takes ~50 seconds -- there is no
        # point in repeating it for nothing.)
        _hasta_imza = (patient.name, patient.weight_kg, patient.height_cm, patient.age,
                       patient.baseline_hr, patient.baseline_sbp, patient.baseline_dbp,
                       patient.baseline_spo2, patient.renal_function,
                       patient.hepatic_function, patient.potassium_mEqL,
                       patient.calcium_mgdL, patient.comorbidity)
        _cache_key = (jepa_version, _hasta_imza, jepa_drug.display_name,
                      round(float(jepa_drug.dose_mg_per_kg or 0.0), 8),
                      round(float(jepa_drug.dose_mg or 0.0), 6),
                      bool(st.session_state.get("jepa_delta_cozme", True))
                      if jepa_version in ("v3_goal_joint", "v4_dual_stream") else None,
                      # A model-only run is a separate result (no reference curve,
                      # baseline entered by hand) -- it must not overwrite the
                      # result with CircAdapt; the two must be stored side by side.
                      _taban_olcum if sadece_model else None)
        _onbellek = st.session_state.setdefault("jepa_results", {})

        if st.button("Run the 40-Minute Prediction with JEPA", type="primary"):
            # Timing: CircAdapt (if any) and the model's rollout time are measured
            # Separately. This project previously made the mistake of "comparing
            # different denominators" (the model had been timed on one machine,
            # CircAdapt on another) -- here both are measured on the same
            # machine, in the same run.
            _circadapt_sn = None
            _model_sn = None
            if sadece_model:
                # CircAdapt is never called. The frames are built from the analytic
                # concentration curve + the hand-entered baseline measurement; the frame
                # timing is the same as that of JEPA v4/v6 (10 s interval).
                _edv0s, _esv0s, _hr0s = _taban_olcum
                traj_result = TransientTrajectoryResult(
                    frames=build_model_only_frames(
                        patient, jepa_drug, _edv0s, _esv0s, _hr0s,
                        window_min=JEPA21_WINDOW_MIN,
                        frame_interval_min=JEPA21_FRAME_INTERVAL_MIN,
                    ),
                    truncated=False,
                )
            else:
                _t0 = time.perf_counter()
                with st.spinner(
                    "Generating a real, 40-minute beat-by-beat reference trajectory from "
                    "CircAdapt (16 frames, each frame several CircAdapt beats) — this "
                    "can take from a few seconds up to a minute..."
                ):
                    try:
                        if jepa_version in ("jepa21", "v6"):
                            # JEPA v6 was trained with the same physics as JEPA v4 (see
                            # data/transient_dataset_v5/generation_config.json --
                            # exactly the same physics as v3_lag, proven with
                            # verify_v5_matches_v3lag.py) -- the reference trajectory
                            # must be generated with the same physics too. Otherwise the
                            # model is produced with one physics and the curve it is
                            # compared against with another (this mistake was made once).
                            traj_result = run_transient_trajectory(
                                patient, jepa_drug, window_min=JEPA21_WINDOW_MIN,
                                frame_interval_min=JEPA21_FRAME_INTERVAL_MIN,
                                apply_bsa_q0_fix=True, disable_pfc_during_drug=True,
                                effect_lag_tau_s=JEPA21_EFFECT_LAG_TAU_S,
                            )
                        elif jepa_version == "v4_dual_stream":
                            # v5 was trained with the two CO/LVESV-correcting flags of
                            # JEPA v4 (BSA/q0 + PFC off) but on the old 150 s frame interval
                            # and without the effect lag (see the comment above
                            # JEPA_MODEL_DIR_V4) -- it cannot share the reference of
                            # v1/v2/v3 (the physics differ).
                            traj_result = run_transient_trajectory(
                                patient, jepa_drug, window_min=JEPA_WINDOW_MIN,
                                frame_interval_min=JEPA_FRAME_INTERVAL_MIN,
                                apply_bsa_q0_fix=JEPA4_APPLY_BSA_Q0_FIX,
                                disable_pfc_during_drug=JEPA4_DISABLE_PFC_DURING_DRUG,
                            )
                        else:
                            # v1/v2/v3 were trained with the old physics -- run with their own physics.
                            traj_result = run_transient_trajectory(
                                patient, jepa_drug, window_min=JEPA_WINDOW_MIN,
                                frame_interval_min=JEPA_FRAME_INTERVAL_MIN,
                            )
                    except CircAdaptException:
                        st.error(
                            "CircAdapt became numerically unstable for this patient/drug "
                            "combination — please change the dose or the patient and "
                            "try again."
                        )
                        traj_result = None
                _circadapt_sn = time.perf_counter() - _t0

            if traj_result is not None:
                if len(traj_result.frames) < 2:
                    st.error(
                        "Not enough frames could be generated (at least 2 frames — baseline + 1 "
                        "step — are required); the rollout cannot be shown."
                    )
                else:
                    if traj_result.truncated:
                        st.warning(
                            "The trajectory was cut short because of a CircAdapt numerical "
                            "instability — the steps shown may not cover the full 40 "
                            "minutes."
                        )
                    # --- Drug coverage warning ---
                    # The model was trained only on the pharmacodynamics of esmolol;
                    # the action vector does not carry the drug identity. Measured (data
                    # with the new physics, 3 seeds, 6 patients): the heart-rate error is
                    # 7.4x for dobutamine and 14x for digoxin. The concentration-based
                    # warning below does not catch these (dobutamine was always in
                    # distribution, digoxin came into distribution after the dose range
                    # was widened) -- so a separate check is needed.
                    konzlar = [fr["conc_mg_L"] for fr in traj_result.frames]
                    kapsam = assess_drug(jepa_drug.display_name, jepa_drug.ec50, konzlar)
                    if kapsam.level == "ciddi":
                        st.error(kapsam.message)
                    elif kapsam.level == "uyari":
                        st.warning(kapsam.message)

                    peak_conc = max(fr["conc_mg_L"] for fr in traj_result.frames)
                    dagilim_disi = not (JEPA_TRAIN_CONC_MIN <= peak_conc <= JEPA_TRAIN_CONC_MAX)
                    if dagilim_disi:
                        ratio = (JEPA_TRAIN_CONC_MIN / peak_conc if peak_conc < JEPA_TRAIN_CONC_MIN
                                 else peak_conc / JEPA_TRAIN_CONC_MAX)
                        yon = "BELOW" if peak_conc < JEPA_TRAIN_CONC_MIN else "ABOVE"
                        st.error(
                            f"**Out-of-distribution (extrapolation) warning — do not trust this prediction.** "
                            f"The peak plasma concentration for this drug/dose is **{peak_conc:.4f} mg/L**, "
                            f"roughly **{ratio:.0f}x {yon}** the range JEPA was trained on ({JEPA_TRAIN_CONC_MIN:.4f}–"
                            f"{JEPA_TRAIN_CONC_MAX:.4f} mg/L). "
                            "The model never saw this input regime during training; the curve it produces "
                            "is an extrapolation. Measurement: for combinations in this situation the error "
                            "comes out 2–3 times that of in-distribution drugs. The plots below "
                            "are intended only for comparison with the CircAdapt (true) curve."
                        )
                    delta_cozme = st.session_state.get("jepa_delta_cozme", True)
                    if False:
                        _ = st.checkbox(
                            "Delta decoding (recommended)", value=True,
                            help="Reads the decoder's output not as an absolute value but as the change "
                                 "relative to the pre-drug frame: "
                                 "prediction = true_baseline + (decoded_t − decoded_0). "
                                 "Measured (30 August 2026): the encoder+decoder preserves the drug-dependent "
                                 "movement almost perfectly (correlation 0.91-0.98) "
                                 "but carries a constant per-patient offset; in the absolute readout that "
                                 "offset was drowning out the signal. With the same weights, without "
                                 "retraining: the EF error drops from 191% of persistence to 40%, and heart rate "
                                 "from 96% to 26%. The first change to pass the project's adoption threshold in 5 out of "
                                 "5 fields (p=0.0001). You can turn it off "
                                 "to compare.")
                    with st.spinner("Running the autoregressive rollout with the JEPA model..."):
                        _t1 = time.perf_counter()
                        if jepa_version == "v6":
                            chart_df = run_jepa_v6_rollout(traj_result.frames, patient)
                        elif jepa_version == "jepa21":
                            chart_df = run_jepa21_rollout(traj_result.frames, patient)
                        elif jepa_version == "v4_dual_stream":
                            chart_df = run_jepa4_rollout(traj_result.frames, patient,
                                                         delta_decode=delta_cozme)
                        elif jepa_version == "v3_goal_joint":
                            chart_df = run_jepa3_rollout(traj_result.frames, patient,
                                                         delta_decode=delta_cozme)
                        elif jepa_version == "v2_joint":
                            chart_df = run_jepa2_rollout(traj_result.frames, patient)
                        else:
                            chart_df = run_jepa_rollout(traj_result.frames, patient)
                        _model_sn = time.perf_counter() - _t1

                    # Ensemble disagreement (phase 1.5) -- a second, independent
                    # reliability signal. The red warning above checks only a
                    # single known axis (the concentration range); this
                    # indicator also catches causes not known in advance, such as
                    # an unusual patient profile or the uncertainty that
                    # accumulates during the rollout.
                    ensemble_info = None
                    try:
                        if sadece_model:
                            # This indicator uses the v3 checkpoints, and those
                            # work with an absolute embedding -- fed with an artificial
                            # P-V curve they would produce a meaningless number.
                            # It is not computed at all in model-only mode.
                            ensemble_info = None
                        else:
                            ensemble_info = compute_ensemble_disagreement(
                                traj_result.frames, patient)
                    except Exception:
                        # If the ensemble checkpoints are missing, the app must
                        # Keep running -- this indicator is an optional extra.
                        ensemble_info = None

                    _onbellek[_cache_key] = {
                        "chart_df": chart_df, "truncated": traj_result.truncated,
                        "patient_name": patient.name, "drug_name": drug.display_name,
                        "jepa_version": jepa_version,
                        "ensemble": ensemble_info,
                        "out_of_distribution": dagilim_disi,
                        "drug_coverage_level": kapsam.level,
                        "sadece_model": sadece_model,
                        "taban_olcum": _taban_olcum if sadece_model else None,
                        "circadapt_sn": _circadapt_sn,
                        "model_sn": _model_sn,
                        "n_kare": len(traj_result.frames),
                    }

    _gosterilecek = (st.session_state.get("jepa_results", {}).get(_cache_key)
                     if _cache_key is not None else None)
    if _gosterilecek is None and st.session_state.get("jepa_results"):
        st.info("There is no prediction for this selection yet. Run it with the button above — "
                "the results for the other models are kept.")
    if _gosterilecek is not None:
        jr = _gosterilecek
        chart_df = jr["chart_df"]

        st.divider()

        # If other models also have a ready result, tell the user -- switching
        # models does not require regeneration.
        _etiketler = {"v6": "JEPA v6", "jepa21": "JEPA v4", "v4_dual_stream": "JEPA v5 (dual-stream)",
                      "v3_goal_joint": "JEPA v3",
                      "v2_joint": "JEPA v2", "v1_hibrit": "Hybrid (v1)"}
        _hazir = sorted({_etiketler.get(k[0], k[0])
                         for k in st.session_state.get("jepa_results", {})
                         if k[1] == _cache_key[1] and k[2] == _cache_key[2]})
        if len(_hazir) > 1:
            st.caption("Models with a ready prediction for this patient/drug: "
                       + ", ".join(_hazir)
                       + ". If you switch models and come back, the result is not "
                         "regenerated; it comes from the cache.")

        version_label = {"v6": "JEPA v6 (seed ensemble + field-selective)",
                         "jepa21": "JEPA v4 (difference embedding + new physics)",
                         "v4_dual_stream": "JEPA v5 (dual-stream encoder)",
                         "v3_goal_joint": "JEPA v3 (goal-state + end-to-end)",
                         "v2_joint": "JEPA v2 (end-to-end)"}.get(jr.get("jepa_version"), "Hybrid (v1)")

        # --- Ensemble disagreement indicator (phase 1.5) ---
        #
        # Measured limitation: this indicator does not catch out-of-distribution-ness.
        # Measured with `scripts/faz15_verify_ood_signal.py` on 18 real patient/drug
        # combinations: in out-of-distribution (digoxin) cases the
        # disagreement is the same as in in-distribution cases (1.01x ratio,
        # 0% detection). Reason: the disagreement comes from the patient encoding,
        # Not from the action -- because the concentration of digoxin is ~0,
        # all seeds consistently produce "no effect", i.e. the models
        # Are wrong in unison.
        #
        # That is why the indicator is not presented as a "reliability confirmation" and
        # the green message is not shown while the extrapolation warning is active --
        # otherwise a misleading reassurance would appear next to the red
        # warning.
        ens = jr.get("ensemble")
        if ens:
            # The drug coverage warning is also a reason "not to give reassurance" --
            # the ensemble disagreement does not catch this case (measured: 1.01x ratio).
            ekstrapolasyon_var = (jr.get("out_of_distribution", False)
                                  or jr.get("drug_coverage_level") in ("uyari", "ciddi"))
            col_a, col_b = st.columns([1, 3])
            with col_a:
                st.metric(
                    "Between-model variability",
                    f"{ens['disagreement']:.3f}",
                    delta=f"typical upper bound {ens['threshold']:.3f}",
                    delta_color="off",
                    help=f"How differently {ens['n_members']} separate training repeats respond to the "
                         "same input. Important limitation: it has been measured that this number "
                         "does not catch out-of-distribution inputs — its value varies with the patient, "
                         "not with the drug/dose. A low value does not mean that the prediction "
                         "is correct.",
                )
            with col_b:
                if ekstrapolasyon_var:
                    st.info(
                        "The between-model variability for this input is low — **but that is not a "
                        "reassurance.** The extrapolation warning above applies. "
                        "Measured: at doses far below the training range the models "
                        "consistently predict 'no effect', i.e. they are all **wrong in the same "
                        "direction**."
                    )
                elif ens["level"] == "normal":
                    st.caption(
                        f"The between-model variability is in the typical range "
                        f"({ens['disagreement']:.3f} ≤ {ens['threshold']:.3f}). "
                        "This shows that the training repeats agree with one another; "
                        "it does **not prove** that the prediction is correct."
                    )
                else:
                    st.warning(ens["message"])
        _sadece_model_sonuc = bool(jr.get("sadece_model"))
        _baslik_ek = " — model only, CircAdapt was not run" if _sadece_model_sonuc else ""
        st.markdown(f"#### Results for {jr['drug_name']} — {jr['patient_name']} "
                    f"({version_label}){_baslik_ek}")

        # --- Timing measurement ------------------------------------------
        # Where the time spent in this tab goes is shown explicitly. The two
        # components are measured in the same run, on the same machine.
        _msn, _csn, _nk = jr.get("model_sn"), jr.get("circadapt_sn"), jr.get("n_kare")
        if _msn is not None:
            _sut = st.columns(3)
            with _sut[0]:
                st.metric("Model rollout time", f"{_msn:.3f} s",
                          help=f"The autoregressive rollout of the neural network over {_nk} "
                               "frames (in JEPA v6, 6 independent members run one "
                               "after another). Model loading is not included in this "
                               "time — the weights are kept in the cache for the "
                               "lifetime of the process and are not reloaded per run.")
            with _sut[1]:
                if _csn is None:
                    st.metric("CircAdapt time", "not run",
                              help="CircAdapt was never called in this run.")
                else:
                    st.metric("CircAdapt time", f"{_csn:.2f} s",
                              help="The time the real heart mechanics engine spent "
                                   "producing the comparison curve. "
                                   "This also includes a one-off baseline "
                                   "call.")
            with _sut[2]:
                if _csn is None:
                    st.metric("Total", f"{_msn:.3f} s")
                else:
                    st.metric("Speed-up", f"{_csn / max(_msn, 1e-9):.0f}x",
                              help="CircAdapt time ÷ model time — both were "
                                   "measured in this run, on this machine. Dividing "
                                   "numbers from different machines by one another "
                                   "would be misleading.")

        if _sadece_model_sonuc:
            _e0, _s0, _h0 = jr.get("taban_olcum") or (float("nan"),) * 3
            st.info(
                "**Model-only run.** CircAdapt was never run, so "
                "there is **no true curve to compare against** and the error (MAE) "
                "cannot be computed — below is only the model's prediction. The model "
                f"started from these three measurements: LVEDV={_e0:.0f} mL, LVESV={_s0:.0f} mL, "
                f"heart rate={_h0:.0f}/min. The remaining input is the drug's plasma "
                "concentration curve (analytic PK) and the patient's registered "
                "data. This is the mode in which the model would really be used in the "
                "clinic: the starting point is not a heart simulator but a measurement "
                "taken from the patient.\n\n"
                "**Whatever baseline value you enter does not change the shape of the "
                "curve.** Measured: when three different baselines (120/50/78, "
                "160/80/60, 90/35/100) are given, the difference between the predicted change "
                "curves is on the order of $10^{-14}$, i.e. "
                "just rounding — whereas the drug's effect on heart rate is 4.7 "
                "beats/min. The baseline only shifts the curve vertically; the drug's "
                "predicted effect stays the same."
            )

        plot_cols = st.columns(2)
        for i, field in enumerate(SCALAR_TARGET_FIELDS):
            label, unit = JEPA_SCALAR_LABELS[field]
            with plot_cols[i % 2]:
                fig, ax = plt.subplots(figsize=(5.5, 3.2))
                if not _sadece_model_sonuc:
                    # In model-only mode the `*_true` columns are a repetition of
                    # the baseline measurement (artificial), not real -- not plotted.
                    ax.plot(chart_df["elapsed_min"], chart_df[f"{field}_true"], "o-",
                            color="steelblue", label="CircAdapt (true)")
                ax.plot(chart_df["elapsed_min"], chart_df[f"{field}_pred"], "s--",
                        color="crimson", label="JEPA (prediction)")
                ax.set_xlabel("Time (min)")
                ax.set_ylabel(f"{label} ({unit})")
                ax.set_title(label)
                ax.legend(fontsize=8)
                st.pyplot(fig)

        if not _sadece_model_sonuc:
            mae_summary = {
                field: float(np.mean(np.abs(chart_df[f"{field}_true"] - chart_df[f"{field}_pred"])))
                for field in SCALAR_TARGET_FIELDS
            }
            st.caption(
                "Mean absolute error (MAE) for this single trajectory: " +
                " · ".join(f"{JEPA_SCALAR_LABELS[k][0]}={v:.3f}" for k, v in mae_summary.items()) +
                " — a single patient/drug combination is not statistically "
                "meaningful; this is just the result of this specific run. For the overall model "
                "performance measured over the 26 trajectories in the test set, "
                "see proje_detayli_anlatim.html Section 8."
            )

        _tablo_df = (chart_df[[c for c in chart_df.columns if not c.endswith("_true")]]
                     if _sadece_model_sonuc else chart_df)
        _tablo_basligi = ("Raw data table (prediction only — no true value)"
                          if _sadece_model_sonuc
                          else "Raw data table (16 frames, true vs. prediction in each frame)")
        with st.expander(_tablo_basligi):
            st.dataframe(
                _tablo_df.style.format({c: "{:.4f}" for c in _tablo_df.columns if c != "frame_idx"}),
                use_container_width=True, hide_index=True,
            )

    # ================= model comparison =================
    if _cache_key is not None:
        st.divider()
        st.markdown("### Compare models side by side")

        _tum = {"v6": "JEPA v6 (seed ensemble + field-selective)",
                "jepa21": "JEPA v4 (difference embedding + new physics)",
                "v4_dual_stream": "JEPA v5 (dual-stream encoder)",
                "v3_goal_joint": "JEPA v3 (goal-state + end-to-end)",
                "v1_hibrit": "Hybrid (v1)",
                "v2_joint": "JEPA v2 (end-to-end)"}

        def _anahtar(model_adi):
            """Cache key -- must have the same format as the single-model flow,
            otherwise the same computation is done twice."""
            return (model_adi, _cache_key[1], _cache_key[2], _cache_key[3], _cache_key[4],
                    bool(st.session_state.get("jepa_delta_cozme", True))
                    if model_adi in ("v3_goal_joint", "v4_dual_stream") else None,
                    # 7th component: the baseline measurement of a model-only run. This
                    # section always generates a CircAdapt reference, hence
                    # None -- but the key format must be the same as in the single-model
                    # flow, otherwise the cache is not shared and the same computation is
                    # done twice.
                    None)

        secili = st.multiselect(
            "Models to compare",
            options=list(_tum), default=["v6", "jepa21"],
            format_func=lambda v: _tum[v], key="jepa_karsilastir_secim",
            help="All selected models are run for the same patient and drug. "
                 "Because v1/v2/v3 share the same (old) physics, the CircAdapt reference "
                 "is generated once for them; because JEPA v4 and v6 share the same (fully corrected) "
                 "physics, once for them as well; because v5 uses its own (partially "
                 "corrected — it has the CO/LVESV flags but no effect lag) "
                 "physics, it requires a separate reference (at most "
                 "3 CircAdapt runs in total). Models that have already been run "
                 "come from the cache.")

        # Which fields to show, and in which order. The default starts with
        # CO: the project's central goal is tracking cardiac output.
        alan_secimi = st.multiselect(
            "Which fields to show (selection order = display order)",
            options=["co", "ef", "hr", "edv", "esv"],
            default=["co", "ef", "hr", "edv", "esv"],
            format_func=lambda f: JEPA_SCALAR_LABELS[f][0],
            key="jepa_karsilastir_alanlar")

        if secili and st.button("Run and compare the selected models"):
            _eksik = [m for m in secili if _anahtar(m) not in _onbellek]
            # There are now four separate physics groups: jepa21+v6 (shared -- both
            # were trained with the same physics), v4_dual_stream (its own -- new physics
            # but the old frame interval), v1/v2/v3 (shared old physics).
            _eski_fizik_eksik = [m for m in _eksik if m not in ("jepa21", "v6", "v4_dual_stream")]
            _n_traj = ((1 if ("jepa21" in _eksik or "v6" in _eksik) else 0)
                       + (1 if "v4_dual_stream" in _eksik else 0)
                       + (1 if _eski_fizik_eksik else 0))
            if not _eksik:
                st.success("All selected models have already been computed — coming from the cache.")
            else:
                with st.spinner(f"Running {_n_traj} CircAdapt reference(s) + {len(_eksik)} rollout(s) "
                                "(generating a reference takes roughly "
                                "one minute per run)..."):
                    _traj_eski = None
                    _traj_v4 = None
                    _traj_v21 = None
                    for _m in _eksik:
                        try:
                            if _m in ("jepa21", "v6"):
                                if _traj_v21 is None:
                                    # jepa21 and v6 were trained with the same physics --
                                    # the reference is generated once.
                                    _traj_v21 = run_transient_trajectory(
                                        patient, jepa_drug, window_min=JEPA21_WINDOW_MIN,
                                        frame_interval_min=JEPA21_FRAME_INTERVAL_MIN,
                                        apply_bsa_q0_fix=True, disable_pfc_during_drug=True,
                                        effect_lag_tau_s=JEPA21_EFFECT_LAG_TAU_S)
                                _tr = _traj_v21
                                _df = (run_jepa_v6_rollout(_tr.frames, patient) if _m == "v6"
                                       else run_jepa21_rollout(_tr.frames, patient))
                            elif _m == "v4_dual_stream":
                                if _traj_v4 is None:
                                    # v5: new physics (BSA/q0 + PFC off) but the old
                                    # frame interval -- cannot be shared with that of v1/v2/v3.
                                    _traj_v4 = run_transient_trajectory(
                                        patient, jepa_drug, window_min=JEPA_WINDOW_MIN,
                                        frame_interval_min=JEPA_FRAME_INTERVAL_MIN,
                                        apply_bsa_q0_fix=JEPA4_APPLY_BSA_Q0_FIX,
                                        disable_pfc_during_drug=JEPA4_DISABLE_PFC_DURING_DRUG)
                                _tr = _traj_v4
                                _df = run_jepa4_rollout(
                                    _tr.frames, patient,
                                    delta_decode=bool(
                                        st.session_state.get("jepa_delta_cozme", True)))
                            else:
                                if _traj_eski is None:
                                    # v1/v2/v3 same physics -- the reference is generated once.
                                    _traj_eski = run_transient_trajectory(
                                        patient, jepa_drug, window_min=JEPA_WINDOW_MIN,
                                        frame_interval_min=JEPA_FRAME_INTERVAL_MIN)
                                _tr = _traj_eski
                                if _m == "v3_goal_joint":
                                    _df = run_jepa3_rollout(
                                        _tr.frames, patient,
                                        delta_decode=bool(
                                            st.session_state.get("jepa_delta_cozme", True)))
                                elif _m == "v2_joint":
                                    _df = run_jepa2_rollout(_tr.frames, patient)
                                else:
                                    _df = run_jepa_rollout(_tr.frames, patient)
                        except CircAdaptException:
                            st.error(_tum[_m] + ": CircAdapt became numerically unstable for this "
                                     "patient/drug combination.")
                            continue
                        _onbellek[_anahtar(_m)] = {
                            "chart_df": _df, "truncated": _tr.truncated,
                            "patient_name": patient.name,
                            "drug_name": jepa_drug.display_name,
                            "jepa_version": _m, "ensemble": None,
                            "out_of_distribution": False,
                            "drug_coverage_level": "egitim_ilaci"}

        _hazir = [(m, _onbellek[_anahtar(m)]["chart_df"])
                  for m in secili if _anahtar(m) in _onbellek]

        if _hazir:
            st.caption(
                "**Caution:** the blue (true) curve of JEPA v4 and of JEPA v5 was generated "
                "with the corrected physics (the BSA/q0 + PFC flags that fix CO/LVESV), "
                "while that of v1/v2/v3 was generated with the old physics — so what is being compared is not only "
                "the models but the world they were trained in. The absolute errors can therefore "
                "be misleading; in the table I also give the error as a percentage of the true "
                "movement, and that is the fair comparison.")

            for field in (alan_secimi or SCALAR_TARGET_FIELDS):
                label, unit = JEPA_SCALAR_LABELS[field]
                st.markdown("**" + label + "** (" + unit + ")")
                kolonlar = st.columns(len(_hazir))
                for (_m, _df), kol in zip(_hazir, kolonlar):
                    with kol:
                        fig, ax = plt.subplots(figsize=(4.2, 2.6))
                        ax.plot(_df["elapsed_min"], _df[field + "_true"], "-",
                                color="steelblue", linewidth=1.4, label="CircAdapt")
                        ax.plot(_df["elapsed_min"], _df[field + "_pred"], "--",
                                color="crimson", linewidth=1.4, label="Model")
                        ax.set_title(_tum[_m].split(" (")[0], fontsize=9)
                        ax.set_xlabel("min", fontsize=8)
                        ax.tick_params(labelsize=7)
                        ax.legend(fontsize=6)
                        fig.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)

            satirlar = []
            for field in (alan_secimi or SCALAR_TARGET_FIELDS):
                satir = {"Field": JEPA_SCALAR_LABELS[field][0]}
                for _m, _df in _hazir:
                    g = _df[field + "_true"].values[1:]
                    t = _df[field + "_pred"].values[1:]
                    hareket = float(g.max() - g.min())
                    mae = float(np.mean(np.abs(g - t)))
                    ad = _tum[_m].split(" (")[0]
                    satir[ad + " · error"] = round(mae, 4)
                    satir[ad + " · movement"] = round(hareket, 4)
                    satir[ad + " · error/movement"] = (
                        format(100 * mae / hareket, ".0f") + "%" if hareket > 1e-9 else "-")
                satirlar.append(satir)
            st.dataframe(pd.DataFrame(satirlar), use_container_width=True, hide_index=True)
            st.caption(
                "**movement** = the range CircAdapt actually covered in that field. "
                "If **error/movement** is low, the model is tracking the true dynamics. "
                "If the movement itself is small (a flat line), even a small error gives a high "
                "percentage — look at the two columns together.")

# --- Tab 6: Download Report ---
with tab_report:
    st.subheader("Clinical Report Output (PDF)")
    if "sim" not in st.session_state:
        st.info("Run the simulation in the 'Simulation' tab first.")
    else:
        sim = st.session_state["sim"]
        st.caption(
            "Generates a PDF report containing the patient information, drug information, simulation summary, CircAdapt plot and "
            "references. Every page of the report is marked with a non-removable warning "
            "stating that it is not for clinical use."
        )
        if sim["inputs"] != current_inputs:
            st.warning(
                "You have changed the patient/drug inputs. The report will still reflect the last "
                "simulation, which was computed with the old inputs."
            )

        heart = sim["heart_result"]
        fig_heart_report = build_comparison_figure(
            heart["t_base"], heart["p_base"], heart["v_base"],
            heart["t_drug"], heart["p_drug"], heart["v_drug"],
            sim["drug_names"], heart["hr_base"], heart["hr_drug_model"],
        )
        pdf_bytes = export_report(
            sim["patient"], sim["drugs"], sim["dose_rec"] or {}, sim["mc_stats"],
            sim["heart_result"], chart_figures=[fig_heart_report],
        )
        file_slug = "_".join(d.display_name.split()[0] for d in sim["drugs"])
        st.download_button(
            "Download PDF Report",
            data=pdf_bytes,
            file_name=f"simulation_report_{file_slug}.pdf",
            mime="application/pdf",
            type="primary",
        )
