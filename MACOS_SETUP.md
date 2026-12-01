# Setup on a MacBook, and one obstacle

This document contains everything you need to know when moving the project
from Windows to macOS. **Read the most critical item first**, because part of
the project will not run directly.

---

## READ THIS FIRST: CircAdapt does not run on macOS

CircAdapt (the heart-and-circulation mechanics engine used by this project) is
a compiled C++ library, and its distributor publishes wheels **only for Windows
and Linux**. The lines in `requirements.txt`:

```
https://framework.circadapt.org/files/circadapt-2602-py3-none-linux_x86_64.whl ; sys_platform == "linux"
https://framework.circadapt.org/files/circadapt-2602-py3-none-win_amd64.whl    ; sys_platform == "win32"
```

There is no macOS line. Checked on 31 August 2026: all four possible macOS
wheel names return **HTTP 404**, only the Windows wheel returns 200:

| File | Result |
|---|---|
| `...macosx_11_0_arm64.whl` | 404 |
| `...macosx_10_9_x86_64.whl` | 404 |
| `...macosx_11_0_universal2.whl` | 404 |
| `...py3-none-any.whl` | 404 |
| `...win_amd64.whl` | **200** |

The only compiled file inside the package is `CircAdaptLib.dll`, a Windows DLL.

### What this means

| What you want to do | On a MacBook | Why |
|---|---|---|
| **Run a JEPA prediction** | works | CircAdapt is not needed (see below) |
| Train / retrain a model | works | only torch + numpy |
| Analysis scripts (PHASE 4/6/7/8) | works | they run on saved data |
| Streamlit app | does not open | it calls CircAdapt for the reference curve |
| Generate new data | does not work | CircAdapt is required |
| The full test suite | partly fails | tests that depend on CircAdapt error out |

**Important detail:** the prediction path of JEPA 2.1 (shown in the app as
"JEPA v4") does not need CircAdapt. This was measured: `run_jepa21_rollout`
encodes frame 0 but does not use the result (in difference space z₀ = 0). All
that is needed is the patient's five pre-drug numbers (EF / ejection fraction,
the percentage of blood the heart pumps out with each beat; CO / cardiac
output, the total blood the heart pumps per minute; heart rate; LVEDV and
LVESV, the volume of blood in the left ventricle, the heart's main pumping
chamber, when it is fully filled and after it has contracted) and the
concentration curve (analytic, from the PK formula; PK / pharmacokinetics: how
a drug is distributed in and removed from the body). In the app CircAdapt runs
only to draw the **comparison curve** (the blue line).

### Three workarounds

**1. Docker (the most practical)**: the Linux wheel works. On Apple Silicon it
is slow because it needs x86 emulation, but it is functional:

```bash
docker run --platform linux/amd64 -it -v "$PWD":/app -w /app python:3.12 bash
pip install -r requirements.txt
```

(To run the Streamlit app itself from the repository's `Dockerfile`, see
"Quick start" in [README.md](README.md).)

**2. Division of labour**: do the work that needs CircAdapt (data generation,
the app) on the Windows machine, and model training and analysis on the
MacBook. Data and models are already in `.gitignore` and have to be moved
separately (see below).

**3. Ask for a macOS build**: request a macOS/arm64 wheel from the developers
through framework.circadapt.org. If the source is open you could also build it
yourself.

---

## Installation

```bash
git clone https://github.com/D0ktay/CardioTwin.git
cd CardioTwin

python3 -m venv .venv
source .venv/bin/activate          # the equivalent of .venv\Scripts\activate on Windows
pip install -r requirements.txt    # the CircAdapt lines are SKIPPED on macOS
```

Verify after installation:

```bash
python -c "import torch, numpy, streamlit; print('base packages ok')"
python -c "import circadapt" ; # on macOS this WILL FAIL -- expected
```

---

## What is and is not in git

### In git (arrives when you clone)

- All source code, tests, documentation
- **Model weights**: `models/jepa21`, `models/dynamics_jepa3_goal_joint_seed0`,
  `models/dynamics_jepa2_joint_seed0` and the two sub-models of v1 (~3 MB in
  total)
- Golden snapshot test data

### Not in git, but downloaded with ONE COMMAND

The datasets were published as a GitHub **Release**, so you do not have to move
them by hand:

```bash
bash scripts/veri_indir.sh              # all of them (~281 MB)
bash scripts/veri_indir.sh v3_lag       # only the current model's (246 MB)
```

| File | Size | Used by |
|---|---|---|
| `transient_dataset_v3_lag.npz` | 246 MB | **JEPA 2.1**, the current model |
| `transient_dataset_v2_newphys.npz` | 17 MB | intermediate experiments |
| `transient_dataset_large.npz` | 17 MB | v1 / v2 / v3 |

**Why a Release and not git:** GitHub has a **hard limit of 100 MB** per file
and `dataset.npz` is 246 MB, so a direct push is rejected. Git LFS would also
work, but its free quota is 1 GB of bandwidth per month, which a few clones use
up. Release assets allow 2 GB per file and do not count against the LFS quota.

The `manifest.csv` files are not included: the code reads only `dataset.npz`,
the manifest is only written (a human-readable copy). For v3_lag it is 130 MB
on its own, so it is unnecessary.

**The data is entirely synthetic.** It was generated with
`sample_synthetic_patient`; the npz contains no field that could carry identity
such as a name, date or file name, and `patient_id` is only an integer index.
That is why publishing it in a public repository is not a problem.

### Still not in git

The ablation experiment models (`dj_*`, `c0_*`, `dd_*`, `b_rec_*`...), ~30 MB.
These are needed only to reproduce past measurements; the app and training do
not need them. They can be retrained if you want.

---

## Running the tests

There are two known issues:

```bash
# The hypothesis library was blocked on this machine by Windows Application
# Control; on macOS it will probably work without trouble. If there is a problem:
pytest tests/ --ignore=tests/test_n_drug_statistical.py -p no:hypothesispytest

# Without CircAdapt, the tests that depend on it error out. For the pure-Python
# tests only:
pytest tests/test_effect_lag.py tests/test_state_alpha_predictor.py \
       tests/test_rollout_k_dataset.py tests/test_paired_stats.py -q
```

Reference: on Windows **282 tests pass** (excluding the 34 tests that depend on
hypothesis).

---

## Physics flags: take care

Physics is no longer a global flag but a **call parameter**. The defaults are
off, so a call to `run_transient_trajectory()` produces the old behaviour.
JEPA 2.1 passes its own physics explicitly:

```python
run_transient_trajectory(
    patient, drug,
    window_min=40.0, frame_interval_min=10/60,
    apply_bsa_q0_fix=True,          # PFC flow target scaled to the patient
    disable_pfc_during_drug=True,   # regulator off during the drug window
    effect_lag_tau_s=40.0,          # WARNING: a REPRESENTATIVE value
)
```

(PFC / PressureFlowControl is CircAdapt's automatic pressure-flow regulator, a
rough analogy of the body's blood-pressure reflex.)

If you change this, the physics JEPA 2.1 saw and the physics the app generates
diverge, and the model looks broken. This mistake was made once in this
project.

---

## Next piece of work

The gap found in the last measurement: the delta predicted by JEPA 2.1 is
**independent of the patient**; `goal_net` sees only the concentration. The
patient-dependent share of the delta:

| Field | Patient-dependent share | Conclusion |
|---|---|---|
| Heart rate | 0.1% | the model misses nothing |
| EF | 12% | small gap |
| CO | 27% | medium gap |
| LVEDV | 48% | large gap |
| **LVESV** | **57%** | **largest gap** |

The fix: `goal_net([a_t, covariates])`, 14 extra input dimensions (covariates:
the patient's constant information such as age, weight and baseline values); it
requires retraining (~1 hour) and **does not require new data**. So it can be
done on the MacBook once `data/transient_dataset_v3_lag/` has been moved over;
CircAdapt is not needed.
