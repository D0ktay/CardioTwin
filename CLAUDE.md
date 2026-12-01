# CLAUDE.md

This file contains project-specific rules for Claude Code working on this
project.

## Project

CardioTwin: a mini clinical world model, a proof of concept. It couples a PK/PD
(pharmacokinetic / pharmacodynamic) Monte Carlo simulation with CircAdapt (a
real heart mechanics engine). For the detailed architecture and explanations of
terms see `README.md` and `CALIBRATION_REPORT.md`.

## Rules

### Always add an explanation when introducing a new medical term

The person presenting this project has no medical background. **When you add a
new medical / clinical term (in a code comment, a docstring, the README, or the
Streamlit interface), add a plain, everyday-language explanation in parentheses
at the place where the term is FIRST USED.** Example format:

- "systolic (the moment the heart contracts and pumps blood)"
- "LV / left ventricle (the heart's main chamber that pumps blood to the body)"
- "EF / ejection fraction (the percentage of blood the heart pumps out with each beat)"
- "bradycardia (an abnormally slow heartbeat)"

This rule always applies, both when adding a new feature and when editing
existing code. If a new category of concept (a new mechanism, a new formula) is
added, also add it briefly to the relevant section of `README.md`.

In Streamlit widgets (slider, metric, selectbox), give the explanation through
the `help=` parameter, so the user sees it when hovering over the "?" icon.

### Never guess CircAdapt parameters

Never guess the names OR the behaviour of CircAdapt (the real heart engine)
parameters. First discover the real names with `print(model['Component'])`,
then verify the question "does the assignment really persist" by testing it
with a small, isolated Python script (with a fresh read). In this project this
has more than once (the `cLv` naming, the `Sf_act` / `ArtVen.p0` mutation bug,
`PFC` neutralizing the `ArtVen` resistance, `Timings.tau_av` being recomputed
from a "law") led to real bugs that silently produced wrong results. For
details see README.md > "Engineering bugs found".

### Run the tests after every change

`python -m pytest tests/ -v` must be run after every significant change. Verify
that existing behaviour (especially the CLI output of
`app.py --patient hasta_a --drug beta_bloker`) is not broken.

### Do NOT use `git add -A`

In this repository `data/` and `models/` are in gitignore, but there are files
in them that were **tracked earlier**. `git add -A` once put 1017 files into a
commit, including a 258 MB `dataset.npz`, and inflated the repository to 401 MB
(it was reverted and went back to 5.9 MB). Add files by **naming them
explicitly**.

### Datasets are not in git, they are in a Release

The `data/*/dataset.npz` files are published as a GitHub Release (because of
git's 100 MB per-file limit). On a new machine:

    bash scripts/veri_indir.sh

For details and macOS-specific obstacles see `MACOS_SETUP.md`.

### Physics is now a call parameter, not a global flag

`run_transient_trajectory(..., apply_bsa_q0_fix=, disable_pfc_during_drug=,
effect_lag_tau_s=)`. The defaults (None) use the module constants and produce
the OLD behaviour. JEPA 2.1 passes its own physics explicitly; v1/v2/v3 run
with the old physics. **Flipping these globally silently breaks the three old
models**: the model is produced with one physics and the CircAdapt curve it is
compared against with another. This mistake was made once in this project.
