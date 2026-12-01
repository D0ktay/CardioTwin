"""
Learned Dynamics Model (JEPA) -- the first sub-package of worldmodel.

This package is conceptually separate from the rest of src/worldmodel/
(patient.py, pk.py, pd.py, simulation.py): those are mathematical/physical
models written by humans that learn nothing from data (Emax/Hill,
deterministic formulas of the Cockcroft-Gault kind). This package instead
trains a "learned dynamics model" with the JEPA (Joint Embedding Predictive
Architecture) architecture from the synthetic data produced by CircAdapt
(the real cardiac mechanics engine) -- the only part of the project that
contains a real learned world model in the ML/deep learning sense (apart
from the use of Gemini in patient_profile/llm_extraction.py).

Modules:
  state_repr.py   -- converts patient/trajectory data into fixed-size vectors
  dataset.py       -- PyTorch Dataset/DataLoader
  model.py          -- Encoder, Predictor, TargetEncoder (EMA), DecoderHead
  train_jepa.py     -- self-supervised JEPA training loop
  train_decoder.py  -- embedding -> interpretable number (EF, CO, HR...) training
  evaluate.py       -- accuracy report against CircAdapt on the held-out test set

Dependency: this package requires `torch` (the rest of the project does
not) -- noted separately in requirements.txt.
"""
