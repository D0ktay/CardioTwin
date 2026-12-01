# Security note: This module writes sensitive patient data (age,
# electrolytes, comorbidity, etc.) to disk -- the saved file must never be
# committed to git (see .gitignore > patient_records/). This is demo/POC
# persistence -- in production, encryption/access control is additionally
# required (the same warning appears in the other patient_profile files).
"""
Persistent on-disk (JSON) storage of the patients created/confirmed in
the Streamlit "Patient Registration" tab -- Streamlit `session_state` only
lives for the duration of the browser session (it is lost when the app is
restarted or the tab is closed); this module makes the "save a patient
under a name, then select them again" flow keep working after the app has
been restarted.

The saved fields have exactly the same names as the corresponding fields
of src/worldmodel/patient.py > Patient -- no conversion layer is needed,
and streamlit_app.py can use this dictionary directly for Patient(**...)
(except name/blood_type/baseline_dbp/baseline_spo2 -- those are fixed/
separately entered fields, see the Patient(...) call in streamlit_app.py).
"""

import json
import os
from datetime import datetime, timezone

DEFAULT_REGISTRY_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "patient_records", "saved_patients.json"
)

# Exactly the same names as the patient-specific fields (including
# comorbidity/known_av_block_degree) of src/worldmodel/patient.py > Patient.
PATIENT_RECORD_FIELDS = (
    "age", "weight_kg", "height_cm", "baseline_hr", "baseline_sbp",
    "renal_function", "hepatic_function", "potassium_mEqL", "calcium_mgdL",
    "comorbidity", "known_av_block_degree",
)


def load_saved_patients(path: str = DEFAULT_REGISTRY_PATH) -> dict[str, dict]:
    """
    If the file does not exist at all (first run, no patient has been
    saved yet) returns an empty dictionary -- it does not raise an error;
    this is a valid/expected initial state.
    """
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_patient_record(name: str, fields: dict, path: str = DEFAULT_REGISTRY_PATH,
                         source: str = "manual", extra_metadata: dict | None = None) -> dict[str, dict]:
    """
    `fields` -- a dictionary containing a subset or all of
    PATIENT_RECORD_FIELDS (missing/None fields are saved as they are; the
    caller falls back to the Patient dataclass defaults anyway). `source`:
    "manual" (entered with the sliders only) | "pdf_extraction" (came from
    a PDF confirmation).

    Saving again under the same name overwrites the record (upsert) --
    there is no separate "already exists, are you sure" check; the user
    interface must present this as a deliberate update.

    Returns: the whole record dictionary as written to the file.
    """
    if not name or not name.strip():
        raise ValueError("The patient name cannot be empty.")

    records = load_saved_patients(path)
    record = {field: fields.get(field) for field in PATIENT_RECORD_FIELDS}
    record["source"] = source
    record["saved_at_utc"] = datetime.now(timezone.utc).isoformat()
    if extra_metadata:
        record["extra_metadata"] = extra_metadata

    records[name.strip()] = record
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    return records


def delete_patient_record(name: str, path: str = DEFAULT_REGISTRY_PATH) -> dict[str, dict]:
    """If the name is not in the records, silently does nothing (does not raise an error)."""
    records = load_saved_patients(path)
    records.pop(name, None)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    return records
