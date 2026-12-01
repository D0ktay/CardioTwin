"""
Patient profile extraction schema (Pydantic v2).

Each field can be in one of three states: found (value + source_quote/
source_document/source_date/confidence populated), null (the report does
not contain this information -- value=None), or conflicting (it lands in
temporal_merge.py's conflicts list; value may still remain None here). No
Field is ever filled in by the LLM through ASSUMPTION/GUESSWORK -- this is
also enforced in the llm_extraction.py prompt.
"""

from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, Field


class ExtractedField(BaseModel):
    """
    A container that carries a single extracted value together with its source.

    If value is None: the report(s) do not contain this information at
    all -- it is not filled in with a default/estimated value.
    source_quote is the original sentence the value was extracted from
    (copied verbatim, without being paraphrased by the LLM) -- even when
    the value is null (e.g. when there is a vague statement such as
    "creatinine is elevated"), source_quote may be populated, value
    null, and confidence "low".
    """

    value: Optional[float | int | str | bool] = None
    source_quote: Optional[str] = None
    source_document: Optional[str] = None
    source_date: Optional[date] = None
    confidence: Optional[Literal["high", "medium", "low"]] = None


class PatientCoreParameters(BaseModel):
    """
    Category A -- required numeric/categorical parameters that feed
    directly into the PK/PD + covariate_mapping.py formulas
    (Cockcroft-Gault, Child-Pugh, allometric scaling).
    """

    age: ExtractedField = Field(default_factory=ExtractedField, description="Age (years)")
    sex: ExtractedField = Field(default_factory=ExtractedField, description='"male" | "female"')
    weight_kg: ExtractedField = Field(default_factory=ExtractedField, description="Weight (kg)")
    height_cm: ExtractedField = Field(
        default_factory=ExtractedField,
        description="Height (cm) -- optional, used to calculate BMI (body mass index)",
    )
    serum_creatinine: ExtractedField = Field(
        default_factory=ExtractedField,
        description="Serum creatinine (mg/dL) -- a blood test value showing how well the kidneys filter the blood; it feeds into the Cockcroft-Gault (renal clearance) formula",
    )
    bilirubin_total: ExtractedField = Field(
        default_factory=ExtractedField,
        description="Total bilirubin (mg/dL) -- one of the indicators of liver function; it feeds into the Child-Pugh (hepatic function score) calculation",
    )
    albumin: ExtractedField = Field(
        default_factory=ExtractedField,
        description="Albumin (g/dL) -- a blood protein produced by the liver, one of the indicators of liver function",
    )
    inr: ExtractedField = Field(
        default_factory=ExtractedField,
        description="INR (the ratio of the blood's clotting time to normal) -- one of the indicators of liver function; it feeds into Child-Pugh",
    )
    baseline_heart_rate: ExtractedField = Field(
        default_factory=ExtractedField, description="Baseline (resting) heart rate (bpm)"
    )
    baseline_bp_systolic: ExtractedField = Field(
        default_factory=ExtractedField,
        description="Baseline systolic blood pressure (mmHg) -- the higher blood pressure value, measured while the heart contracts",
    )
    baseline_bp_diastolic: ExtractedField = Field(
        default_factory=ExtractedField,
        description="Baseline diastolic blood pressure (mmHg) -- the lower blood pressure value, measured while the heart relaxes",
    )
    potassium: ExtractedField = Field(default_factory=ExtractedField, description="Potassium (mEq/L)")
    magnesium: ExtractedField = Field(default_factory=ExtractedField, description="Magnesium (mg/dL)")
    calcium: ExtractedField = Field(default_factory=ExtractedField, description="Calcium (mg/dL)")
    baseline_ejection_fraction: ExtractedField = Field(
        default_factory=ExtractedField,
        description="Baseline ejection fraction / EF (%) -- the percentage of blood the heart pumps out with each beat, if available",
    )
    baseline_qtc: ExtractedField = Field(
        default_factory=ExtractedField,
        description="Baseline QTc (ms) -- the heart's electrical recovery time on the ECG; prolongation is associated with arrhythmia risk, if available",
    )
    known_av_block_degree: ExtractedField = Field(
        default_factory=ExtractedField,
        description='Known degree of AV block (a delay in the heart\'s electrical conduction) -- "none" | "first" | "second" | "third"',
    )
    # Child-Pugh's ascites/encephalopathy criteria -- per the step 0/1 review
    # these are kept here (Category A, a direct input to covariate_mapping.py)
    # rather than under PatientFlags, because Child-Pugh scoring is part of a
    # numeric/categorical calculation, not a free-text "flag".
    ascites_present: ExtractedField = Field(
        default_factory=ExtractedField,
        description="Whether ascites (fluid build-up in the abdominal cavity, a sign of advanced liver disease) is present -- true/false, a Child-Pugh criterion",
    )
    hepatic_encephalopathy_grade: ExtractedField = Field(
        default_factory=ExtractedField,
        description="Grade of hepatic encephalopathy (confusion caused by liver failure) -- from 0 to 4, a Child-Pugh criterion (0=none)",
    )


class DrugAllergy(BaseModel):
    drug_or_class: str
    reaction_type: Optional[str] = None
    severity: Optional[str] = None
    source_quote: str
    source_document: str


class ChronicCondition(BaseModel):
    """
    Chronic condition -- an object carrying a source quote instead of a
    plain string: no list element should exist without a source quote.
    """

    name: str
    source_quote: str
    source_document: str


class CurrentMedication(BaseModel):
    drug_name: str
    dose: Optional[str] = None
    frequency: Optional[str] = None
    duration: Optional[str] = None
    source_quote: str
    source_document: str


class InteractingSupplement(BaseModel):
    """
    Over-the-counter supplement/herbal product -- known_cyp_pgp_effect is
    Not a judgement produced by the LLM; it is only the verbatim transfer of
    a note in the report text about this effect, if there is one (e.g. "the
    patient was told about the drug interaction with grapefruit juice") --
    the LLM does not invent a CYP/P-gp effect here.
    """

    name: str
    known_cyp_pgp_effect: Optional[str] = None
    source_quote: str
    source_document: str


class PatientFlags(BaseModel):
    """Category B -- fields that feed into the flag/rule engine."""

    drug_allergies: list[DrugAllergy] = Field(default_factory=list)
    chronic_conditions: list[ChronicCondition] = Field(default_factory=list)
    pregnancy_status: ExtractedField = Field(
        default_factory=ExtractedField,
        description='"not_pregnant" | "pregnant_trimester_1" | "pregnant_trimester_2" | "pregnant_trimester_3" | "unknown"',
    )
    lactation_status: ExtractedField = Field(default_factory=ExtractedField)
    current_medications: list[CurrentMedication] = Field(default_factory=list)
    otc_supplements: list[InteractingSupplement] = Field(default_factory=list)


class PatientProfile(BaseModel):
    core_parameters: PatientCoreParameters = Field(default_factory=PatientCoreParameters)
    flags: PatientFlags = Field(default_factory=PatientFlags)
    extraction_metadata: dict = Field(default_factory=dict)
