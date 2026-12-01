"""
Patient Profile LLM Extraction module.

Purpose: to extract structured patient data from the patient files the
user uploads (PDF -- examination report, laboratory result, discharge
summary, etc.), validate that data, and feed it into the existing PK/PD +
CircAdapt layer (see src/worldmodel/patient.py > Patient, Drug) as
patient-specific parameters.

Architectural principle: here the LLM is a data extractor, not a decision
maker. No clearance/dose/clinical judgement is produced by the LLM -- all
calculations (Cockcroft-Gault, Child-Pugh, allometric scaling) are done by
the deterministic Python functions in covariate_mapping.py.

Flow: file_ingestion -> llm_extraction -> temporal_merge -> validation
      -> (user confirmation, review_data) -> covariate_mapping
      -> src.worldmodel.patient.Patient / existing PK parameters
"""
