# Security note: This module processes sensitive patient data.
# - Uploaded PDFs and the extracted data are sent to an external LLM API
#   (Gemini) -- this means the data is transmitted to a third-party service.
# - In a production environment: data retention period, encryption, access
#   logs, and KVKK (the Turkish data protection law)/GDPR compliance must be
#   assessed separately (outside the scope of this task).
# - This implementation is a demo/POC; additional work is required to meet
#   production security requirements.
"""
LLM extraction layer -- Gemini API call + prompt management.

Architectural principle (never violate it): here the LLM is a data
extractor, not a decision maker. The LLM produces no clearance value,
dose recommendation or clinical judgement -- it only extracts structured
data conforming to the schema from the text (or from the scanned PDF
image). All calculations (Cockcroft-Gault, Child-Pugh, allometric
scaling) are done by the deterministic Python functions in
covariate_mapping.py -- not in this file.

`google-genai` (the current unified Gemini SDK) is used -- instead of the
old `google-generativeai` package, because this project is being built
from scratch and google-genai is the actively maintained package.
"""

import os
from datetime import datetime, timezone

from pydantic import BaseModel, Field, ValidationError

from patient_profile.schema import ExtractedField, PatientCoreParameters, PatientFlags, PatientProfile

# The model name is not hard-coded -- it can be read from an environment
# variable; if it cannot be read, this fixed default is used. No code change
# is needed to switch it.
# "gemini-2.5-pro" -- a model to which Google has closed access for new
# free/API-only accounts (verified in a live test: "no longer available to
# new users" / free-tier quota limit=0) -- "gemini-flash-latest" is an alias
# recommended by Google itself and kept continuously up to date (it is not
# Pinned to a specific model version), so it was chosen as the default.
DEFAULT_GEMINI_MODEL = os.environ.get("GEMINI_MODEL_NAME", "gemini-flash-latest")


class _PatientProfileExtraction(BaseModel):
    """
    The schema given to Gemini as `response_schema` -- not `PatientProfile`
    Itself. `PatientProfile.extraction_metadata` is a free-form `dict` (never
    filled in by the LLM; added afterwards by
    `_validate_and_attach_metadata`) -- but pydantic returns
    `additionalProperties: true` in the JSON schema generated for this type,
    and the Gemini Developer API (not the Enterprise/Vertex mode) does not
    support it (the "additionalProperties is only supported in Gemini
    Enterprise Agent Platform mode" error). That is why the LLM is given
    this sub-schema containing only the two fields it is actually asked to
    fill in (core_parameters/flags).
    """

    core_parameters: PatientCoreParameters = Field(default_factory=PatientCoreParameters)
    flags: PatientFlags = Field(default_factory=PatientFlags)

PROMPT_TEMPLATE = """\
You are a medical document analysis system. Your task is to extract
structured data conforming to the specified JSON schema from the given
patient report text. The report may be written in Turkish or in English
(or another language); read it in its original language.

Absolute rules:
1. If a piece of information is not explicitly stated in the text, leave
   that field null. Never guess, never make an assumption such as "it is
   probably normal", never make up a typical/average value.
2. For every value you find, copy the original sentence in which the value
   appears into the source_quote field verbatim. Do not paraphrase and do
   not translate; take it exactly as it is in the text.
3. If a numeric value is vague (e.g. the text says "creatinine is elevated"
   / "kreatinin yüksek" but no number is given), leave value null, but
   still add that sentence to source_quote and set confidence: "low".
4. If the units differ (e.g. creatinine is given in µmol/L), convert to
   mg/dL and preserve the original value/unit in source_quote.
   If you are not sure, do not convert; leave value null and
   write the original expression in source_quote.
5. If the same piece of information appears in the text with more than one
   different value (e.g. two different creatinine values on two different
   dates), give only the most recently dated value in this file as value,
   but also note the other one in extraction_metadata.
6. Do not produce clinical interpretation, risk assessment or
   recommendations for any field. You are only an extraction engine, not a
   diagnostic/decision tool.
7. Even if the text contains information that is not in the schema, do not
   try to add it to the schema. Fill in only the given schema.
8. In the description of some fields, the fixed values that are allowed are
   given in English in quotation marks (e.g. "male" | "female" for sex,
   "none" | "first" | "second" | "third" for known_av_block_degree).
   If the report contains this information in Turkish or in a different
   wording (e.g. "Cinsiyet: Erkek", "Kadın hasta", "3. derece AV blok"),
   Always write one of the English fixed values given in the description
   into the value field (e.g. "Erkek" -> "male", "Kadın" -> "female") --
   Never fill value with the original Turkish word from the report and
   Never leave it null for this reason (if the report explicitly contains
   the information, this is not the "information is not in the text" case
   of rule 1). Still put the original (untranslated) sentence from the
   report into source_quote -- rule 2 applies here too; only value is
   normalised. This rule does not apply to any other field for which the
   description does not give a fixed set of values (e.g. free-text fields).

Report file name: {filename}
Report text:
{document_text}
"""


class LLMExtractionError(Exception):
    """For an API error, timeout, rate limit, or JSON that does not conform to the schema."""


def _build_client():
    try:
        from google import genai
    except ImportError as exc:
        raise LLMExtractionError(
            "The 'google-genai' package is not installed -- check that it has been added to requirements.txt."
        ) from exc

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise LLMExtractionError(
            "The GEMINI_API_KEY environment variable is not set -- it is required to access the Gemini API."
        )
    return genai.Client(api_key=api_key)


def _generate_raw_json(contents, model_name: str, client=None) -> str:
    """
    Makes a single call to the Gemini API and returns the raw JSON text.

    The `client` parameter exists for testability -- no real API call is
    made in the tests (step 9); a fake client (mimicking contents/response)
    is injected here.
    """
    if client is None:
        client = _build_client()

    from google.genai import types

    try:
        response = client.models.generate_content(
            model=model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_PatientProfileExtraction,
            ),
        )
    except Exception as exc:
        raise LLMExtractionError(f"The Gemini API call failed (network/rate limit/timeout): {exc}") from exc

    if not response.text:
        raise LLMExtractionError("The Gemini API returned an empty response.")
    return response.text


# Mapping for categorical fields from "acceptable raw value" -> "the
# canonical value the schema expects" -- a defensive layer (rule 8 in
# PROMPT_TEMPLATE already instructs the LLM to do this normalisation itself,
# but it is not guaranteed that the LLM will always follow an instruction to
# the letter -- so it is additionally repeated here in deterministic Python
# code). validation.py deliberately does not do this (that layer is
# "immutable"; it never modifies the data, it only labels it) --
# normalisation must live in this file, the single boundary point at which
# raw LLM output is converted into our data model (PatientProfile). A value
# that is not in the mapping (e.g. a genuinely unrecognised expression) is
# left untouched -- validation.py flags it as "out_of_range" (outside the
# expected set) and shows it to the user; we do not silently make a guess
# here (see the module docstring -- the same spirit as the "the LLM is not a
# decision maker" principle: the code does not make up data either).
# Note: the keys below are intentionally Turkish -- they exist to parse
# Turkish-language medical reports and must not be translated.
_CATEGORICAL_VALUE_ALIASES: dict[str, dict[str, str]] = {
    "sex": {
        "erkek": "male",
        "kadın": "female",
        "kadin": "female",
    },
    "known_av_block_degree": {
        "yok": "none",
        "birinci derece": "first", "1. derece": "first", "1.derece": "first",
        "ikinci derece": "second", "2. derece": "second", "2.derece": "second",
        "üçüncü derece": "third", "3. derece": "third", "3.derece": "third", "tam blok": "third",
    },
}


def _normalize_categorical_fields(core: PatientCoreParameters) -> PatientCoreParameters:
    """
    For each field in `_CATEGORICAL_VALUE_ALIASES`, if the raw value
    (lower-cased and with whitespace stripped) is found in the mapping
    table it is converted to the canonical value. Values that are already
    canonical (e.g. "male") or not found in the mapping at all are left
    Untouched.
    """
    updates: dict[str, ExtractedField] = {}
    for field_name, aliases in _CATEGORICAL_VALUE_ALIASES.items():
        ef = getattr(core, field_name)
        if isinstance(ef.value, str):
            canonical = aliases.get(ef.value.strip().lower())
            if canonical is not None and canonical != ef.value:
                updates[field_name] = ef.model_copy(update={"value": canonical})
    if not updates:
        return core
    return core.model_copy(update=updates)


def _validate_and_attach_metadata(raw_json: str, filename: str, model_name: str) -> PatientProfile:
    try:
        extracted = _PatientProfileExtraction.model_validate_json(raw_json)
    except ValidationError as exc:
        raise LLMExtractionError(
            f"'{filename}': the LLM response does not conform to the expected schema -- this file could not be processed, please try again. Details: {exc}"
        ) from exc

    return PatientProfile(
        core_parameters=_normalize_categorical_fields(extracted.core_parameters),
        flags=extracted.flags,
        extraction_metadata={
            "source_document": filename,
            "llm_model": model_name,
            "extracted_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )


def extract_patient_profile_from_text(
    document_text: str, filename: str, model_name: str | None = None, client=None
) -> PatientProfile:
    """
    Sends the raw text extracted from a PDF that has a text layer (not
    scanned) to Gemini and parses the result as a PatientProfile.
    """
    model_name = model_name or DEFAULT_GEMINI_MODEL
    prompt = PROMPT_TEMPLATE.format(filename=filename, document_text=document_text)
    raw_json = _generate_raw_json(prompt, model_name, client=client)
    return _validate_and_attach_metadata(raw_json, filename, model_name)


def extract_patient_profile_from_pdf_bytes(
    pdf_bytes: bytes, filename: str, model_name: str | None = None, client=None
) -> PatientProfile:
    """
    For a scanned PDF (insufficient text layer) -- gives the raw PDF bytes
    directly to Gemini as multimodal input (see the file_ingestion.py
    module docstring for why this path was chosen over local OCR).
    """
    model_name = model_name or DEFAULT_GEMINI_MODEL
    prompt_text = PROMPT_TEMPLATE.format(
        filename=filename,
        document_text="(This is a scanned document -- the text must be read from the attached PDF image.)",
    )

    if client is None:
        client = _build_client()
    from google.genai import types

    contents = [
        types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
        prompt_text,
    ]
    raw_json = _generate_raw_json(contents, model_name, client=client)
    return _validate_and_attach_metadata(raw_json, filename, model_name)
