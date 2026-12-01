"""
Time-based merging -- if the user has uploaded more than one PDF for the
same patient, reduces the PatientProfiles extracted separately from each
file to a single merged PatientProfile.

Two different merge strategies:
  - Category A (time-dependent variables -- creatinine, EF, electrolytes,
    vital signs, etc.): the value with the most recent `source_date` wins.
    If no date could be detected in any file, the upload order (last
    uploaded) is used as a fallback and confidence="low" is set.
  - Persistent history fields (chronic conditions, drug allergies, current
    medications, OTC supplements): accumulated from all files (union),
    de-duplicated when the same name recurs, with each record keeping its
    own source.

Special case -- known_av_block_degree: structurally this field sits in
PatientCoreParameters (like Category A), but clinically it is persistent
history information (once an AV block has been diagnosed, a later report
not mentioning it does not mean it "resolved" -- most likely that report
did not address the topic at all). That is why the safe side was chosen:
not the most recent value but the most severe (highest-degree) reported
value wins.

Conflict detection: if, for the same field, different files contain two
values that differ from each other to a physiologically meaningful extent
(>30% relative difference for numeric fields, any mismatch for
categorical fields), this is not resolved automatically -- it is added to
the `conflicts` list and shown separately to the user on the review
screen (see review_data.py).
"""

from patient_profile.schema import (
    ChronicCondition,
    CurrentMedication,
    DrugAllergy,
    ExtractedField,
    InteractingSupplement,
    PatientCoreParameters,
    PatientFlags,
    PatientProfile,
)

NUMERIC_CONFLICT_RELATIVE_THRESHOLD = 0.30

_AV_BLOCK_SEVERITY = {"none": 0, "first": 1, "second": 2, "third": 3}

# known_av_block_degree is part of PatientCoreParameters but its merge
# strategy differs from Category A (see the module docstring) -- so it is
# kept separate from the generic Category A loop.
_GENERIC_CORE_FIELDS = [
    name for name in PatientCoreParameters.model_fields if name != "known_av_block_degree"
]


def _is_numeric(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _significantly_different(a, b) -> bool:
    if _is_numeric(a) and _is_numeric(b):
        denom = max(abs(a), abs(b), 1e-9)
        return abs(a - b) / denom > NUMERIC_CONFLICT_RELATIVE_THRESHOLD
    return a != b


def _merge_time_dependent_field(field_label: str, candidates: list[ExtractedField]) -> tuple[ExtractedField, dict | None]:
    """
    candidates: ExtractedFields whose value is populated, in file upload
    Order (candidates[-1] = the last uploaded).

    Returns: (winning ExtractedField, conflict record or None).
    """
    if not candidates:
        return ExtractedField(), None

    distinct_values = {}
    for ef in candidates:
        distinct_values.setdefault(ef.value, []).append(ef)

    conflict = None
    if len(distinct_values) > 1:
        values_list = list(distinct_values.keys())
        has_meaningful_conflict = any(
            _significantly_different(values_list[i], values_list[j])
            for i in range(len(values_list))
            for j in range(i + 1, len(values_list))
        )
        if has_meaningful_conflict:
            conflict = {
                "field": field_label,
                "candidates": [
                    {
                        "value": ef.value,
                        "source_document": ef.source_document,
                        "source_quote": ef.source_quote,
                        "source_date": ef.source_date.isoformat() if ef.source_date else None,
                    }
                    for ef in candidates
                ],
            }

    dated = [ef for ef in candidates if ef.source_date is not None]
    if dated:
        winner = max(dated, key=lambda ef: ef.source_date)
    else:
        winner = candidates[-1].model_copy(update={"confidence": "low"})
    return winner, conflict


def _merge_av_block_degree(candidates: list[ExtractedField]) -> tuple[ExtractedField, dict | None]:
    """
    Selects not the most recent but the most severe (highest-degree)
    reported value -- see the module docstring for the rationale.
    """
    if not candidates:
        return ExtractedField(), None

    known = [ef for ef in candidates if ef.value in _AV_BLOCK_SEVERITY]
    if not known:
        return candidates[-1], None

    winner = max(known, key=lambda ef: _AV_BLOCK_SEVERITY[ef.value])

    conflict = None
    distinct_values = {ef.value for ef in known}
    if len(distinct_values) > 1:
        conflict = {
            "field": "known_av_block_degree",
            "note": "The most severe (highest-degree) value was selected -- it is treated as persistent history, see temporal_merge.py.",
            "candidates": [
                {
                    "value": ef.value,
                    "source_document": ef.source_document,
                    "source_quote": ef.source_quote,
                    "source_date": ef.source_date.isoformat() if ef.source_date else None,
                }
                for ef in known
            ],
        }
    return winner, conflict


def _merge_core_parameters(profiles: list[PatientProfile]) -> tuple[PatientCoreParameters, list[dict]]:
    conflicts: list[dict] = []
    merged: dict = {}

    for field_name in _GENERIC_CORE_FIELDS:
        candidates = [
            getattr(p.core_parameters, field_name)
            for p in profiles
            if getattr(p.core_parameters, field_name).value is not None
        ]
        winner, conflict = _merge_time_dependent_field(field_name, candidates)
        merged[field_name] = winner
        if conflict:
            conflicts.append(conflict)

    av_candidates = [
        p.core_parameters.known_av_block_degree
        for p in profiles
        if p.core_parameters.known_av_block_degree.value is not None
    ]
    winner, conflict = _merge_av_block_degree(av_candidates)
    merged["known_av_block_degree"] = winner
    if conflict:
        conflicts.append(conflict)

    return PatientCoreParameters(**merged), conflicts


def _dedupe_by_key(items: list, key_fn) -> list:
    seen = set()
    result = []
    for item in items:
        key = key_fn(item).strip().lower()
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def _merge_flags(profiles: list[PatientProfile]) -> tuple[PatientFlags, list[dict]]:
    conflicts: list[dict] = []

    pregnancy_candidates = [p.flags.pregnancy_status for p in profiles if p.flags.pregnancy_status.value is not None]
    pregnancy_winner, pregnancy_conflict = _merge_time_dependent_field("pregnancy_status", pregnancy_candidates)
    if pregnancy_conflict:
        conflicts.append(pregnancy_conflict)

    lactation_candidates = [p.flags.lactation_status for p in profiles if p.flags.lactation_status.value is not None]
    lactation_winner, lactation_conflict = _merge_time_dependent_field("lactation_status", lactation_candidates)
    if lactation_conflict:
        conflicts.append(lactation_conflict)

    all_allergies: list[DrugAllergy] = [a for p in profiles for a in p.flags.drug_allergies]
    all_conditions: list[ChronicCondition] = [c for p in profiles for c in p.flags.chronic_conditions]
    all_medications: list[CurrentMedication] = [m for p in profiles for m in p.flags.current_medications]
    all_supplements: list[InteractingSupplement] = [s for p in profiles for s in p.flags.otc_supplements]

    merged_flags = PatientFlags(
        drug_allergies=_dedupe_by_key(all_allergies, lambda a: a.drug_or_class),
        chronic_conditions=_dedupe_by_key(all_conditions, lambda c: c.name),
        pregnancy_status=pregnancy_winner,
        lactation_status=lactation_winner,
        current_medications=_dedupe_by_key(all_medications, lambda m: m.drug_name),
        otc_supplements=_dedupe_by_key(all_supplements, lambda s: s.name),
    )
    return merged_flags, conflicts


def merge_profiles(profiles: list[PatientProfile]) -> tuple[PatientProfile, list[dict]]:
    """
    Reduces the PatientProfiles extracted from multiple files to a
    Single merged PatientProfile.

    Returns: (merged_profile, conflicts). If conflicts is empty, no field
    is conflicting -- but `ready_to_confirm` (see review_data.py) still
    separately checks whether all required fields are populated; an empty
    conflicts list does not mean "everything is fine".
    """
    if not profiles:
        raise ValueError("At least one PatientProfile must be provided.")
    if len(profiles) == 1:
        return profiles[0], []

    core, core_conflicts = _merge_core_parameters(profiles)
    flags, flag_conflicts = _merge_flags(profiles)

    merged = PatientProfile(
        core_parameters=core,
        flags=flags,
        extraction_metadata={
            "merged_from_documents": [
                p.extraction_metadata.get("source_document", f"document_{i}") for i, p in enumerate(profiles)
            ],
            "document_count": len(profiles),
        },
    )
    return merged, core_conflicts + flag_conflicts
