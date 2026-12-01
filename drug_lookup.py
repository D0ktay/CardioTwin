"""
Connection to Real Drug Databases (RxNorm + openFDA)
==========================================================

Until now we entered every drug into YAML by hand. This module makes it
possible to pull real data from two free, public medical data APIs:

1. RxNorm (US National Library of Medicine, no API key required) --
   fetches a standard identifier (RxCUI) from a drug name. This provides
   the verification that "this drug really exists and has this official
   identity".

2. openFDA (no API key required) -- fetches the relevant text sections
   from a drug's FDA prescribing information (label)
   ("clinical_pharmacology", "dosage_and_administration", etc.).

Important design decision: the text coming from openFDA is not parsed
Fully automatically (e.g. trying to extract a number with a regex from a
sentence such as "half-life: 3.5 hours"). The reason: FDA labels are
free text, and the format/unit/sentence structure differs greatly from
drug to drug -- automatic numeric extraction would not be reliable and
risks silently producing a wrong PK parameter (as we have seen many
times throughout this project, a number that "looks real but is wrong"
is more dangerous than having no number at all). Instead, this module
provides a SEMI-AUTOMATIC flow: it fetches the relevant text section,
the developer reads it and calibrates the PK parameters manually (as was
done for esmolol/nicardipine/dobutamine/digoxin in Phases 1-8), and
records the source in configs/drugs_verified.yaml with source_url +
retrieved_date.
"""

import json
import urllib.parse
import urllib.request
from datetime import date, datetime

RXNORM_BASE = "https://rxnav.nlm.nih.gov/REST"
OPENFDA_BASE = "https://api.fda.gov/drug/label.json"

DEFAULT_LABEL_SECTIONS = [
    "clinical_pharmacology",
    "dosage_and_administration",
    "indications_and_usage",
]


def lookup_rxcui(drug_name: str, timeout: float = 10.0) -> dict:
    """
    Fetches the standard RxCUI identifier of a drug name from RxNorm.
    This gives an official answer to the question "is this a real drug
    recognised in RxNorm?" -- if the code is run with a made-up name,
    rxcui=None is returned, which makes it possible to notice that a
    wrong/made-up drug name was entered.

    Returns: {"drug_name", "rxcui", "source_url", "retrieved_date"}
    """
    url = f"{RXNORM_BASE}/rxcui.json?name={urllib.parse.quote(drug_name)}"
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        data = json.loads(resp.read())

    rxcui_list = data.get("idGroup", {}).get("rxnormId", [])
    return {
        "drug_name": drug_name,
        "rxcui": rxcui_list[0] if rxcui_list else None,
        "source_url": url,
        "retrieved_date": date.today().isoformat(),
    }


def fetch_fda_label_sections(drug_name: str, sections: list[str] | None = None,
                              route: str | None = None, timeout: float = 10.0) -> dict:
    """
    Fetches the relevant text sections of a drug's FDA label from openFDA.

    drug_name: generic name (searched in the openfda.generic_name field)
    sections: which label sections to request (default:
        DEFAULT_LABEL_SECTIONS)
    route: optional -- a route-of-administration filter such as
        "INTRAVENOUS" (the oral/IV forms of the same drug can have
        different PK profiles, e.g. metoprolol tartrate IV vs oral)

    Returns: {"drug_name", "found", "sections" (the raw text of the
        sections found -- not parsed), "source_url", "retrieved_date"}

    Note: This function does not extract numeric PK parameters; it only
    fetches the raw text. The developer must read this text and calibrate
    the parameters themselves (see the module docstring).
    """
    if sections is None:
        sections = DEFAULT_LABEL_SECTIONS

    # If multi-word drug names are given without quotes, openFDA matches the
    # words separately (e.g. "sodium nitroprusside" -> can return an unrelated
    # result such as "sodium fluoride") -- quotes are required for an exact
    # phrase match. We found this out by trial (see the module tests).
    quoted_name = f'"{drug_name}"' if " " in drug_name else drug_name
    query = f"openfda.generic_name:{urllib.parse.quote(quoted_name)}"
    if route:
        query += f"+AND+openfda.route:{urllib.parse.quote(route)}"
    url = f"{OPENFDA_BASE}?search={query}&limit=1"

    with urllib.request.urlopen(url, timeout=timeout) as resp:
        data = json.loads(resp.read())

    results = data.get("results", [])
    retrieved = date.today().isoformat()
    if not results:
        return {
            "drug_name": drug_name, "found": False, "sections": {},
            "source_url": url, "retrieved_date": retrieved,
        }

    label = results[0]
    extracted = {}
    for section in sections:
        value = label.get(section)
        extracted[section] = value[0] if value else None

    return {
        "drug_name": drug_name,
        "found": True,
        "generic_name": label.get("openfda", {}).get("generic_name"),
        "sections": extracted,
        "source_url": url,
        "retrieved_date": retrieved,
    }


def summarize_for_calibration(drug_name: str, route: str | None = None,
                               max_chars_per_section: int = 500) -> str:
    """
    Combines lookup_rxcui + fetch_fda_label_sections and produces a
    truncated, readable summary for a developer to read in the terminal
    and calibrate the PK parameters by hand. No number is extracted
    automatically -- this function only shows "where you need to look".
    """
    rxcui_info = lookup_rxcui(drug_name)
    label_info = fetch_fda_label_sections(drug_name, route=route)

    lines = [
        f"Drug: {drug_name}",
        f"RxCUI: {rxcui_info['rxcui']} (source: {rxcui_info['source_url']})",
    ]
    if not label_info["found"]:
        lines.append("No label found in openFDA.")
        return "\n".join(lines)

    lines.append(f"openFDA generic name: {label_info.get('generic_name')}")
    lines.append(f"Source: {label_info['source_url']}")
    for section, text in label_info["sections"].items():
        lines.append(f"\n--- {section} ---")
        if text:
            lines.append(text[:max_chars_per_section] +
                          ("..." if len(text) > max_chars_per_section else ""))
        else:
            lines.append("(this section is not present in the label)")

    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    # FDA label texts can contain arbitrary Unicode characters (e.g. "≥")
    # -- the default code page of the Windows console may fail to encode them
    # and crash. With errors="replace" we prevent the script from crashing for this reason.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    # A quick exploratory output for the 5 drugs in configs/drugs_verified.yaml
    # -- this is how it was actually used during calibration.
    for name, route in [
        ("esmolol", None),
        ("metoprolol", "INTRAVENOUS"),
        ("sodium nitroprusside", None),
        ("dobutamine", None),
        ("digoxin", None),
    ]:
        print("=" * 70)
        print(summarize_for_calibration(name, route=route))
        print()
