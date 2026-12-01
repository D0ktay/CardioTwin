"""
Clinical Report Output

Exports the simulation result to a PDF that imitates the format of a real
hospital report (patient information header, chart, summary, references)
but starts at the very top of the page with a warning in capital letters
that cannot be removed.

Important: This module does not carry the identity of a real
hospital/institution (only the name of this project appears in the header)
and the disclaimer text cannot be removed/hidden by any parameter -- it is
shown both at the top and at the bottom of every page. This is a deliberate
design decision so that the simulation output is not mistaken for a real
medical document.
"""

import io
import os
from datetime import datetime

import matplotlib
from fpdf import FPDF

from .patient import Drug
from .provenance import provenance_report
from .clinical_metrics import ejection_fraction, cardiac_output, classify_cardiac_function

DISCLAIMER = (
    "SIMULATION RESULT -- FOR EDUCATION / RESEARCH ONLY. "
    "NOT for clinical DECISION-MAKING."
)

# Display-only English labels for the colour keys returned by
# clinical_metrics.classify_cardiac_function() (the keys themselves are
# matched by streamlit_app.py and are therefore left unchanged).
_COLOR_LABEL = {"green": "green", "yellow": "yellow", "red": "red"}

# A Unicode-capable TTF is needed for non-ASCII characters (e.g. the Turkish
# letters ı, ğ, ş, ç, ö, ü, İ that can appear in patient/drug names) -- we do
# Not rely on an operating system font (e.g. C:\Windows\Fonts\arial.ttf)
# because that only works on Windows (it raises FileNotFoundError in Linux
# environments such as Streamlit Cloud). Instead we use matplotlib's own
# DejaVu Sans font -- matplotlib is already a dependency of the project and
# ships this font with pip on every platform -- independent of the operating
# system, always in the same place.
_MPL_FONT_DIR = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
_UNICODE_FONT_REGULAR = os.path.join(_MPL_FONT_DIR, "DejaVuSans.ttf")
_UNICODE_FONT_BOLD = os.path.join(_MPL_FONT_DIR, "DejaVuSans-Bold.ttf")


class _ClinicalReportPDF(FPDF):
    """FPDF subclass -- prints the disclaimer automatically at the top/bottom
    of every page (header/footer hooks); the caller has no way of skipping
    it."""

    def header(self):
        self.set_fill_color(200, 0, 0)
        self.set_text_color(255, 255, 255)
        # 9pt: in DejaVu Sans Bold the disclaimer text (~175mm) just fits the
        # usable width of the page (~190mm) -- at 10pt it overflowed the
        # page margins and was clipped.
        self.set_font("Arial", "B", 9)
        self.cell(0, 9, DISCLAIMER, border=0, align="C", fill=True, new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0, 0, 0)
        self.ln(3)

    def footer(self):
        self.set_y(-15)
        self.set_font("Arial", "B", 8)
        self.set_text_color(200, 0, 0)
        self.cell(0, 5, DISCLAIMER, align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_font("Arial", "", 7)
        self.set_text_color(120, 120, 120)
        self.cell(0, 4, f"Page {self.page_no()}", align="C")
        self.set_text_color(0, 0, 0)


def _add_unicode_fonts(pdf: _ClinicalReportPDF):
    """Loads a Unicode-capable TTF font for non-ASCII characters (e.g. the
    Turkish letters ı, ğ, ş, ç, ö, ü) -- FPDF's default core fonts
    (Helvetica/Arial core) do not support them. We still register the font
    family under the name "Arial" (even though the real file is DejaVu Sans)
    -- so that all the set_font("Arial", ...) calls in the rest of this file
    keep working unchanged."""
    pdf.add_font("Arial", "", _UNICODE_FONT_REGULAR)
    pdf.add_font("Arial", "B", _UNICODE_FONT_BOLD)


def _matplotlib_fig_to_png_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    return buf.read()


def export_report(patient, drugs, dose_rec: dict, mc_stats: dict,
                   heart_result: dict, chart_figures: list | None = None) -> bytes:
    """
    Exports the simulation result to PDF.

    patient: the Patient object used in this simulation
    drugs: a single Drug object (backward compatibility) or a list[Drug]
        (polypharmacy -- when N drugs are given at the same time). If a
        single Drug is given it is automatically converted to a one-element
        list internally -- old callers (the single-drug flow) keep working
        unchanged.
    dose_rec: the dict returned by recommend_dose()
    mc_stats: the statistical summary returned by summarize()
    heart_result: the CircAdapt result returned by run_comparison() (single
        drug) or run_polypharmacy_comparison() (N drugs) -- no distinction
        is needed here because both carry the
        "hr_drug_model"/"v_drug"/"p_drug" fields in the same way (see
        integrate_drug_with_circadapt.py).
    chart_figures: matplotlib Figure objects to embed in the PDF (optional)

    Returns: the raw bytes of the PDF file (can be passed directly to
    st.download_button in Streamlit, or written to disk with
    open(path, "wb").write(...)).
    """
    if isinstance(drugs, Drug):
        drugs = [drugs]

    pdf = _ClinicalReportPDF(format="A4")
    _add_unicode_fonts(pdf)
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "Mini Clinical World Model — Simulation Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Arial", "", 9)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 6, f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(4)

    # --- Patient Information ---
    pdf.set_font("Arial", "B", 13)
    pdf.cell(0, 8, "Patient Information", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Arial", "", 10)
    patient_rows = [
        ("Name", patient.name),
        ("Weight", f"{patient.weight_kg} kg"),
        ("Height", f"{patient.height_cm} cm"),
        ("Age", str(patient.age)),
        ("Baseline heart rate", f"{patient.baseline_hr} bpm"),
        ("Baseline systolic BP", f"{patient.baseline_sbp} mmHg"),
        ("Renal (kidney) function", f"{patient.renal_function:.2f} (normal=1.0)"),
        ("Hepatic (liver) function", f"{patient.hepatic_function:.2f} (normal=1.0)"),
        ("Potassium", f"{patient.potassium_mEqL:.2f} mEq/L (normal 3.5-5.0)"),
        ("Calcium", f"{patient.calcium_mgdL:.2f} mg/dL (normal 8.5-10.5)"),
        ("Comorbidity", patient.comorbidity or "None"),
    ]
    for label, value in patient_rows:
        pdf.set_font("Arial", "B", 10)
        pdf.cell(55, 6, label, new_x="RIGHT")
        pdf.set_font("Arial", "", 10)
        pdf.cell(0, 6, str(value), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # --- Drug Information ---
    pdf.set_font("Arial", "B", 13)
    title = "Drug Information" if len(drugs) == 1 else f"Drug Information ({len(drugs)} drugs -- polypharmacy)"
    pdf.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Arial", "", 10)
    for i, drug in enumerate(drugs):
        if len(drugs) > 1:
            pdf.set_font("Arial", "B", 10)
            pdf.cell(0, 6, f"Drug {i + 1}", new_x="LMARGIN", new_y="NEXT")
        drug_rows = [
            ("Drug", drug.display_name),
            ("Class", drug.drug_class or "-"),
            ("Administered dose", f"{drug.dose_mg:.2f} mg"),
        ]
        for label, value in drug_rows:
            pdf.set_font("Arial", "B", 10)
            pdf.cell(55, 6, label, new_x="RIGHT")
            pdf.set_font("Arial", "", 10)
            pdf.cell(0, 6, str(value), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # --- Simulation Summary ---
    pdf.set_font("Arial", "B", 13)
    pdf.cell(0, 8, "Simulation Summary", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Arial", "", 10)
    edv_drug = heart_result["v_drug"].max()
    esv_drug = heart_result["v_drug"].min()
    ef_drug = ejection_fraction(edv_drug, esv_drug)
    co_drug = cardiac_output(edv_drug, esv_drug, heart_result["hr_drug_model"])
    cls_drug = classify_cardiac_function(ef_drug, co_drug)

    # dose_rec may be empty (polypharmacy with 3+ drugs -- no dose
    # recommendation is computed, see streamlit_app.py) -- in that case the
    # "Recommended dose" row is skipped.
    summary_rows = []
    if "dose_mg" in dose_rec:
        summary_rows.append(("Recommended dose", f"{dose_rec['dose_mg']:.1f} mg"))
    summary_rows += [
        ("Bradycardia risk", f"{mc_stats['pct_bradycardia_risk']:.1f}%"),
        ("Mean minimum heart rate", f"{mc_stats['mean_min_hr']:.1f} bpm"),
        ("Mechanical risk (CircAdapt)", "Yes" if dose_rec.get("mechanical_risk") else "No"),
        ("CircAdapt heart rate (drug)", f"{heart_result['hr_drug_model']:.0f} bpm"),
        ("Peak LV pressure (drug)", f"{heart_result['p_drug'].max():.1f} mmHg"),
        ("LVEDV / end-diastolic volume (drug)", f"{edv_drug:.1f} mL"),
        ("EF / ejection fraction (drug)", f"{cls_drug['ef_label']} ({_COLOR_LABEL.get(cls_drug['ef_color'], cls_drug['ef_color'])})"),
        ("CO / cardiac output (drug)", f"{cls_drug['co_label']} ({_COLOR_LABEL.get(cls_drug['co_color'], cls_drug['co_color'])})"),
    ]
    # The tau_av fields may be missing for old callers (such as a
    # session_state saved before Phase 5) -- optional, backward compatible.
    if "tau_av_drug_ms" in heart_result:
        summary_rows.append((
            "AV delay / PR-interval-like (drug)",
            f"{heart_result['tau_av_drug_ms']:.0f} ms "
            f"({heart_result['tau_av_drug_ms'] - heart_result['tau_av_base_ms']:+.0f} ms vs. baseline)",
        ))
    for label, value in summary_rows:
        pdf.set_font("Arial", "B", 10)
        # 75mm: the longest label in the table ("LVEDV / end-diastolic volume
        # (drug)") measures ~72mm wide in DejaVu Sans Bold 10pt -- a narrower
        # column width caused the label text to spill over the value column
        # (a visual overlap).
        pdf.cell(75, 6, label, new_x="RIGHT")
        pdf.set_font("Arial", "", 10)
        pdf.cell(0, 6, str(value), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)
    # The "I" (italic) style was not registered with add_font -- if it were
    # used, FPDF would silently fall back to a core font without Unicode
    # support and crash on non-ASCII characters. That is why the registered
    # "" (regular) style is used.
    pdf.set_font("Arial", "", 8)
    pdf.set_text_color(110, 110, 110)
    pdf.cell(0, 4, "Bradycardia: abnormally slow heart rate (this project uses a threshold of <50 bpm).",
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(2)
    pdf.set_font("Arial", "", 9)
    pdf.multi_cell(0, 5, dose_rec.get("reasoning", ""))
    pdf.ln(4)

    # --- Charts ---
    if chart_figures:
        for fig in chart_figures:
            png_bytes = _matplotlib_fig_to_png_bytes(fig)
            pdf.image(io.BytesIO(png_bytes), w=pdf.epw)
            pdf.ln(4)

    # --- References (only parameters marked as "literature") ---
    pdf.add_page()
    pdf.set_font("Arial", "B", 13)
    kaynakca_title = "References (Literature-Sourced Parameters for This Drug)" if len(drugs) == 1 \
        else "References (Literature-Sourced Parameters for the Drugs)"
    pdf.cell(0, 8, kaynakca_title, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Arial", "", 9)
    for drug in drugs:
        if len(drugs) > 1:
            pdf.set_font("Arial", "B", 10)
            pdf.cell(0, 6, drug.display_name, new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Arial", "", 9)
        report_rows = provenance_report(patient, drug)
        literature_rows = [r for r in report_rows if r["source_type"] == "literature"]
        if literature_rows:
            for row in literature_rows:
                pdf.set_font("Arial", "B", 9)
                pdf.cell(0, 5, f"{row['parameter']} = {row['value']}", new_x="LMARGIN", new_y="NEXT")
                pdf.set_font("Arial", "", 9)
                pdf.multi_cell(0, 5, row["detail"])
                pdf.ln(1)
        else:
            pdf.multi_cell(0, 5, "No parameters marked as literature-sourced were found for this drug.")
        pdf.ln(2)

    pdf.ln(4)
    pdf.set_font("Arial", "B", 9)
    pdf.cell(0, 5, "Note:", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Arial", "", 9)
    pdf.multi_cell(
        0, 5,
        "All other parameters not listed in this report (dose-response "
        "magnitudes such as emax/ec50/keo) are illustrative; they have not "
        "been calibrated from a real dose-response study. For the full "
        "list of sources, see CALIBRATION_REPORT.md."
    )

    return bytes(pdf.output())
