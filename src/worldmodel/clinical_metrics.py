"""
Clinically Meaningful Metrics

Until now we showed the CircAdapt results as raw pressure/volume numbers.
This file converts them into the standard metrics that cardiology actually
uses -- to answer the question "is the heart working well or badly" with a
single number that a doctor would recognize too.
"""

# Normal ranges for EF (ejection fraction) -- thresholds widely accepted in
# the clinical literature.
EF_NORMAL_MIN = 55.0     # >= this value: normal pumping
EF_MILD_MIN = 40.0        # between this value and EF_NORMAL_MIN: mildly reduced
# < EF_MILD_MIN: low (a sign of heart failure)

# Normal range for CO (cardiac output).
CO_NORMAL_MIN = 4.0
CO_NORMAL_MAX = 8.0
CO_BORDERLINE_MIN = 2.5
CO_BORDERLINE_MAX = 10.0


def ejection_fraction(edv: float, esv: float) -> float:
    """
    EF / ejection fraction -- what percentage of the blood inside it the
    heart pumps out with each beat. In cardiology it is the standard answer
    to the question "how well is the heart pumping".

    edv: EDV / end-diastolic volume (the volume of the heart at the moment
        it is full -- "diastole" is the phase in which the heart relaxes and
        fills with blood; that is why the highest volume is measured here)
    esv: ESV / end-systolic volume (the volume of the heart at the moment
        it has EMPTIED -- "systole" is the phase in which the heart
        contracts and pumps blood; that is why the LOWEST volume is
        measured here)

    Formula: EF = (EDV - ESV) / EDV * 100

    Normal: 55-70% (the heart is pumping well)
    Mildly reduced: 40-54%
    Low (a sign of heart failure): <40% (the heart cannot pump strongly
        enough -- e.g. the picture seen in systolic heart failure)
    """
    if edv <= 0:
        return 0.0
    return (edv - esv) / edv * 100.0


def cardiac_output(edv: float, esv: float, heart_rate_bpm: float) -> float:
    """
    CO / cardiac output -- the total amount of blood the heart pumps per
    Minute, in litres. The basic indicator of whether the body's organs are
    being supplied with enough blood.

    First the stroke volume (the amount of blood the heart pumps in A
    Single beat) is computed: SV = EDV - ESV (mL). Then it is multiplied by
    the heart rate (the number of beats per minute):

    CO (L/min) = SV (mL) * heart rate (bpm) / 1000

    Normal range: 4-8 L/min (adult, at rest).
    """
    stroke_volume_ml = edv - esv
    return stroke_volume_ml * heart_rate_bpm / 1000.0


def classify_cardiac_function(ef: float, co: float) -> dict:
    """
    Labels EF and CO as green (normal) / yellow (caution) / red (abnormal)
    according to their normal ranges -- so that the user can answer the
    question "is this heart working well or badly" at a glance.

    Note: the colour values ("green", "yellow", "red") are lookup keys
    matched by streamlit_app.py and report.py.

    Returns: {"overall_color", "ef_color", "co_color", "ef_label", "co_label", "summary"}
    """
    if ef >= EF_NORMAL_MIN:
        ef_color = "green"
    elif ef >= EF_MILD_MIN:
        ef_color = "yellow"
    else:
        ef_color = "red"

    if CO_NORMAL_MIN <= co <= CO_NORMAL_MAX:
        co_color = "green"
    elif CO_BORDERLINE_MIN <= co < CO_NORMAL_MIN or CO_NORMAL_MAX < co <= CO_BORDERLINE_MAX:
        co_color = "yellow"
    else:
        co_color = "red"

    priority = {"red": 2, "yellow": 1, "green": 0}
    overall_color = max((ef_color, co_color), key=lambda c: priority[c])

    summaries = {
        "green": "The heart is pumping within the normal range.",
        "yellow": "There is a mild deviation in cardiac function; it should be monitored.",
        "red": "There is a marked deviation in cardiac function (e.g. low EF -- the heart may not be pumping strongly enough).",
    }

    return {
        "overall_color": overall_color,
        "ef_color": ef_color,
        "co_color": co_color,
        "ef_label": f"EF {ef:.0f}%",
        "co_label": f"CO {co:.1f} L/min",
        "summary": summaries[overall_color],
    }
