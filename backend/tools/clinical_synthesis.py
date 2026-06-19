"""Physician-style synthesis: patient findings, interpretations, timeline, recommendations."""

import re
from typing import Any, Dict, List, Optional, Tuple

from tools.lab_data_quality import (
    interpret_lab_result,
    is_abnormal_lab_result,
    is_borderline_result,
    is_boilerplate_finding,
    is_educational_text,
    is_valid_lab_result,
)

_CLINICAL_NOTES = {
    "triglyceride": "Associated with increased cardiovascular and metabolic risk; lifestyle and repeat testing may be warranted.",
    "hdl": "Low HDL may increase cardiovascular risk.",
    "vitamin d": "Consistent with Vitamin D deficiency; supplementation and repeat testing may be considered.",
    "glucose": "Random glucose elevation may not reflect fasting status; correlate with fasting glucose or HbA1c.",
    "hba1c": "Reflects average blood sugar over approximately three months.",
    "pus": "May suggest urinary tract inflammation or infection; urine culture may be indicated if symptomatic.",
    "leukocyte": "May indicate urinary inflammation; clinical correlation advised.",
    "nitrite": "Can support a diagnosis of urinary tract infection when positive.",
    "b12": "Borderline or low-normal level; monitoring or supplementation may be discussed with a clinician.",
    "urine culture": "Recommended when urinalysis suggests possible infection.",
}


def format_patient_finding(item: Dict[str, Any]) -> Dict[str, str]:
    name = str(item.get("test_name") or item.get("test") or "Test").strip()
    value = str(item.get("value") or "").strip()
    unit = str(item.get("unit") or "").strip()
    ref = str(item.get("reference_range") or "").strip()
    interp = interpret_lab_result(item)
    val_line = f"{value} {unit}".strip()
    lines = [val_line]
    if ref:
        lines.append(f"Reference: {ref}")
    lines.append(f"Interpretation: {interp}")
    note = _clinical_note(name, interp)
    if note:
        lines.append(note)
    page = item.get("page")
    if page not in (None, ""):
        lines.append(f"Source: Page {page}")
    return {"title": name, "content": "\n".join(lines), "page": page}


def _clinical_note(test_name: str, interpretation: str) -> str:
    lower = test_name.lower()
    for key, note in _CLINICAL_NOTES.items():
        if key in lower:
            if "borderline" in interpretation.lower() and key == "b12":
                return note
            if key != "b12" and ("abnormal" in interpretation.lower() or "elevated" in interpretation.lower()
                                  or "deficient" in interpretation.lower() or "low" in interpretation.lower()):
                return note
    return ""


def build_patient_detailed_findings(lab_results: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    ranked = _rank_by_importance(lab_results)
    return [format_patient_finding(item) for item in ranked[:24]]


def _rank_by_importance(lab_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    def score(item: Dict[str, Any]) -> Tuple[int, str]:
        name = str(item.get("test_name") or "").lower()
        if is_abnormal_lab_result(item):
            pri = 0
            if "vitamin d" in name or "triglyceride" in name or "pus" in name or "glucose" in name:
                pri = -1
        elif is_borderline_result(item):
            pri = 1
        else:
            pri = 2
        return (pri, name)

    valid = [r for r in lab_results if is_valid_lab_result(r)]
    return sorted(valid, key=score)


def build_clinical_assessment_text(lab_results: List[Dict[str, Any]]) -> str:
    lines: List[str] = [build_overall_interpretation(lab_results), ""]
    flagged = [r for r in _rank_by_importance(lab_results) if is_abnormal_lab_result(r) or is_borderline_result(r)]
    if flagged:
        lines.append("Priority results for clinical review:")
        for item in flagged[:12]:
            name = item.get("test_name") or "Test"
            interp = interpret_lab_result(item)
            val = str(item.get("value") or "").strip()
            unit = str(item.get("unit") or "").strip()
            line = f"• {name}: {val} {unit}".strip() + f" — {interp}"
            note = _clinical_note(str(name), interp)
            if note:
                line += f". {note}"
            lines.append(line)
    return "\n".join(lines).strip()


def build_overall_interpretation(lab_results: List[Dict[str, Any]]) -> str:
    valid = [r for r in lab_results if is_valid_lab_result(r)]
    abnormal = [r for r in valid if is_abnormal_lab_result(r)]
    borderline = [r for r in valid if is_borderline_result(r)]
    urine = [r for r in valid if _is_urine_test(str(r.get("test_name") or ""))]

    if not abnormal and not borderline:
        return (
            "Overall, the laboratory profile is largely within reference limits on the reported tests. "
            "Correlate with symptoms and prior results as clinically appropriate."
        )

    parts = [
        "Overall, the laboratory profile shows several areas that warrant clinical attention "
        "alongside many results within normal limits."
    ]
    if abnormal:
        parts.append("Main abnormalities include:")
        for item in abnormal[:8]:
            name = item.get("test_name") or "Test"
            parts.append(f"• {_finding_short(item)}")
    if borderline:
        parts.append("Borderline or low-normal results include:")
        for item in borderline[:4]:
            parts.append(f"• {_finding_short(item)}")
    if urine:
        urine_abnormal = [r for r in urine if is_abnormal_lab_result(r)]
        if urine_abnormal:
            parts.append(
                "Urinalysis findings may warrant clinical correlation and consideration of urine culture "
                "if urinary symptoms are present."
            )
    return "\n".join(parts)


def _finding_short(item: Dict[str, Any]) -> str:
    name = item.get("test_name") or "Test"
    val = str(item.get("value") or "").strip()
    unit = str(item.get("unit") or "").strip()
    interp = interpret_lab_result(item)
    return f"{name} {val} {unit}".strip() + f" ({interp})"


def _is_urine_test(name: str) -> bool:
    lower = name.lower()
    return any(k in lower for k in ("pus", "urine", "nitrite", "leukocyte", "urinalysis", "microscopy"))


def build_executive_summary_fields(
    lab_results: List[Dict[str, Any]],
    patient_name: str = "the patient",
) -> Dict[str, str]:
    abnormal = [r for r in lab_results if is_abnormal_lab_result(r)]
    top = abnormal[0] if abnormal else None
    if top:
        name = top.get("test_name") or "Laboratory result"
        interp = interpret_lab_result(top)
        most_sig = (
            f"{name} is {interp.lower()} ({top.get('value', '')} {top.get('unit', '')}).".strip()
        )
        note = _clinical_note(str(name), interp)
        if note:
            most_sig += f" {note}"
    else:
        most_sig = f"Laboratory review for {patient_name} shows predominantly normal screening results."

    bullets = []
    for item in abnormal[:6]:
        bullets.append(f"• {_finding_short(item)}")
    background = build_overall_interpretation(lab_results)
    if bullets:
        background += "\n\nKey abnormal findings:\n" + "\n".join(bullets)

    tension = ""
    if abnormal:
        tension = (
            "Prioritize follow-up for abnormal lipids, vitamin deficiencies, glycemic markers, "
            "and any urinalysis abnormalities; align repeat testing and treatment with clinical symptoms."
        )
    return {
        "most_significant_finding": most_sig,
        "background": background,
        "central_management_tension": tension,
    }


def build_actionable_recommendations(lab_results: List[Dict[str, Any]]) -> List[str]:
    recs: List[str] = []
    seen = set()
    names = " ".join(str(r.get("test_name") or "").lower() for r in lab_results)

    def add(text: str):
        key = text.lower()
        if key in seen:
            return
        seen.add(key)
        recs.append(text)

    if "triglyceride" in names and any(is_abnormal_lab_result(r) for r in lab_results if "triglyceride" in str(r.get("test_name", "")).lower()):
        add("Consider lifestyle modification and discuss repeat lipid testing after clinical consultation.")
    if "vitamin d" in names and any(is_abnormal_lab_result(r) for r in lab_results if "vitamin d" in str(r.get("test_name", "")).lower()):
        add("Evaluate and treat Vitamin D deficiency; repeat level after supplementation as advised.")
    if "hdl" in names and any(is_abnormal_lab_result(r) for r in lab_results if "hdl" in str(r.get("test_name", "")).lower()):
        add("Discuss strategies to improve HDL and overall cardiovascular risk profile.")
    if any(_is_urine_test(str(r.get("test_name") or "")) and is_abnormal_lab_result(r) for r in lab_results):
        add("Consider urine culture if urinary symptoms are present or if urinalysis remains abnormal.")
    if any(is_borderline_result(r) for r in lab_results if "b12" in str(r.get("test_name", "")).lower()):
        add("Monitor Vitamin B12 level and discuss supplementation if clinically indicated.")
    if "hbsag" in names or "hcv" in names or "hiv" in names:
        add("Confirm any positive infectious-disease screen with appropriate confirmatory testing.")

    return recs


def build_clinical_questions(lab_results: List[Dict[str, Any]]) -> List[str]:
    questions: List[str] = []
    seen = set()
    names = " ".join(str(r.get("test_name") or "").lower() for r in lab_results)

    def add(q: str):
        key = q.lower()
        if key in seen:
            return
        seen.add(key)
        questions.append(q)

    if "vitamin d" in names:
        add("Does the Vitamin D deficiency require supplementation, and at what dosage?")
    if any(_is_urine_test(str(r.get("test_name") or "")) for r in lab_results):
        add("Are the urine findings suggestive of a urinary tract infection?")
        add("When should urine culture results be reviewed and acted upon?")
    if "triglyceride" in names:
        add("Is further evaluation required for elevated triglycerides?")
    if "b12" in names:
        add("Should Vitamin B12 levels be monitored given the borderline result?")
    if "glucose" in names or "hba1c" in names:
        add("Should fasting glucose or HbA1c be used to confirm glycemic status?")
    if "hdl" in names:
        add("How can HDL cholesterol be improved?")

    return questions


def extract_timeline_rows(source_text: str, lab_results: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    from tools.lab_data_quality import extract_patient_demographics
    from tools.lab_text_parser import extract_dates_from_text

    rows: List[Dict[str, str]] = []
    seen = set()

    def add(date: str, investigation: str, key_finding: str = ""):
        if not date and not investigation:
            return
        key = f"{date}|{investigation}".lower()
        if key in seen:
            return
        seen.add(key)
        rows.append({
            "date": date,
            "investigation": investigation,
            "key_finding": key_finding or "Documented in source report",
        })

    demo = extract_patient_demographics(source_text)
    if demo.get("sample_date"):
        add(demo["sample_date"], "Sample collected", "Laboratory sample obtained")
    if demo.get("review_date"):
        add(demo["review_date"], "Report generated", "Final laboratory report issued")

    for item in extract_dates_from_text(source_text):
        add(item.get("date", ""), item.get("event", ""), "Documented in report")

    panel_date = _most_common_lab_date(lab_results)
    test_names = [str(r.get("test_name") or "") for r in lab_results if is_valid_lab_result(r)]
    if panel_date and test_names:
        add(
            panel_date,
            "Laboratory investigations",
            f"{len(test_names)} tests reported (e.g. {', '.join(test_names[:4])})",
        )

    return rows


def _most_common_lab_date(lab_results: List[Dict[str, Any]]) -> str:
    counts: Dict[str, int] = {}
    for item in lab_results:
        d = str(item.get("date") or "").strip()
        if d:
            counts[d] = counts.get(d, 0) + 1
    if not counts:
        return ""
    return max(counts, key=counts.get)


def filter_educational_recommendations(recs: List[str]) -> List[str]:
    out = []
    for r in recs:
        text = str(r).strip()
        if not text or is_educational_text(text):
            continue
        out.append(text)
    return out
