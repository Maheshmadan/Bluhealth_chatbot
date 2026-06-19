"""Build structured healthcare JSON from programmatically merged chunk data."""

from typing import Any, Dict, List


def build_structured_from_consolidated(consolidated: Dict[str, Any]) -> Dict[str, Any]:
    """Map merged chunk extraction to structured extraction schema without LLM loss."""
    patient = _build_demographics(consolidated.get("patient_info") or [])
    provider = _build_provider(consolidated.get("key_entities") or [])

    return {
        "patient_demographics": patient,
        "provider_details": provider,
        "claim_information": {},
        "diagnoses": list(consolidated.get("diagnoses") or []),
        "medications": list(consolidated.get("medications") or []),
        "lab_results": list(consolidated.get("lab_results") or []),
        "imaging_findings": [],
        "procedures": list(consolidated.get("procedures") or []),
        "clinical_findings": list(consolidated.get("clinical_findings") or []),
        "past_medical_history": [],
        "timeline": list(consolidated.get("timeline") or []),
        "abnormal_results": list(consolidated.get("abnormal_results") or []),
        "recommendations": _normalize_recommendations(consolidated.get("recommendations") or []),
        "risk_indicators": _build_risk_indicators(consolidated),
        "document_overview": consolidated.get("document_overview") or "",
        "consolidated_summary": consolidated.get("consolidated_summary") or "",
        "_built_from": "programmatic_merge",
        "_merge_stats": consolidated.get("_merge_stats") or {},
    }


def _build_demographics(patient_info: List[Dict]) -> Dict[str, str]:
    demo: Dict[str, str] = {
        "name": "",
        "age": "",
        "sex": "",
        "dob": "",
        "phone": "",
        "address": "",
    }
    field_map = {
        "name": ("name", "patient name", "patient_name"),
        "age": ("age",),
        "sex": ("sex", "gender"),
        "dob": ("dob", "date of birth", "birth"),
        "phone": ("phone", "mobile", "contact"),
        "address": ("address",),
    }
    for item in patient_info:
        if not isinstance(item, dict):
            continue
        field = str(item.get("field") or "").lower()
        value = str(item.get("value") or "").strip()
        if not value:
            continue
        for demo_key, aliases in field_map.items():
            if any(alias in field for alias in aliases):
                if not demo[demo_key]:
                    demo[demo_key] = value
    return demo


def _build_provider(entities: List[Dict]) -> Dict[str, str]:
    provider = {"hospital": "", "doctor": "", "facility": "", "department": ""}
    for item in entities:
        if not isinstance(item, dict):
            continue
        etype = str(item.get("type") or "").lower()
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        if "hospital" in etype or "lab" in etype or "facility" in etype:
            if not provider["hospital"]:
                provider["hospital"] = name
        elif "doctor" in etype or "physician" in etype:
            if not provider["doctor"]:
                provider["doctor"] = name
    return provider


def _normalize_recommendations(recs: List) -> List:
    out = []
    for item in recs:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict):
            text = item.get("recommendation") or item.get("text")
            if text:
                out.append(text)
    return out


def _build_risk_indicators(consolidated: Dict[str, Any]) -> List[Dict[str, Any]]:
    risks = []
    for item in consolidated.get("abnormal_results") or []:
        if not isinstance(item, dict):
            continue
        test = item.get("test") or item.get("test_name")
        significance = item.get("significance") or item.get("flag")
        if test:
            risks.append({
                "risk": f"{test}: {item.get('value', '')} — {significance or 'abnormal'}".strip(" —"),
                "severity": "Abnormal result",
                "page": item.get("page"),
                "chunk_id": item.get("chunk_id"),
                "evidence_quote": item.get("evidence_quote", ""),
            })
    return risks
