"""Enrich BluHealth reports from structured extraction — timeline, findings, glossary, questions."""

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from tools.lab_data_quality import filter_lab_results, is_abnormal_lab_result
from tools.report_cleanup import format_doctor_question, format_recommendation, humanize_report_text
from tools.response_sanitizer import is_placeholder
from utils.list_utils import as_list, as_mapping

_DATE_FIELD_RE = re.compile(
    r"(sample|collected|collection|received|reported|report|review|visit|test)\s*date",
    re.I,
)

_LAB_CATEGORY_RULES: Tuple[Tuple[Tuple[str, ...], str], ...] = (
    (("hba1c", "glucose", "glucos", "fasting sugar", "blood sugar"), "Glycemic Control"),
    (("triglyceride", "hdl", "ldl", "vldl", "cholesterol", "lipid"), "Lipid Profile"),
    (("vitamin d", "25-oh", "25 oh", "vit d"), "Vitamin D"),
    (("vitamin b12", "b12", "cobalamin"), "Vitamin B12"),
    (("tsh", "t3", "t4", "thyroid", "free t"), "Thyroid Profile"),
    (("creatinine", "urea", "bun", "egfr", "microalbumin", "protein/creatinine", "protein creatinine"), "Renal Function"),
    (("bilirubin", "sgot", "sgpt", "alt", "ast", "alkaline phosphatase", "ggt", "liver"), "Liver Function"),
    (("hemoglobin", "hb ", "rbc", "wbc", "platelet", "pcv", "mcv", "mch", "hematocrit"), "Complete Blood Count"),
    (("pus cell", "epithelial", "bacteria", "yeast", "cast", "crystal", "urine", "urinalysis", "microscopy"), "Urine Analysis"),
    (("hbsag", "hcv", "hiv", "hepatitis", "syphilis", "vdrl"), "Infectious Disease Screening"),
    (("calcium", "phosphorus", "magnesium", "sodium", "potassium", "chloride"), "Electrolytes & Minerals"),
    (("iron", "ferritin", "tibc", "transferrin"), "Iron Studies"),
    (("psa", "prostate"), "Prostate"),
    (("crp", "esr"), "Inflammation Markers"),
)

_GLOSSARY_KNOWLEDGE: Dict[str, Tuple[str, str]] = {
    "hba1c": ("HbA1c", "Average blood sugar level over approximately the last 3 months."),
    "hdl": ("HDL Cholesterol", "The 'good' cholesterol that helps remove other cholesterol from the bloodstream."),
    "ldl": ("LDL Cholesterol", "The 'bad' cholesterol that can build up in arteries."),
    "triglyceride": ("Triglycerides", "A type of fat in the blood; high levels can increase heart disease risk."),
    "vitamin d": ("Vitamin D", "A vitamin important for bone health and immune function; deficiency is common."),
    "tsh": ("TSH (Thyroid Stimulating Hormone)", "A hormone that regulates thyroid gland activity."),
    "pus cell": ("Pus Cells", "White blood cells in urine that may indicate infection or inflammation."),
    "urinary tract infection": ("Urinary Tract Infection (UTI)", "An infection in the urinary system, often causing symptoms or abnormal urine findings."),
    "uti": ("Urinary Tract Infection (UTI)", "An infection in the urinary system."),
    "creatinine": ("Creatinine", "A waste product filtered by the kidneys; used to assess kidney function."),
    "bilirubin": ("Bilirubin", "A substance from red blood cell breakdown; elevated levels may indicate liver or bile duct problems."),
    "glucosuria": ("Glucosuria", "Glucose in the urine, which may suggest elevated blood sugar."),
    "metabolic syndrome": ("Metabolic Syndrome", "A cluster of conditions including high blood sugar, blood pressure, and lipids."),
    "microalbumin": ("Microalbumin", "A small amount of protein in urine; an early marker of kidney damage."),
}

_ABNORMAL_FLAGS = frozenset({
    "high", "low", "elevated", "decreased", "abnormal", "positive", "reactive",
    "critical", "flagged", "h", "l", "abn",
})

_CONTRADICTION_PAIRS = (
    (
        ("cholesterol", "normal", "within normal"),
        ("triglyceride", "298", "elevated", "high", "low hdl"),
    ),
    (
        ("blood sugar", "normal", "within normal"),
        ("hba1c", "elevated", "high", "diabetes", "prediabetes"),
    ),
    (
        ("going well", "normal cholesterol", "cholesterol levels are within normal"),
        ("triglyceride", "298", "elevated triglyceride", "low hdl"),
    ),
)


def enrich_bluhealth_report(
    report: Dict[str, Any],
    structured: Optional[Dict[str, Any]] = None,
    consolidated: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Merge programmatic extraction into LLM report before final cleanup."""
    if not isinstance(report, dict):
        return {}
    structured = structured or {}
    consolidated = consolidated or {}

    enriched = dict(report)
    lab_results = _collect_lab_results(structured, consolidated)
    trace_index = _build_evidence_index(lab_results, structured, consolidated)
    enriched.setdefault("metadata", {})["evidence_index"] = trace_index

    doc_type = _detect_document_type(structured, consolidated, lab_results)
    enriched["metadata"]["document_type"] = doc_type

    enriched["member_details"] = _enrich_member_details(
        as_mapping(enriched.get("member_details")),
        structured,
        consolidated,
        lab_results,
    )

    timeline = _merge_timeline(
        enriched.get("timeline"),
        structured,
        consolidated,
        lab_results,
    )
    if timeline:
        enriched["timeline"] = timeline

    findings = _merge_detailed_findings(
        enriched.get("detailed_findings"),
        structured,
        consolidated,
        lab_results,
    )
    if findings:
        enriched["detailed_findings"] = findings

    recs = _merge_recommendations(
        enriched.get("recommendations"),
        structured,
        consolidated,
    )
    if recs:
        enriched["recommendations"] = recs

    glossary = _merge_glossary(enriched.get("glossary"), lab_results, structured, consolidated)
    if glossary:
        enriched["glossary"] = glossary

    questions = _merge_questions(
        enriched.get("questions_for_doctors"),
        lab_results,
        structured,
        consolidated,
        enriched,
    )
    if questions:
        enriched["questions_for_doctors"] = questions

    enriched["key_events"] = _build_key_events(lab_results, structured, consolidated, enriched.get("key_events"))
    enriched["risk_indicators"] = _build_risk_indicators(lab_results, structured, consolidated, enriched.get("risk_indicators"))
    enriched["evidence_summary"] = _build_evidence_summary(trace_index, enriched.get("evidence_summary"))

    enriched["plain_language"] = _fix_plain_language_contradictions(
        enriched.get("plain_language") or {},
        lab_results,
        enriched,
    )
    enriched["plain_language"] = _fill_plain_language_gaps(
        enriched.get("plain_language") or {},
        lab_results,
        enriched,
    )

    contradictions = detect_contradictions(enriched, lab_results)
    if contradictions:
        enriched["metadata"]["quality_contradictions"] = contradictions
        enriched["plain_language"] = _apply_contradiction_fixes(
            enriched.get("plain_language") or {},
            contradictions,
            lab_results,
        )

    return enriched


def detect_contradictions(report: Dict[str, Any], lab_results: List[Dict[str, Any]]) -> List[str]:
    issues: List[str] = []
    plain = report.get("plain_language") or {}
    combined = " ".join(
        str(v) for v in [
            plain.get("going_well", ""),
            plain.get("most_important", ""),
            as_mapping(report.get("executive_summary")).get("background", ""),
            report.get("clinical_assessment", ""),
        ]
    ).lower()

    abnormal_names = " ".join(
        _lab_line(item).lower() for item in lab_results if _is_abnormal(item)
    )

    for well_markers, bad_markers in _CONTRADICTION_PAIRS:
        if any(m in combined for m in well_markers):
            if any(m in abnormal_names or m in combined for m in bad_markers if m not in well_markers):
                issues.append(
                    "Plain-language summary may contradict extracted lab values "
                    f"(e.g. {'/'.join(well_markers[:2])} vs abnormal lipids or glucose)."
                )
                break

    if "within normal" in combined and "triglyceride" in abnormal_names:
        if any(x in abnormal_names for x in ("298", "elevated", "high")):
            issues.append("Report states normal cholesterol/sugar but triglycerides or HDL are abnormal.")

    return issues


def _apply_contradiction_fixes(
    plain: Dict[str, str],
    contradictions: List[str],
    lab_results: List[Dict[str, Any]],
) -> Dict[str, str]:
    fixed = dict(plain)
    abnormal_lines = [_lab_line(r) for r in lab_results if _is_abnormal(r)]
    normal_lines = [_lab_line(r) for r in lab_results if not _is_abnormal(r)][:8]

    going_well = fixed.get("going_well", "")
    if going_well and any(
        phrase in going_well.lower()
        for phrase in ("cholesterol levels are within normal", "blood sugar and cholesterol")
    ):
        lipid_abnormal = [
            ln for ln in abnormal_lines
            if any(k in ln.lower() for k in ("triglyceride", "hdl", "ldl", "cholesterol"))
        ]
        if lipid_abnormal:
            fixed["going_well"] = (
                "Several results were within normal limits, including: "
                + "; ".join(normal_lines[:4])
                + "."
            ) if normal_lines else going_well.replace(
                "blood sugar and cholesterol levels are within normal ranges",
                "some blood sugar markers were normal, though lipid results need attention",
            )

    needs = fixed.get("needs_attention", "")
    if abnormal_lines and (not needs or len(needs) < 40):
        fixed["needs_attention"] = "; ".join(abnormal_lines[:6]) + "."

    return fixed


def _fix_plain_language_contradictions(
    plain: Dict[str, str],
    lab_results: List[Dict[str, Any]],
    report: Dict[str, Any],
) -> Dict[str, str]:
    return _apply_contradiction_fixes(plain, [], lab_results)


def _enrich_member_details(
    member: Dict[str, Any],
    structured: Dict,
    consolidated: Dict,
    lab_results: List[Dict],
) -> Dict[str, str]:
    """Fill patient header fields from programmatic extraction when LLM output is sparse."""
    out = dict(member or {})
    demo = structured.get("patient_demographics") or {}
    if not out.get("patient_name"):
        out["patient_name"] = humanize_report_text(demo.get("name"))
    if not out.get("age_sex"):
        parts = [humanize_report_text(demo.get("age")), humanize_report_text(demo.get("sex"))]
        out["age_sex"] = " / ".join(p for p in parts if p)
    if not out.get("review_date"):
        out["review_date"] = _extract_report_date(structured, consolidated, lab_results)
    return out


def _extract_report_date(structured: Dict, consolidated: Dict, lab_results: List[Dict]) -> str:
    for source in (consolidated, structured):
        for item in as_list(source.get("patient_info")):
            if not isinstance(item, dict):
                continue
            field = str(item.get("field") or "").lower()
            value = humanize_report_text(item.get("value"))
            if value and ("reported" in field or "report date" in field):
                return value
        for item in as_list(source.get("dates_events")):
            if not isinstance(item, dict):
                continue
            event = str(item.get("event") or "").lower()
            if "reported" in event:
                return humanize_report_text(item.get("date"))
    panel_date = _most_common_date(lab_results)
    return panel_date or ""


def _fill_plain_language_gaps(
    plain: Dict[str, str],
    lab_results: List[Dict[str, Any]],
    report: Dict[str, Any],
) -> Dict[str, str]:
    """Populate plain-language slots from lab data when LLM/fallback left them empty."""
    fixed = dict(plain or {})
    normal_lines = [_lab_line(r) for r in lab_results if not _is_abnormal(r) and _lab_line(r)]
    abnormal_lines = [_lab_line(r) for r in lab_results if _is_abnormal(r) and _lab_line(r)]

    if not str(fixed.get("going_well") or "").strip() and normal_lines:
        fixed["going_well"] = (
            "Several results were within normal limits, including: "
            + "; ".join(normal_lines[:5])
            + "."
        )
    if not str(fixed.get("needs_attention") or "").strip() and abnormal_lines:
        fixed["needs_attention"] = "; ".join(abnormal_lines[:6]) + "."
    if not str(fixed.get("most_important") or "").strip():
        exec_sum = as_mapping(report.get("executive_summary"))
        fixed["most_important"] = humanize_report_text(
            exec_sum.get("most_significant_finding") or exec_sum.get("background") or ""
        )
    return fixed


def _collect_lab_results(structured: Dict, consolidated: Dict) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for source in (consolidated, structured):
        for item in as_list(source.get("lab_results")):
            if not isinstance(item, dict):
                continue
            key = (
                str(item.get("test_name", "")).lower(),
                str(item.get("value", "")).lower(),
            )
            if key in seen:
                continue
            seen.add(key)
            results.append(item)
    return filter_lab_results(results)


def _build_evidence_index(
    lab_results: List[Dict],
    structured: Dict,
    consolidated: Dict,
) -> List[Dict[str, Any]]:
    index: List[Dict[str, Any]] = []
    for item in lab_results:
        if not isinstance(item, dict):
            continue
        test = humanize_report_text(item.get("test_name"))
        value = humanize_report_text(item.get("value"))
        if not test or not value:
            continue
        index.append({
            "test_name": test,
            "value": value,
            "unit": humanize_report_text(item.get("unit")),
            "reference_range": humanize_report_text(item.get("reference_range")),
            "flag": humanize_report_text(item.get("flag")),
            "page": item.get("page"),
            "chunk_id": item.get("chunk_id"),
            "evidence_quote": humanize_report_text(item.get("evidence_quote")),
        })
    return index


def _detect_document_type(structured: Dict, consolidated: Dict, lab_results: List) -> str:
    imaging = len(as_list(structured.get("imaging_findings"))) + len(as_list(consolidated.get("imaging_findings")))
    if lab_results and imaging == 0:
        return "laboratory_report"
    if imaging > 0 and lab_results:
        return "mixed_clinical_report"
    if imaging > 0:
        return "imaging_report"
    if lab_results:
        return "laboratory_report"
    return "clinical_report"


def _merge_timeline(
    existing: Any,
    structured: Dict,
    consolidated: Dict,
    lab_results: List[Dict],
) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    seen: Set[str] = set()

    def add(date: str, investigation: str, key_finding: str, page=None, chunk_id=None):
        date = humanize_report_text(date)
        investigation = humanize_report_text(investigation)
        key_finding = humanize_report_text(key_finding)
        if not any((date, investigation, key_finding)):
            return
        key = f"{date}|{investigation}|{key_finding}".lower()
        if key in seen:
            return
        seen.add(key)
        row: Dict[str, str] = {
            "date": date,
            "investigation": investigation,
            "key_finding": key_finding,
        }
        if page is not None:
            row["page"] = str(page)
        if chunk_id:
            row["chunk_id"] = str(chunk_id)
        rows.append(row)

    for item in as_list(existing):
        if isinstance(item, dict):
            add(
                item.get("date"),
                item.get("investigation") or item.get("event"),
                item.get("key_finding") or item.get("significance") or item.get("finding"),
                item.get("page"),
                item.get("chunk_id"),
            )

    for source in (consolidated, structured):
        for item in as_list(source.get("timeline")):
            if isinstance(item, dict):
                add(
                    item.get("date"),
                    item.get("event") or item.get("investigation"),
                    item.get("significance") or item.get("key_finding"),
                    item.get("page"),
                    item.get("chunk_id"),
                )
        for item in as_list(source.get("dates_events")):
            if isinstance(item, dict):
                add(item.get("date"), item.get("event"), "", item.get("page"), item.get("chunk_id"))

        for info in as_list(source.get("patient_info")):
            if not isinstance(info, dict):
                continue
            field = str(info.get("field") or "")
            value = humanize_report_text(info.get("value"))
            if not value or not field:
                continue
            if _DATE_FIELD_RE.search(field) or "date" in field.lower():
                add(value, field, "Documented in report", info.get("page"), info.get("chunk_id"))

    panel_date = _most_common_date(lab_results)
    if panel_date:
        tests_today = [humanize_report_text(r.get("test_name")) for r in lab_results if r.get("test_name")]
        if tests_today:
            add(
                panel_date,
                "Laboratory investigations",
                f"{len(tests_today)} tests performed (e.g. {', '.join(tests_today[:5])})",
            )

    return rows


def _most_common_date(lab_results: List[Dict]) -> str:
    counts: Dict[str, int] = {}
    for item in lab_results:
        d = humanize_report_text(item.get("date"))
        if d:
            counts[d] = counts.get(d, 0) + 1
    if not counts:
        return ""
    return max(counts, key=counts.get)


def _lab_category(test_name: str) -> str:
    lowered = test_name.lower()
    for keywords, category in _LAB_CATEGORY_RULES:
        if any(kw in lowered for kw in keywords):
            return category
    return "Other Laboratory Results"


def _lab_line(item: Dict[str, Any]) -> str:
    name = humanize_report_text(item.get("test_name") or item.get("test"))
    value = humanize_report_text(item.get("value"))
    unit = humanize_report_text(item.get("unit"))
    ref = humanize_report_text(item.get("reference_range"))
    flag = humanize_report_text(item.get("flag") or item.get("significance"))
    if not name:
        return ""
    parts = [name]
    if value:
        val = value + (f" {unit}" if unit else "")
        parts.append(val)
    if ref:
        parts.append(f"(ref: {ref})")
    if flag and not is_placeholder(flag):
        parts.append(f"— {flag}")
    return " ".join(parts)


def _is_abnormal(item: Dict[str, Any]) -> bool:
    return is_abnormal_lab_result(item)


def _merge_detailed_findings(
    existing: Any,
    structured: Dict,
    consolidated: Dict,
    lab_results: List[Dict],
) -> List[Dict[str, Any]]:
    findings: List[Dict[str, Any]] = []
    seen_titles: Set[str] = set()

    def add_finding(title: str, content: str, page=None, chunk_id=None, evidence_quote=None):
        title = humanize_report_text(title)
        content = humanize_report_text(content)
        if not title and not content:
            return
        if not title:
            title = "Finding"
        key = title.lower()
        if key in seen_titles:
            return
        seen_titles.add(key)
        row: Dict[str, Any] = {"title": title, "content": content}
        if page is not None:
            row["page"] = page
        if chunk_id:
            row["chunk_id"] = chunk_id
        if evidence_quote:
            row["evidence_quote"] = evidence_quote
        findings.append(row)

    for item in as_list(existing):
        if isinstance(item, dict):
            add_finding(
                item.get("title") or item.get("category"),
                item.get("content") or item.get("finding") or item.get("description"),
                item.get("page"),
                item.get("chunk_id"),
                item.get("evidence_quote"),
            )

    for source in (consolidated, structured):
        for item in as_list(source.get("clinical_findings")):
            if isinstance(item, dict):
                add_finding(
                    item.get("finding") or item.get("body_system") or "Clinical Finding",
                    item.get("significance") or item.get("finding") or "",
                    item.get("page"),
                    item.get("chunk_id"),
                    item.get("evidence_quote"),
                )
        for item in as_list(source.get("abnormal_results")):
            if isinstance(item, dict):
                add_finding(
                    item.get("test") or "Abnormal Result",
                    f"{item.get('value', '')} — {item.get('significance', '')}".strip(" —"),
                    item.get("page"),
                    item.get("chunk_id"),
                    item.get("evidence_quote"),
                )

    if lab_results:
        grouped: Dict[str, List[str]] = {}
        trace: Dict[str, Dict] = {}
        for item in lab_results:
            name = humanize_report_text(item.get("test_name"))
            if not name:
                continue
            cat = _lab_category(name)
            line = _lab_line(item)
            if not line:
                continue
            grouped.setdefault(cat, []).append(line)
            if cat not in trace:
                trace[cat] = {
                    "page": item.get("page"),
                    "chunk_id": item.get("chunk_id"),
                    "evidence_quote": item.get("evidence_quote"),
                }

        abnormal_cats = []
        normal_cats = []
        for cat, lines in grouped.items():
            has_abnormal = any(
                _is_abnormal(next(
                    (r for r in lab_results if _lab_category(humanize_report_text(r.get("test_name") or "")) == cat),
                    {},
                ))
                for _ in [1]
            )
            has_abnormal = any(
                _is_abnormal(r)
                for r in lab_results
                if _lab_category(humanize_report_text(r.get("test_name") or "")) == cat
            )
            (abnormal_cats if has_abnormal else normal_cats).append((cat, lines))

        for cat, lines in abnormal_cats + normal_cats:
            meta = trace.get(cat, {})
            add_finding(
                cat,
                "; ".join(lines),
                meta.get("page"),
                meta.get("chunk_id"),
                meta.get("evidence_quote"),
            )

    return findings


def _extract_rec_text(item: Any) -> str:
    if isinstance(item, str):
        return format_recommendation(item)
    if isinstance(item, dict):
        return format_recommendation(item)
    return humanize_report_text(item)


def _merge_recommendations(existing: Any, structured: Dict, consolidated: Dict) -> List[str]:
    recs: List[str] = []
    seen: Set[str] = set()

    def add(text: str):
        text = _extract_rec_text(text)
        if not text:
            return
        key = text.lower()
        if key in seen:
            return
        seen.add(key)
        recs.append(text)

    for item in as_list(existing):
        add(item)

    for source in (consolidated, structured):
        for item in as_list(source.get("recommendations")):
            add(item)
        for item in as_list(source.get("clinical_findings")):
            if isinstance(item, dict):
                sig = humanize_report_text(item.get("significance") or item.get("interpretation"))
                if sig and any(w in sig.lower() for w in ("advised", "recommend", "suggest", "follow", "correlate", "repeat", "culture")):
                    add(sig)
        for item in as_list(source.get("lab_results")):
            if isinstance(item, dict):
                quote = humanize_report_text(item.get("evidence_quote") or "")
                if quote and any(w in quote.lower() for w in ("advised", "recommend", "suggest", "follow-up", "correlate", "culture", "repeat")):
                    add(quote)

    return recs


def _merge_glossary(
    existing: Any,
    lab_results: List[Dict],
    structured: Dict,
    consolidated: Dict,
) -> List[Dict[str, str]]:
    entries: List[Dict[str, str]] = []
    seen: Set[str] = set()

    def add(term: str, definition: str):
        term = humanize_report_text(term)
        definition = humanize_report_text(definition)
        if not term or not definition or is_placeholder(term) or is_placeholder(definition):
            return
        if term.lower() == definition.lower():
            return
        key = term.lower()
        if key in seen:
            return
        seen.add(key)
        entries.append({"term": term, "definition": definition})

    for item in as_list(existing):
        if isinstance(item, dict):
            add(item.get("term"), item.get("definition"))

    searchable = " ".join(
        humanize_report_text(r.get("test_name") or "")
        for r in lab_results
    ).lower()

    for source in (consolidated, structured):
        for item in as_list(source.get("abnormal_results")):
            if isinstance(item, dict):
                test = humanize_report_text(item.get("test"))
                searchable += " " + test.lower()

    for keyword, (term, definition) in _GLOSSARY_KNOWLEDGE.items():
        if keyword in searchable:
            add(term, definition)

    return entries


def _merge_questions(
    existing: Any,
    lab_results: List[Dict],
    structured: Dict,
    consolidated: Dict,
    report: Dict,
) -> List[str]:
    questions: List[str] = []
    seen: Set[str] = set()

    def add(q: str):
        text = format_doctor_question(q)
        if not text:
            return
        key = text.lower()
        if key in seen:
            return
        seen.add(key)
        questions.append(text)

    for item in as_list(existing):
        add(item)

    abnormal = [r for r in lab_results if _is_abnormal(r)]
    abnormal_names = " ".join(humanize_report_text(r.get("test_name") or "").lower() for r in abnormal)

    if "triglyceride" in abnormal_names:
        val = next((humanize_report_text(r.get("value")) for r in abnormal if "triglyceride" in str(r.get("test_name", "")).lower()), "")
        add(f"Could the elevated triglycerides ({val}) indicate metabolic syndrome or require treatment?")
    if "hdl" in abnormal_names:
        add("How can HDL cholesterol be improved, and should lipid testing be repeated?")
    if "vitamin d" in abnormal_names:
        add("Is Vitamin D supplementation required, and at what dosage?")
    if any(k in abnormal_names for k in ("pus", "bacteria", "epithelial")):
        add("Do the urine findings require a urine culture and sensitivity test?")
    if "hba1c" in abnormal_names or "glucose" in abnormal_names:
        add("Should plasma glucose be correlated with any urine glucose findings?")
    if "bilirubin" in abnormal_names or "sgpt" in abnormal_names or "sgot" in abnormal_names:
        add("Should liver function tests be repeated if bilirubin or liver enzymes were elevated?")
    if "protein" in abnormal_names and "creatinine" in abnormal_names:
        add("Is a protein/creatinine ratio test needed given the protein findings?")
    if any(k in abnormal_names for k in ("hemoglobin", "hb ", "mch", "mchc", "pcv", "hematocrit")):
        add("What is the likely cause of the abnormal red blood cell indices and what further testing is advised?")
    if "tsh" in abnormal_names or "thyroxine" in abnormal_names or "t3" in abnormal_names:
        add("Should thyroid function be rechecked given the current results?")

    for rec in as_list(report.get("recommendations"))[:3]:
        if isinstance(rec, str) and "culture" in rec.lower():
            add("When should the urine culture results be reviewed and acted upon?")

    return questions[:8]


def _build_key_events(
    lab_results: List[Dict],
    structured: Dict,
    consolidated: Dict,
    existing: Any,
) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    def add(event: Dict):
        key = str(event.get("event") or event.get("finding") or "").lower()
        if not key or key in seen:
            return
        seen.add(key)
        events.append(event)

    for item in as_list(existing):
        if isinstance(item, dict):
            add(item)

    for item in lab_results:
        name = humanize_report_text(item.get("test_name"))
        if not name:
            continue
        line = _lab_line(item)
        add({
            "date": humanize_report_text(item.get("date")),
            "event": name,
            "significance": line,
            "page": item.get("page"),
            "chunk_id": item.get("chunk_id"),
        })

    return events


def _build_risk_indicators(
    lab_results: List[Dict],
    structured: Dict,
    consolidated: Dict,
    existing: Any,
) -> List[Dict[str, Any]]:
    risks: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    for item in as_list(existing):
        if isinstance(item, dict):
            risk = humanize_report_text(item.get("risk"))
            if risk and risk.lower() not in seen:
                seen.add(risk.lower())
                risks.append(item)

    for item in lab_results:
        if not _is_abnormal(item):
            continue
        name = humanize_report_text(item.get("test_name"))
        line = _lab_line(item)
        if name and line.lower() not in seen:
            seen.add(line.lower())
            risks.append({
                "risk": line,
                "severity": "Abnormal laboratory result",
                "page": item.get("page"),
                "chunk_id": item.get("chunk_id"),
            })

    for source in (consolidated, structured):
        for item in as_list(source.get("risk_indicators")):
            if isinstance(item, dict):
                risk = humanize_report_text(item.get("risk"))
                if risk and risk.lower() not in seen:
                    seen.add(risk.lower())
                    risks.append(item)

    return risks


def _build_evidence_summary(trace_index: List[Dict], existing: Any) -> List[Dict[str, Any]]:
    summary: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    for item in as_list(existing):
        if isinstance(item, dict):
            claim = humanize_report_text(item.get("claim"))
            if claim and claim.lower() not in seen:
                seen.add(claim.lower())
                summary.append(item)

    for item in trace_index[:40]:
        test = item.get("test_name")
        value = item.get("value")
        unit = item.get("unit") or ""
        ref = item.get("reference_range") or ""
        if not test:
            continue
        claim = f"{test}: {value} {unit}".strip()
        if ref:
            claim += f" (ref: {ref})"
        if claim.lower() in seen:
            continue
        seen.add(claim.lower())
        summary.append({
            "claim": claim,
            "quote": item.get("evidence_quote") or "",
            "page": item.get("page"),
            "chunk_id": item.get("chunk_id"),
        })

    return summary
