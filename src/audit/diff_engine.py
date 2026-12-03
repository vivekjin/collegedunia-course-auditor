"""Stage 7 three-source diff engine comparing CSV, CollegeDunia, and Official Website findings."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from src.ai.course_matcher import match_college_courses, normalize_course_signature
from src.ai.llm_provider import LLMProvider, estimate_cost_usd
from src.audit.state_store import StateStore
from src.scrapers.official_site import (
    analyze_programme_label,
    classify_fee_table_entry,
    split_degree_and_specialization,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

DiffClassification = Literal[
    "confirmed_match",
    "equivalent_different_naming",
    "possible_addition",
    "possible_deletion",
    "different_specialization",
    "different_degree_level",
    "conflicting_information",
    "manual_review",
]

ALL_DIFF_CLASSIFICATIONS: tuple[DiffClassification, ...] = (
    "confirmed_match",
    "equivalent_different_naming",
    "possible_addition",
    "possible_deletion",
    "different_specialization",
    "different_degree_level",
    "conflicting_information",
    "manual_review",
)


@dataclass(frozen=True)
class SourceCoverageAssessment:
    """Evaluates whether official website + CollegeDunia evidence justifies deletion checks."""

    official_site_status: str
    collegedunia_status: str
    official_course_count: int
    collegedunia_course_count: int
    has_scanned_or_failed_pdf: bool
    adequate_for_deletion: bool
    coverage_notes: str
    hit_page_limit: bool = False
    hit_pdf_limit: bool = False
    eligible_pages_discovered: int = 0
    eligible_pages_visited: int = 0
    relevant_pages_remaining: int = 0
    department_pages_visited: int = 0
    programme_pages_visited: int = 0
    inaccessible_relevant_pages: int = 0
    crawl_completion_reason: str = "not_recorded"


@dataclass(frozen=True)
class EvidenceLogRecord:
    """Single source-provenance record exported to the Evidence_Log Excel sheet."""

    college_id: int
    college_name: str
    source_type: str
    source_url: str
    retrieved_at: str
    extraction_status: str
    pdf_page_number: int | None
    evidence_snippet: str
    item_reference: str


@dataclass(frozen=True)
class CourseAdditionRow:
    """Row exported to Course_Additions.xlsx for courses present externally but absent from CSV."""

    college_id: int
    college_name: str
    course_name: str
    degree_name: str | None
    specialization: str | None
    degree_level: str | None
    study_mode: str
    duration: str | None
    year_wise_fees: str | None
    billing_period: str
    academic_year: str | None
    source_url: str
    evidence_snippet: str
    pdf_page_number: int | None
    confidence: str
    review_status: str
    reason_for_addition: str
    normalized_course_name: str | None = None
    normalization_note: str | None = None
    missing_fields_flags: str = ""


@dataclass(frozen=True)
class CourseDeletionRow:
    """Row exported to Course_Deletions.xlsx when complete coverage supports possible deletion."""

    college_id: int
    college_name: str
    csv_course_id: int | None
    csv_course_name: str
    degree_name: str | None
    specialization: str | None
    source_checks_performed: str
    official_website_verification_status: str
    collegedunia_verification_status: str
    evidence_and_source_urls: str
    reason_for_possible_deletion: str
    confidence: str
    review_status: str


@dataclass(frozen=True)
class ManualReviewRow:
    """Row exported to Manual_Review sheet for uncertain, conflicting, or partial-evidence items."""

    college_id: int
    college_name: str
    classification: DiffClassification
    csv_course_id: int | None
    csv_course_name: str | None
    collegedunia_course_name: str | None
    official_course_name: str | None
    degree_name: str | None
    specialization: str | None
    study_mode: str | None
    billing_period: str
    official_website_status: str
    collegedunia_status: str
    source_urls: str
    evidence_snippet: str
    pdf_page_number: int | None
    confidence: str
    reason: str
    deterministic_classification: str | None = None
    ai_match_classification: str | None = None
    ai_match_status: str | None = None
    ai_match_rationale: str | None = None
    ai_match_evidence_url: str | None = None


@dataclass(frozen=True)
class CollegeDiffSummary:
    """Per-college summary counts across all 8 diff classifications."""

    college_id: int
    college_name: str
    csv_course_count: int
    collegedunia_course_count: int
    official_course_count: int
    official_site_status: str
    collegedunia_status: str
    adequate_coverage_for_deletion: bool
    counts: dict[str, int]
    crawl_completion_reason: str = "not_recorded"
    hit_page_limit: bool = False
    hit_pdf_limit: bool = False
    eligible_pages_visited: int = 0
    eligible_pages_discovered: int = 0
    relevant_pages_remaining: int = 0
    department_pages_visited: int = 0
    programme_pages_visited: int = 0


@dataclass(frozen=True)
class FeeEntryRow:
    """Classified fee-table entry exported to Fee_Entries preserving period, year, and provenance."""

    college_id: int
    college_name: str
    entry_text: str
    entry_classification: str
    linked_degree: str | None
    specialization: str | None
    amount_text: str
    amount_inr: float | None
    currency: str | None
    billing_period: str
    academic_year: str | None
    fee_category: str
    needs_manual_review: bool
    review_status: str
    review_reason: str | None
    source_url: str
    pdf_page_number: int | None
    retrieved_at: str
    table_section_heading: str | None = None
    parent_program_heading: str | None = None


@dataclass(frozen=True)
class AIUsageRow:
    """Per-college Stage 6 AI execution, cache, token, cost, error, and budget report row."""

    college_id: int
    college_name: str
    api_calls: int
    cache_hits: int
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float | None
    errors_and_retries: str
    budget_remaining: int
    model_name: str = ""
    prompt_version: str = ""
    stage_status: str = ""
    updated_at: str = ""
    retries_count: int = 0
    failed_calls: int = 0
    last_run_api_calls: int = 0
    last_run_cache_hits: int = 0
    last_run_retries_count: int = 0
    last_run_failed_calls: int = 0
    last_run_input_tokens: int = 0
    last_run_output_tokens: int = 0
    last_run_estimated_cost_usd: float | None = 0.0
    ledger_scope: str = ""
    ledger_live_calls: int = 0
    ledger_max_calls: int = 20


@dataclass(frozen=True)
class AuditDiffBundle:
    """Complete Stage 7 / Stage 8 output ready for Excel export across one or more colleges."""

    additions: tuple[CourseAdditionRow, ...]
    deletions: tuple[CourseDeletionRow, ...]
    manual_reviews: tuple[ManualReviewRow, ...]
    evidence_logs: tuple[EvidenceLogRecord, ...]
    college_summaries: tuple[CollegeDiffSummary, ...]
    matched_count: int
    equivalent_count: int
    fee_entries: tuple[FeeEntryRow, ...] = field(default_factory=tuple)
    ai_usage_rows: tuple[AIUsageRow, ...] = field(default_factory=tuple)
    cd_unverified_candidates: tuple[CourseAdditionRow, ...] = field(default_factory=tuple)


def _is_combined_multi_subject_label(course_name: str) -> bool:
    """Detect bundled CollegeDunia showcase labels (e.g. 'BA History, Economics, Tamil and English')."""
    text = re.sub(r"\s+", " ", course_name or "").strip()
    if not text:
        return False
    deg_m = re.match(r"^(?:B\.?\s*A|M\.?\s*A|B\.?\s*Sc|M\.?\s*Sc|B\.?\s*Com|M\.?\s*Com|BBA|MBA)\b\.?\s*(.*)$", text, re.I)
    tail = deg_m.group(1).strip() if deg_m else text
    if "," in tail and re.search(r"\b(?:and|&)\b", tail, re.I):
        parts = [p.strip() for p in re.split(r",|\band\b|&", tail, flags=re.I) if p.strip()]
        if len(parts) >= 3:
            return True
    if re.search(r"\bgeneral\s+(?:and|&)\s+\w+", tail, re.I):
        return True
    return False


def _split_csv_degree_spec(course_name: str, level: str | None) -> tuple[str | None, str | None]:
    """Extract readable degree name & specialization from a CSV or CollegeDunia course string."""
    deg_m = re.search(r"\[([^\]]+)\]", course_name)
    deg = deg_m.group(1).strip() if deg_m else None
    spec_m = re.findall(r"\(([^)]+)\)", course_name)
    spec = spec_m[-1].strip() if spec_m else None
    if deg is None:
        _canon, deg_tok, _lvl, spec_tok = normalize_course_signature(course_name, explicit_level=level)
        deg = deg_tok.upper() if deg_tok else None
        spec = spec or (spec_tok if spec_tok else None)
    return deg, spec


def assess_source_coverage(
    *,
    official_site_status: str | None,
    collegedunia_status: str | None,
    official_courses: list[dict[str, Any]],
    collegedunia_courses: list[dict[str, Any]],
    official_pdfs: list[dict[str, Any]],
    coverage_metadata: dict[str, Any] | None = None,
) -> SourceCoverageAssessment:
    """Determine whether external evidence is complete enough to propose `possible_deletion`.

    Critical safety rule: incomplete crawls, hit page/PDF limits, remaining unvisited
    relevant pages, inaccessible sites, scanned PDFs needing OCR, or empty catalogs
    must NEVER allow automatic `possible_deletion`.
    """
    off_status = official_site_status or "not_run"
    cd_status = collegedunia_status or "not_run"

    bad_pdfs = [
        p
        for p in official_pdfs
        if p.get("is_scanned_ocr_required")
        or p.get("extraction_status") in ("invalid_or_corrupt_pdf", "encrypted_pdf")
        or str(p.get("extraction_status", "")).startswith("fetch_")
    ]

    meta = coverage_metadata or {}
    hit_page_limit = bool(meta.get("hit_page_limit", False))
    hit_pdf_limit = bool(meta.get("hit_pdf_limit", False))
    eligible_discovered = int(meta.get("eligible_pages_discovered", 0) or 0)
    eligible_visited = int(meta.get("eligible_pages_visited", 0) or 0)
    remaining = int(meta.get("relevant_pages_remaining", 0) or 0)
    dept_visited = int(meta.get("department_pages_visited", 0) or 0)
    prog_visited = int(meta.get("programme_pages_visited", 0) or 0)
    inaccessible_pages = int(meta.get("inaccessible_relevant_pages", 0) or 0)
    completion_reason = str(meta.get("crawl_completion_reason") or ("not_recorded" if not meta else "unknown"))

    reasons: list[str] = []
    if off_status != "crawl_ok":
        reasons.append(f"official_site_status={off_status!r} (requires 'crawl_ok')")
    if not official_courses:
        reasons.append("0 official courses extracted")
    if bad_pdfs:
        reasons.append(f"{len(bad_pdfs)} official PDF(s) scanned/OCR-required or unreadable")
    if hit_page_limit:
        reasons.append(f"crawl hit max_pages limit ({eligible_visited}/{eligible_discovered} visited)")
    if hit_pdf_limit:
        reasons.append("crawl hit max_pdfs limit")
    if remaining > 0:
        reasons.append(f"{remaining} relevant page(s) unvisited/remaining")
    if inaccessible_pages > 0:
        reasons.append(f"{inaccessible_pages} relevant page(s) inaccessible")
    if cd_status not in ("scrape_ok", "scrape_partial"):
        reasons.append(f"collegedunia_status={cd_status!r}")

    adequate = (
        off_status == "crawl_ok"
        and len(official_courses) > 0
        and len(bad_pdfs) == 0
        and not hit_page_limit
        and not hit_pdf_limit
        and remaining == 0
        and inaccessible_pages == 0
        and cd_status == "scrape_ok"
    )
    notes = (
        "Complete official HTML/PDF + CollegeDunia coverage verified (eligible queue exhausted)."
        if adequate
        else "Insufficient coverage for deletion: " + "; ".join(reasons)
    )
    return SourceCoverageAssessment(
        official_site_status=off_status,
        collegedunia_status=cd_status,
        official_course_count=len(official_courses),
        collegedunia_course_count=len(collegedunia_courses),
        has_scanned_or_failed_pdf=bool(bad_pdfs),
        adequate_for_deletion=adequate,
        coverage_notes=notes,
        hit_page_limit=hit_page_limit,
        hit_pdf_limit=hit_pdf_limit,
        eligible_pages_discovered=eligible_discovered,
        eligible_pages_visited=eligible_visited,
        relevant_pages_remaining=remaining,
        department_pages_visited=dept_visited,
        programme_pages_visited=prog_visited,
        inaccessible_relevant_pages=inaccessible_pages,
        crawl_completion_reason=completion_reason,
    )


def _build_missing_field_flags(
    *,
    study_mode: str | None,
    fee_summary: str | None,
    billing_period: str,
    academic_year: str | None,
    evidence_snippet: str | None,
) -> str:
    """Build explicit machine-readable missing/uncertain metadata flags for Course_Additions."""
    flags: list[str] = []
    if not study_mode or study_mode.strip().lower() == "unknown":
        flags.append("study_mode_unknown")
    if not fee_summary:
        flags.append("fees_missing")
    elif "unknown" in (billing_period or "").lower():
        flags.append("billing_period_unknown")
    if not academic_year:
        flags.append("academic_year_unknown")
    if not evidence_snippet or not evidence_snippet.strip():
        flags.append("evidence_missing")
    return "; ".join(flags) if flags else "none"


def _merge_official_metadata(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge duplicate/multi-mode metadata for the same official course name without losing evidence."""
    if len(entries) == 1:
        merged = dict(entries[0])
        merged["source_urls"] = [str(merged["source_url"])] if merged.get("source_url") else []
        return merged

    base = dict(entries[0])
    seen_urls: list[str] = []
    seen_snippets: list[str] = []
    merged_fees: list[dict[str, Any]] = []
    seen_fee_sig: set[tuple[Any, ...]] = set()
    modes: list[str] = []

    for ent in entries:
        u = str(ent.get("source_url") or "").strip()
        if u and u not in seen_urls:
            seen_urls.append(u)
        sn = str(ent.get("evidence_snippet") or "").strip()
        if sn and sn not in seen_snippets:
            seen_snippets.append(sn)
        md = str(ent.get("study_mode") or "").strip()
        if md and md != "Unknown" and md not in modes:
            modes.append(md)
        if not base.get("duration_text") and ent.get("duration_text"):
            base["duration_text"] = ent.get("duration_text")
        if not base.get("academic_year") and ent.get("academic_year"):
            base["academic_year"] = ent.get("academic_year")
        if base.get("pdf_page_number") is None and ent.get("pdf_page_number") is not None:
            base["pdf_page_number"] = ent.get("pdf_page_number")
        if not base.get("normalized_course_name") and ent.get("normalized_course_name"):
            base["normalized_course_name"] = ent.get("normalized_course_name")
        if not base.get("normalization_note") and ent.get("normalization_note"):
            base["normalization_note"] = ent.get("normalization_note")
        for f in ent.get("fees", []) or []:
            fsig = (
                f.get("amount_inr") or f.get("amount_text"),
                f.get("billing_period"),
                f.get("fee_category"),
                f.get("academic_year"),
            )
            if fsig not in seen_fee_sig:
                seen_fee_sig.add(fsig)
                merged_fees.append(f)

    base["source_urls"] = seen_urls
    base["source_url"] = "; ".join(seen_urls)
    base["evidence_snippet"] = " | ".join(seen_snippets) if seen_snippets else base.get("evidence_snippet")
    base["fees"] = merged_fees
    base["needs_manual_review"] = any(bool(e.get("needs_manual_review")) for e in entries)
    if len(modes) == 1:
        base["study_mode"] = modes[0]
    elif len(modes) > 1:
        base["study_mode"] = " / ".join(modes)
    confs = [str(e.get("confidence") or "medium") for e in entries]
    base["confidence"] = "low" if "low" in confs else ("high" if all(c == "high" for c in confs) else "medium")
    return base


def _format_fee_summary(fees: list[dict[str, Any]]) -> tuple[str | None, str, str | None, bool]:
    """Format year-wise fee context without guessing billing period or amounts."""
    if not fees:
        return None, "unknown", None, True

    parts: list[str] = []
    periods: set[str] = set()
    years: set[str] = set()
    any_review = False

    for f in fees:
        amt = f.get("amount_inr") or f.get("amount_text")
        period = str(f.get("billing_period") or "unknown")
        cat = str(f.get("fee_category") or "unknown")
        yr = f.get("academic_year") or f.get("year_or_period_label")
        if amt is not None:
            label = f"{yr}: " if yr else ""
            parts.append(f"{label}INR {amt} ({period}, {cat})")
        periods.add(period)
        if yr:
            years.add(str(yr))
        if f.get("needs_manual_review") or period == "unknown":
            any_review = True

    period_str = ", ".join(sorted(periods)) if periods else "unknown"
    year_str = ", ".join(sorted(years)) if years else None
    summary_str = "; ".join(parts) if parts else None
    return summary_str, period_str, year_str, any_review


def build_college_diff(
    *,
    college_id: int,
    college_name: str,
    csv_records: list[dict[str, Any]],
    collegedunia_courses: list[dict[str, Any]],
    collegedunia_cutoffs: list[dict[str, Any]],
    official_courses: list[dict[str, Any]],
    official_fees: list[dict[str, Any]],
    official_pdfs: list[dict[str, Any]],
    ai_extracted_courses: list[dict[str, Any]],
    official_site_status: str | None,
    collegedunia_status: str | None,
    collegedunia_url: str | None,
    official_website_url: str | None,
    coverage_metadata: dict[str, Any] | None = None,
    provider: LLMProvider | None = None,
    persisted_ai_matches: list[dict[str, Any]] | None = None,
) -> AuditDiffBundle:
    """Run three-source diffing for a single college with strict evidence & coverage guards."""
    # Classify fee entries first and filter non-course fee/admin entries out of course matching
    combined_official: list[dict[str, Any]] = []
    seen_off_keys: set[tuple[str, str]] = set()
    fee_entries: list[FeeEntryRow] = []
    seen_fee_keys: set[tuple[Any, ...]] = set()
    manual_reviews: list[ManualReviewRow] = []
    seen_unclassified_keys: set[tuple[str, str]] = set()
    official_fee_labels: set[str] = {
        str(f.get("course_or_program") or "").strip().lower() for f in official_fees if f.get("course_or_program")
    }
    specialized_fee_degrees: set[str] = set()

    for f in official_fees:
        entry_txt = str(f.get("course_or_program") or "").strip()
        stored_cls = str(f.get("entry_classification") or "").strip()
        cls_txt_res, detected_deg, cls_reason = classify_fee_table_entry(
            entry_txt,
            context_text=str(f.get("page_title") or ""),
            in_fee_context=True,
        )
        entry_cls = stored_cls if stored_cls and stored_cls != "unclassified" else cls_txt_res
        linked_deg = f.get("linked_degree") if f.get("linked_degree") is not None else detected_deg
        period = str(f.get("billing_period") or "unknown")
        needs_rev = bool(f.get("needs_manual_review")) or entry_cls == "unclassified"
        rev_reason = f.get("review_reason") or (cls_reason if entry_cls == "unclassified" else None)
        src_u = str(f.get("source_url") or official_website_url or "")
        pdf_pg = f.get("pdf_page_number")
        sec_hdr = f.get("table_section_heading")
        par_prog = f.get("parent_program_heading")
        fee_key = (entry_txt.lower(), str(f.get("amount_text") or ""), period, src_u, pdf_pg, sec_hdr or "", par_prog or "")
        if fee_key not in seen_fee_keys:
            seen_fee_keys.add(fee_key)
            _fe_deg, fe_parsed_spec, _ = split_degree_and_specialization(entry_txt)
            if linked_deg and (
                f.get("specialization")
                or fe_parsed_spec
                or entry_cls == "fee_subject_row"
            ):
                specialized_fee_degrees.add(linked_deg)
            fee_entries.append(
                FeeEntryRow(
                    college_id=college_id,
                    college_name=college_name,
                    entry_text=entry_txt,
                    entry_classification=entry_cls,
                    linked_degree=linked_deg,
                    specialization=f.get("specialization"),
                    amount_text=str(f.get("amount_text") or ""),
                    amount_inr=f.get("amount_inr"),
                    currency=f.get("currency"),
                    billing_period=period,
                    academic_year=f.get("academic_year"),
                    fee_category=str(f.get("fee_category") or "unknown"),
                    needs_manual_review=needs_rev,
                    review_status="Manual Review Required" if needs_rev else "Categorized",
                    review_reason=rev_reason,
                    source_url=src_u,
                    pdf_page_number=pdf_pg,
                    retrieved_at=str(f.get("retrieved_at") or ""),
                    table_section_heading=sec_hdr,
                    parent_program_heading=par_prog,
                )
            )
        if entry_cls == "unclassified":
            ukey = (entry_txt.lower(), src_u)
            if ukey not in seen_unclassified_keys:
                seen_unclassified_keys.add(ukey)
                ctx_bits = [
                    f"pg {pdf_pg}" if pdf_pg else "",
                    f"section={sec_hdr}" if sec_hdr else "",
                    f"parent={par_prog}" if par_prog else "",
                ]
                ctx_tag = " | ".join(b for b in ctx_bits if b)
                snip = f"{entry_txt} | {f.get('amount_text') or ''}" + (f" [{ctx_tag}]" if ctx_tag else "")
                manual_reviews.append(
                    ManualReviewRow(
                        college_id=college_id,
                        college_name=college_name,
                        classification="manual_review",
                        csv_course_id=None,
                        csv_course_name=None,
                        collegedunia_course_name=None,
                        official_course_name=entry_txt,
                        degree_name=linked_deg,
                        specialization=f.get("specialization"),
                        study_mode="Unknown",
                        billing_period=period,
                        official_website_status=str(official_site_status or "not_checked"),
                        collegedunia_status=str(collegedunia_status or "not_checked"),
                        source_urls=src_u,
                        evidence_snippet=snip.strip(" |"),
                        pdf_page_number=pdf_pg,
                        confidence="low",
                        reason=rev_reason or "Unclassified fee-table entry routed to manual review.",
                    )
                )

    for ai_c in ai_extracted_courses:
        cname = str(ai_c["course_name"])
        src_u = str(ai_c.get("source_url") or "")
        key = (cname.strip().lower(), src_u)
        if key in seen_off_keys:
            continue
        seen_off_keys.add(key)
        entry_cls, linked_deg, cls_reason = classify_fee_table_entry(
            cname,
            context_text=str(ai_c.get("evidence_snippet") or ""),
            in_fee_context=("fee" in src_u.lower()),
        )
        if entry_cls != "actual_course":
            if entry_cls == "unclassified":
                ukey = (cname.strip().lower(), src_u)
                if ukey not in seen_unclassified_keys:
                    seen_unclassified_keys.add(ukey)
                    manual_reviews.append(
                        ManualReviewRow(
                            college_id=college_id,
                            college_name=college_name,
                            classification="manual_review",
                            csv_course_id=None,
                            csv_course_name=None,
                            collegedunia_course_name=None,
                            official_course_name=cname,
                            degree_name=linked_deg,
                            specialization=ai_c.get("specialization"),
                            study_mode=ai_c.get("study_mode") or "Unknown",
                            billing_period="unknown",
                            official_website_status=str(official_site_status or "not_checked"),
                            collegedunia_status=str(collegedunia_status or "not_checked"),
                            source_urls=src_u,
                            evidence_snippet=str(ai_c.get("evidence_snippet") or cname),
                            pdf_page_number=ai_c.get("pdf_page_number"),
                            confidence="low",
                            reason=cls_reason or "Excluded non-course/unclassified entry.",
                        )
                    )
            elif cname.strip().lower() not in official_fee_labels:
                official_fee_labels.add(cname.strip().lower())
                fee_entries.append(
                    FeeEntryRow(
                        college_id=college_id,
                        college_name=college_name,
                        entry_text=cname,
                        entry_classification=entry_cls,
                        linked_degree=linked_deg,
                        specialization=ai_c.get("specialization"),
                        amount_text="Not specified on header row",
                        amount_inr=None,
                        currency=None,
                        billing_period="unknown",
                        academic_year=ai_c.get("academic_year"),
                        fee_category="unknown",
                        needs_manual_review=False,
                        review_status="Categorized (Header/Cohort)",
                        review_reason=cls_reason,
                        source_url=src_u,
                        pdf_page_number=ai_c.get("pdf_page_number"),
                        retrieved_at=str(ai_c.get("retrieved_at") or ""),
                    )
                )
            continue
        fees_raw = ai_c.get("year_wise_fees_json")
        fees_list = json.loads(fees_raw) if isinstance(fees_raw, str) else list(ai_c.get("year_wise_fees", []))
        combined_official.append(
            {
                "course_name": cname,
                "degree_name": ai_c.get("degree_name"),
                "specialization": ai_c.get("specialization"),
                "degree_level": ai_c.get("degree_level"),
                "study_mode": ai_c.get("study_mode") or "Unknown",
                "duration_text": f"{ai_c['duration_years']} Years" if ai_c.get("duration_years") else None,
                "academic_year": ai_c.get("academic_year"),
                "source_url": src_u,
                "pdf_page_number": ai_c.get("pdf_page_number"),
                "evidence_snippet": ai_c.get("evidence_snippet") or cname,
                "confidence": ai_c.get("confidence") or "medium",
                "needs_manual_review": bool(ai_c.get("needs_manual_review")),
                "review_reason": ai_c.get("review_reason"),
                "retrieved_at": ai_c.get("retrieved_at") or "",
                "fees": fees_list,
                "origin": "ai_extracted",
            }
        )

    for off_c in official_courses:
        cname = str(off_c["course_name"])
        src_u = str(off_c.get("source_url", ""))
        key = (cname.strip().lower(), src_u)
        if key in seen_off_keys:
            continue
        seen_off_keys.add(key)
        entry_cls, linked_deg, cls_reason = classify_fee_table_entry(
            cname,
            context_text=str(off_c.get("page_title") or ""),
            in_fee_context=("fee" in src_u.lower() or off_c.get("evidence_type") == "official_pdf"),
        )
        if entry_cls != "actual_course":
            if entry_cls == "unclassified":
                ukey = (cname.strip().lower(), src_u)
                if ukey not in seen_unclassified_keys:
                    seen_unclassified_keys.add(ukey)
                    manual_reviews.append(
                        ManualReviewRow(
                            college_id=college_id,
                            college_name=college_name,
                            classification="manual_review",
                            csv_course_id=None,
                            csv_course_name=None,
                            collegedunia_course_name=None,
                            official_course_name=cname,
                            degree_name=linked_deg,
                            specialization=off_c.get("specialization"),
                            study_mode=off_c.get("study_mode") or "Unknown",
                            billing_period="unknown",
                            official_website_status=str(official_site_status or "not_checked"),
                            collegedunia_status=str(collegedunia_status or "not_checked"),
                            source_urls=src_u,
                            evidence_snippet=cname,
                            pdf_page_number=off_c.get("pdf_page_number"),
                            confidence="low",
                            reason=cls_reason or "Excluded non-course/unclassified entry.",
                        )
                    )
            elif cname.strip().lower() not in official_fee_labels:
                official_fee_labels.add(cname.strip().lower())
                fee_entries.append(
                    FeeEntryRow(
                        college_id=college_id,
                        college_name=college_name,
                        entry_text=cname,
                        entry_classification=entry_cls,
                        linked_degree=linked_deg,
                        specialization=off_c.get("specialization"),
                        amount_text="Not specified on header row",
                        amount_inr=None,
                        currency=None,
                        billing_period="unknown",
                        academic_year=off_c.get("academic_year"),
                        fee_category="unknown",
                        needs_manual_review=False,
                        review_status="Categorized (Header/Cohort)",
                        review_reason=cls_reason,
                        source_url=src_u,
                        pdf_page_number=off_c.get("pdf_page_number"),
                        retrieved_at=str(off_c.get("retrieved_at") or ""),
                    )
                )
            continue

        off_spec = str(off_c.get("specialization") or "").strip().lower()
        off_deg = off_c.get("degree_name")
        # Normalize degree/specialization cleanly (e.g. 'Design (MDes)' -> 'M.Des', spec=None; 'Online M Tech and MDes Programs' -> umbrella)
        prog_ana = analyze_programme_label(cname, context_text=str(off_c.get("page_title") or ""))
        if prog_ana.kind == "ambiguous_umbrella":
            manual_reviews.append(
                ManualReviewRow(
                    college_id=college_id,
                    college_name=college_name,
                    classification="manual_review",
                    csv_course_id=None,
                    csv_course_name=None,
                    collegedunia_course_name=None,
                    official_course_name=cname,
                    degree_name="; ".join(prog_ana.degrees) or off_deg,
                    specialization=None,
                    study_mode=prog_ana.study_mode if prog_ana.study_mode != "Unknown" else (off_c.get("study_mode") or "Unknown"),
                    billing_period="unknown",
                    official_website_status=str(official_site_status or "not_checked"),
                    collegedunia_status=str(collegedunia_status or "not_checked"),
                    source_urls=src_u,
                    evidence_snippet=f"{cname} -> normalized candidates: {', '.join(prog_ana.candidate_labels)}",
                    pdf_page_number=off_c.get("pdf_page_number"),
                    confidence="low",
                    reason=prog_ana.reason or "Ambiguous umbrella/multi-degree label routed to manual review.",
                )
            )
            continue

        matching_fees = []
        norm_cname_hint = str(off_c.get("normalized_course_name") or "").strip().lower()
        for fe in fee_entries:
            if fe.entry_classification not in ("actual_course", "fee_subject_row", "fee_cohort_or_category"):
                continue
            fe_low = fe.entry_text.strip().lower()
            exact_label = fe_low == cname.strip().lower() or (bool(norm_cname_hint) and fe_low == norm_cname_hint)
            parent_match = bool(
                fe.parent_program_heading
                and fe.parent_program_heading.strip().lower() == cname.strip().lower()
            )
            fe_spec_low = str(fe.specialization or "").strip().lower()
            _, fe_parsed_spec, _ = split_degree_and_specialization(fe.entry_text)
            fee_has_specific_track = bool(
                fe_spec_low
                or fe_parsed_spec
                or fe.entry_classification == "fee_subject_row"
            )
            spec_match = bool(
                off_spec
                and (off_spec in fe_low or (fe_spec_low and off_spec == fe_spec_low))
                and (not fe.linked_degree or fe.linked_degree == off_deg)
            )
            # Parent/bare degree may match degree-wide/unspecialized fees ONLY when they are NOT
            # specialized child tracks belonging to a specific specialization under that degree.
            deg_only_match = bool(
                not off_spec
                and fe.linked_degree
                and fe.linked_degree == off_deg
                and not fee_has_specific_track
                and (
                    off_deg not in specialized_fee_degrees
                    or fe.entry_classification == "fee_cohort_or_category"
                    or fe_low == (off_deg or "").lower()
                )
            )
            if exact_label or parent_match or spec_match or deg_only_match:
                matching_fees.append(
                    {
                        "amount_inr": fe.amount_inr,
                        "amount_text": fe.amount_text,
                        "billing_period": fe.billing_period,
                        "fee_category": fe.fee_category,
                        "academic_year": fe.academic_year,
                        "needs_manual_review": fe.needs_manual_review,
                    }
                )

        if prog_ana.kind == "split_candidates":
            for cand_label in prog_ana.candidate_labels:
                c_deg, c_spec, c_lvl = split_degree_and_specialization(cand_label)
                combined_official.append(
                    {
                        "course_name": cand_label,
                        "normalized_course_name": cand_label,
                        "normalization_note": f"Split from multi-degree label '{cname}' (original preserved).",
                        "degree_name": c_deg,
                        "specialization": c_spec,
                        "degree_level": c_lvl,
                        "study_mode": prog_ana.study_mode if prog_ana.study_mode != "Unknown" else (off_c.get("study_mode") or "Unknown"),
                        "duration_text": off_c.get("duration_text"),
                        "academic_year": off_c.get("academic_year"),
                        "source_url": src_u,
                        "pdf_page_number": off_c.get("pdf_page_number"),
                        "evidence_snippet": f"{cname} -> {cand_label}",
                        "confidence": "medium",
                        "needs_manual_review": True,
                        "review_reason": prog_ana.reason,
                        "retrieved_at": off_c.get("retrieved_at") or "",
                        "fees": matching_fees,
                        "origin": off_c.get("evidence_type") or "official_html",
                    }
                )
            continue

        eff_norm = off_c.get("normalized_course_name")
        eff_note = off_c.get("normalization_note")
        if eff_norm is None and len(prog_ana.candidate_labels) == 1 and prog_ana.candidate_labels[0] != cname:
            eff_norm = prog_ana.candidate_labels[0]
            eff_note = f"Normalized '{cname}' -> '{eff_norm}' (original text preserved)."
        re_deg, re_spec, re_lvl = split_degree_and_specialization(eff_norm or cname)
        eff_deg = re_deg or off_deg
        eff_spec = re_spec
        eff_lvl = re_lvl or off_c.get("degree_level")

        combined_official.append(
            {
                "course_name": cname,
                "normalized_course_name": eff_norm,
                "normalization_note": eff_note,
                "degree_name": eff_deg,
                "specialization": eff_spec,
                "degree_level": eff_lvl,
                "study_mode": prog_ana.study_mode if (off_c.get("study_mode") in (None, "", "Unknown") and prog_ana.study_mode != "Unknown") else (off_c.get("study_mode") or "Unknown"),
                "duration_text": off_c.get("duration_text"),
                "academic_year": off_c.get("academic_year"),
                "source_url": src_u,
                "pdf_page_number": off_c.get("pdf_page_number"),
                "evidence_snippet": cname,
                "confidence": "medium",
                "needs_manual_review": bool(off_c.get("needs_manual_review")),
                "review_reason": eff_note,
                "retrieved_at": off_c.get("retrieved_at") or "",
                "fees": matching_fees,
                "origin": off_c.get("evidence_type") or "official_html",
            }
        )

    coverage = assess_source_coverage(
        official_site_status=official_site_status,
        collegedunia_status=collegedunia_status,
        official_courses=combined_official,
        collegedunia_courses=collegedunia_courses,
        official_pdfs=official_pdfs,
        coverage_metadata=coverage_metadata,
    )
    counts: dict[str, int] = {cls: 0 for cls in ALL_DIFF_CLASSIFICATIONS}
    counts["manual_review"] += len(manual_reviews)

    # Preserve CollegeDunia parent-category/slug context for bare specialization names;
    # only assign a degree when unambiguously supported, otherwise route to manual_review.
    effective_cd_courses: list[dict[str, Any]] = []
    for cd in collegedunia_courses:
        cname = str(cd.get("course_name") or "").strip()
        cd_ana = analyze_programme_label(cname)
        if cd_ana.kind == "no_degree":
            parent_cat = str(cd.get("parent_category") or "").strip()
            slug = str(cd.get("course_slug") or "").strip()
            page_ctx = str(cd.get("page_context") or "").strip()
            cd_mode = str(cd.get("study_mode") or "").strip() or "Unknown"
            if cd_mode == "Unknown" and "online" in f"{parent_cat} {page_ctx} {slug}".lower():
                cd_mode = "Online"

            explicit_deg: str | None = None
            for ctx_candidate in (parent_cat, slug.replace("-", " ")):
                if not ctx_candidate:
                    continue
                ctx_ana = analyze_programme_label(ctx_candidate)
                if len(ctx_ana.degrees) == 1 and ctx_ana.kind != "ambiguous_umbrella":
                    explicit_deg = ctx_ana.degrees[0]
                    break

            if explicit_deg:
                enriched_cd = dict(cd)
                enriched_cd["study_mode"] = cd_mode
                enriched_cd["match_name"] = f"{explicit_deg} ({cname})"
                enriched_cd["normalized_course_name"] = f"{explicit_deg} ({cname})"
                enriched_cd["normalization_note"] = (
                    f"Explicitly inherited parent degree '{explicit_deg}' from CollegeDunia context '{parent_cat or slug}'."
                )
                effective_cd_courses.append(enriched_cd)
            else:
                cd_src = str(cd.get("course_url") or cd.get("source_url") or collegedunia_url or "")
                ctx_summary = " | ".join(
                    p
                    for p in (
                        f"parent_category={parent_cat}" if parent_cat else "",
                        f"slug={slug}" if slug else "",
                        f"context={page_ctx}" if page_ctx else "",
                        f"mode={cd_mode}",
                    )
                    if p
                )
                manual_reviews.append(
                    ManualReviewRow(
                        college_id=college_id,
                        college_name=college_name,
                        classification="manual_review",
                        csv_course_id=None,
                        csv_course_name=None,
                        collegedunia_course_name=cname,
                        official_course_name=None,
                        degree_name=None,
                        specialization=cname,
                        study_mode=cd_mode,
                        billing_period="unknown",
                        official_website_status=str(official_site_status or "not_checked"),
                        collegedunia_status=str(collegedunia_status or "not_checked"),
                        source_urls=cd_src,
                        evidence_snippet=f"{cname} | {ctx_summary}" if ctx_summary else cname,
                        pdf_page_number=None,
                        confidence="low",
                        reason=(
                            f"Bare specialization '{cname}' lacks an unambiguous explicit parent degree on CollegeDunia; "
                            "routed to manual review with context preserved."
                        ),
                    )
                )
            continue

        if cd_ana.kind == "ambiguous_umbrella":
            cd_src = str(cd.get("course_url") or cd.get("source_url") or collegedunia_url or "")
            manual_reviews.append(
                ManualReviewRow(
                    college_id=college_id,
                    college_name=college_name,
                    classification="manual_review",
                    csv_course_id=None,
                    csv_course_name=None,
                    collegedunia_course_name=cname,
                    official_course_name=None,
                    degree_name="; ".join(cd_ana.degrees) or None,
                    specialization=None,
                    study_mode=cd_ana.study_mode if cd_ana.study_mode != "Unknown" else str(cd.get("study_mode") or "Unknown"),
                    billing_period="unknown",
                    official_website_status=str(official_site_status or "not_checked"),
                    collegedunia_status=str(collegedunia_status or "not_checked"),
                    source_urls=cd_src,
                    evidence_snippet=cname,
                    pdf_page_number=None,
                    confidence="low",
                    reason=cd_ana.reason or "Ambiguous umbrella label on CollegeDunia routed to manual review.",
                )
            )
            continue

        effective_cd_courses.append(cd)

    match_report = match_college_courses(
        college_id=college_id,
        csv_records=csv_records,
        collegedunia_courses=effective_cd_courses,
        official_courses=combined_official,
        official_site_reliable=coverage.adequate_for_deletion,
        provider=provider,
    )

    # Index external records using composite (course_name, study_mode) + merged by course_name
    off_groups_by_name: dict[str, list[dict[str, Any]]] = {}
    off_groups_by_comp: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for c in combined_official:
        cname_k = c["course_name"]
        mode_k = str(c.get("study_mode") or "Unknown")
        off_groups_by_name.setdefault(cname_k, []).append(c)
        off_groups_by_comp.setdefault((cname_k, mode_k), []).append(c)
    off_by_name = {k: _merge_official_metadata(v) for k, v in off_groups_by_name.items()}
    off_by_comp = {k: _merge_official_metadata(v) for k, v in off_groups_by_comp.items()}
    cd_by_name = {str(c["course_name"]): c for c in effective_cd_courses}
    csv_by_id = {int(r["course_id"]): r for r in csv_records if r.get("course_id") is not None}

    additions: list[CourseAdditionRow] = []
    cd_unverified: list[CourseAdditionRow] = []
    deletions: list[CourseDeletionRow] = []
    evidence_logs: list[EvidenceLogRecord] = []
    seen_addition_keys: set[tuple[int, str, str]] = set()
    seen_cd_unverified_keys: set[tuple[int, str, str]] = set()
    seen_deletion_keys: set[tuple[int, str]] = set()

    # Log source-specific evidence separately in Evidence_Log (including full CollegeDunia context)
    for cd in collegedunia_courses:
        cd_ctx = " | ".join(
            p
            for p in (
                str(cd.get("course_name") or ""),
                f"parent={cd['parent_category']}" if cd.get("parent_category") else "",
                f"slug={cd['course_slug']}" if cd.get("course_slug") else "",
                f"fee={cd.get('fee_text')}" if cd.get("fee_text") else "",
                f"ctx={cd['page_context']}" if cd.get("page_context") else "",
            )
            if p
        )
        evidence_logs.append(
            EvidenceLogRecord(
                college_id=college_id,
                college_name=college_name,
                source_type="collegedunia_course",
                source_url=str(cd.get("course_url") or cd.get("source_url") or collegedunia_url or ""),
                retrieved_at=str(cd.get("retrieved_at") or ""),
                extraction_status=coverage.collegedunia_status,
                pdf_page_number=None,
                evidence_snippet=cd_ctx,
                item_reference=str(cd.get("course_name") or ""),
            )
        )
    for cut in collegedunia_cutoffs:
        c_status = str(cut.get("cutoff_status") or "").strip() or "not_recorded"
        v_status = str(cut.get("validation_status") or "").strip()
        h_code = cut.get("http_status_code")
        v_reason = str(cut.get("validation_reason") or "").strip()
        full_cut_status = (
            f"{c_status} | link={v_status}" + (f" ({h_code})" if h_code is not None else "")
            if v_status
            else c_status
        )
        cut_snip = f"[{cut.get('academic_year')}] {cut.get('link_text')}"
        if v_reason:
            cut_snip = f"{cut_snip} | {v_reason}"
        evidence_logs.append(
            EvidenceLogRecord(
                college_id=college_id,
                college_name=college_name,
                source_type="collegedunia_cutoff",
                source_url=str(cut.get("cutoff_url") or cut.get("source_url") or ""),
                retrieved_at=str(cut.get("retrieved_at") or ""),
                extraction_status=full_cut_status,
                pdf_page_number=None,
                evidence_snippet=cut_snip,
                item_reference=str(cut.get("course_or_category") or cut.get("link_text") or ""),
            )
        )
    for off in combined_official:
        evidence_logs.append(
            EvidenceLogRecord(
                college_id=college_id,
                college_name=college_name,
                source_type=str(off.get("origin") or "official_site"),
                source_url=str(off.get("source_url") or official_website_url or ""),
                retrieved_at=str(off.get("retrieved_at") or ""),
                extraction_status=coverage.official_site_status,
                pdf_page_number=off.get("pdf_page_number"),
                evidence_snippet=str(off.get("evidence_snippet") or off["course_name"]),
                item_reference=off["course_name"],
            )
        )
    for pdf in official_pdfs:
        evidence_logs.append(
            EvidenceLogRecord(
                college_id=college_id,
                college_name=college_name,
                source_type="official_pdf_document",
                source_url=str(pdf.get("pdf_url") or ""),
                retrieved_at=str(pdf.get("retrieved_at") or ""),
                extraction_status=str(pdf.get("extraction_status") or ""),
                pdf_page_number=1 if pdf.get("page_count") else None,
                evidence_snippet=str(pdf.get("error_message") or pdf.get("sample_text") or "")[:250],
                item_reference=str(pdf.get("pdf_title") or pdf.get("pdf_url") or ""),
            )
        )
        if pdf.get("is_scanned_ocr_required") or str(pdf.get("extraction_status") or "") in (
            "ocr_required",
            "partial_ocr_required",
        ):
            pdf_url = str(pdf.get("pdf_url") or "")
            counts["manual_review"] += 1
            manual_reviews.append(
                ManualReviewRow(
                    college_id=college_id,
                    college_name=college_name,
                    classification="manual_review",
                    csv_course_id=None,
                    csv_course_name=None,
                    collegedunia_course_name=None,
                    official_course_name=str(pdf.get("pdf_title") or pdf_url.rsplit("/", 1)[-1] or "Scanned PDF Document"),
                    degree_name=None,
                    specialization=None,
                    study_mode="Unknown",
                    billing_period="unknown",
                    official_website_status=coverage.official_site_status,
                    collegedunia_status=coverage.collegedunia_status,
                    source_urls=pdf_url,
                    evidence_snippet=str(
                        pdf.get("error_message") or "Scanned/image-only PDF detected; OCR required or unavailable."
                    ),
                    pdf_page_number=1 if pdf.get("page_count") else None,
                    confidence="low",
                    reason=(
                        f"Scanned PDF requires OCR verification ({pdf.get('extraction_status')}): "
                        f"{pdf_url} ({pdf.get('page_count') or 0} pages). No values inferred."
                    ),
                )
            )

    _VALID_PERSISTED_AI_CLASSES = {
        "equivalent_different_naming",
        "different_specialization",
        "different_degree_level",
        "conflicting_information",
        "manual_review",
    }
    ai_match_by_id_ext: dict[tuple[int, str], dict[str, Any]] = {}
    ai_match_by_name_ext: dict[tuple[str, str], dict[str, Any]] = {}
    ai_match_by_csv_id: dict[int, dict[str, Any]] = {}
    for am in persisted_ai_matches or []:
        if not am.get("used_llm"):
            continue
        ext_n = str(am.get("official_course_name") or am.get("collegedunia_course_name") or "").strip().lower()
        cid_val = am.get("csv_course_id")
        cname_val = str(am.get("csv_course_name") or "").strip().lower()
        if cid_val is not None and ext_n:
            ai_match_by_id_ext[(int(cid_val), ext_n)] = am
        if cid_val is not None and int(cid_val) not in ai_match_by_csv_id:
            ai_match_by_csv_id[int(cid_val)] = am
        if cname_val and ext_n:
            ai_match_by_name_ext[(cname_val, ext_n)] = am

    def _find_persisted_ai_match(res_obj: Any) -> dict[str, Any] | None:
        ext_n = str(res_obj.official_course_name or res_obj.collegedunia_course_name or "").strip().lower()
        if res_obj.csv_course_id is not None and ext_n and (int(res_obj.csv_course_id), ext_n) in ai_match_by_id_ext:
            return ai_match_by_id_ext[(int(res_obj.csv_course_id), ext_n)]
        cname_l = str(res_obj.csv_course_name or "").strip().lower()
        if cname_l and ext_n and (cname_l, ext_n) in ai_match_by_name_ext:
            return ai_match_by_name_ext[(cname_l, ext_n)]
        if res_obj.csv_course_id is not None and int(res_obj.csv_course_id) in ai_match_by_csv_id:
            return ai_match_by_csv_id[int(res_obj.csv_course_id)]
        return None

    def _validate_persisted_ai_match(
        am: dict[str, Any],
        res_obj: Any,
    ) -> tuple[bool, list[str], str]:
        if str(am.get("match_status") or "") != "completed":
            return False, [], f"incomplete match_status={am.get('match_status')!r}"
        ai_cls = str(am.get("classification") or "")
        if ai_cls not in _VALID_PERSISTED_AI_CLASSES:
            return False, [], f"disallowed AI classification={ai_cls!r}"
        am_off = str(am.get("official_course_name") or "").strip()
        am_cd = str(am.get("collegedunia_course_name") or "").strip()
        if not am_off and not am_cd:
            return False, [], "AI match missing external target course"
        target_exists = (am_off and am_off in off_by_name) or (am_cd and am_cd in cd_by_name)
        if not target_exists:
            return False, [], "AI target course not backed by persisted official/CollegeDunia records"
        raw_urls = am.get("evidence_urls_json") or am.get("evidence_urls") or "[]"
        try:
            ev_list = json.loads(raw_urls) if isinstance(raw_urls, str) else list(raw_urls)
        except (TypeError, json.JSONDecodeError):
            ev_list = []
        fallback_u = ""
        if am_off and am_off in off_by_name:
            fallback_u = str(off_by_name[am_off].get("source_url") or "")
        elif am_cd and am_cd in cd_by_name:
            fallback_u = str(cd_by_name[am_cd].get("course_url") or cd_by_name[am_cd].get("source_url") or "")
        clean_urls = [str(u) for u in (*ev_list, fallback_u) if u]
        clean_urls = list(dict.fromkeys(clean_urls))
        if not clean_urls:
            return False, [], "AI decision lacks source URL evidence"
        if ai_cls == "equivalent_different_naming":
            csv_row_chk = csv_by_id.get(res_obj.csv_course_id or -1, {})
            csv_m = str(csv_row_chk.get("courses_could_be") or "Unknown").strip().lower()
            ext_rec = off_by_name.get(am_off) if am_off else cd_by_name.get(am_cd, {})
            ext_m = str((ext_rec or {}).get("study_mode") or "Unknown").strip().lower()
            if {"full time", "part time"}.issubset({csv_m, ext_m}) or (
                csv_m in ("full time", "part time") and ext_m in ("full time", "part time") and csv_m != ext_m
            ):
                return False, clean_urls, f"mode conflict ({csv_m} vs {ext_m})"
        return True, clean_urls, ""

    ai_resolved_equiv_externals: set[str] = set()
    # Pre-scan valid AI resolutions on deterministic manual_review rows to prevent false duplicate additions
    for res_pre in match_report.results:
        det_pre = "confirmed_match" if res_pre.classification == "exact_match" else res_pre.classification
        if det_pre != "manual_review":
            continue
        am_pre = _find_persisted_ai_match(res_pre)
        if not am_pre:
            continue
        is_ok, _u_pre, _why_pre = _validate_persisted_ai_match(am_pre, res_pre)
        if is_ok and str(am_pre.get("classification")) == "equivalent_different_naming":
            for tname in (am_pre.get("official_course_name"), am_pre.get("collegedunia_course_name"), res_pre.official_course_name, res_pre.collegedunia_course_name):
                if tname:
                    ai_resolved_equiv_externals.add(str(tname).strip().lower())

    for res in match_report.results:
        cls_mapped: DiffClassification = (
            "confirmed_match" if res.classification == "exact_match" else res.classification  # type: ignore[assignment]
        )
        det_cls: str = cls_mapped
        ai_cls_applied: str | None = None
        ai_status_applied: str | None = None
        ai_rationale_applied: str | None = None
        ai_ev_url_applied: str | None = None
        forced_conflict_reason: str | None = None

        am_row = _find_persisted_ai_match(res)
        if am_row is not None:
            is_valid_ai, ai_urls, invalid_why = _validate_persisted_ai_match(am_row, res)
            am_cls = str(am_row.get("classification") or "")
            am_rat = str(am_row.get("reason") or "")
            ai_url_joined = "; ".join(ai_urls)
            if not is_valid_ai:
                ai_cls_applied = am_cls or None
                ai_status_applied = f"ignored ({invalid_why})"
                ai_rationale_applied = am_rat or None
                ai_ev_url_applied = ai_url_joined or None
                evidence_logs.append(
                    EvidenceLogRecord(
                        college_id=college_id,
                        college_name=college_name,
                        source_type="ai_course_match",
                        source_url=ai_url_joined or str(official_website_url or collegedunia_url or ""),
                        retrieved_at=str(am_row.get("created_at") or ""),
                        extraction_status="ai_match_ignored_unsupported",
                        pdf_page_number=am_row.get("pdf_page_number"),
                        evidence_snippet=f"det={det_cls} | ai={am_cls} | ignored: {invalid_why} | rationale={am_rat}",
                        item_reference=str(res.csv_course_name or am_row.get("csv_course_name") or ""),
                    )
                )
            elif det_cls == "manual_review":
                ai_cls_applied = am_cls
                ai_status_applied = "applied"
                ai_rationale_applied = am_rat or None
                ai_ev_url_applied = ai_url_joined
                cls_mapped = am_cls  # type: ignore[assignment]
                evidence_logs.append(
                    EvidenceLogRecord(
                        college_id=college_id,
                        college_name=college_name,
                        source_type="ai_course_match",
                        source_url=ai_url_joined,
                        retrieved_at=str(am_row.get("created_at") or ""),
                        extraction_status=f"ai_applied:{am_cls}",
                        pdf_page_number=am_row.get("pdf_page_number"),
                        evidence_snippet=f"det={det_cls} -> ai={am_cls} | rationale={am_rat}",
                        item_reference=str(res.csv_course_name or am_row.get("csv_course_name") or ""),
                    )
                )
            elif am_cls != det_cls and not (det_cls == "confirmed_match" and am_cls == "equivalent_different_naming"):
                # Conflict between deterministic decisive result and valid AI result -> mandatory Manual_Review
                ai_cls_applied = am_cls
                ai_status_applied = "conflict_flagged"
                ai_rationale_applied = am_rat or None
                ai_ev_url_applied = ai_url_joined
                cls_mapped = "manual_review"
                forced_conflict_reason = (
                    f"Conflict between deterministic ({det_cls}) and AI ({am_cls}); flagged for manual review. "
                    f"| Deterministic: {res.reason} | AI: {am_rat}"
                )
                evidence_logs.append(
                    EvidenceLogRecord(
                        college_id=college_id,
                        college_name=college_name,
                        source_type="ai_course_match",
                        source_url=ai_url_joined,
                        retrieved_at=str(am_row.get("created_at") or ""),
                        extraction_status="ai_deterministic_conflict",
                        pdf_page_number=am_row.get("pdf_page_number"),
                        evidence_snippet=f"conflict: det={det_cls} vs ai={am_cls} | rationale={am_rat}",
                        item_reference=str(res.csv_course_name or am_row.get("csv_course_name") or ""),
                    )
                )
            else:
                ai_cls_applied = am_cls
                ai_status_applied = "agreed"
                ai_rationale_applied = am_rat or None
                ai_ev_url_applied = ai_url_joined
                evidence_logs.append(
                    EvidenceLogRecord(
                        college_id=college_id,
                        college_name=college_name,
                        source_type="ai_course_match",
                        source_url=ai_url_joined,
                        retrieved_at=str(am_row.get("created_at") or ""),
                        extraction_status="ai_agreed",
                        pdf_page_number=am_row.get("pdf_page_number"),
                        evidence_snippet=f"agreed={det_cls} | rationale={am_rat}",
                        item_reference=str(res.csv_course_name or am_row.get("csv_course_name") or ""),
                    )
                )

        if cls_mapped in ("confirmed_match", "equivalent_different_naming"):
            counts[cls_mapped] += 1
            continue

        if cls_mapped == "possible_addition":
            ext_name = res.official_course_name or res.collegedunia_course_name or ""
            if ext_name.strip().lower() in ai_resolved_equiv_externals:
                continue
            ext_canon, _, _, _ = normalize_course_signature(ext_name)
            mode_key = str(res.study_mode or "Unknown")
            dedup_key = (college_id, ext_canon or ext_name.lower(), mode_key)

            off_meta = (
                off_by_comp.get((res.official_course_name, mode_key))
                or off_by_name.get(res.official_course_name or "")
            )
            if res.official_course_name and off_meta is not None:
                if dedup_key in seen_addition_keys:
                    continue
                seen_addition_keys.add(dedup_key)

                fee_summary, period_str, fee_yr, fee_review = _format_fee_summary(off_meta.get("fees", []))
                src_url = str(off_meta.get("source_url") or official_website_url or "")
                snippet = str(off_meta.get("evidence_snippet") or ext_name)
                pdf_page = off_meta.get("pdf_page_number")
                conf = str(off_meta.get("confidence") or "medium")
                eff_mode = str(res.study_mode or off_meta.get("study_mode") or "Unknown")
                mode_unknown = eff_mode.strip().lower() in ("", "unknown")
                acad_yr = off_meta.get("academic_year") or fee_yr
                needs_rev = (
                    bool(off_meta.get("needs_manual_review"))
                    or fee_review
                    or mode_unknown
                    or not snippet.strip()
                )
                is_ai = off_meta.get("origin") == "ai_extracted"
                if is_ai:
                    rev_status = (
                        "AI-Extracted Candidate (Manual Review Required)"
                        if needs_rev
                        else "AI-Extracted Candidate (Awaiting Verification)"
                    )
                else:
                    rev_status = (
                        "Official-Site Addition (Manual Review Required)"
                        if needs_rev
                        else "Official-Site Verified Addition"
                    )
                deg_name = off_meta.get("degree_name")
                spec_name = off_meta.get("specialization")
                deg_lvl = off_meta.get("degree_level")
                dur_txt = off_meta.get("duration_text")
                norm_cname = off_meta.get("normalized_course_name")
                norm_note = off_meta.get("normalization_note")
                missing_flags = _build_missing_field_flags(
                    study_mode=eff_mode,
                    fee_summary=fee_summary,
                    billing_period=period_str,
                    academic_year=acad_yr,
                    evidence_snippet=snippet,
                )

                if res.collegedunia_course_name:
                    cd_meta = cd_by_name.get(res.collegedunia_course_name, {})
                    cd_url = str(cd_meta.get("course_url") or cd_meta.get("source_url") or collegedunia_url or "")
                    combined_urls = [u for u in (src_url, cd_url, *res.evidence_urls) if u]
                    src_url = "; ".join(dict.fromkeys(combined_urls))
                    snippet = f"Official: {snippet} | CollegeDunia: {res.collegedunia_course_name}"
                    reason = (
                        f"Found on verified official site and CollegeDunia ({src_url}); missing from CSV."
                    )
                else:
                    reason = f"Found on verified official site ({src_url}) and missing from CSV."

                counts["possible_addition"] += 1
                additions.append(
                    CourseAdditionRow(
                        college_id=college_id,
                        college_name=college_name,
                        course_name=ext_name,
                        degree_name=deg_name,
                        specialization=spec_name,
                        degree_level=deg_lvl,
                        study_mode=eff_mode,
                        duration=dur_txt,
                        year_wise_fees=fee_summary,
                        billing_period=period_str,
                        academic_year=acad_yr,
                        source_url=src_url,
                        evidence_snippet=snippet,
                        pdf_page_number=pdf_page,
                        confidence=conf,
                        review_status=rev_status,
                        reason_for_addition=reason,
                        normalized_course_name=norm_cname,
                        normalization_note=norm_note,
                        missing_fields_flags=missing_flags,
                    )
                )
            else:
                # Strict rule: CollegeDunia-only candidates (without official site confirmation) NEVER enter Course_Additions.
                if dedup_key in seen_cd_unverified_keys:
                    continue
                seen_cd_unverified_keys.add(dedup_key)

                cd_meta = cd_by_name.get(ext_name, {})
                cd_norm = cd_meta.get("normalized_course_name")
                sd_deg, sd_spec, sd_lvl = split_degree_and_specialization(cd_norm or ext_name)
                if sd_deg is not None:
                    deg_name, spec_name, deg_lvl = sd_deg, sd_spec, sd_lvl
                else:
                    deg_name, spec_name = _split_csv_degree_spec(cd_norm or ext_name, None)
                    deg_lvl = cd_meta.get("degree_level")
                dur_txt = cd_meta.get("duration_text")
                fee_txt = cd_meta.get("fee_text")
                fee_summary = str(fee_txt) if fee_txt else None
                period_str = "unknown"
                acad_yr = None
                norm_cname = cd_norm
                norm_note = cd_meta.get("normalization_note")
                src_url = str(cd_meta.get("course_url") or cd_meta.get("source_url") or collegedunia_url or "")
                ctx_bits = [
                    ext_name,
                    f"parent={cd_meta['parent_category']}" if cd_meta.get("parent_category") else "",
                    f"slug={cd_meta['course_slug']}" if cd_meta.get("course_slug") else "",
                    f"fee={fee_txt}" if fee_txt else "",
                    f"ctx={cd_meta['page_context']}" if cd_meta.get("page_context") else "",
                ]
                snippet = " | ".join(b for b in ctx_bits if b)
                eff_mode = str(res.study_mode or cd_meta.get("study_mode") or "Unknown")
                missing_flags = _build_missing_field_flags(
                    study_mode=eff_mode,
                    fee_summary=fee_summary,
                    billing_period=period_str,
                    academic_year=acad_yr,
                    evidence_snippet=snippet,
                )
                if _is_combined_multi_subject_label(ext_name):
                    rev_status = "CollegeDunia-Only Unverified Combined Label (Manual Review Required)"
                    reason = (
                        "Combined multi-subject label on CollegeDunia; retained unsplit and unverified pending "
                        "official individual programme evidence."
                    )
                else:
                    rev_status = "CollegeDunia-Only Unverified Candidate (Manual Review Required)"
                    reason = (
                        "Listed on CollegeDunia and missing from CSV, but not verified on official website "
                        "(routed out of Course_Additions into Manual_Review / CD_Unverified_Candidates)."
                    )
                cd_unverified.append(
                    CourseAdditionRow(
                        college_id=college_id,
                        college_name=college_name,
                        course_name=ext_name,
                        degree_name=deg_name,
                        specialization=spec_name,
                        degree_level=deg_lvl,
                        study_mode=eff_mode,
                        duration=dur_txt,
                        year_wise_fees=fee_summary,
                        billing_period=period_str,
                        academic_year=acad_yr,
                        source_url=src_url,
                        evidence_snippet=snippet,
                        pdf_page_number=None,
                        confidence="low",
                        review_status=rev_status,
                        reason_for_addition=reason,
                        normalized_course_name=norm_cname,
                        normalization_note=norm_note,
                        missing_fields_flags=missing_flags,
                    )
                )
                counts["manual_review"] += 1
                manual_reviews.append(
                    ManualReviewRow(
                        college_id=college_id,
                        college_name=college_name,
                        classification="manual_review",
                        csv_course_id=None,
                        csv_course_name=None,
                        collegedunia_course_name=ext_name,
                        official_course_name=None,
                        degree_name=deg_name,
                        specialization=spec_name,
                        study_mode=eff_mode,
                        billing_period=period_str,
                        official_website_status=coverage.official_site_status,
                        collegedunia_status=coverage.collegedunia_status,
                        source_urls=src_url,
                        evidence_snippet=snippet,
                        pdf_page_number=None,
                        confidence="low",
                        reason=f"{rev_status}: {reason}",
                    )
                )
            continue

        if cls_mapped == "possible_deletion":
            csv_name = res.csv_course_name or ""
            del_key = (college_id, f"{res.csv_course_id}:{csv_name.lower()}")
            if del_key in seen_deletion_keys:
                continue
            seen_deletion_keys.add(del_key)

            csv_row = csv_by_id.get(res.csv_course_id or -1, {})
            deg_name, spec_name = _split_csv_degree_spec(csv_name, csv_row.get("level"))
            ev_urls = [u for u in (official_website_url, collegedunia_url, *res.evidence_urls) if u]
            ev_urls_str = "; ".join(dict.fromkeys(ev_urls))

            # Enforce strict coverage check even if upstream matcher proposed possible_deletion
            if coverage.adequate_for_deletion and ev_urls_str:
                counts["possible_deletion"] += 1
                deletions.append(
                    CourseDeletionRow(
                        college_id=college_id,
                        college_name=college_name,
                        csv_course_id=res.csv_course_id,
                        csv_course_name=csv_name,
                        degree_name=deg_name,
                        specialization=spec_name,
                        source_checks_performed=(
                            f"CSV checked ({len(csv_records)} rows); Official site crawled "
                            f"({coverage.official_course_count} courses); CollegeDunia scraped "
                            f"({coverage.collegedunia_course_count} courses)"
                        ),
                        official_website_verification_status=coverage.official_site_status,
                        collegedunia_verification_status=coverage.collegedunia_status,
                        evidence_and_source_urls=ev_urls_str,
                        reason_for_possible_deletion=res.reason,
                        confidence="medium",
                        review_status="Possible Deletion (Verify Before Removing)",
                    )
                )
            else:
                counts["manual_review"] += 1
                manual_reviews.append(
                    ManualReviewRow(
                        college_id=college_id,
                        college_name=college_name,
                        classification="manual_review",
                        csv_course_id=res.csv_course_id,
                        csv_course_name=csv_name,
                        collegedunia_course_name=res.collegedunia_course_name,
                        official_course_name=res.official_course_name,
                        degree_name=deg_name,
                        specialization=spec_name,
                        study_mode=res.study_mode,
                        billing_period="unknown",
                        official_website_status=coverage.official_site_status,
                        collegedunia_status=coverage.collegedunia_status,
                        source_urls=ev_urls_str or "No verified source URL",
                        evidence_snippet=coverage.coverage_notes,
                        pdf_page_number=None,
                        confidence="low",
                        reason=f"Downgraded from deletion to manual_review: {coverage.coverage_notes}",
                    )
                )
            continue

        # All remaining findings (manual_review, conflicting_information, different_specialization, different_degree_level)
        counts[cls_mapped] += 1
        csv_row = csv_by_id.get(res.csv_course_id or -1, {})
        ref_name = res.csv_course_name or res.official_course_name or res.collegedunia_course_name or ""
        deg_name, spec_name = _split_csv_degree_spec(ref_name, csv_row.get("level"))
        ev_urls = [u for u in (*res.evidence_urls, official_website_url, collegedunia_url) if u]
        ev_urls_str = "; ".join(dict.fromkeys(ev_urls))

        off_meta = off_by_name.get(res.official_course_name or "", {})
        snippet = str(off_meta.get("evidence_snippet") or res.reason)
        pdf_page = off_meta.get("pdf_page_number")

        manual_reviews.append(
            ManualReviewRow(
                college_id=college_id,
                college_name=college_name,
                classification=cls_mapped,
                csv_course_id=res.csv_course_id,
                csv_course_name=res.csv_course_name,
                collegedunia_course_name=res.collegedunia_course_name,
                official_course_name=res.official_course_name,
                degree_name=deg_name,
                specialization=spec_name,
                study_mode=res.study_mode,
                billing_period="unknown",
                official_website_status=coverage.official_site_status,
                collegedunia_status=coverage.collegedunia_status,
                source_urls=ev_urls_str,
                evidence_snippet=snippet,
                pdf_page_number=pdf_page,
                confidence="low" if cls_mapped == "manual_review" else "medium",
                reason=forced_conflict_reason or res.reason,
                deterministic_classification=det_cls if (ai_cls_applied or det_cls) else None,
                ai_match_classification=ai_cls_applied,
                ai_match_status=ai_status_applied,
                ai_match_rationale=ai_rationale_applied,
                ai_match_evidence_url=ai_ev_url_applied,
            )
        )

    summary = CollegeDiffSummary(
        college_id=college_id,
        college_name=college_name,
        csv_course_count=len(csv_records),
        collegedunia_course_count=len(collegedunia_courses),
        official_course_count=len(combined_official),
        official_site_status=coverage.official_site_status,
        collegedunia_status=coverage.collegedunia_status,
        adequate_coverage_for_deletion=coverage.adequate_for_deletion,
        counts=counts,
        crawl_completion_reason=coverage.crawl_completion_reason,
        hit_page_limit=coverage.hit_page_limit,
        hit_pdf_limit=coverage.hit_pdf_limit,
        eligible_pages_visited=coverage.eligible_pages_visited,
        eligible_pages_discovered=coverage.eligible_pages_discovered,
        relevant_pages_remaining=coverage.relevant_pages_remaining,
        department_pages_visited=coverage.department_pages_visited,
        programme_pages_visited=coverage.programme_pages_visited,
    )

    return AuditDiffBundle(
        additions=tuple(additions),
        deletions=tuple(deletions),
        manual_reviews=tuple(manual_reviews),
        evidence_logs=tuple(evidence_logs),
        college_summaries=(summary,),
        matched_count=counts["confirmed_match"],
        equivalent_count=counts["equivalent_different_naming"],
        fee_entries=tuple(fee_entries),
        cd_unverified_candidates=tuple(cd_unverified),
    )


def run_diff_from_storage(
    *,
    college_ids: list[int],
    store: StateStore,
    parquet_path: Path,
    provider: LLMProvider | None = None,
) -> AuditDiffBundle:
    """Load persisted Stage 2/4/5/6 data (read-only on Parquet) and build a combined AuditDiffBundle."""
    if not parquet_path.exists():
        raise FileNotFoundError(f"Cleaned Parquet not found at {parquet_path}")

    csv_df = pd.read_parquet(
        parquet_path,
        columns=[
            "college_id",
            "college_name",
            "course_id",
            "course_name",
            "courses_could_be",
            "level",
            "duplicate_classification",
            "duplicate_group_id",
            "duplicate_diff_details",
        ],
    )

    all_additions: list[CourseAdditionRow] = []
    all_cd_unverified: list[CourseAdditionRow] = []
    all_deletions: list[CourseDeletionRow] = []
    all_manual: list[ManualReviewRow] = []
    all_evidence: list[EvidenceLogRecord] = []
    all_summaries: list[CollegeDiffSummary] = []
    all_fee_entries: list[FeeEntryRow] = []
    all_ai_usage: list[AIUsageRow] = []
    usage_by_cid = {int(r["college_id"]): r for r in store.get_ai_usage_logs(college_ids)}
    ledger_row = (
        store.get_budget_ledger("stage8_live")
        or store.get_budget_ledger("stage8_mock")
        or {}
    )
    ledger_scope = str(ledger_row.get("scope") or "")
    ledger_live_calls = int(ledger_row.get("live_calls") or 0)
    ledger_max_calls = int(ledger_row.get("max_calls") or 20)
    total_matched = 0
    total_equiv = 0

    for cid in college_ids:
        col = store.get_college(cid)
        if col is None:
            continue
        col_csv = csv_df[csv_df["college_id"] == cid].to_dict("records")
        bundle = build_college_diff(
            college_id=cid,
            college_name=col.college_name,
            csv_records=col_csv,
            collegedunia_courses=store.get_scraped_courses(cid),
            collegedunia_cutoffs=store.get_scraped_cutoffs(cid),
            official_courses=store.get_official_courses(cid),
            official_fees=store.get_official_fees(cid),
            official_pdfs=store.get_official_pdfs(cid),
            ai_extracted_courses=store.get_ai_extracted_courses(cid),
            official_site_status=col.official_site_status,
            collegedunia_status=col.scrape_status,
            collegedunia_url=col.collegedunia_url,
            official_website_url=col.official_site_verified_url or col.official_website_url,
            coverage_metadata=col.official_coverage,
            provider=provider,
            persisted_ai_matches=store.get_course_match_results(cid),
        )
        all_additions.extend(bundle.additions)
        all_cd_unverified.extend(bundle.cd_unverified_candidates)
        all_deletions.extend(bundle.deletions)
        all_manual.extend(bundle.manual_reviews)
        all_evidence.extend(bundle.evidence_logs)
        all_summaries.extend(bundle.college_summaries)
        all_fee_entries.extend(bundle.fee_entries)
        total_matched += bundle.matched_count
        total_equiv += bundle.equivalent_count

        if cid in usage_by_cid:
            u = usage_by_cid[cid]
            try:
                errs = json.loads(u.get("errors_json") or "[]")
            except (TypeError, json.JSONDecodeError):
                errs = [str(u.get("errors_json"))]
            retries = int(u.get("retries_count") or 0)
            failed = int(u.get("failed_calls") or 0)
            err_parts = [f"retries={retries}", f"failed={failed}"]
            if errs:
                err_parts.append("errors=" + " | ".join(str(e) for e in errs[:5]))
            m_name = str(u.get("model_name") or "")
            pricing_known = ("mock" in m_name.lower()) or (estimate_cost_usd(m_name, 1, 1) is not None)
            all_ai_usage.append(
                AIUsageRow(
                    college_id=cid,
                    college_name=col.college_name,
                    api_calls=int(u.get("api_calls") or 0),
                    cache_hits=int(u.get("cache_hits") or 0),
                    input_tokens=int(u.get("input_tokens") or 0),
                    output_tokens=int(u.get("output_tokens") or 0),
                    estimated_cost_usd=round(float(u.get("estimated_cost_usd") or 0.0), 6) if pricing_known else None,
                    errors_and_retries="; ".join(err_parts),
                    budget_remaining=int(u.get("budget_remaining") or 0),
                    model_name=m_name,
                    prompt_version=str(u.get("prompt_version") or ""),
                    stage_status=str(u.get("stage_status") or ""),
                    updated_at=str(u.get("updated_at") or ""),
                    retries_count=retries,
                    failed_calls=failed,
                    last_run_api_calls=int(u.get("last_run_api_calls") or 0),
                    last_run_cache_hits=int(u.get("last_run_cache_hits") or 0),
                    last_run_retries_count=int(u.get("last_run_retries_count") or 0),
                    last_run_failed_calls=int(u.get("last_run_failed_calls") or 0),
                    last_run_input_tokens=int(u.get("last_run_input_tokens") or 0),
                    last_run_output_tokens=int(u.get("last_run_output_tokens") or 0),
                    last_run_estimated_cost_usd=round(float(u.get("last_run_estimated_cost_usd") or 0.0), 6) if pricing_known else None,
                    ledger_scope=ledger_scope,
                    ledger_live_calls=ledger_live_calls,
                    ledger_max_calls=ledger_max_calls,
                )
            )

    return AuditDiffBundle(
        additions=tuple(all_additions),
        deletions=tuple(all_deletions),
        manual_reviews=tuple(all_manual),
        evidence_logs=tuple(all_evidence),
        college_summaries=tuple(all_summaries),
        matched_count=total_matched,
        equivalent_count=total_equiv,
        fee_entries=tuple(all_fee_entries),
        ai_usage_rows=tuple(all_ai_usage),
        cd_unverified_candidates=tuple(all_cd_unverified),
    )
