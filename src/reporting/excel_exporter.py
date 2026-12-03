"""Professional Excel workbook generator for Course_Additions.xlsx and Course_Deletions.xlsx."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from src.audit.diff_engine import ALL_DIFF_CLASSIFICATIONS, AuditDiffBundle
from src.utils.logger import get_logger

logger = get_logger(__name__)

_HEADER_FILL = PatternFill(start_color="1F3A5F", end_color="1F3A5F", fill_type="solid")
_HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
_BODY_FONT = Font(name="Calibri", size=10, color="111111")
_ZEBRA_FILL = PatternFill(start_color="F5F8FC", end_color="F5F8FC", fill_type="solid")


@dataclass(frozen=True)
class ExcelExportResult:
    """Paths and sheet record counts returned after generating Excel workbooks."""

    additions_xlsx_path: Path
    deletions_xlsx_path: Path
    sheet_counts: dict[str, int]


DATA_DICTIONARY_ROWS: tuple[tuple[str, str, str], ...] = (
    ("Sheet: Course_Additions", "Column: College ID / College Name", "Stable identifier and display name from cleaned CSV."),
    ("Sheet: Course_Additions", "Column: Course Name / Normalized Course Name / Degree / Specialization", "Original extracted course name preserved alongside cautiously normalized candidate (when Roman year prefix applies), parsed degree, and specialization."),
    ("Sheet: Course_Additions", "Column: Study Mode / Duration / Academic Year", "Full-Time/Part-Time/Online/Unknown mode, duration, and reference academic year (never invented)."),
    ("Sheet: Course_Additions", "Column: Year-wise Fees / Billing Period", "Extracted fee summary and explicit period (annual/semester/one_time/total/unknown). Unclear periods stay 'unknown'."),
    ("Sheet: Course_Additions", "Column: Source URL / Evidence Snippet / PDF Page", "Exact web page or PDF URL, quoted text snippet, and 1-based PDF page number where applicable."),
    ("Sheet: Course_Additions", "Column: Confidence / Review Status / Missing Fields / Reason", "Strictly contains Official-Site and AI-extracted Official additions missing from CSV. CollegeDunia-only entries NEVER appear here. Missing/uncertain study mode or fee attributes set 'Manual Review Required' and list flags such as study_mode_unknown, fees_missing, billing_period_unknown."),
    ("Sheet: CD_Unverified_Candidates", "Unverified CollegeDunia Candidates", "Courses found ONLY on CollegeDunia without official college website confirmation (preserved separately from Course_Additions and also routed to Manual_Review)."),
    ("Sheet: Course_Deletions", "Column: CSV Course ID / CSV Course Name", "Identifier and course title from the customised CSV under review."),
    ("Sheet: Course_Deletions", "Column: Source Checks / Verification Statuses", "Summary of CSV, official website, and CollegeDunia coverage checks. Deletions require crawl_ok + complete non-scanned PDFs."),
    ("Sheet: Course_Deletions", "Column: Evidence & Source URLs / Confidence / Review Status", "Urls checked and human verification requirement before ever removing a course."),
    ("Sheet: Summary", "Classification Counts", "Counts per college across all 8 diff categories plus coverage adequacy flag."),
    ("Sheet: Manual_Review", "Uncertain & Conflicting Rows", "All manual_review, conflicting_information (including Stage 2 CSV conflicts), different_specialization, and different_degree_level rows."),
    ("Sheet: Evidence_Log", "Source Provenance", "Separate per-source evidence entries (CollegeDunia courses/cutoffs, official HTML/PDFs, AI extractions) with timestamps."),
    ("Sheet: Fee_Entries", "Classified Fee Table Entries", "Structured fee rows grouped by source PDF URL, PDF page, table/section heading, and parent programme heading; classified into actual_course, fee_subject_row, fee_cohort_or_category, fee_summary_or_total, refundable_or_other_charge, or unclassified."),
    ("Fee Classification", "actual_course", "Confirmed programme/course row eligible for course matching when supported by page evidence."),
    ("Fee Classification", "fee_subject_row", "Subject-wise fee entry (e.g. 'HISTORY', 'ECONOMICS', 'TAMIL') appearing under a confirmed parent programme heading in a numbered fee table."),
    ("Fee Classification", "fee_cohort_or_category", "Student cohort, admission category, or fee-schedule header (e.g. 'PhD Newly Enrolled Students', 'MTech (All Categories)')."),
    ("Fee Classification", "fee_summary_or_total", "Summary payable or total fee row (e.g. 'Total Fee payable for two years...'); original billing period preserved."),
    ("Fee Classification", "refundable_or_other_charge", "Refundable caution/security deposit or auxiliary non-tuition charge (never reported as a course)."),
    ("Fee Classification", "unclassified", "Ambiguous or administrative entry that cannot be safely assigned; routed to Manual_Review."),
    ("Classification", "confirmed_match", "CSV course matched deterministically (RapidFuzz >= 92%) with compatible degree level and study mode."),
    ("Classification", "equivalent_different_naming", "Course matched via hybrid RapidFuzz + AI semantic verification despite phrasing differences."),
    ("Classification", "possible_addition", "Course found on verified official website and/or CollegeDunia that is missing from the CSV."),
    ("Classification", "possible_deletion", "CSV course absent from BOTH verified complete official website (crawl_ok, no scanned PDFs) and CollegeDunia."),
    ("Classification", "different_specialization", "Same degree on external site, but specialization differs from CSV."),
    ("Classification", "different_degree_level", "Subject overlaps, but degree level differs (e.g. UG vs PG vs Doctorate)."),
    ("Classification", "conflicting_information", "Stage 2 conflicting CSV duplicate group or study-mode/attribute conflict across sources."),
    ("Classification", "manual_review", "Insufficient coverage, inaccessible/partial website, scanned PDF needing OCR, or uncertain match."),
)


def _write_formatted_sheet(
    wb: Workbook,
    title: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    int_cols: set[int] | None = None,
) -> None:
    ws: Worksheet = wb.create_sheet(title=title)
    ws.append(list(headers))

    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.font = _HEADER_FONT
        cell.fill = _HEADER_FILL
        cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 24

    int_col_set = int_cols or set()
    for r_idx, row_vals in enumerate(rows, start=2):
        ws.append(list(row_vals))
        for c_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=r_idx, column=c_idx)
            cell.font = _BODY_FONT
            cell.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
            if r_idx % 2 == 0:
                cell.fill = _ZEBRA_FILL
            if (c_idx - 1) in int_col_set and isinstance(cell.value, int):
                cell.number_format = "#,##0"

    ws.freeze_panes = "A2"
    if ws.max_row >= 1 and ws.max_column >= 1:
        ws.auto_filter.ref = f"A1:{get_column_letter(ws.max_column)}{ws.max_row}"

    # Auto-size columns cleanly with sensible bounds
    for col_idx, hdr in enumerate(headers, start=1):
        max_len = len(str(hdr))
        for r_idx in range(2, min(ws.max_row + 1, 250)):
            val = ws.cell(row=r_idx, column=col_idx).value
            if val is not None:
                first_line = str(val).splitlines()[0] if str(val) else ""
                max_len = max(max_len, len(first_line))
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 4, 14), 52)


def _add_common_sheets(
    wb: Workbook,
    bundle: AuditDiffBundle,
    *,
    include_ai_usage: bool = False,
) -> None:
    """Add Summary, Manual_Review, Evidence_Log, Fee_Entries, optional AI_Usage_Report, and Data_Dictionary."""
    summary_headers = [
        "College ID",
        "College Name",
        "CSV Courses",
        "CollegeDunia Courses",
        "Official Courses",
        "Official Site Status",
        "CollegeDunia Status",
        "Crawl Completion Reason",
        "Hit Page Limit",
        "Hit PDF Limit",
        "Pages Visited",
        "Pages Discovered",
        "Relevant Pages Remaining",
        "Dept Pages Visited",
        "Programme Pages Visited",
        "Adequate Coverage for Deletion",
        *[cls for cls in ALL_DIFF_CLASSIFICATIONS],
    ]
    summary_rows = [
        [
            s.college_id,
            s.college_name,
            s.csv_course_count,
            s.collegedunia_course_count,
            s.official_course_count,
            s.official_site_status,
            s.collegedunia_status,
            s.crawl_completion_reason,
            "Yes" if s.hit_page_limit else "No",
            "Yes" if s.hit_pdf_limit else "No",
            s.eligible_pages_visited,
            s.eligible_pages_discovered,
            s.relevant_pages_remaining,
            s.department_pages_visited,
            s.programme_pages_visited,
            "Yes" if s.adequate_coverage_for_deletion else "No",
            *[s.counts.get(cls, 0) for cls in ALL_DIFF_CLASSIFICATIONS],
        ]
        for s in bundle.college_summaries
    ]
    _write_formatted_sheet(
        wb,
        "Summary",
        summary_headers,
        summary_rows,
        int_cols={0, 2, 3, 4, 10, 11, 12, 13, 14, *range(16, 16 + len(ALL_DIFF_CLASSIFICATIONS))},
    )

    mr_headers = [
        "College ID",
        "College Name",
        "Classification",
        "CSV Course ID",
        "CSV Course Name",
        "CollegeDunia Course Name",
        "Official Course Name",
        "Degree Name",
        "Specialization",
        "Study Mode",
        "Billing Period",
        "Official Website Status",
        "CollegeDunia Status",
        "Source URLs",
        "Evidence Snippet",
        "PDF Page Number",
        "Confidence",
        "Reason",
    ]
    if include_ai_usage:
        mr_headers.extend(
            [
                "Deterministic Result",
                "AI Match Outcome",
                "AI Match Status",
                "AI Rationale",
                "AI Match Evidence URL",
            ]
        )
    mr_rows = [
        [
            m.college_id,
            m.college_name,
            m.classification,
            m.csv_course_id,
            m.csv_course_name,
            m.collegedunia_course_name,
            m.official_course_name,
            m.degree_name,
            m.specialization,
            m.study_mode,
            m.billing_period,
            m.official_website_status,
            m.collegedunia_status,
            m.source_urls,
            m.evidence_snippet,
            m.pdf_page_number,
            m.confidence,
            m.reason,
            *(
                [
                    m.deterministic_classification,
                    m.ai_match_classification,
                    m.ai_match_status,
                    m.ai_match_rationale,
                    m.ai_match_evidence_url,
                ]
                if include_ai_usage
                else []
            ),
        ]
        for m in bundle.manual_reviews
    ]
    _write_formatted_sheet(wb, "Manual_Review", mr_headers, mr_rows, int_cols={0, 3, 15})

    ev_headers = [
        "College ID",
        "College Name",
        "Source Type",
        "Source URL",
        "Retrieved At (UTC)",
        "Extraction Status",
        "PDF Page Number",
        "Evidence Snippet",
        "Item Reference",
    ]
    ev_rows = [
        [
            e.college_id,
            e.college_name,
            e.source_type,
            e.source_url,
            e.retrieved_at,
            e.extraction_status,
            e.pdf_page_number,
            e.evidence_snippet,
            e.item_reference,
        ]
        for e in bundle.evidence_logs
    ]
    _write_formatted_sheet(wb, "Evidence_Log", ev_headers, ev_rows, int_cols={0, 6})

    fee_headers = [
        "College ID",
        "College Name",
        "Source URL",
        "PDF Page Number",
        "Table / Section Heading",
        "Parent Programme Heading",
        "Fee Entry Text",
        "Entry Classification",
        "Linked Degree",
        "Specialization",
        "Amount Text",
        "Amount (INR)",
        "Currency",
        "Billing Period",
        "Academic Year",
        "Fee Category",
        "Needs Manual Review",
        "Review Status",
        "Review Reason",
        "Retrieved At (UTC)",
    ]
    sorted_fees = sorted(
        bundle.fee_entries,
        key=lambda f: (
            f.college_id,
            f.source_url,
            f.pdf_page_number or 0,
            f.table_section_heading or "",
            f.parent_program_heading or "",
        ),
    )
    fee_rows = [
        [
            f.college_id,
            f.college_name,
            f.source_url,
            f.pdf_page_number,
            f.table_section_heading,
            f.parent_program_heading,
            f.entry_text,
            f.entry_classification,
            f.linked_degree,
            f.specialization,
            f.amount_text,
            f.amount_inr,
            f.currency,
            f.billing_period,
            f.academic_year,
            f.fee_category,
            "Yes" if f.needs_manual_review else "No",
            f.review_status,
            f.review_reason,
            f.retrieved_at,
        ]
        for f in sorted_fees
    ]
    _write_formatted_sheet(wb, "Fee_Entries", fee_headers, fee_rows, int_cols={0, 3})

    cd_headers = [
        "College ID",
        "College Name",
        "Course Name",
        "Normalized Course Name",
        "Normalization Note",
        "Degree Name",
        "Specialization",
        "Degree Level",
        "Full-Time / Part-Time Mode",
        "Duration",
        "Listed Fee Text",
        "Source URL",
        "Evidence Snippet",
        "Confidence",
        "Review Status",
        "Missing Fields / Flags",
        "Reason",
    ]
    cd_rows = [
        [
            c.college_id,
            c.college_name,
            c.course_name,
            c.normalized_course_name,
            c.normalization_note,
            c.degree_name,
            c.specialization,
            c.degree_level,
            c.study_mode if c.study_mode not in (None, "", "Unknown") else "N/A (Unknown)",
            c.duration or "N/A",
            c.year_wise_fees or "N/A",
            c.source_url,
            c.evidence_snippet,
            c.confidence,
            c.review_status,
            c.missing_fields_flags,
            c.reason_for_addition,
        ]
        for c in bundle.cd_unverified_candidates
    ]
    _write_formatted_sheet(wb, "CD_Unverified_Candidates", cd_headers, cd_rows, int_cols={0})

    dict_rows = [list(row) for row in DATA_DICTIONARY_ROWS]
    if include_ai_usage:
        ai_headers = [
            "College ID",
            "College Name",
            "API Calls",
            "Cache Hits",
            "Input Tokens",
            "Output Tokens",
            "Estimated Cost (USD)",
            "Errors & Retries",
            "Budget Remaining",
            "Model & Prompt Version",
            "Stage Status",
            "Updated At (UTC)",
            "Cumulative Retries",
            "Cumulative Failed Calls",
            "Current-Run API Calls",
            "Current-Run Cache Hits",
            "Current-Run Retries",
            "Current-Run Failed Calls",
            "Current-Run Input Tokens",
            "Current-Run Output Tokens",
            "Current-Run Cost (USD)",
            "Global Ledger (Used / Cap)",
        ]
        ai_rows = [
            [
                u.college_id,
                u.college_name,
                u.api_calls,
                u.cache_hits,
                u.input_tokens,
                u.output_tokens,
                u.estimated_cost_usd if u.estimated_cost_usd is not None else "N/A (unverified pricing)",
                u.errors_and_retries,
                u.budget_remaining,
                f"{u.model_name} ({u.prompt_version})" if u.prompt_version else u.model_name,
                u.stage_status,
                u.updated_at,
                u.retries_count,
                u.failed_calls,
                u.last_run_api_calls,
                u.last_run_cache_hits,
                u.last_run_retries_count,
                u.last_run_failed_calls,
                u.last_run_input_tokens,
                u.last_run_output_tokens,
                u.last_run_estimated_cost_usd if u.last_run_estimated_cost_usd is not None else "N/A (unverified pricing)",
                f"{u.ledger_scope}: {u.ledger_live_calls}/{u.ledger_max_calls}" if u.ledger_scope else "N/A",
            ]
            for u in bundle.ai_usage_rows
        ]
        _write_formatted_sheet(
            wb,
            "AI_Usage_Report",
            ai_headers,
            ai_rows,
            int_cols={0, 2, 3, 4, 5, 8, 12, 13, 14, 15, 16, 17, 18, 19},
        )
        dict_rows.append(
            [
                "Sheet: AI_Usage_Report",
                "Stage 8 Token, Cache & Budget Accounting",
                "Per-college live API calls, disk cache hits, input/output tokens, estimated cost (USD), retries/errors, and remaining cumulative call budget.",
            ]
        )

    _write_formatted_sheet(
        wb,
        "Data_Dictionary",
        ["Scope / Category", "Field or Value", "Definition"],
        dict_rows,
    )


def _safe_save_workbook(wb: Workbook, target_path: Path) -> Path:
    """Save workbook atomically via temp file; fall back to timestamped filename if target is locked."""
    tmp_path = target_path.with_name(f".{target_path.stem}.{os.getpid()}.tmp.xlsx")
    wb.save(tmp_path)
    try:
        os.replace(tmp_path, target_path)
        return target_path
    except PermissionError:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        fallback_path = target_path.with_name(f"{target_path.stem}_{stamp}{target_path.suffix}")
        os.replace(tmp_path, fallback_path)
        logger.warning(
            "Target Excel file %s is locked/open; saved safely to fallback %s without corrupting open file.",
            target_path,
            fallback_path,
        )
        return fallback_path


def export_audit_workbooks(
    bundle: AuditDiffBundle,
    *,
    output_dir: Path,
    additions_filename: str = "Course_Additions.xlsx",
    deletions_filename: str = "Course_Deletions.xlsx",
    include_ai_usage: bool = False,
) -> ExcelExportResult:
    """Export idempotent, formatted additions and deletions Excel workbooks."""
    output_dir.mkdir(parents=True, exist_ok=True)
    add_path = output_dir / additions_filename
    del_path = output_dir / deletions_filename

    # 1. Course_Additions.xlsx
    wb_add = Workbook()
    wb_add.remove(wb_add.active)
    add_headers = [
        "College ID",
        "College Name",
        "Course Name",
        "Normalized Course Name",
        "Normalization Note",
        "Degree Name",
        "Specialization",
        "Degree Level",
        "Full-Time / Part-Time Mode",
        "Duration",
        "Year-wise Fees",
        "Billing Period",
        "Academic Year",
        "Source URL",
        "Evidence Snippet",
        "PDF Page Number",
        "Confidence",
        "Review Status",
        "Missing Fields / Flags",
        "Reason for Addition",
    ]
    add_rows = [
        [
            a.college_id,
            a.college_name,
            a.course_name,
            a.normalized_course_name,
            a.normalization_note,
            a.degree_name,
            a.specialization,
            a.degree_level,
            a.study_mode if a.study_mode not in (None, "", "Unknown") else "N/A (Unknown)",
            a.duration or "N/A",
            a.year_wise_fees or "N/A",
            a.billing_period,
            a.academic_year or "N/A",
            a.source_url,
            a.evidence_snippet,
            a.pdf_page_number,
            a.confidence,
            a.review_status,
            a.missing_fields_flags,
            a.reason_for_addition,
        ]
        for a in bundle.additions
    ]
    _write_formatted_sheet(wb_add, "Course_Additions", add_headers, add_rows, int_cols={0, 15})
    _add_common_sheets(wb_add, bundle, include_ai_usage=include_ai_usage)
    saved_add_path = _safe_save_workbook(wb_add, add_path)

    # 2. Course_Deletions.xlsx
    wb_del = Workbook()
    wb_del.remove(wb_del.active)
    del_headers = [
        "College ID",
        "College Name",
        "CSV Course ID",
        "CSV Course Name",
        "Degree Name",
        "Specialization",
        "Source Checks Performed",
        "Official Website Verification Status",
        "CollegeDunia Verification Status",
        "Evidence and Source URLs",
        "Reason for Possible Deletion",
        "Confidence",
        "Review Status",
    ]
    del_rows = [
        [
            d.college_id,
            d.college_name,
            d.csv_course_id,
            d.csv_course_name,
            d.degree_name,
            d.specialization,
            d.source_checks_performed,
            d.official_website_verification_status,
            d.collegedunia_verification_status,
            d.evidence_and_source_urls,
            d.reason_for_possible_deletion,
            d.confidence,
            d.review_status,
        ]
        for d in bundle.deletions
    ]
    _write_formatted_sheet(wb_del, "Course_Deletions", del_headers, del_rows, int_cols={0, 2})
    _add_common_sheets(wb_del, bundle, include_ai_usage=include_ai_usage)
    saved_del_path = _safe_save_workbook(wb_del, del_path)

    counts = {
        "Course_Additions": len(bundle.additions),
        "Course_Deletions": len(bundle.deletions),
        "Summary": len(bundle.college_summaries),
        "Manual_Review": len(bundle.manual_reviews),
        "Evidence_Log": len(bundle.evidence_logs),
        "Fee_Entries": len(bundle.fee_entries),
        "CD_Unverified_Candidates": len(bundle.cd_unverified_candidates),
        "Data_Dictionary": len(DATA_DICTIONARY_ROWS) + (1 if include_ai_usage else 0),
    }
    if include_ai_usage:
        counts["AI_Usage_Report"] = len(bundle.ai_usage_rows)
    logger.info("Exported Excel workbooks to %s and %s (%s)", saved_add_path, saved_del_path, counts)
    return ExcelExportResult(
        additions_xlsx_path=saved_add_path,
        deletions_xlsx_path=saved_del_path,
        sheet_counts=counts,
    )


def export_stage8_workbooks(
    bundle: AuditDiffBundle,
    *,
    output_dir: Path,
    additions_filename: str = "Course_Additions_Stage8.xlsx",
    deletions_filename: str = "Course_Deletions_Stage8.xlsx",
) -> ExcelExportResult:
    """Export Stage 8 AI workbooks with AI_Usage_Report without overwriting Stage 7 files."""
    return export_audit_workbooks(
        bundle,
        output_dir=output_dir,
        additions_filename=additions_filename,
        deletions_filename=deletions_filename,
        include_ai_usage=True,
    )
