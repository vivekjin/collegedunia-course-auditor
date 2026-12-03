"""Offline Stage 8A unit & integration tests (persistence, resume, cumulative budget, Stage 8 Excel)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest
from openpyxl import load_workbook

import main as cli_main
import httpx
import pymupdf
from src.ai.course_extractor import (
    PROMPT_VERSION as EXTRACTOR_PROMPT_VERSION,
    ChunkExtractionOutput,
    ExtractedCourseEntry,
    chunk_official_evidence,
)
from src.ai.course_matcher import (
    MATCHER_PROMPT_VERSION,
    AmbiguousPairDecision,
    BatchMatchDecisions,
    match_college_courses,
)
from src.ai.llm_provider import (
    GeminiProvider,
    LLMBudgetExceededError,
    LLMBudgetTracker,
    LLMDiskCache,
    MockLLMProvider,
)
from src.audit.diff_engine import build_college_diff, run_diff_from_storage
from src.audit.state_store import StateStore
from src.config import Settings
from src.reporting.excel_exporter import export_audit_workbooks, export_stage8_workbooks
from src.scrapers.collegedunia import scrape_collegedunia_college
from src.scrapers.official_site import (
    _extract_courses_and_fees_from_pdf,
    _extract_courses_from_html,
    _score_priority_link,
    classify_fee_table_entry,
    crawl_official_website,
)
from src.scrapers.pdf_extractor import extract_pdf_bytes
from src.utils.browser import PoliteHttpFetcher
from src.utils.retry import RetryPolicy


def _write_test_parquet(parquet_path: Path) -> None:
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        [
            {
                "college_id": 101,
                "college_name": "Alpha College",
                "state_name": "Tamil Nadu",
                "city_name": "Chennai",
                "course_id": 1001,
                "course_name": "Bachelor of Science [B.Sc] (Mathematics)",
                "courses_could_be": "Full Time",
                "level": "Graduation",
                "course_count": 1,
                "duplicate_classification": "unique",
                "duplicate_group_id": "",
                "duplicate_diff_details": "",
            },
            {
                "college_id": 102,
                "college_name": "Beta Institute",
                "state_name": "Telangana",
                "city_name": "Hyderabad",
                "course_id": 2001,
                "course_name": "Bachelor of Commerce [B.Com] (Banking Management)",
                "courses_could_be": "Full Time",
                "level": "Graduation",
                "course_count": 1,
                "duplicate_classification": "unique",
                "duplicate_group_id": "",
                "duplicate_diff_details": "",
            },
        ]
    )
    df.to_parquet(parquet_path, index=False)


def _write_cached_html(pages_dir: Path, college_id: int, url: str, body_html: str) -> None:
    col_dir = pages_dir / str(college_id)
    col_dir.mkdir(parents=True, exist_ok=True)
    html_file = col_dir / "page_1.html"
    html_file.write_text(body_html, encoding="utf-8")
    meta_file = col_dir / "page_1.meta.json"
    meta_file.write_text(
        json.dumps(
            {
                "status_code": 200,
                "requested_url": url,
                "final_url": url,
                "retrieved_at": "2026-11-27T10:00:00Z",
            }
        ),
        encoding="utf-8",
    )


def test_sqlite_schema_migration_and_full_ai_metadata_persistence(tmp_path: Path) -> None:
    """Verify legacy DB upgrade and persistence of all required Stage 8 AI fields."""
    db_path = tmp_path / "legacy_audit.db"
    # Simulate an older pre-Stage-8 schema missing new Stage 8 columns
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE colleges (
            college_id INTEGER PRIMARY KEY,
            college_name TEXT NOT NULL,
            state_name TEXT NOT NULL,
            city_name TEXT NOT NULL,
            course_count INTEGER NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            attempts INTEGER NOT NULL DEFAULT 0,
            error_message TEXT,
            created_at TEXT NOT NULL,
            started_at TEXT,
            completed_at TEXT,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE ai_extracted_courses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            college_id INTEGER NOT NULL,
            course_name TEXT NOT NULL,
            degree_name TEXT,
            specialization TEXT,
            degree_level TEXT,
            study_mode TEXT,
            duration_years REAL,
            academic_year TEXT,
            department TEXT,
            admission_availability TEXT,
            year_wise_fees_json TEXT,
            evidence_snippet TEXT NOT NULL,
            confidence TEXT NOT NULL,
            needs_manual_review INTEGER NOT NULL DEFAULT 0,
            review_reason TEXT,
            source_url TEXT NOT NULL,
            page_title TEXT,
            pdf_page_number INTEGER,
            retrieved_at TEXT NOT NULL
        );
        CREATE TABLE course_match_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            college_id INTEGER NOT NULL,
            classification TEXT NOT NULL,
            csv_course_id INTEGER,
            csv_course_name TEXT,
            collegedunia_course_name TEXT,
            official_course_name TEXT,
            study_mode TEXT,
            similarity_score REAL,
            used_llm INTEGER NOT NULL DEFAULT 0,
            reason TEXT NOT NULL,
            evidence_urls_json TEXT,
            created_at TEXT NOT NULL
        );
        """
    )
    conn.close()

    store = StateStore(db_path)
    store.populate_colleges(
        pd.DataFrame(
            [
                {
                    "college_id": 101,
                    "college_name": "Alpha College",
                    "state_name": "Tamil Nadu",
                    "city_name": "Chennai",
                    "course_count": 1,
                }
            ]
        )
    )
    store.save_ai_stage6_results(
        college_id=101,
        extracted_courses=[
            {
                "course_name": "B.Sc. Computer Science",
                "normalized_course_name": "B.Sc (Computer Science)",
                "degree_name": "B.Sc",
                "specialization": "Computer Science",
                "degree_level": "UG",
                "study_mode": "Full Time",
                "evidence_snippet": "B.Sc. Computer Science - 3 Years",
                "confidence": "high",
                "extraction_status": "grounded",
                "needs_manual_review": False,
                "source_url": "https://alpha.edu/courses.pdf",
                "pdf_page_number": 3,
                "model_name": "gemini-2.5-flash",
                "prompt_version": EXTRACTOR_PROMPT_VERSION,
                "input_tokens": 420,
                "output_tokens": 110,
                "estimated_cost_usd": 0.000401,
                "retrieved_at": "2026-11-27T10:00:00Z",
            }
        ],
        match_results=[
            {
                "classification": "equivalent_different_naming",
                "csv_course_id": 1001,
                "csv_course_name": "Bachelor of Science [B.Sc] (Mathematics)",
                "normalized_course_name": "B.Sc (Mathematics)",
                "official_course_name": "B.Sc Mathematics Honours",
                "study_mode": "Full Time",
                "similarity_score": 84.5,
                "used_llm": True,
                "match_status": "completed",
                "reason": "Same UG Science programme.",
                "evidence_snippet": "B.Sc Mathematics Honours - 3 Years",
                "evidence_urls": ["https://alpha.edu/courses.pdf"],
                "pdf_page_number": 2,
                "model_name": "gemini-2.5-flash",
                "prompt_version": MATCHER_PROMPT_VERSION,
                "input_tokens": 180,
                "output_tokens": 45,
                "estimated_cost_usd": 0.000167,
            }
        ],
        counts_by_classification={"equivalent_different_naming": 1},
        usage_summary={
            "model_name": "gemini-2.5-flash",
            "prompt_version": f"{EXTRACTOR_PROMPT_VERSION}+{MATCHER_PROMPT_VERSION}",
            "stage_status": "completed",
            "api_calls": 2,
            "cache_hits": 1,
            "retries_count": 1,
            "failed_calls": 0,
            "input_tokens": 600,
            "output_tokens": 155,
            "estimated_cost_usd": 0.000568,
            "budget_remaining": 18,
            "errors": [],
        },
    )

    ext_rows = store.get_ai_extracted_courses(101)
    assert len(ext_rows) == 1
    assert ext_rows[0]["normalized_course_name"] == "B.Sc (Computer Science)"
    assert ext_rows[0]["extraction_status"] == "grounded"
    assert ext_rows[0]["pdf_page_number"] == 3
    assert ext_rows[0]["model_name"] == "gemini-2.5-flash"
    assert ext_rows[0]["prompt_version"] == EXTRACTOR_PROMPT_VERSION
    assert ext_rows[0]["input_tokens"] == 420
    assert ext_rows[0]["output_tokens"] == 110
    assert ext_rows[0]["estimated_cost_usd"] == pytest.approx(0.000401)

    match_rows = store.get_course_match_results(101)
    assert len(match_rows) == 1
    assert match_rows[0]["normalized_course_name"] == "B.Sc (Mathematics)"
    assert match_rows[0]["match_status"] == "completed"
    assert match_rows[0]["evidence_snippet"] == "B.Sc Mathematics Honours - 3 Years"
    assert match_rows[0]["pdf_page_number"] == 2
    assert match_rows[0]["model_name"] == "gemini-2.5-flash"
    assert match_rows[0]["prompt_version"] == MATCHER_PROMPT_VERSION
    assert match_rows[0]["input_tokens"] == 180
    assert match_rows[0]["output_tokens"] == 45

    usage_rows = store.get_ai_usage_logs([101])
    assert len(usage_rows) == 1
    assert usage_rows[0]["api_calls"] == 2
    assert usage_rows[0]["cache_hits"] == 1
    assert usage_rows[0]["retries_count"] == 1
    assert usage_rows[0]["budget_remaining"] == 18
    assert store.is_ai_college_completed(
        101,
        model_name="gemini-2.5-flash",
        prompt_version=f"{EXTRACTOR_PROMPT_VERSION}+{MATCHER_PROMPT_VERSION}",
    )


def test_cumulative_budget_cap_cache_reuse_and_partial_resume(tmp_path: Path) -> None:
    """Verify 1 shared cumulative budget across colleges/stages plus zero-duplication resume."""
    parquet_path = tmp_path / "data" / "output" / "cleaned_courses.parquet"
    _write_test_parquet(parquet_path)

    pages_dir = tmp_path / "cache" / "pages"
    _write_cached_html(
        pages_dir,
        101,
        "https://alpha.edu/programmes",
        "<html><body><h1>Courses</h1><p>B.Sc (Mathematics) - 3 Years Full Time</p></body></html>",
    )
    # Give college 102 two chunks (> 5500 chars) so cumulative budget of 2 calls interrupts mid-college 102
    para_a = "B.Com (Banking Services) - 3 Years Full Time " + ("Details of programme syllabus. " * 220)
    para_b = "M.Com (Finance) - 2 Years Full Time " + ("Postgraduate curriculum details. " * 80)
    _write_cached_html(
        pages_dir,
        102,
        "https://beta.edu/programmes",
        f"<html><body><h1>Programmes</h1><p>{para_a}</p><p>{para_b}</p></body></html>",
    )

    store = StateStore(tmp_path / "cache" / "audit.db")
    store.populate_from_parquet(parquet_path)
    items = [store.get_college(101), store.get_college(102)]
    assert all(i is not None for i in items)

    settings = Settings(
        project_root=tmp_path,
        input_csv_path=tmp_path / "data" / "input" / "customise_course.csv",
        output_dir=tmp_path / "data" / "output",
        cache_dir=tmp_path / "cache",
        audit_db_path=tmp_path / "cache" / "audit.db",
        pages_cache_dir=pages_dir,
        llm_cache_dir=tmp_path / "cache" / "llm",
        log_dir=tmp_path / "logs",
        llm_max_calls_per_run=2,
    )

    def responder(_sys: str, user_prompt: str, schema):
        if schema.__name__ == "ChunkExtractionOutput":
            if "B.Sc (Mathematics)" in user_prompt:
                return ChunkExtractionOutput(
                    courses=[
                        ExtractedCourseEntry(
                            course_name="B.Sc (Mathematics)",
                            degree_name="B.Sc",
                            specialization="Mathematics",
                            degree_level="UG",
                            study_mode="Full Time",
                            evidence_snippet="B.Sc (Mathematics) - 3 Years Full Time",
                            confidence="high",
                        )
                    ]
                )
            if "B.Com (Banking Services)" in user_prompt:
                return ChunkExtractionOutput(
                    courses=[
                        ExtractedCourseEntry(
                            course_name="B.Com Banking Services",
                            degree_name="B.Com",
                            specialization="Banking Services",
                            degree_level="UG",
                            study_mode="Full Time",
                            evidence_snippet="B.Com (Banking Services) - 3 Years Full Time",
                            confidence="high",
                        )
                    ]
                )
            return ChunkExtractionOutput(
                courses=[
                    ExtractedCourseEntry(
                        course_name="M.Com (Finance)",
                        degree_name="M.Com",
                        specialization="Finance",
                        degree_level="PG",
                        study_mode="Full Time",
                        evidence_snippet="M.Com (Finance) - 2 Years Full Time",
                        confidence="high",
                    )
                ]
            )
        return BatchMatchDecisions(
            decisions=[
                AmbiguousPairDecision(
                    pair_id="pair_0",
                    classification="equivalent_different_naming",
                    rationale="Banking Management and Banking Services match.",
                )
            ]
        )

    cache = LLMDiskCache(settings.llm_cache_dir)

    # Pass 1: Cumulative cap=2 across both colleges -> college 101 finishes (1 call), college 102 hits cap on chunk 2!
    tracker1 = LLMBudgetTracker(max_calls=2)
    provider1 = MockLLMProvider(responder=responder, cache=cache, budget=tracker1)
    counts1 = cli_main._run_stage6_ai_for_items(
        items,  # type: ignore[arg-type]
        store,
        parquet_path,
        settings,
        provider=provider1,
        resume=True,
    )
    assert tracker1.live_calls == 2 and tracker1.budget_remaining == 0
    assert counts1["completed"] == 1
    assert counts1["partial_budget"] == 1

    logs_pass1 = {r["college_id"]: r for r in store.get_ai_usage_logs([101, 102])}
    assert logs_pass1[101]["stage_status"] == "completed"
    assert logs_pass1[101]["api_calls"] == 1
    assert logs_pass1[101]["budget_remaining"] == 1
    assert logs_pass1[102]["stage_status"] == "partial_budget"
    assert logs_pass1[102]["api_calls"] == 1
    assert logs_pass1[102]["budget_remaining"] == 0

    # Pass 2 (--resume with cap=20): college 101 skipped completely, college 102 reuses chunk 1 from cache (1 cache hit)
    # and spends only 2 new calls (chunk 2 extraction + borderline matching) with zero duplicate SQLite rows!
    tracker2 = LLMBudgetTracker(max_calls=20)
    provider2 = MockLLMProvider(responder=responder, cache=cache, budget=tracker2)
    counts2 = cli_main._run_stage6_ai_for_items(
        items,  # type: ignore[arg-type]
        store,
        parquet_path,
        settings,
        provider=provider2,
        resume=True,
    )
    assert counts2["skipped_completed"] == 1
    assert counts2["completed"] == 1
    assert tracker2.cache_hits == 1
    assert tracker2.live_calls == 2
    assert tracker2.budget_remaining == 18

    ext_102 = store.get_ai_extracted_courses(102)
    assert [c["course_name"] for c in ext_102] == ["B.Com Banking Services", "M.Com (Finance)"]
    logs_pass2 = {r["college_id"]: r for r in store.get_ai_usage_logs([101, 102])}
    assert logs_pass2[102]["stage_status"] == "completed"
    assert logs_pass2[102]["cache_hits"] == 1
    assert logs_pass2[102]["api_calls"] == 3  # Cumulative across Pass 1 (1) + Pass 2 (2)
    assert logs_pass2[102]["last_run_api_calls"] == 2
    assert logs_pass2[102]["last_run_cache_hits"] == 1

    # Pass 3 (Export Stage 8 workbooks alongside untouched Stage 7.5 workbooks)
    stage7_res = export_audit_workbooks(
        run_diff_from_storage(college_ids=[101, 102], store=store, parquet_path=parquet_path),
        output_dir=settings.output_dir,
    )
    stage8_bundle = run_diff_from_storage(college_ids=[101, 102], store=store, parquet_path=parquet_path)
    stage8_res = export_stage8_workbooks(stage8_bundle, output_dir=settings.output_dir)

    assert stage7_res.additions_xlsx_path.name == "Course_Additions.xlsx"
    assert stage8_res.additions_xlsx_path.name == "Course_Additions_Stage8.xlsx"
    assert stage8_res.deletions_xlsx_path.name == "Course_Deletions_Stage8.xlsx"
    assert "AI_Usage_Report" not in load_workbook(stage7_res.additions_xlsx_path).sheetnames

    wb8 = load_workbook(stage8_res.additions_xlsx_path)
    assert "AI_Usage_Report" in wb8.sheetnames
    ws_ai = wb8["AI_Usage_Report"]
    headers = [ws_ai.cell(row=1, column=i).value for i in range(1, ws_ai.max_column + 1)]
    assert headers[:9] == [
        "College ID",
        "College Name",
        "API Calls",
        "Cache Hits",
        "Input Tokens",
        "Output Tokens",
        "Estimated Cost (USD)",
        "Errors & Retries",
        "Budget Remaining",
    ]
    assert ws_ai.max_row == 3  # Header + 2 colleges (101, 102)


def test_default_budget_cap_is_20_and_missing_key_guard_blocks_live_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure default cap stays 20 and missing GEMINI_API_KEY fails before any network attempt."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
    settings = Settings(
        project_root=tmp_path,
        input_csv_path=tmp_path / "missing.csv",
        output_dir=tmp_path / "output",
        cache_dir=tmp_path / "cache",
        audit_db_path=tmp_path / "cache" / "audit.db",
        pages_cache_dir=tmp_path / "cache" / "pages",
        llm_cache_dir=tmp_path / "cache" / "llm",
        log_dir=tmp_path / "logs",
        gemini_api_key="",
    )
    assert settings.llm_max_calls_per_run == 20
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiProvider(api_key=settings.gemini_api_key, model_name=settings.gemini_model)


def test_stage8a1_pdf_priority_filters_sls_feedback_and_mamc_admin_notices(tmp_path: Path) -> None:
    """Regression: Symbiosis feedback/ATR and MAMC ceremony/date-sheet PDFs must never beat fee/catalogue PDFs."""
    sls_feedback = _score_priority_link(
        "",
        "https://www.symlaw.ac.in/assets/pdf/program%20structure/1.4.2_SLSP_Stakeholder_feedback_2022-2023_10125.pdf",
    )
    sls_atr = _score_priority_link(
        "Feedback Analysis & ATR",
        "https://www.symlaw.ac.in/assets/pdf/program%20structure/1.4.1_SLS-P_010125_2020_2021_Feedback_Analysis&ATR.pdf",
    )
    sls_refund = _score_priority_link("Refund Policy", "https://www.symlaw.ac.in/assets/pdf/refund-policy.pdf")
    sls_prog_pdf = _score_priority_link(
        "Programme Structure BA LLB",
        "https://www.symlaw.ac.in/assets/pdf/program%20structure/PS_SLS, PuneB.A. LL.B. (Hons)_2024-29.pdf",
    )
    fergusson_fee = _score_priority_link(
        "Fee Structure Self Finance",
        "https://fergusson.edu/wp-content/uploads/2026/08/Fees-Structure-Self-Finance-2026-27.pdf",
    )
    mamc_ceremony = _score_priority_link(
        "Consequent upon the completion of Orientation Program of MBBS",
        "https://mamc.delhi.gov.in/sites/default/files/mamc/marquee-files/white_coat_ceremony.pdf",
    )
    mamc_datesheet = _score_priority_link(
        "Date-Sheet for Practical Exam",
        "https://mamc.delhi.gov.in/sites/default/files/mamc/news_files/date_sheet_of_suppl._practical_exam_of_pg_md_ms.pdf",
    )
    mamc_captcha = _score_priority_link(
        "Get new captcha!",
        "https://mamc.delhi.gov.in/image-captcha-refresh/webform_submission_mamc_feedback_node_10803_add_form",
    )

    assert sls_feedback < 0
    assert sls_atr < 0
    assert sls_refund < 0
    assert mamc_ceremony < 0
    assert mamc_datesheet < 0
    assert mamc_captcha < 0
    assert sls_prog_pdf > 100
    assert fergusson_fee > 100

    # Simulate crawl with max_pdfs=2: genuine fee & programme structure PDFs must be chosen over feedback/ATR PDFs
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "B.A. LL.B. (Hons) Programme Structure - 5 Years Full Time")
    sample_pdf = doc.tobytes()
    doc.close()

    home_html = """
    <html><head><title>Symbiosis Law School, Pune</title></head><body>
      <h1>Symbiosis Law School Pune</h1>
      <a href="/assets/pdf/program%20structure/1.4.2_SLSP_Stakeholder_feedback_2022-2023_10125.pdf">Feedback 2023</a>
      <a href="/assets/pdf/program%20structure/1.4.1_SLS-P_Feedback_Analysis&ATR.pdf">ATR 2021</a>
      <a href="/assets/pdf/program%20structure/PS_SLS_BALLB_2024-29.pdf">BA LLB Programme Structure</a>
      <a href="/assets/pdf/Fees-Structure-2026-27.pdf">Fee Structure 2026-27</a>
    </body></html>
    """
    fetched_pdfs: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/robots.txt"):
            return httpx.Response(404)
        if url == "https://www.symlaw.ac.in/":
            return httpx.Response(200, text=home_html)
        if url.endswith(".pdf"):
            fetched_pdfs.append(url)
            return httpx.Response(200, content=sample_pdf, headers={"content-type": "application/pdf"})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    fetcher = PoliteHttpFetcher(
        cache_pages_dir=tmp_path / "pages",
        rate_limit_delay_seconds=0.0,
        retry_policy=RetryPolicy(max_retries=0),
        transport=transport,
        sleep_fn=lambda _s: None,
    )
    with fetcher:
        crawl = crawl_official_website(
            college_id=9127,
            college_name="Symbiosis Law School",
            city_name="Pune",
            state_name="Maharashtra",
            official_website_url="https://www.symlaw.ac.in/",
            fetcher=fetcher,
            max_pages=4,
            max_pdfs=2,
        )
    assert len(fetched_pdfs) == 2
    assert all("Stakeholder_feedback" not in u and "ATR" not in u for u in fetched_pdfs)
    assert len(crawl.pdf_records) == 2


def test_stage8a1_ocr_unavailable_reliable_low_conf_and_manual_review(tmp_path: Path) -> None:
    """Verify safe OCR workflow: never fabricate fees; low/unavailable OCR routes to Manual_Review."""
    # Build a synthetic scanned-like PDF containing an embedded raster image with zero text layer
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=200)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), 0)
    pix.set_rect(pix.irect, (200, 200, 200))
    page.insert_image(pymupdf.Rect(10, 10, 100, 100), pixmap=pix)
    scanned_pdf_bytes = doc.tobytes()
    doc.close()

    # 1. OCR disabled / unavailable
    r_unavail = extract_pdf_bytes(
        scanned_pdf_bytes,
        source_url="https://fergusson.edu/scan-fees.pdf",
        retrieved_at="2026-11-27T12:00:00Z",
        enable_ocr=False,
    )
    assert r_unavail.status == "ocr_required"
    assert r_unavail.is_scanned_ocr_required is True
    assert r_unavail.ocr_status == "ocr_unavailable"
    assert r_unavail.pages[0].extraction_source == "ocr_unavailable"

    # Diff engine must route scanned PDF to Manual_Review with provenance
    diff_unavail = build_college_diff(
        college_id=1284,
        college_name="Fergusson College",
        csv_records=[],
        collegedunia_courses=[],
        collegedunia_cutoffs=[],
        official_courses=[],
        official_fees=[],
        official_pdfs=[
            {
                "pdf_url": r_unavail.source_url,
                "pdf_title": r_unavail.title,
                "page_count": r_unavail.page_count,
                "extraction_status": r_unavail.status,
                "is_scanned_ocr_required": r_unavail.is_scanned_ocr_required,
                "error_message": r_unavail.error_message,
                "retrieved_at": r_unavail.retrieved_at,
            }
        ],
        ai_extracted_courses=[],
        official_site_status="crawl_partial",
        collegedunia_status="scrape_partial",
        collegedunia_url="https://collegedunia.com/college/1284",
        official_website_url="https://fergusson.edu/",
    )
    assert any("scan-fees.pdf" in m.source_urls and "OCR" in m.reason for m in diff_unavail.manual_reviews)

    # 2. OCR runner returns reliable text (78% confidence -> extracted, but flagged verify manually)
    r_ok = extract_pdf_bytes(
        scanned_pdf_bytes,
        source_url="https://fergusson.edu/scan-fees.pdf",
        retrieved_at="2026-11-27T12:00:00Z",
        ocr_runner=lambda _png, _p: ("B.Sc (Computer Science)\nSemester Fee Rs. 45,000", 78.0),
    )
    assert r_ok.status == "extracted"
    assert r_ok.ocr_status == "ocr_completed"
    assert r_ok.pages[0].extraction_source == "ocr"
    assert r_ok.pages[0].ocr_confidence == pytest.approx(78.0)
    assert r_ok.pages[0].needs_manual_review is True

    # 3. OCR runner returns low confidence -> discard untrusted text, do not fabricate fees
    r_low = extract_pdf_bytes(
        scanned_pdf_bytes,
        source_url="https://fergusson.edu/scan-fees.pdf",
        retrieved_at="2026-11-27T12:00:00Z",
        ocr_runner=lambda _png, _p: ("garbled 99999", 22.0),
    )
    assert r_low.status == "ocr_required"
    assert r_low.ocr_status == "ocr_low_confidence"
    assert r_low.is_scanned_ocr_required is True
    assert r_low.pages[0].extraction_source == "ocr_unreliable"


def test_stage8a1_mamc_medical_degrees_and_robots_respect(tmp_path: Path) -> None:
    """Verify MAMC MBBS, MD/MS, Diploma, M.Ch extraction while strictly honoring robots.txt Disallow."""
    home_html = """
    <html><head><title>Maulana Azad Medical College</title></head><body>
      <h1>Maulana Azad Medical College</h1>
      <p>New Delhi, Delhi NCR</p>
      <a href="/mamc/courses-offered">Courses Offered</a>
      <a href="/mamc/private-disallowed">Disallowed Courses</a>
    </body></html>
    """
    courses_html = """
    <html><head><title>Courses Offered | MAMC</title></head><body><main>
      <table>
        <tr><th>Name of the Course</th><th>No. of Seats</th></tr>
        <tr><td>Undergraduate (M.B.B.S.)</td><td>250</td></tr>
        <tr><td>Postgraduate (MD/MS)</td><td>153</td></tr>
        <tr><td>Postgraduate (DIPLOMA)</td><td>23</td></tr>
        <tr><td>Post-Doctoral (M. Ch.)</td><td>4</td></tr>
      </table>
    </main></body></html>
    """
    fetched: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        fetched.append(url)
        if url.endswith("/robots.txt"):
            return httpx.Response(200, text="User-agent: *\nDisallow: /mamc/private-disallowed\n")
        if url == "https://mamc.delhi.gov.in/":
            return httpx.Response(200, text=home_html)
        if url == "https://mamc.delhi.gov.in/mamc/courses-offered":
            return httpx.Response(200, text=courses_html)
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    fetcher = PoliteHttpFetcher(
        cache_pages_dir=tmp_path / "pages",
        rate_limit_delay_seconds=0.0,
        retry_policy=RetryPolicy(max_retries=0),
        transport=transport,
        sleep_fn=lambda _s: None,
    )
    with fetcher:
        crawl = crawl_official_website(
            college_id=10720,
            college_name="Maulana Azad Medical College",
            city_name="New Delhi",
            state_name="Delhi NCR",
            official_website_url="https://mamc.delhi.gov.in/",
            fetcher=fetcher,
            max_pages=6,
            max_pdfs=2,
        )

    assert "https://mamc.delhi.gov.in/mamc/private-disallowed" not in fetched
    degs = {c.degree_name for c in crawl.courses}
    assert {"MBBS", "MD/MS", "Diploma", "M.Ch"}.issubset(degs)


def test_stage8a1_persistent_sqlite_budget_across_resume_and_retries(tmp_path: Path) -> None:
    """CRITICAL: Verify SQLite budget ledger persists across --resume, counts retries, ignores cache hits, and keeps cap=20."""
    db_path = tmp_path / "cache" / "audit.db"
    cache = LLMDiskCache(tmp_path / "cache" / "llm")

    # 1. Verify default max_calls stays 20 in fresh ledger and cannot be silently bypassed on re-init
    store1 = StateStore(db_path)
    t_default = LLMBudgetTracker(max_calls=20, ledger=store1, ledger_scope="default_check")
    assert t_default.budget_remaining == 20

    # 2. Verify retries consume budget slots and cap stops BEFORE retry #4 when max_calls=3
    class RetryModels:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, *, model, contents, config):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("429 rate limit")

            class U:
                prompt_token_count = 50
                candidates_token_count = 10
                total_token_count = 60

            class R:
                text = json.dumps({"courses": []})
                usage_metadata = U()

            return R()

    models_obj = RetryModels()

    class FakeClient:
        models = models_obj

    tracker_run1 = LLMBudgetTracker(max_calls=3, ledger=store1, ledger_scope="stage8_live")
    gem1 = GeminiProvider(
        api_key="dummy-key",
        model_name="gemini-2.5-flash",
        cache=cache,
        budget=tracker_run1,
        client_factory=lambda _k, _t: FakeClient(),
        sleep_fn=lambda _s: None,
    )
    # Prompt 1: attempt 1 fails (429) -> retry attempt 2 succeeds => consumes 2 live calls, retries_count=1
    res1 = gem1.generate_structured(
        system_prompt="sys", user_prompt="chunk_one", response_schema=ChunkExtractionOutput
    )
    assert res1.ok
    assert models_obj.calls == 2
    assert tracker_run1.live_calls == 2
    assert tracker_run1.retries_count == 1
    assert tracker_run1.budget_remaining == 1

    # Cache hit on identical prompt_1 must NOT consume a live call!
    res_cached = gem1.generate_structured(
        system_prompt="sys", user_prompt="chunk_one", response_schema=ChunkExtractionOutput
    )
    assert res_cached.from_cache
    assert tracker_run1.live_calls == 2
    assert tracker_run1.cache_hits == 1

    # 3. Simulate a brand new process execution (`main.py --resume`): new StateStore & LLMBudgetTracker!
    store2 = StateStore(db_path)
    # Even if a caller asks for max_calls=20, persisted cap=3 is enforced and live_calls=2 MUST NOT reset to 0!
    tracker_run2 = LLMBudgetTracker(max_calls=20, ledger=store2, ledger_scope="stage8_live")
    assert tracker_run2.live_calls == 2
    assert tracker_run2.budget_remaining == 1

    # Prompt 2 hits 429 on attempt 1 (consumes final 3rd slot), then retry MUST raise LLMBudgetExceededError BEFORE calling API a 4th time!
    class Always429Models:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, *, model, contents, config):
            self.calls += 1
            raise RuntimeError("429 quota exceeded")

    always_429 = Always429Models()

    class Client429:
        models = always_429

    gem2 = GeminiProvider(
        api_key="dummy-key",
        model_name="gemini-2.5-flash",
        cache=cache,
        budget=tracker_run2,
        client_factory=lambda _k, _t: Client429(),
        sleep_fn=lambda _s: None,
    )
    with pytest.raises(LLMBudgetExceededError):
        gem2.generate_structured(
            system_prompt="sys", user_prompt="chunk_two", response_schema=ChunkExtractionOutput
        )
    assert always_429.calls == 1  # Stopped BEFORE sending retry request #4!
    persisted = store2.get_budget_ledger("stage8_live")
    assert persisted is not None
    assert persisted["live_calls"] == 3
    assert persisted["max_calls"] == 3
    # Attempt 1 on chunk_one retried once (1); retry on chunk_two was blocked BEFORE sending API call!
    assert persisted["retries_count"] == 1

    # 4. Also verify main._run_stage6_ai_for_items honours persisted budget across separate CLI invocations
    parquet_path = tmp_path / "data" / "output" / "cleaned_courses.parquet"
    _write_test_parquet(parquet_path)
    _write_cached_html(
        tmp_path / "cache" / "pages",
        101,
        "https://alpha.edu/programmes",
        "<html><body><h1>Courses</h1><p>B.Sc (Mathematics) - 3 Years Full Time</p></body></html>",
    )
    _write_cached_html(
        tmp_path / "cache" / "pages",
        102,
        "https://beta.edu/programmes",
        "<html><body><h1>Programmes</h1><p>B.Com (Banking) - 3 Years Full Time</p></body></html>",
    )
    store2.populate_from_parquet(parquet_path)
    items = [store2.get_college(101), store2.get_college(102)]
    settings_cli = Settings(
        project_root=tmp_path,
        input_csv_path=tmp_path / "data" / "input" / "customise_course.csv",
        output_dir=tmp_path / "data" / "output",
        cache_dir=tmp_path / "cache",
        audit_db_path=db_path,
        pages_cache_dir=tmp_path / "cache" / "pages",
        llm_cache_dir=tmp_path / "cache" / "llm",
        log_dir=tmp_path / "logs",
        llm_max_calls_per_run=1,
    )
    # Run 1 spends the 1 allowed call in ledger scope='stage8_mock'
    res_cli_1 = cli_main._run_stage6_ai_for_items(
        [items[0]],  # type: ignore[list-item]
        store2,
        parquet_path,
        settings_cli,
        use_mock=True,
        resume=True,
    )
    assert res_cli_1["completed"] == 1
    assert store2.get_budget_ledger("stage8_mock")["live_calls"] == 1  # type: ignore[index]

    # Run 2 with --resume MUST NOT reset ledger even if settings asks for max_calls=20: blocks college 102 immediately!
    settings_cli_resumed = Settings(**{**settings_cli.__dict__, "llm_max_calls_per_run": 20})
    res_cli_2 = cli_main._run_stage6_ai_for_items(
        items,  # type: ignore[arg-type]
        StateStore(db_path),
        parquet_path,
        settings_cli_resumed,
        use_mock=True,
        resume=True,
    )
    assert res_cli_2["skipped_completed"] == 1
    assert res_cli_2["partial_budget"] == 1
    assert StateStore(db_path).get_budget_ledger("stage8_mock")["live_calls"] == 1  # type: ignore[index]


def test_stage8a1_strict_additions_missing_flags_and_cd_sheet(tmp_path: Path) -> None:
    """Fixes 1 & 2: Course_Additions holds ONLY official-verified courses; missing mode/fees flagged cleanly."""
    b = build_college_diff(
        college_id=8801,
        college_name="Strict Business Rules Institute",
        csv_records=[],
        collegedunia_courses=[
            {
                "course_name": "B.Sc (Artificial Intelligence)",
                "course_url": "https://collegedunia.com/college/8801/bsc-ai",
                "fee_text": "Rs. 50,000",
                "study_mode": "Full Time",
                "retrieved_at": "2026-11-28T00:00:00Z",
            }
        ],
        collegedunia_cutoffs=[],
        official_courses=[
            {
                "course_name": "M.Tech (Data Science)",
                "degree_name": "M.Tech",
                "specialization": "Data Science",
                "degree_level": "PG",
                "study_mode": "Unknown",
                "academic_year": "2026-27",
                "source_url": "https://strict.edu/mtech",
                "evidence_type": "html_page",
                "retrieved_at": "2026-11-28T00:00:00Z",
            }
        ],
        official_fees=[],
        official_pdfs=[],
        ai_extracted_courses=[],
        official_site_status="crawl_ok",
        collegedunia_status="scrape_ok",
        collegedunia_url="https://collegedunia.com/college/8801",
        official_website_url="https://strict.edu/",
    )

    # 1. Official-site course enters Course_Additions EVEN with missing study_mode/fees, flagged cleanly
    assert [a.course_name for a in b.additions] == ["M.Tech (Data Science)"]
    row = b.additions[0]
    assert row.review_status == "Official-Site Addition (Manual Review Required)"
    assert "study_mode_unknown" in row.missing_fields_flags
    assert "fees_missing" in row.missing_fields_flags

    # 2. CollegeDunia-only candidate stays OUT of Course_Additions and in CD_Unverified_Candidates + Manual_Review
    assert [c.course_name for c in b.cd_unverified_candidates] == ["B.Sc (Artificial Intelligence)"]
    assert any(m.collegedunia_course_name == "B.Sc (Artificial Intelligence)" for m in b.manual_reviews)

    res = export_audit_workbooks(b, output_dir=tmp_path)
    wb = load_workbook(res.additions_xlsx_path)
    assert "CD_Unverified_Candidates" in wb.sheetnames
    add_hdrs = [wb["Course_Additions"].cell(1, i).value for i in range(1, wb["Course_Additions"].max_column + 1)]
    assert "Missing Fields / Flags" in add_hdrs
    assert wb["CD_Unverified_Candidates"].max_row == 2
    assert wb["CD_Unverified_Candidates"].cell(2, 3).value == "B.Sc (Artificial Intelligence)"


def test_stage8a1_contextual_study_mode_heading_table_and_no_guessing(tmp_path: Path) -> None:
    """Fix 3: Section/banner/title study modes propagate locally without guessing mixed/absent modes."""
    mixed_html = """
    <html><head><title>Programmes | Tech University (Apply Online)</title></head><body><main>
      <h1>Academic Programmes - Apply Online</h1>
      <p>Admissions open 2026 via online application portal.</p>
      <h2>Part-Time M.Tech Programmes</h2>
      <table>
        <tr><th>Programme</th><th>Duration</th></tr>
        <tr><td>M.Tech (Data Science)</td><td>3 Years</td></tr>
        <tr><td>M.Tech (Robotics) - Executive</td><td>3 Years</td></tr>
      </table>
      <h2>Full-Time / Regular B.Tech Programmes</h2>
      <ul>
        <li>B.Tech (Computer Science)</li>
      </ul>
      <h2>Postgraduate Programmes</h2>
      <ul>
        <li>M.Sc (Physics)</li>
      </ul>
      <h2>Full-Time &amp; Part-Time Ph.D. Programmes</h2>
      <ul>
        <li>Ph.D. (Chemistry)</li>
      </ul>
    </main></body></html>
    """
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Regular Programme Fee Schedule 2026-27")
    sample_pdf = doc.tobytes()
    doc.close()

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/robots.txt"):
            return httpx.Response(404)
        if url == "https://techuni.edu.in/":
            return httpx.Response(
                200,
                text="<html><title>Tech University, Pune</title><body><h1>Tech University Pune</h1><a href='/programmes'>Programmes</a></body></html>",
            )
        if url == "https://techuni.edu.in/programmes":
            return httpx.Response(200, text=mixed_html)
        if url.endswith(".pdf"):
            return httpx.Response(200, content=sample_pdf)
        return httpx.Response(404)

    fetcher = PoliteHttpFetcher(
        cache_pages_dir=tmp_path / "pages",
        rate_limit_delay_seconds=0.0,
        retry_policy=RetryPolicy(max_retries=0),
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _s: None,
    )
    with fetcher:
        crawl = crawl_official_website(
            college_id=8802,
            college_name="Tech University",
            city_name="Pune",
            state_name="Maharashtra",
            official_website_url="https://techuni.edu.in/",
            fetcher=fetcher,
            max_pages=4,
            max_pdfs=1,
        )

    modes_by_name = {c.course_name: c.study_mode for c in crawl.courses}
    assert modes_by_name["M.Tech (Data Science)"] == "Part Time"
    assert modes_by_name["M.Tech (Robotics) - Executive"] == "Part Time"
    assert modes_by_name["B.Tech (Computer Science)"] == "Full Time"
    # No heading mode & mixed "Apply Online" portal text MUST stay 'Unknown', never guessed!
    assert modes_by_name["M.Sc (Physics)"] == "Unknown"
    assert modes_by_name["Ph.D. (Chemistry)"] == "Unknown"

    # Also test CollegeDunia section heading vs portal "Apply Online" exclusion
    cd_base = "https://collegedunia.com/college/8802-tech-university-pune"
    cd_courses_html = """
    <html><body>
      <h2>Part-Time M.Tech Courses (Apply Online)</h2>
      <div>
        <a href="/college/8802-tech-university-pune/mtech-ai">M.Tech AI</a>
      </div>
      <h2>Other Degree Courses</h2>
      <div>
        <a href="/college/8802-tech-university-pune/ba-history">BA History</a>
      </div>
    </body></html>
    """
    def cd_handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if u.endswith("/robots.txt"):
            return httpx.Response(404)
        if u == cd_base:
            return httpx.Response(200, text=f"<html><title>Tech University</title><body><a href='{cd_base}/courses-fees'>Courses</a></body></html>")
        if u == f"{cd_base}/courses-fees":
            return httpx.Response(200, text=cd_courses_html)
        return httpx.Response(404)

    with PoliteHttpFetcher(
        cache_pages_dir=tmp_path / "cd_pages",
        rate_limit_delay_seconds=0.0,
        retry_policy=RetryPolicy(max_retries=0),
        transport=httpx.MockTransport(cd_handler),
        sleep_fn=lambda _s: None,
    ) as cd_fetcher:
        cd_res = scrape_collegedunia_college(college_id=8802, collegedunia_url=cd_base, fetcher=cd_fetcher)
    cd_modes = {c.course_name: c.study_mode for c in cd_res.courses}
    assert cd_modes["M.Tech AI"] == "Part Time"
    assert cd_modes["BA History"] is None  # 'Apply Online' did not falsely force 'Online'!


def test_stage8a1_fee_linking_parent_isolation_and_multi_mode_merge() -> None:
    """Fix 4: Bare parent degree does not inherit specialized tracks' fees; duplicate course titles merge cleanly."""
    b = build_college_diff(
        college_id=8803,
        college_name="Fee Linking & Merge Institute",
        csv_records=[],
        collegedunia_courses=[],
        collegedunia_cutoffs=[],
        official_courses=[
            {
                "course_name": "M.Tech",
                "degree_name": "M.Tech",
                "specialization": None,
                "degree_level": "PG",
                "study_mode": "Full Time",
                "source_url": "https://fee.edu/prog",
                "evidence_type": "html_page",
                "retrieved_at": "2026-11-28T00:00:00Z",
            },
            # Duplicate title across two pages: page 1 has snippet + duration, page 2 adds academic_year
            {
                "course_name": "B.Sc (Physics)",
                "degree_name": "B.Sc",
                "specialization": "Physics",
                "degree_level": "UG",
                "study_mode": "Full Time",
                "duration_text": "3 Years",
                "source_url": "https://fee.edu/ug",
                "evidence_type": "html_page",
                "retrieved_at": "2026-11-28T00:00:00Z",
            },
            {
                "course_name": "B.Sc (Physics)",
                "degree_name": "B.Sc",
                "specialization": "Physics",
                "degree_level": "UG",
                "study_mode": "Full Time",
                "academic_year": "2026-27",
                "source_url": "https://fee.edu/fees.pdf",
                "pdf_page_number": 4,
                "evidence_type": "official_pdf",
                "retrieved_at": "2026-11-28T00:00:00Z",
            },
        ],
        official_fees=[
            {
                "course_or_program": "M.Tech (VLSI Design)",
                "specialization": "VLSI Design",
                "amount_text": "INR 95,000",
                "amount_inr": 95000.0,
                "currency": "INR",
                "academic_year": "2026-27",
                "billing_period": "semester",
                "fee_category": "tuition",
                "needs_manual_review": False,
                "evidence_type": "official_pdf",
                "source_url": "https://fee.edu/fees.pdf",
                "pdf_page_number": 2,
                "retrieved_at": "2026-11-28T00:00:00Z",
                "entry_classification": "actual_course",
                "linked_degree": "M.Tech",
            },
            {
                "course_or_program": "B.Sc (Physics)",
                "specialization": "Physics",
                "amount_text": "INR 25,000",
                "amount_inr": 25000.0,
                "currency": "INR",
                "academic_year": "2026-27",
                "billing_period": "annual",
                "fee_category": "tuition",
                "needs_manual_review": False,
                "evidence_type": "official_pdf",
                "source_url": "https://fee.edu/fees.pdf",
                "pdf_page_number": 4,
                "retrieved_at": "2026-11-28T00:00:00Z",
                "entry_classification": "actual_course",
                "linked_degree": "B.Sc",
            },
        ],
        official_pdfs=[],
        ai_extracted_courses=[],
        official_site_status="crawl_ok",
        collegedunia_status="scrape_ok",
        collegedunia_url="https://collegedunia.com/college/8803",
        official_website_url="https://fee.edu/",
    )

    by_name = {a.course_name: a for a in b.additions}
    # Bare M.Tech MUST NOT absorb VLSI Design's 95,000 fee!
    assert by_name["M.Tech"].year_wise_fees is None
    assert "fees_missing" in by_name["M.Tech"].missing_fields_flags

    # Duplicate B.Sc (Physics) merged metadata from both pages cleanly (duration + academic_year + pdf page + both URLs + fee)
    phys = by_name["B.Sc (Physics)"]
    assert phys.duration == "3 Years"
    assert phys.academic_year == "2026-27"
    assert phys.pdf_page_number == 4
    assert "25000" in (phys.year_wise_fees or "")
    assert "https://fee.edu/ug" in phys.source_url and "https://fee.edu/fees.pdf" in phys.source_url


def test_stage8a1_cutoff_link_destination_validation_and_evidence_log(tmp_path: Path) -> None:
    """Fix 5: Cutoff destination links classify valid/broken/inaccessible/not_checked cleanly and log status."""
    base = "https://collegedunia.com/college/8804-cutoff-college-pune"
    cutoff_html = """
    <html><body>
      <h2>Cutoffs 2026 &amp; 2025</h2>
      <a href="https://collegedunia.com/college/8804-cutoff-college-pune/cutoff-ok-2026">Cutoff 2026 Working</a>
      <a href="https://collegedunia.com/college/8804-cutoff-college-pune/cutoff-404-2025">Cutoff 2025 Missing</a>
      <a href="https://collegedunia.com/college/8804-cutoff-college-pune/cutoff-403-2025">Cutoff 2025 Forbidden</a>
    </body></html>
    """
    broken_only_base = "https://collegedunia.com/college/8805-broken-cutoff-pune"
    broken_only_html = """
    <html><body>
      <a href="https://collegedunia.com/college/8805-broken-cutoff-pune/cutoff-404-2026">Broken Cutoff 2026</a>
    </body></html>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if u.endswith("/robots.txt"):
            return httpx.Response(200, text="User-agent: *\nDisallow: /college/8804-cutoff-college-pune/cutoff-403-2025\n")
        if u == base:
            return httpx.Response(200, text="<html><title>Cutoff College</title><body><a href='/college/8804-cutoff-college-pune/cutoff'>Cutoff</a></body></html>")
        if u == f"{base}/courses-fees":
            return httpx.Response(200, text="<html><body></body></html>")
        if u == f"{base}/cutoff":
            return httpx.Response(200, text=cutoff_html)
        if u.endswith("cutoff-ok-2026"):
            return httpx.Response(200, text="<html><body>Cutoff 2026 Ranks</body></html>")
        if u == broken_only_base:
            return httpx.Response(200, text="<html><title>Broken Cutoff College</title><body><a href='/college/8805-broken-cutoff-pune/cutoff'>Cutoff</a></body></html>")
        if u == f"{broken_only_base}/courses-fees":
            return httpx.Response(200, text="<html><body></body></html>")
        if u == f"{broken_only_base}/cutoff":
            return httpx.Response(200, text=broken_only_html)
        return httpx.Response(404)

    with PoliteHttpFetcher(
        cache_pages_dir=tmp_path / "pages",
        rate_limit_delay_seconds=0.0,
        retry_policy=RetryPolicy(max_retries=0),
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _s: None,
    ) as fetcher:
        res_mixed = scrape_collegedunia_college(college_id=8804, collegedunia_url=base, fetcher=fetcher)
        res_broken = scrape_collegedunia_college(college_id=8805, collegedunia_url=broken_only_base, fetcher=fetcher)

    by_link = {c.link_text: c for c in res_mixed.cutoffs_2025_2026}
    assert by_link["Cutoff 2026 Working"].validation_status == "valid"
    assert by_link["Cutoff 2026 Working"].http_status_code == 200
    assert by_link["Cutoff 2025 Missing"].validation_status == "broken"
    assert by_link["Cutoff 2025 Missing"].http_status_code == 404
    assert by_link["Cutoff 2025 Forbidden"].validation_status == "inaccessible"
    assert res_mixed.cutoff_check_status == "verified_cutoff_link"

    # When NO discovered candidate cutoff link resolves, status must NOT claim 'verified_cutoff_link'!
    assert res_broken.cutoff_check_status == "candidate_links_broken"
    assert res_broken.cutoffs_2025_2026[0].validation_status == "broken"

    # Persist into SQLite and verify Evidence_Log preserves full cutoff validation status!
    store = StateStore(tmp_path / "audit.db")
    store.populate_colleges(
        pd.DataFrame([{"college_id": 8804, "college_name": "Cutoff College", "state_name": "Maharashtra", "city_name": "Pune", "course_count": 0}])
    )
    store.mark_in_progress(8804)
    store.save_collegedunia_scrape(
        college_id=8804,
        collegedunia_url=res_mixed.collegedunia_url,
        scrape_status=res_mixed.status,
        official_website_url=None,
        courses=[],
        cutoffs=[
            {
                "academic_year": c.academic_year,
                "link_text": c.link_text,
                "cutoff_url": c.cutoff_url,
                "course_or_category": c.course_or_category,
                "source_url": c.source_url,
                "retrieved_at": c.retrieved_at,
                "validation_status": c.validation_status,
                "http_status_code": c.http_status_code,
                "validation_reason": c.validation_reason,
            }
            for c in res_mixed.cutoffs_2025_2026
        ],
        cutoff_check_status=res_mixed.cutoff_check_status,
        cutoff_check_reason=res_mixed.cutoff_check_reason,
    )
    stored_cutoffs = store.get_scraped_cutoffs(8804)
    assert any(r["validation_status"] == "valid" and r["http_status_code"] == 200 for r in stored_cutoffs)

    b_ev = build_college_diff(
        college_id=8804,
        college_name="Cutoff College",
        csv_records=[],
        collegedunia_courses=[],
        collegedunia_cutoffs=stored_cutoffs,
        official_courses=[],
        official_fees=[],
        official_pdfs=[],
        ai_extracted_courses=[],
        official_site_status="not_run",
        collegedunia_status="scrape_ok",
        collegedunia_url=base,
        official_website_url=None,
    )
    cut_evs = [e for e in b_ev.evidence_logs if e.source_type == "collegedunia_cutoff"]
    assert len(cut_evs) == 3
    assert any("link=valid (200)" in e.extraction_status for e in cut_evs)
    assert any("link=broken (404)" in e.extraction_status for e in cut_evs)
    assert any("link=inaccessible" in e.extraction_status for e in cut_evs)


def test_stage8a3_symbiosis_fee_precision_rejects_curriculum_codes_and_preserves_inr_usd_fees(tmp_path: Path) -> None:
    """Stage 8A.3 A: Reject curriculum codes/credits/marks as fees while keeping genuine INR/USD fee tables."""
    # 1. HTML curriculum tables with 'Course', 'Marks', 'Credits', 'Hours' must NEVER trigger 'rs' substring fee parsing
    curriculum_html = """
    <html><head><title>BA LL.B. (Hons.) | Symbiosis Law School</title></head><body>
      <h1>Symbiosis Law School Pune</h1>
      <h2>Bachelor of Arts and Bachelor of Laws (B.A. LL.B.)</h2>
      <h2>Semester I Curriculum</h2>
      <table>
        <tr><th>Catalog Course Code</th><th>Course Code</th><th>Course Title</th><th>Credit</th><th>Continuous Assessment</th><th>Term End Examination</th><th>Total Marks</th></tr>
        <tr><td>T1470</td><td>0101250101</td><td>Law of Torts including MV Accident</td><td>4</td><td>40</td><td>60</td><td>100</td></tr>
        <tr><td>T6752</td><td>0101250102</td><td>Jurisprudence</td><td>4</td><td>40</td><td>60</td><td>100</td></tr>
      </table>
      <h2>Classification of Credits</h2>
      <table>
        <tr><th>Category of Courses</th><th>Total</th></tr>
        <tr><td>Compulsory Core Credits</td><td>163</td></tr>
        <tr><td>Grand Total Credits</td><td>203</td></tr>
      </table>
    </body></html>
    """
    html_courses, html_fees = _extract_courses_from_html(
        curriculum_html,
        college_id=9127,
        source_url="https://www.symlaw.ac.in/academics-ba-llb.php",
        retrieved_at="2026-11-30T00:00:00Z",
    )
    assert html_fees == []
    assert any(c.degree_name == "LLB" for c in html_courses)

    # 2. PDF with real Page 2 fee lines/tables (INR + US$) and Page 4 curriculum table
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Programme Structure B.A. LL.B. (Hons.) 2024-29")
    p2 = doc.new_page()
    p2.insert_text((50, 60), "Approved Fee Structure - Indian Students (Amount in INR)")
    p2.insert_text((50, 90), "Academic Fees (Per Annum) Rs. 5,06,000")
    p2.insert_text((50, 120), "Institute Deposit (Refundable) Rs. 20,000")
    p2.insert_text((50, 160), "International Students (Amount in US$)")
    p2.insert_text((50, 190), "Academic Fees (Per Annum) $8,900")
    p2.insert_text((50, 220), "Academic Fees (Per Annum) to be paid (A) $1,300")
    p4 = doc.new_page()
    # Draw an explicit bordered table for curriculum codes/marks
    p4.draw_rect(pymupdf.Rect(40, 50, 540, 140))
    for x in (130, 240, 420, 480):
        p4.draw_line((x, 50), (x, 140))
    for y in (80, 110):
        p4.draw_line((40, y), (540, y))
    p4.insert_text((45, 70), "Catalog Code")
    p4.insert_text((135, 70), "Course Code")
    p4.insert_text((245, 70), "Course Title")
    p4.insert_text((425, 70), "Credit")
    p4.insert_text((485, 70), "Total Marks")
    p4.insert_text((45, 100), "T1470")
    p4.insert_text((135, 100), "0101250101")
    p4.insert_text((245, 100), "Constitutional Law")
    p4.insert_text((425, 100), "4")
    p4.insert_text((485, 100), "100")
    p4.insert_text((45, 130), "T6752")
    p4.insert_text((135, 130), "0101250102")
    p4.insert_text((245, 130), "Administrative Law")
    p4.insert_text((425, 130), "4")
    p4.insert_text((485, 130), "100")
    pdf_bytes = doc.tobytes()
    doc.close()

    pdf_res = extract_pdf_bytes(
        pdf_bytes,
        source_url="https://www.symlaw.ac.in/assets/pdf/programme-structure-ba-llb-2024-29.pdf",
        retrieved_at="2026-11-30T00:00:00Z",
    )
    _pdf_courses, pdf_fees = _extract_courses_and_fees_from_pdf(pdf_res, college_id=9127)
    amounts = {round(f.amount_inr or 0) for f in pdf_fees}
    assert 506000 in amounts
    assert 20000 in amounts
    assert 8900 in amounts
    assert 1300 in amounts
    assert 1470 not in amounts
    assert 6752 not in amounts
    assert 101250101 not in amounts
    assert 101250102 not in amounts
    assert any(f.currency == "USD" and round(f.amount_inr or 0) == 8900 for f in pdf_fees)
    assert any(f.entry_classification == "unclassified" and f.needs_manual_review for f in pdf_fees)


def test_stage8a3_mamc_notices_circulars_bonds_not_promoted_to_courses() -> None:
    """Stage 8A.3 B: Notice, circular, surety bond, and bulletin titles must stay out of official_courses."""
    mamc_html = """
    <html><head><title>Courses & Admissions | Maulana Azad Medical College</title></head><body>
      <main>
        <h1>Maulana Azad Medical College</h1>
        <ul>
          <li>Undergraduate (M.B.B.S.)</li>
          <li>Postgraduate (MD/MS)</li>
          <li>Postgraduate (DIPLOMA)</li>
          <li>Post-Doctoral (M. Ch.)</li>
          <li><a href="/files/surety_bond_2022.pdf">Surety Bond Under Graduate Courses (MBBS/BDS) Admission -2022</a></li>
          <li><a href="/files/boi_ug_2022.pdf">Bulletin of Information (BOI) Under Graduate Courses (MBBS/BDS) Admission -2022</a></li>
          <li><a href="/files/circular_2022.pdf">Circular: Academic session MBBS course for year 2021,shall commence from 14th Feb.2022</a></li>
          <li><a href="/files/instr_2021.pdf">Instruction for MBBS Counselling / Admission Year -2021</a></li>
          <li><a href="/files/boi_ug_2021.pdf">Bulletin of Information (BOI) Under Graduate Courses (MBBS/BDS) Admission -2021</a></li>
          <li><a href="/files/list_docs.pdf">List of documents to submitted in MBBS, admission 2019</a></li>
          <li><a href="/files/adm_notif.pdf">Admission Notification for MBBS Session 2019-20</a></li>
          <li><a href="/files/pg_instr.pdf">Instruction for admission in PG- MD/MS/Diploma Course -2022 351.59 KB Download</a></li>
        </ul>
      </main>
    </body></html>
    """
    courses, _fees = _extract_courses_from_html(
        mamc_html,
        college_id=10720,
        source_url="https://mamc.delhi.gov.in/mamc/courses-offered",
        retrieved_at="2026-11-30T00:00:00Z",
    )
    names = [c.course_name for c in courses]
    assert names == [
        "Undergraduate (M.B.B.S.)",
        "Postgraduate (MD/MS)",
        "Postgraduate (DIPLOMA)",
        "Post-Doctoral (M. Ch.)",
    ]
    cls_bond, _d, reason = classify_fee_table_entry("Surety Bond Under Graduate Courses (MBBS/BDS) Admission -2022")
    assert cls_bond == "unclassified"
    assert "notice" in (reason or "").lower() or "bond" in (reason or "").lower()


def test_stage8a3_avvm_chunk_priority_excludes_external_allotment_pdf(tmp_path: Path) -> None:
    """Stage 8A.3 C: chunk_official_evidence must exclude cutoff allotment lists and rank fee/programme docs first."""
    college_dir = tmp_path / "pages" / "1"
    college_dir.mkdir(parents=True, exist_ok=True)

    # 1. Alphabetically earlier third-party MBA cutoff allotment list PDF
    allot_doc = pymupdf.open()
    for pno in range(1, 5):
        pg = allot_doc.new_page()
        pg.insert_text((50, 60), f"PROVISIONAL ALLOTMENT LIST MBA 2025 Page {pno} Candidate Name Rank")
    (college_dir / "docs_MBA-PROVISIONAL-ALLOTMENT-LIST-2025.pdf").write_bytes(allot_doc.tobytes())
    allot_doc.close()
    (college_dir / "docs_MBA-PROVISIONAL-ALLOTMENT-LIST-2025.pdf.meta.json").write_text(
        json.dumps(
            {
                "status_code": 200,
                "requested_url": "https://static.tn-mbamca.com/docs/MBA-PROVISIONAL-ALLOTMENT-LIST-2025.pdf",
                "final_url": "https://static.tn-mbamca.com/docs/MBA-PROVISIONAL-ALLOTMENT-LIST-2025.pdf",
                "retrieved_at": "2026-11-30T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    # 2. AVVM genuine fee structure PDF
    fee_doc = pymupdf.open()
    pg_fee = fee_doc.new_page()
    pg_fee.insert_text((50, 60), "AVVM Sri Pushpam College Fee Structure 2024-25 B.Sc Mathematics Rs. 15,000")
    (college_dir / "public_pdf_Fees_Structure_2024_2025.pdf").write_bytes(fee_doc.tobytes())
    fee_doc.close()
    (college_dir / "public_pdf_Fees_Structure_2024_2025.pdf.meta.json").write_text(
        json.dumps(
            {
                "status_code": 200,
                "requested_url": "https://avvmspc.ac.in/public/pdf/Fees_Structure_2024_2025.pdf",
                "final_url": "https://avvmspc.ac.in/public/pdf/Fees_Structure_2024_2025.pdf",
                "retrieved_at": "2026-11-30T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    # 3. AVVM genuine programmes HTML
    (college_dir / "programmes_123456.html").write_text(
        "<html><head><title>Programmes</title></head><body><h1>Programmes Offered</h1><p>B.Sc Physics, B.Com, M.Sc Chemistry</p></body></html>",
        encoding="utf-8",
    )
    (college_dir / "programmes_123456.meta.json").write_text(
        json.dumps(
            {
                "status_code": 200,
                "requested_url": "https://avvmspc.ac.in/programmes",
                "final_url": "https://avvmspc.ac.in/programmes",
                "retrieved_at": "2026-11-30T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    chunks = chunk_official_evidence(college_id=1, pages_cache_dir=tmp_path / "pages", max_chunks=6)
    urls = [c.source_url for c in chunks]
    assert not any("tn-mbamca.com" in u or "ALLOTMENT" in u for u in urls)
    assert urls[0] == "https://avvmspc.ac.in/public/pdf/Fees_Structure_2024_2025.pdf"
    assert "https://avvmspc.ac.in/programmes" in urls


def test_stage8a4_symbiosis_nav_feedback_filtered_and_linked_pdf_extracted(tmp_path: Path) -> None:
    """Stage 8A.4 A: Navigation/feedback anchors stay evidence-only while real PDF/page courses extract cleanly."""
    pdf_doc = pymupdf.open()
    pg = pdf_doc.new_page()
    pg.insert_text((50, 60), "Symbiosis Law School, Pune")
    pg.insert_text((50, 85), "Bachelor of Arts and Bachelor of Laws (Honours)")
    pg.insert_text((50, 110), "Programme Structure 2026-2031")
    pg.insert_text((50, 135), "B.A. LL.B. (Hons) 2026-2031")
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()

    struct_html = """
    <html><head><title>Programme Structure | Symbiosis Law School, Pune</title></head><body><main>
      <h1>Symbiosis Law School Pune</h1>
      <h2>LL.B.</h2>
      <h3>click here to view LL.B. Program structure</h3>
      <h2>Stakeholder Feedback BA LLB</h2>
      <h3>click here to view Stakeholder Feedback BA LLB</h3>
      <h3>Academics LL.B</h3>
      <h3>3 Years LL.B. Admission Process</h3>
      <a href="/assets/pdf/programme-structure-ba-llb-2026-31.pdf">Click here to view BA LLB Programme structure</a>
    </main></body></html>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if u.endswith("/robots.txt"):
            return httpx.Response(404)
        if u == "https://www.symlaw.ac.in/":
            return httpx.Response(
                200,
                text="<html><title>Symbiosis Law School, Pune</title><body><a href='/program-structure.php'>Programme Structure</a></body></html>",
            )
        if u == "https://www.symlaw.ac.in/program-structure.php":
            return httpx.Response(200, text=struct_html)
        if u.endswith("programme-structure-ba-llb-2026-31.pdf"):
            return httpx.Response(200, content=pdf_bytes)
        return httpx.Response(404)

    with PoliteHttpFetcher(
        cache_pages_dir=tmp_path / "pages",
        rate_limit_delay_seconds=0.0,
        retry_policy=RetryPolicy(max_retries=0),
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _s: None,
    ) as fetcher:
        crawl = crawl_official_website(
            college_id=9127,
            college_name="Symbiosis Law School",
            city_name="Pune",
            state_name="Maharashtra",
            official_website_url="https://www.symlaw.ac.in/",
            fetcher=fetcher,
        )

    names = [c.course_name for c in crawl.courses]
    for bad in (
        "click here to view LL.B. Program structure",
        "Stakeholder Feedback BA LLB",
        "click here to view Stakeholder Feedback BA LLB",
        "Academics LL.B",
        "3 Years LL.B. Admission Process",
    ):
        assert bad not in names
    assert "LL.B." in names
    assert any(
        c.evidence_type == "official_pdf" and "Bachelor of Arts and Bachelor of Laws" in c.course_name and c.pdf_page_number == 1
        for c in crawl.courses
    )
    assert any(p.pdf_url.endswith("programme-structure-ba-llb-2026-31.pdf") for p in crawl.pdf_records)


def test_stage8a4_fergusson_admission_notices_and_category_headings_excluded(tmp_path: Path) -> None:
    """Stage 8A.4 B: Exclude notice/category headings while extracting real courses from course tables."""
    html = """
    <html><head><title>Fergusson College, Pune</title></head><body><main>
      <h1>Fergusson College</h1>
      <h2>Diploma &amp; Certifications</h2>
      <li>M.Sc. Data Science Admissions (2nd Round) Notice</li>
      <li>*Important* M.Sc. Computer Applications - #rd Round Notice 2026-27</li>
      <h3>M.Sc. Programs</h3>
      <table>
        <tr><th>Sr. No.</th><th>Course Name</th><th>Contact Email ID for Query</th></tr>
        <tr><td>1</td><td>M.Sc. Data Science</td><td>pg@fergusson.edu</td></tr>
        <tr><td>2</td><td>M.Sc. Computer Applications</td><td>pgca@fergusson.edu</td></tr>
        <tr><td>3</td><td>B.Sc Botany (Grant-in–Aid)</td><td>bot@fergusson.edu</td></tr>
        <tr><td>4</td><td>B.Voc. Fashion Technology</td><td>bvoc@fergusson.edu</td></tr>
      </table>
    </main></body></html>
    """
    courses, _fees = _extract_courses_from_html(
        html,
        college_id=1284,
        source_url="https://fergusson.edu/admission-helpdesk",
        retrieved_at="2026-11-30T00:00:00Z",
    )
    names = [c.course_name for c in courses]
    assert "Diploma & Certifications" not in names
    assert "M.Sc. Data Science Admissions (2nd Round) Notice" not in names
    assert "*Important* M.Sc. Computer Applications - #rd Round Notice 2026-27" not in names
    assert "M.Sc. Data Science" in names
    assert "M.Sc. Computer Applications" in names
    bot = next(c for c in courses if "Botany" in c.course_name)
    assert bot.degree_name == "B.Sc" and bot.specialization == "Botany"
    bvoc = next(c for c in courses if "Fashion Technology" in c.course_name)
    assert bvoc.degree_name == "B.Voc"

    # Generic umbrella heading 'M.Sc. Programs' must route to Manual_Review, never Course_Additions
    diff = build_college_diff(
        college_id=1284,
        college_name="Fergusson College",
        csv_records=[],
        collegedunia_courses=[],
        collegedunia_cutoffs=[],
        official_courses=[
            {
                "course_name": c.course_name,
                "degree_name": c.degree_name,
                "specialization": c.specialization,
                "degree_level": c.degree_level,
                "study_mode": c.study_mode,
                "duration_text": c.duration_text,
                "academic_year": c.academic_year,
                "evidence_type": c.evidence_type,
                "source_url": c.source_url,
                "pdf_page_number": c.pdf_page_number,
                "retrieved_at": c.retrieved_at,
                "needs_manual_review": c.needs_manual_review,
            }
            for c in courses
        ],
        official_fees=[],
        official_pdfs=[],
        ai_extracted_courses=[],
        official_site_status="crawl_ok",
        collegedunia_status="scrape_ok",
        collegedunia_url="https://collegedunia.com/college/1284",
        official_website_url="https://fergusson.edu/",
    )
    add_names = [a.course_name for a in diff.additions]
    assert "M.Sc. Programs" not in add_names
    assert "M.Sc. Data Science" in add_names


def test_stage8a4_mamc_surety_bond_stamp_paper_not_tuition_or_be_degree() -> None:
    """Stage 8A.4 C: Surety bond stamp paper amount must stay other_charges, never tuition or B.E. course."""
    doc = pymupdf.open()
    pg = doc.new_page()
    pg.insert_text((50, 60), "TO BE TYPED ON A NON-JUDICIAL STAMP PAPER OF RS. 100/-")
    pg.insert_text((50, 85), "SURETY BONDFOR MBBS/BDS COURSES")
    pg.insert_text((50, 115), "MBBS Annual Tuition Fee Rs. 15,000 per annum")
    pdf_bytes = doc.tobytes()
    doc.close()

    pdf_res = extract_pdf_bytes(
        pdf_bytes,
        source_url="https://mamc.delhi.gov.in/sites/default/files/mamc/pdf/surety-bond-2022_1.pdf",
        retrieved_at="2026-11-30T00:00:00Z",
    )
    courses, fees = _extract_courses_and_fees_from_pdf(pdf_res, college_id=10720)
    assert courses == []
    stamp_fee = next(f for f in fees if round(f.amount_inr or 0) == 100)
    assert stamp_fee.entry_classification == "refundable_or_other_charge"
    assert stamp_fee.fee_category == "other_charges"
    assert stamp_fee.linked_degree is None
    assert stamp_fee.needs_manual_review is True
    tuition_fee = next(f for f in fees if round(f.amount_inr or 0) == 15000)
    assert tuition_fee.fee_category == "tuition"


def test_stage8b_prepilot_estimator_exact_batch_ceiling(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Stage 8B.1: _estimate_stage6_usage must compute ceil(ambiguous_pairs / 15) batches without hardcoding."""
    import types

    db_path = tmp_path / "audit.db"
    parquet_path = tmp_path / "cleaned.parquet"
    pages_dir = tmp_path / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    store = StateStore(db_path)

    # Create 4 isolated colleges with exact counts of borderline CSV->official pairs (13, 21, 30, 31)
    # Using distinct names that land in RapidFuzz 60-92% band (same degree token + slightly reworded spec)
    rows = []
    for cid, pair_cnt in ((901, 13), (902, 21), (903, 30), (904, 31)):
        for i in range(pair_cnt):
            rows.append(
                {
                    "college_id": cid,
                    "college_name": f"Batch Test {cid}",
                    "state_name": "Maharashtra",
                    "city_name": "Pune",
                    "course_id": cid * 1000 + i,
                    "course_name": f"Bachelor of Science [B.Sc] (Applied Field Track Alpha {i:02d})",
                    "courses_could_be": "Full Time",
                    "level": "Graduation",
                    "course_count": pair_cnt,
                    "duplicate_classification": "unique",
                    "duplicate_group_id": "",
                    "duplicate_diff_details": "",
                }
            )
    pd.DataFrame(rows).to_parquet(parquet_path, index=False)
    store.populate_from_parquet(parquet_path)

    items = []
    for cid, pair_cnt in ((901, 13), (902, 21), (903, 30), (904, 31)):
        store.mark_in_progress(cid)
        store.save_official_site_crawl(
            college_id=cid,
            official_site_status="crawl_ok",
            verified_url=f"https://u{cid}.edu/",
            courses=[
                {
                    "course_name": f"B.Sc (Applied Field Stream Beta {i:02d})",
                    "degree_name": "B.Sc",
                    "specialization": f"Applied Field Stream Beta {i:02d}",
                    "degree_level": "UG",
                    "study_mode": "Full Time",
                    "duration_text": "3 Years",
                    "academic_year": "2026",
                    "evidence_type": "html_page",
                    "source_url": f"https://u{cid}.edu/prog",
                    "pdf_page_number": None,
                    "retrieved_at": "2026-11-30T00:00:00Z",
                }
                for i in range(pair_cnt)
            ],
            fees=[],
            pdf_records=[],
            manual_review_notes=[],
        )
        col = store.get_college(cid)
        assert col is not None
        items.append(col)

    cli_main._estimate_stage6_usage(
        items,
        store,
        parquet_path,
        pages_dir,
        model_name="gemini-2.5-flash",
        api_key_set=False,
        temperature=0.0,
        max_calls=20,
    )
    out = capsys.readouterr().out
    # chunks=0 for all 4 -> est_calls == match batches only: ceil(13/15)=1, ceil(21/15)=2, ceil(30/15)=2, ceil(31/15)=3
    assert "college_id=901" in out and "est_calls=1" in out
    assert "college_id=902" in out and "est_calls=2" in out
    assert "college_id=903" in out and "est_calls=2" in out
    assert "college_id=904" in out and "est_calls=3" in out
    assert "Total estimated calls=8" in out
    _ = types  # keep clean


def test_stage8b_prepilot_persisted_ai_match_integration_conflict_and_evidence(tmp_path: Path) -> None:
    """Stage 8B.2: Persisted AI match decisions integrate safely with deterministic results into Stage 8 Excel."""
    db_path = tmp_path / "audit.db"
    parquet_path = tmp_path / "cleaned.parquet"
    out_dir = tmp_path / "output"
    store = StateStore(db_path)

    csv_df = pd.DataFrame(
        [
            # Pair 1: deterministic borderline (60-92%) resolved by valid completed AI decision -> equivalent_different_naming
            {
                "college_id": 701,
                "college_name": "Integration College",
                "state_name": "Maharashtra",
                "city_name": "Pune",
                "course_id": 70101,
                "course_name": "Master of Science [M.Sc] (Computer Science & Engineering)",
                "courses_could_be": "Full Time",
                "level": "Post Graduation",
                "course_count": 4,
                "duplicate_classification": "unique",
                "duplicate_group_id": "",
                "duplicate_diff_details": "",
            },
            # Pair 2: deterministic different_specialization vs AI equivalent -> CONFLICT -> Manual_Review
            {
                "college_id": 701,
                "college_name": "Integration College",
                "state_name": "Maharashtra",
                "city_name": "Pune",
                "course_id": 70102,
                "course_name": "Bachelor of Arts [BA] (Mathematics)",
                "courses_could_be": "Full Time",
                "level": "Graduation",
                "course_count": 4,
                "duplicate_classification": "unique",
                "duplicate_group_id": "",
                "duplicate_diff_details": "",
            },
            # Pair 3: incomplete/failed AI match -> IGNORED
            {
                "college_id": 701,
                "college_name": "Integration College",
                "state_name": "Maharashtra",
                "city_name": "Pune",
                "course_id": 70103,
                "course_name": "Bachelor of Commerce [B.Com] (Accounting)",
                "courses_could_be": "Full Time",
                "level": "Graduation",
                "course_count": 4,
                "duplicate_classification": "unique",
                "duplicate_group_id": "",
                "duplicate_diff_details": "",
            },
            # Pair 4: unsupported AI target (not in persisted external records) -> IGNORED, never becomes deletion/addition
            {
                "college_id": 701,
                "college_name": "Integration College",
                "state_name": "Maharashtra",
                "city_name": "Pune",
                "course_id": 70104,
                "course_name": "Bachelor of Science [B.Sc] (Physics)",
                "courses_could_be": "Full Time",
                "level": "Graduation",
                "course_count": 4,
                "duplicate_classification": "unique",
                "duplicate_group_id": "",
                "duplicate_diff_details": "",
            },
        ]
    )
    csv_df.to_parquet(parquet_path, index=False)
    store.populate_from_parquet(parquet_path)
    store.mark_in_progress(701)
    store.save_official_site_crawl(
        college_id=701,
        official_site_status="crawl_ok",
        verified_url="https://int.edu/",
        courses=[
            {
                "course_name": "M.Sc. Computer Science Engineering Track",
                "degree_name": "M.Sc",
                "specialization": "Computer Science Engineering Track",
                "degree_level": "PG",
                "study_mode": "Full Time",
                "evidence_type": "html_page",
                "source_url": "https://int.edu/msc-cs",
                "retrieved_at": "2026-11-30T00:00:00Z",
            },
            {
                "course_name": "B.A. Botany",
                "degree_name": "BA",
                "specialization": "Botany",
                "degree_level": "UG",
                "study_mode": "Full Time",
                "evidence_type": "html_page",
                "source_url": "https://int.edu/ba-botany",
                "retrieved_at": "2026-11-30T00:00:00Z",
            },
        ],
        fees=[],
        pdf_records=[],
        manual_review_notes=[],
    )
    store.save_ai_stage6_results(
        college_id=701,
        extracted_courses=[],
        match_results=[
            {
                "classification": "equivalent_different_naming",
                "csv_course_id": 70101,
                "csv_course_name": "Master of Science [M.Sc] (Computer Science & Engineering)",
                "official_course_name": "M.Sc. Computer Science Engineering Track",
                "study_mode": "Full Time",
                "used_llm": True,
                "match_status": "completed",
                "reason": "AI confirmed same CS track naming.",
                "evidence_urls": ["https://int.edu/msc-cs"],
            },
            {
                "classification": "equivalent_different_naming",
                "csv_course_id": 70102,
                "csv_course_name": "Bachelor of Arts [BA] (Mathematics)",
                "official_course_name": "B.A. Botany",
                "study_mode": "Full Time",
                "used_llm": True,
                "match_status": "completed",
                "reason": "AI incorrectly claimed Mathematics == Botany.",
                "evidence_urls": ["https://int.edu/ba-botany"],
            },
            {
                "classification": "equivalent_different_naming",
                "csv_course_id": 70103,
                "csv_course_name": "Bachelor of Commerce [B.Com] (Accounting)",
                "official_course_name": "B.A. Botany",
                "study_mode": "Full Time",
                "used_llm": True,
                "match_status": "failed",
                "reason": "Timed out during LLM batch.",
                "evidence_urls": ["https://int.edu/ba-botany"],
            },
            {
                "classification": "possible_addition",
                "csv_course_id": 70104,
                "csv_course_name": "Bachelor of Science [B.Sc] (Physics)",
                "official_course_name": "Invented Quantum Degree",
                "study_mode": "Full Time",
                "used_llm": True,
                "match_status": "completed",
                "reason": "Unsupported course.",
                "evidence_urls": [],
            },
        ],
        counts_by_classification={"equivalent_different_naming": 2},
        usage_summary={
            "model_name": "gemini-2.5-flash",
            "prompt_version": "course_extractor_v1+course_matcher_v2",
            "stage_status": "completed",
            "api_calls": 1,
            "cache_hits": 0,
            "retries_count": 0,
            "failed_calls": 1,
            "input_tokens": 120,
            "output_tokens": 45,
            "estimated_cost_usd": 0.000149,
            "budget_remaining": 19,
            "errors": [],
        },
    )

    bundle = run_diff_from_storage(college_ids=[701], store=store, parquet_path=parquet_path)
    exp = export_stage8_workbooks(bundle, output_dir=out_dir, additions_filename="Course_Additions_Stage8Test.xlsx", deletions_filename="Course_Deletions_Stage8Test.xlsx")

    # 1. Resolved AI pair 70101 did NOT duplicate into Course_Additions and no hallucinated additions/deletions exist
    assert all(a.course_name != "M.Sc. Computer Science Engineering Track" for a in bundle.additions)
    assert all("Invented Quantum Degree" not in a.course_name for a in bundle.additions)
    assert bundle.deletions == ()

    # 2. Conflict on 70102 forced into Manual_Review preserving BOTH deterministic & AI outcomes
    wb = load_workbook(exp.additions_xlsx_path)
    ws_mr = wb["Manual_Review"]
    mr_headers = [ws_mr.cell(row=1, column=i).value for i in range(1, ws_mr.max_column + 1)]
    assert "Deterministic Result" in mr_headers
    assert "AI Match Outcome" in mr_headers
    assert "AI Match Status" in mr_headers
    det_col = mr_headers.index("Deterministic Result") + 1
    ai_col = mr_headers.index("AI Match Outcome") + 1
    status_col = mr_headers.index("AI Match Status") + 1
    id_col = mr_headers.index("CSV Course ID") + 1
    row_70102 = next(
        r for r in range(2, ws_mr.max_row + 1) if ws_mr.cell(row=r, column=id_col).value == 70102
    )
    assert ws_mr.cell(row=row_70102, column=det_col).value == "different_specialization"
    assert ws_mr.cell(row=row_70102, column=ai_col).value == "equivalent_different_naming"
    assert ws_mr.cell(row=row_70102, column=status_col).value == "conflict_flagged"

    # 3. Evidence_Log includes ai_course_match provenance
    assert any(e.source_type == "ai_course_match" and e.extraction_status == "ai_applied:equivalent_different_naming" for e in bundle.evidence_logs)
    assert any(e.source_type == "ai_course_match" and e.extraction_status == "ai_deterministic_conflict" for e in bundle.evidence_logs)
    assert any(e.source_type == "ai_course_match" and e.extraction_status == "ai_match_ignored_unsupported" for e in bundle.evidence_logs)


def test_stage8b_prepilot_cumulative_usage_reconciliation_and_retry_failure(tmp_path: Path) -> None:
    """Stage 8B.3: Retry->budget failure records failed_calls accurately and partial+resume sums reconcile with ledger."""
    import types

    store = StateStore(tmp_path / "audit.db")
    store.populate_colleges(
        pd.DataFrame([{"college_id": 601, "college_name": "Ledger U", "state_name": "TN", "city_name": "Chennai", "course_count": 0}])
    )
    # 1. Retry -> LLMBudgetExceededError on attempt 1 must record Attempt 0's failure while holding cap=1
    tracker = LLMBudgetTracker(max_calls=1, ledger=store, ledger_scope="stage8_live")

    class _AlwaysTimeoutModels:
        def generate_content(self, **_kw: object) -> object:
            raise TimeoutError("503 upstream timeout")

    provider = GeminiProvider(
        api_key="AIzaDummyKeyNeverSent",
        cache=None,
        budget=tracker,
        retry_policy=RetryPolicy(max_retries=1, base_delay_seconds=0.0),
        client_factory=lambda _k, _t: types.SimpleNamespace(models=_AlwaysTimeoutModels()),
        sleep_fn=lambda _s: None,
    )
    with pytest.raises(LLMBudgetExceededError):
        provider.generate_structured(
            system_prompt="s",
            user_prompt="u",
            response_schema=ChunkExtractionOutput,
            prompt_version="v1",
        )
    ledger_row = store.get_budget_ledger("stage8_live")
    assert ledger_row is not None
    assert ledger_row["live_calls"] == 1
    assert ledger_row["failed_calls"] == 1
    assert "TimeoutError" in str(ledger_row["errors_json"])

    # 2. Cumulative per-college usage accumulation across two partial passes + Stage 8 Excel distinction
    store.save_ai_usage_log(
        college_id=601,
        usage_summary={
            "model_name": "gemini-2.5-flash",
            "prompt_version": "v1",
            "stage_status": "partial_budget",
            "last_run_api_calls": 4,
            "last_run_cache_hits": 0,
            "last_run_retries_count": 1,
            "last_run_failed_calls": 1,
            "last_run_input_tokens": 1000,
            "last_run_output_tokens": 400,
            "last_run_estimated_cost_usd": 0.0013,
            "budget_remaining": 16,
            "errors": ["pass1 timeout"],
        },
    )
    store.save_ai_usage_log(
        college_id=601,
        usage_summary={
            "model_name": "gemini-2.5-flash",
            "prompt_version": "v1",
            "stage_status": "completed",
            "last_run_api_calls": 2,
            "last_run_cache_hits": 3,
            "last_run_retries_count": 0,
            "last_run_failed_calls": 0,
            "last_run_input_tokens": 600,
            "last_run_output_tokens": 200,
            "last_run_estimated_cost_usd": 0.00068,
            "budget_remaining": 14,
            "errors": [],
        },
    )
    row_601 = store.get_ai_usage_logs([601])[0]
    assert row_601["api_calls"] == 6
    assert row_601["last_run_api_calls"] == 2
    assert row_601["cache_hits"] == 3
    assert row_601["last_run_cache_hits"] == 3
    assert row_601["retries_count"] == 1
    assert row_601["failed_calls"] == 1
    assert row_601["input_tokens"] == 1600
    assert row_601["last_run_input_tokens"] == 600
    assert "pass1 timeout" in row_601["errors_json"]

    pq = tmp_path / "cleaned.parquet"
    _write_test_parquet(pq)
    b = run_diff_from_storage(college_ids=[601], store=store, parquet_path=pq)
    exp = export_stage8_workbooks(b, output_dir=tmp_path / "out", additions_filename="A.xlsx", deletions_filename="D.xlsx")
    wb = load_workbook(exp.additions_xlsx_path)
    ws = wb["AI_Usage_Report"]
    hdrs = [ws.cell(row=1, column=i).value for i in range(1, ws.max_column + 1)]
    assert ws.cell(row=2, column=hdrs.index("API Calls") + 1).value == 6
    assert ws.cell(row=2, column=hdrs.index("Current-Run API Calls") + 1).value == 2
    assert ws.cell(row=2, column=hdrs.index("Cumulative Retries") + 1).value == 1
    assert ws.cell(row=2, column=hdrs.index("Cumulative Failed Calls") + 1).value == 1


def test_stage8b_prepilot_concurrent_live_run_lock_and_cli_scope_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stage 8B.4: ExclusiveRunLock blocks concurrent live runs and --college-ids processes only explicit IDs."""
    from src.audit.state_store import ConcurrentRunLockError, ExclusiveRunLock

    lock_path = tmp_path / "cache" / "stage8_live.lock"
    with ExclusiveRunLock(lock_path):
        with pytest.raises(ConcurrentRunLockError):
            with ExclusiveRunLock(lock_path):
                pass

    # Re-acquiring succeeds cleanly after exit
    with ExclusiveRunLock(lock_path):
        pass

    # Verify CLI returns exit code 2 cleanly when another live run holds cache/stage8_live.lock
    parquet_path = tmp_path / "output" / "cleaned_courses.parquet"
    db_path = tmp_path / "cache" / "audit.db"
    _write_test_parquet(parquet_path)
    df3 = pd.read_parquet(parquet_path)
    extra = df3.iloc[:1].copy()
    extra["college_id"] = 103
    extra["college_name"] = "Gamma College"
    extra["course_id"] = 3001
    pd.concat([df3, extra], ignore_index=True).to_parquet(parquet_path, index=False)

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaDummyKeyNeverSent")
    monkeypatch.setattr(cli_main, "get_settings", lambda: Settings(
        project_root=tmp_path,
        input_csv_path=tmp_path / "missing.csv",
        output_dir=tmp_path / "output",
        cache_dir=tmp_path / "cache",
        pages_cache_dir=tmp_path / "cache" / "pages",
        llm_cache_dir=tmp_path / "cache" / "llm",
        audit_db_path=db_path,
        log_dir=tmp_path / "logs",
        llm_provider="gemini",
        gemini_api_key="AIzaDummyKeyNeverSent",
    ))

    with ExclusiveRunLock(lock_path):
        exit_code = cli_main.main(["--college-ids", "101", "--run-ai", "--db-path", str(db_path), "--parquet-path", str(parquet_path)])
        assert exit_code == 2

    # Explicit --college-ids 101 must leave college 102 and 103 completely untouched (0 usage logs for 102/103)
    store = StateStore(db_path)
    exit_mock = cli_main.main(["--college-ids", "101", "--run-ai", "--mock-ai", "--db-path", str(db_path), "--parquet-path", str(parquet_path)])
    assert exit_mock == 0
    assert len(store.get_ai_usage_logs([101])) == 1
    assert store.get_ai_usage_logs([102, 103]) == []


def test_stage8b_gemini_38_flash_config_sdk_schema_and_unknown_pricing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stage 8B model migration: gemini-3.8-flash config, SDK Pydantic schemas, and non-invented pricing."""
    from google.genai import _transformers as genai_tr, types as genai_types
    from src.ai.course_extractor import EXTRACTOR_SYSTEM_PROMPT
    from src.ai.course_matcher import MATCHER_SYSTEM_PROMPT
    from src.ai.llm_provider import estimate_cost_usd
    from src.config import get_settings

    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    (tmp_path / ".env").write_text(
        "LLM_PROVIDER=gemini\nGEMINI_API_KEY=AIzaDummyUnitKey\nGEMINI_MODEL=gemini-3.8-flash\nLLM_MAX_CALLS_PER_RUN=20\n",
        encoding="utf-8",
    )
    settings = get_settings(tmp_path)
    assert settings.gemini_model == "gemini-3.8-flash"
    assert settings.llm_max_calls_per_run == 20
    assert settings.llm_temperature == 0.0

    # Unknown gemini-3.8-flash pricing must return None rather than inventing numbers
    assert estimate_cost_usd("gemini-3.8-flash", 1000, 500) is None

    # Usage report row for unverified pricing must display N/A instead of 0.0
    pq = tmp_path / "cleaned.parquet"
    _write_test_parquet(pq)
    st = StateStore(tmp_path / "audit.db")
    st.populate_from_parquet(pq)
    st.save_ai_usage_log(
        college_id=101,
        usage_summary={
            "model_name": "gemini-3.8-flash",
            "prompt_version": "v1",
            "stage_status": "completed",
            "last_run_api_calls": 2,
            "last_run_cache_hits": 0,
            "last_run_retries_count": 0,
            "last_run_failed_calls": 0,
            "last_run_input_tokens": 1200,
            "last_run_output_tokens": 300,
            "last_run_estimated_cost_usd": None,
            "budget_remaining": 14,
            "errors": [],
        },
    )
    rep_b = run_diff_from_storage(college_ids=[101], store=st, parquet_path=pq)
    assert rep_b.ai_usage_rows[0].estimated_cost_usd is None
    assert rep_b.ai_usage_rows[0].input_tokens == 1200
    exp_u = export_stage8_workbooks(rep_b, output_dir=tmp_path / "out", additions_filename="U.xlsx", deletions_filename="UD.xlsx")
    wb_u = load_workbook(exp_u.additions_xlsx_path)
    ws_u = wb_u["AI_Usage_Report"]
    hdr_u = [ws_u.cell(row=1, column=i).value for i in range(1, ws_u.max_column + 1)]
    assert ws_u.cell(row=2, column=hdr_u.index("Estimated Cost (USD)") + 1).value == "N/A (unverified pricing)"
    assert ws_u.cell(row=2, column=hdr_u.index("Current-Run Cost (USD)") + 1).value == "N/A (unverified pricing)"

    provider = GeminiProvider(api_key=settings.gemini_api_key, cache=None)
    assert provider.model_name == "gemini-3.8-flash"

    # Offline SDK schema compatibility checks for both structured Pydantic outputs
    for sys_p, schema in (
        (EXTRACTOR_SYSTEM_PROMPT, ChunkExtractionOutput),
        (MATCHER_SYSTEM_PROMPT, BatchMatchDecisions),
    ):
        cfg = genai_types.GenerateContentConfig(
            system_instruction=sys_p,
            temperature=settings.llm_temperature,
            response_mime_type="application/json",
            response_schema=schema,
        )
        assert cfg.response_schema is schema
        converted = genai_tr.t_schema(provider._client._api_client, schema)
        assert converted is not None and converted.properties


def _make_fake_gemini_client(http_calls: list[dict], *, fail_exc: Exception | None = None, payload_json: str | None = None):
    """Build an offline fake google-genai client object that records every attempt."""

    class _UsageMeta:
        prompt_token_count = 100
        candidates_token_count = 40

    class _FakeResponse:
        def __init__(self, text: str) -> None:
            self.text = text
            self.parsed = None
            self.usage_metadata = _UsageMeta()

    class _FakeModels:
        def generate_content(self, *, model, contents, config):
            http_calls.append({"model": model, "contents": contents})
            if fail_exc is not None:
                raise fail_exc
            return _FakeResponse(
                payload_json
                or '{"courses":[],"warnings":[]}'
            )

    class _FakeClient:
        models = _FakeModels()

    return _FakeClient()


def test_stage8b1_global_vs_per_run_limit_enforced(tmp_path) -> None:
    """Verify min(global, per_run) enforcement and that _sync_from_row never inflates a lower cap."""
    from src.ai.llm_provider import RetryPolicy

    db_path = tmp_path / "audit.db"
    store = StateStore(db_path)

    # Pre-seed SQLite ledger at 7/20 (5 failed, 2 retries) just like production state
    for idx in range(7):
        allowed, _ = store.reserve_budget_slot("stage8_live", max_calls=20, is_retry=(idx in (2, 5)))
        assert allowed is True
        if idx < 5:
            store.record_budget_outcome("stage8_live", from_cache=False, failed=True, error="503", max_calls=20)
        else:
            store.record_budget_outcome("stage8_live", from_cache=False, input_tokens=50, output_tokens=20, max_calls=20)

    # 1) Requested lower global cap must NEVER be overwritten upward by SQLite max_calls=20
    capped_tracker = LLMBudgetTracker(max_calls=6, ledger=store, ledger_scope="stage8_live")
    assert capped_tracker.max_calls == 6
    assert capped_tracker.global_budget_remaining == 0

    # 2) Global=20 (7 used, 13 remaining), per_run=2 -> stops after 2 HTTP attempts (9/20)
    http_calls_a: list[dict] = []
    tracker_a = LLMBudgetTracker(
        max_calls=20,
        per_run_max_calls=2,
        ledger=store,
        ledger_scope="stage8_live",
    )
    provider_a = GeminiProvider(
        api_key="dummy-offline-key",
        model_name="gemini-3.8-flash",
        cache=LLMDiskCache(tmp_path / "llm_cache_a"),
        budget=tracker_a,
        retry_policy=RetryPolicy(max_retries=0, base_delay_seconds=0.0, max_delay_seconds=0.0, jitter_seconds=0.0),
    )
    provider_a._client = _make_fake_gemini_client(http_calls_a)

    provider_a.generate_structured(system_prompt="sys", user_prompt="prompt-a1", response_schema=ChunkExtractionOutput)
    provider_a.generate_structured(system_prompt="sys", user_prompt="prompt-a2", response_schema=ChunkExtractionOutput)
    with pytest.raises(LLMBudgetExceededError):
        provider_a.generate_structured(system_prompt="sys", user_prompt="prompt-a3", response_schema=ChunkExtractionOutput)

    assert len(http_calls_a) == 2
    assert tracker_a.run_live_calls == 2
    assert tracker_a.per_run_budget_remaining == 0
    assert store.get_budget_ledger("stage8_live")["live_calls"] == 9
    assert store.get_budget_ledger("stage8_live")["max_calls"] == 20

    # 3) Global=20, per_run=1 -> stops after 1 HTTP attempt (10/20)
    http_calls_b: list[dict] = []
    tracker_b = LLMBudgetTracker(
        max_calls=20,
        per_run_max_calls=1,
        ledger=store,
        ledger_scope="stage8_live",
    )
    provider_b = GeminiProvider(
        api_key="dummy-offline-key",
        model_name="gemini-3.8-flash",
        cache=LLMDiskCache(tmp_path / "llm_cache_b"),
        budget=tracker_b,
        retry_policy=RetryPolicy(max_retries=0, base_delay_seconds=0.0, max_delay_seconds=0.0, jitter_seconds=0.0),
    )
    provider_b._client = _make_fake_gemini_client(http_calls_b)

    provider_b.generate_structured(system_prompt="sys", user_prompt="prompt-b1", response_schema=ChunkExtractionOutput)
    with pytest.raises(LLMBudgetExceededError):
        provider_b.generate_structured(system_prompt="sys", user_prompt="prompt-b2", response_schema=ChunkExtractionOutput)

    assert len(http_calls_b) == 1
    assert tracker_b.run_live_calls == 1
    assert store.get_budget_ledger("stage8_live")["live_calls"] == 10

    # 4) Global remaining=1 (19/20 used), per_run=2 -> global cap allows only 1 HTTP attempt (20/20)
    for _ in range(9):
        allowed, _ = store.reserve_budget_slot("stage8_live", max_calls=20, is_retry=False)
        assert allowed is True
        store.record_budget_outcome("stage8_live", from_cache=False, max_calls=20)
    assert store.get_budget_ledger("stage8_live")["live_calls"] == 19

    http_calls_c: list[dict] = []
    tracker_c = LLMBudgetTracker(
        max_calls=20,
        per_run_max_calls=2,
        ledger=store,
        ledger_scope="stage8_live",
    )
    provider_c = GeminiProvider(
        api_key="dummy-offline-key",
        model_name="gemini-3.8-flash",
        cache=LLMDiskCache(tmp_path / "llm_cache_c"),
        budget=tracker_c,
        retry_policy=RetryPolicy(max_retries=0, base_delay_seconds=0.0, max_delay_seconds=0.0, jitter_seconds=0.0),
    )
    provider_c._client = _make_fake_gemini_client(http_calls_c)

    provider_c.generate_structured(system_prompt="sys", user_prompt="prompt-c1", response_schema=ChunkExtractionOutput)
    with pytest.raises(LLMBudgetExceededError):
        provider_c.generate_structured(system_prompt="sys", user_prompt="prompt-c2", response_schema=ChunkExtractionOutput)

    assert len(http_calls_c) == 1
    assert tracker_c.run_live_calls == 1
    assert tracker_c.budget_remaining == 0
    assert store.get_budget_ledger("stage8_live")["live_calls"] == 20


def test_stage8b1_retry_503_cannot_exceed_per_run_or_global_and_never_refunds(tmp_path) -> None:
    """HTTP 503 + automatic retries must reserve every attempt before HTTP and never refund failures."""
    from src.ai.llm_provider import RetryPolicy

    store = StateStore(tmp_path / "retry_audit.db")
    for _ in range(7):
        allowed, _ = store.reserve_budget_slot("stage8_live", max_calls=20, is_retry=False)
        assert allowed is True
        store.record_budget_outcome("stage8_live", from_cache=False, failed=True, error="503", max_calls=20)

    http_calls: list[dict] = []
    tracker = LLMBudgetTracker(
        max_calls=20,
        per_run_max_calls=2,
        ledger=store,
        ledger_scope="stage8_live",
    )
    provider = GeminiProvider(
        api_key="dummy-offline-key",
        model_name="gemini-3.8-flash",
        cache=LLMDiskCache(tmp_path / "llm_cache"),
        budget=tracker,
        retry_policy=RetryPolicy(
            max_retries=5,
            base_delay_seconds=0.0,
            max_delay_seconds=0.0,
            jitter_seconds=0.0,
        ),
    )
    provider._client = _make_fake_gemini_client(
        http_calls,
        fail_exc=RuntimeError("503 UNAVAILABLE: Service is currently unavailable"),
    )

    with pytest.raises(LLMBudgetExceededError):
        provider.generate_structured(system_prompt="sys", user_prompt="retry-prompt", response_schema=ChunkExtractionOutput)

    # Exactly 2 HTTP attempts total (initial + 1 retry), NEVER 3! Failed attempts remain charged.
    assert len(http_calls) == 2
    assert tracker.run_live_calls == 2
    assert tracker.run_retries_count == 1
    ledger = store.get_budget_ledger("stage8_live")
    assert ledger["live_calls"] == 9
    assert ledger["retries_count"] == 1
    assert ledger["failed_calls"] == 8

    # Exhausted to 19/20, per_run=2, 503 on first call -> retry stops before 2nd HTTP call at 20/20
    for _ in range(10):
        allowed, _ = store.reserve_budget_slot("stage8_live", max_calls=20, is_retry=False)
        assert allowed is True
        store.record_budget_outcome("stage8_live", from_cache=False, max_calls=20)
    assert store.get_budget_ledger("stage8_live")["live_calls"] == 19

    http_calls_exhaust: list[dict] = []
    tracker_exhaust = LLMBudgetTracker(
        max_calls=20,
        per_run_max_calls=2,
        ledger=store,
        ledger_scope="stage8_live",
    )
    provider_exhaust = GeminiProvider(
        api_key="dummy-offline-key",
        model_name="gemini-3.8-flash",
        cache=LLMDiskCache(tmp_path / "llm_cache"),
        budget=tracker_exhaust,
        retry_policy=RetryPolicy(max_retries=3, base_delay_seconds=0.0, max_delay_seconds=0.0, jitter_seconds=0.0),
    )
    provider_exhaust._client = _make_fake_gemini_client(
        http_calls_exhaust,
        fail_exc=RuntimeError("503 UNAVAILABLE"),
    )

    with pytest.raises(LLMBudgetExceededError):
        provider_exhaust.generate_structured(system_prompt="sys", user_prompt="exhaust-prompt", response_schema=ChunkExtractionOutput)

    assert len(http_calls_exhaust) == 1
    assert tracker_exhaust.run_live_calls == 1
    assert store.get_budget_ledger("stage8_live")["live_calls"] == 20


def test_stage8b1_concurrent_requests_respect_global_and_per_run_limits(tmp_path) -> None:
    """Concurrent threads sharing a tracker OR sharing SQLite cannot overspend per-run or global limits."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from src.ai.llm_provider import RetryPolicy

    # 1) Shared tracker under high thread contention with per_run=3
    db_path = tmp_path / "concurrent_shared.db"
    store = StateStore(db_path)
    tracker = LLMBudgetTracker(max_calls=20, per_run_max_calls=3, ledger=store, ledger_scope="stage8_live")
    http_calls: list[dict] = []
    call_lock = threading.Lock()

    class _ThreadSafeModels:
        def generate_content(self, *, model, contents, config):
            with call_lock:
                http_calls.append({"model": model, "contents": contents})

            class _Resp:
                text = '{"courses":[],"warnings":[]}'
                parsed = None

                class _Usage:
                    prompt_token_count = 10
                    candidates_token_count = 5

                usage_metadata = _Usage()

            return _Resp()

    class _ThreadSafeClient:
        models = _ThreadSafeModels()

    provider = GeminiProvider(
        api_key="dummy-offline-key",
        model_name="gemini-3.8-flash",
        cache=LLMDiskCache(tmp_path / "llm_cache_concurrent"),
        budget=tracker,
        retry_policy=RetryPolicy(max_retries=0, base_delay_seconds=0.0, max_delay_seconds=0.0, jitter_seconds=0.0),
    )
    provider._client = _ThreadSafeClient()

    def _worker(i: int) -> str:
        try:
            provider.generate_structured(system_prompt="sys", user_prompt=f"concurrent-prompt-{i}", response_schema=ChunkExtractionOutput)
            return "ok"
        except LLMBudgetExceededError:
            return "budget"

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(_worker, range(16)))

    assert outcomes.count("ok") == 3
    assert outcomes.count("budget") == 13
    assert len(http_calls) == 3
    assert tracker.run_live_calls == 3
    assert store.get_budget_ledger("stage8_live")["live_calls"] == 3

    # 2) Separate StateStore / LLMBudgetTracker connections racing against global SQLite limit=5
    db_path_multi = tmp_path / "concurrent_multi.db"
    init_store = StateStore(db_path_multi)
    init_store.get_or_init_budget_ledger("stage8_live", max_calls=5)

    def _conn_worker(_i: int) -> str:
        local_store = StateStore(db_path_multi)
        local_tracker = LLMBudgetTracker(max_calls=5, per_run_max_calls=5, ledger=local_store, ledger_scope="stage8_live")
        try:
            local_tracker.reserve_call(is_retry=False)
            return "ok"
        except LLMBudgetExceededError:
            return "budget"

    with ThreadPoolExecutor(max_workers=6) as pool:
        multi_outcomes = list(pool.map(_conn_worker, range(12)))

    assert multi_outcomes.count("ok") == 5
    assert multi_outcomes.count("budget") == 7
    assert init_store.get_budget_ledger("stage8_live")["live_calls"] == 5


def test_stage8b1_cli_resume_and_max_run_calls_and_cache_hits(tmp_path, monkeypatch) -> None:
    """Verify CLI --max-run-calls + --resume preserves SQLite cumulative ledger and cache hits cost 0 calls."""
    from src.ai.llm_provider import RetryPolicy

    parquet_path = tmp_path / "data" / "output" / "cleaned_courses.parquet"
    _write_test_parquet(parquet_path)

    pages_dir = tmp_path / "cache" / "pages"
    para_a = "B.Com (Banking Services) - 3 Years Full Time " + ("Details of programme syllabus. " * 220)
    para_b = "M.Com (Finance) - 2 Years Full Time " + ("Postgraduate curriculum details. " * 80)
    _write_cached_html(
        pages_dir,
        102,
        "https://beta.edu/programmes",
        f"<html><body><h1>Programmes</h1><p>{para_a}</p><p>{para_b}</p></body></html>",
    )

    db_path = tmp_path / "cache" / "audit.db"
    store = StateStore(db_path)
    store.populate_from_parquet(parquet_path)

    # Pre-seed SQLite budget at 4/20 prior usage
    for _ in range(4):
        allowed, _ = store.reserve_budget_slot("stage8_live", max_calls=20, is_retry=False)
        assert allowed is True
        store.record_budget_outcome("stage8_live", from_cache=False, max_calls=20)

    llm_cache_dir = tmp_path / "cache" / "llm"
    http_calls: list[dict] = []

    def _offline_create_provider(settings_obj, *, budget=None, use_cache=True, retry_policy=None):
        prov = GeminiProvider(
            api_key="dummy-offline-key",
            model_name="gemini-3.8-flash",
            cache=LLMDiskCache(llm_cache_dir) if use_cache else None,
            budget=budget,
            retry_policy=RetryPolicy(max_retries=0, base_delay_seconds=0.0, max_delay_seconds=0.0, jitter_seconds=0.0),
        )
        prov._client = _make_fake_gemini_client(
            http_calls,
            payload_json=(
                '{"courses":[{"course_name":"B.Com Banking Services","study_mode":"Full Time",'
                '"evidence_snippet":"B.Com (Banking Services) - 3 Years Full Time"}],"warnings":[]}'
            ),
        )
        return prov

    fake_settings = Settings(
        project_root=tmp_path,
        input_csv_path=tmp_path / "data" / "input" / "customise_course.csv",
        output_dir=tmp_path / "data" / "output",
        cache_dir=tmp_path / "cache",
        audit_db_path=db_path,
        pages_cache_dir=pages_dir,
        llm_cache_dir=llm_cache_dir,
        log_dir=tmp_path / "logs",
        gemini_api_key="dummy-offline-key",
        gemini_model="gemini-3.8-flash",
        llm_max_calls_per_run=20,
        llm_per_run_call_limit=None,
    )
    monkeypatch.setattr(cli_main, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(cli_main, "create_llm_provider", _offline_create_provider)

    # Reject invalid non-positive --max-run-calls
    with pytest.raises(SystemExit):
        cli_main.main(["--college-ids", "102", "--run-ai", "--resume", "--max-run-calls", "0"])

    # Run 1 with --resume --max-run-calls 1: only 1 live HTTP call permitted across 2 chunks; cumulative becomes 5/20
    exit_code_1 = cli_main.main(
        ["--college-ids", "102", "--run-ai", "--resume", "--max-run-calls", "1"]
    )
    assert exit_code_1 == 0
    assert len(http_calls) == 1
    ledger_after_1 = store.get_budget_ledger("stage8_live")
    assert ledger_after_1["max_calls"] == 20
    assert ledger_after_1["live_calls"] == 5

    # Run 2 with --resume --max-run-calls 1: 1st chunk hits disk cache (0 live calls!), 2nd chunk uses 1 live call -> 6/20
    exit_code_2 = cli_main.main(
        ["--college-ids", "102", "--run-ai", "--resume", "--max-run-calls", "1"]
    )
    assert exit_code_2 == 0
    assert len(http_calls) == 2
    ledger_after_2 = store.get_budget_ledger("stage8_live")
    assert ledger_after_2["max_calls"] == 20
    assert ledger_after_2["live_calls"] == 6
    assert ledger_after_2["cache_hits"] == 1






