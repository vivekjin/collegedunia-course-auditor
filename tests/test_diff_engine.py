"""Comprehensive offline tests for Stage 7 Diff Engine & Excel Reporting."""

from __future__ import annotations

import hashlib
from pathlib import Path

from openpyxl import load_workbook

from src.ai.course_matcher import AmbiguousPairDecision, BatchMatchDecisions
from src.ai.llm_provider import MockLLMProvider
from src.audit.diff_engine import AuditDiffBundle, build_college_diff, run_diff_from_storage
from src.audit.state_store import StateStore
from src.config import get_settings
from src.reporting.excel_exporter import export_audit_workbooks


def test_diff_engine_complete_coverage_all_classifications() -> None:
    """Test confirmed match, equivalent naming, addition, deletion with complete coverage,
    different specialization, degree-level mismatch, mode conflict, unknown period, and Stage 2 conflict."""
    csv_records = [
        {"course_id": 1, "course_name": "Bachelor of Science [B.Sc] (Mathematics)", "courses_could_be": "Full Time", "level": "Graduation", "duplicate_classification": "unique", "duplicate_group_id": ""},
        {"course_id": 2, "course_name": "Bachelor of Commerce [B.Com] (Banking Management)", "courses_could_be": "Full Time", "level": "Graduation", "duplicate_classification": "unique", "duplicate_group_id": ""},
        {"course_id": 3, "course_name": "Bachelor of Science [B.Sc] (Physics)", "courses_could_be": "Full Time", "level": "Graduation", "duplicate_classification": "unique", "duplicate_group_id": ""},
        {"course_id": 4, "course_name": "Master of Science [M.Sc] (Zoology)", "courses_could_be": "Full Time", "level": "Post Graduation", "duplicate_classification": "unique", "duplicate_group_id": ""},
        {"course_id": 5, "course_name": "Master of Business Administration [MBA]", "courses_could_be": "Full Time", "level": "Post Graduation", "duplicate_classification": "unique", "duplicate_group_id": ""},
        {"course_id": 6, "course_name": "Diploma in Ancient Epigraphy", "courses_could_be": "Full Time", "level": "10+2", "duplicate_classification": "unique", "duplicate_group_id": ""},
        {"course_id": 558, "course_name": "M.Phil. (Economics)", "courses_could_be": "Full Time", "level": "Doctorate/M.Phil", "duplicate_classification": "conflicting_record", "duplicate_group_id": "1|M.Phil. (Economics)|Full Time", "duplicate_diff_details": "Conflicting fees"},
        {"course_id": 22309, "course_name": "M.Phil. (Economics)", "courses_could_be": "Full Time", "level": "Doctorate/M.Phil", "duplicate_classification": "conflicting_record", "duplicate_group_id": "1|M.Phil. (Economics)|Full Time", "duplicate_diff_details": "Conflicting fees"},
    ]

    official_courses = [
        {"course_name": "B.Sc (Mathematics)", "degree_name": "B.Sc", "specialization": "Mathematics", "degree_level": "UG", "study_mode": "Full Time", "source_url": "https://college.edu/courses", "evidence_type": "html_page", "retrieved_at": "2026-11-26T18:00:00Z"},
        {"course_name": "B.Com Banking and Financial Services", "degree_name": "B.Com", "specialization": "Banking and Financial Services", "degree_level": "UG", "study_mode": "Full Time", "source_url": "https://college.edu/courses", "evidence_type": "html_page", "retrieved_at": "2026-11-26T18:00:00Z"},
        {"course_name": "B.Sc (Chemistry)", "degree_name": "B.Sc", "specialization": "Chemistry", "degree_level": "UG", "study_mode": "Full Time", "source_url": "https://college.edu/courses", "evidence_type": "html_page", "retrieved_at": "2026-11-26T18:00:00Z"},
        {"course_name": "B.Sc (Zoology)", "degree_name": "B.Sc", "specialization": "Zoology", "degree_level": "UG", "study_mode": "Full Time", "source_url": "https://college.edu/courses", "evidence_type": "html_page", "retrieved_at": "2026-11-26T18:00:00Z"},
        {"course_name": "Master of Business Administration [MBA]", "degree_name": "MBA", "specialization": None, "degree_level": "PG", "study_mode": "Part Time", "source_url": "https://college.edu/courses", "evidence_type": "html_page", "retrieved_at": "2026-11-26T18:00:00Z"},
        {"course_name": "B.Sc (Data Science)", "degree_name": "B.Sc", "specialization": "Data Science", "degree_level": "UG", "study_mode": "Full Time", "duration_text": "3 Years", "academic_year": "2026-27", "source_url": "https://college.edu/fees.pdf", "evidence_type": "official_pdf", "pdf_page_number": 2, "retrieved_at": "2026-11-26T18:00:00Z"},
    ]
    official_fees = [
        {"course_or_program": "B.Sc (Data Science)", "amount_inr": 45000.0, "billing_period": "unknown", "fee_category": "tuition", "academic_year": "2026-27", "needs_manual_review": True},
    ]

    mock = MockLLMProvider(
        responses=[
            BatchMatchDecisions(
                decisions=[
                    AmbiguousPairDecision(
                        pair_id="pair_0",
                        classification="equivalent_different_naming",
                        rationale="Equivalent B.Com Banking degree naming.",
                    )
                ]
            )
        ]
    )

    bundle = build_college_diff(
        college_id=1,
        college_name="Sample College",
        csv_records=csv_records,
        collegedunia_courses=[{"course_name": "B.Sc (Mathematics)", "source_url": "https://collegedunia.com/college/1/courses-fees", "retrieved_at": "2026-11-26T18:00:00Z"}],
        collegedunia_cutoffs=[],
        official_courses=official_courses,
        official_fees=official_fees,
        official_pdfs=[{"pdf_url": "https://college.edu/fees.pdf", "page_count": 2, "extraction_status": "extracted", "is_scanned_ocr_required": False, "retrieved_at": "2026-11-26T18:00:00Z"}],
        ai_extracted_courses=[],
        official_site_status="crawl_ok",
        collegedunia_status="scrape_ok",
        collegedunia_url="https://collegedunia.com/college/1",
        official_website_url="https://college.edu/",
        provider=mock,
    )

    counts = bundle.college_summaries[0].counts
    assert counts["confirmed_match"] == 1
    assert counts["equivalent_different_naming"] == 1
    assert counts["different_specialization"] == 1
    assert counts["different_degree_level"] == 1
    assert counts["conflicting_information"] == 2  # MBA mode conflict + Stage 2 CSV conflict group
    assert counts["possible_deletion"] == 1
    assert counts["possible_addition"] >= 1

    # Verify addition carries PDF page, unknown billing period, and Manual Review Required flag
    ds_add = next(a for a in bundle.additions if a.course_name == "B.Sc (Data Science)")
    assert ds_add.pdf_page_number == 2
    assert ds_add.billing_period == "unknown"
    assert "Manual Review" in ds_add.review_status

    # Verify deletion has full provenance
    assert len(bundle.deletions) == 1
    assert bundle.deletions[0].csv_course_name == "Diploma in Ancient Epigraphy"
    assert "https://college.edu/" in bundle.deletions[0].evidence_and_source_urls


def test_incomplete_coverage_and_inaccessible_site_block_deletions() -> None:
    """Incomplete crawl, scanned OCR PDF, or inaccessible website must yield manual_review, never possible_deletion."""
    csv_records = [
        {"course_id": 99, "course_name": "Diploma in Epigraphy", "courses_could_be": "Full Time", "level": "10+2", "duplicate_classification": "unique", "duplicate_group_id": ""},
    ]

    # Case 1: Official site crawl_partial with scanned PDF needing OCR
    b_partial = build_college_diff(
        college_id=2,
        college_name="Partial College",
        csv_records=csv_records,
        collegedunia_courses=[],
        collegedunia_cutoffs=[],
        official_courses=[{"course_name": "B.A. History", "source_url": "https://partial.edu/courses", "retrieved_at": "2026-11-26T18:00:00Z"}],
        official_fees=[],
        official_pdfs=[{"pdf_url": "https://partial.edu/scan.pdf", "page_count": 10, "extraction_status": "ocr_required", "is_scanned_ocr_required": True, "retrieved_at": "2026-11-26T18:00:00Z"}],
        ai_extracted_courses=[],
        official_site_status="crawl_partial",
        collegedunia_status="scrape_ok",
        collegedunia_url="https://collegedunia.com/college/2",
        official_website_url="https://partial.edu/",
    )
    assert len(b_partial.deletions) == 0
    assert any(m.classification == "manual_review" and m.csv_course_id == 99 for m in b_partial.manual_reviews)

    # Case 2: Official site completely inaccessible
    b_down = build_college_diff(
        college_id=3,
        college_name="Down College",
        csv_records=csv_records,
        collegedunia_courses=[],
        collegedunia_cutoffs=[],
        official_courses=[],
        official_fees=[],
        official_pdfs=[],
        ai_extracted_courses=[],
        official_site_status="inaccessible",
        collegedunia_status="scrape_ok",
        collegedunia_url="https://collegedunia.com/college/3",
        official_website_url="https://down.edu/",
    )
    assert len(b_down.deletions) == 0
    assert len(b_down.manual_reviews) == 1
    assert b_down.manual_reviews[0].classification == "manual_review"


def test_missing_evidence_deduplication_and_excel_formatting_and_idempotency(tmp_path: Path) -> None:
    """Verify missing evidence flags, duplicate course deduplication, Excel sheets/formatting, and idempotent export."""
    bundle = build_college_diff(
        college_id=5,
        college_name="Dedup Test College",
        csv_records=[],
        collegedunia_courses=[],
        collegedunia_cutoffs=[],
        official_courses=[
            {"course_name": "B.Sc (AI)", "source_url": "https://dedup.edu/p1", "retrieved_at": "2026-11-26T18:00:00Z"},
            {"course_name": "B.Sc (AI)", "source_url": "https://dedup.edu/p1", "retrieved_at": "2026-11-26T18:00:00Z"},
        ],
        official_fees=[],
        official_pdfs=[],
        ai_extracted_courses=[
            {
                "course_name": "M.Sc (Cyber Security)",
                "degree_name": "M.Sc",
                "specialization": "Cyber Security",
                "degree_level": "PG",
                "study_mode": "Full Time",
                "evidence_snippet": "",  # Missing snippet!
                "confidence": "low",
                "needs_manual_review": True,
                "source_url": "https://dedup.edu/p2",
                "retrieved_at": "2026-11-26T18:00:00Z",
            }
        ],
        official_site_status="crawl_ok",
        collegedunia_status="scrape_ok",
        collegedunia_url="https://collegedunia.com/college/5",
        official_website_url="https://dedup.edu/",
    )

    # Duplicate B.Sc (AI) rows must deduplicate into 1 addition row
    assert sum(1 for a in bundle.additions if a.course_name == "B.Sc (AI)") == 1
    # Missing evidence triggers Manual Review Required
    cyber = next(a for a in bundle.additions if a.course_name == "M.Sc (Cyber Security)")
    assert "Manual Review" in cyber.review_status

    # Export twice to confirm idempotency and verify sheet structure & formatting
    out1 = export_audit_workbooks(bundle, output_dir=tmp_path)
    out2 = export_audit_workbooks(bundle, output_dir=tmp_path)
    assert out1.sheet_counts == out2.sheet_counts

    wb_add = load_workbook(out2.additions_xlsx_path)
    assert wb_add.sheetnames == ["Course_Additions", "Summary", "Manual_Review", "Evidence_Log", "Fee_Entries", "CD_Unverified_Candidates", "Data_Dictionary"]
    ws_add = wb_add["Course_Additions"]
    assert ws_add.freeze_panes == "A2"
    assert ws_add.auto_filter.ref is not None
    # Header + 2 deduplicated addition rows = 3 rows
    assert ws_add.max_row == 3

    wb_del = load_workbook(out2.deletions_xlsx_path)
    assert wb_del.sheetnames == ["Course_Deletions", "Summary", "Manual_Review", "Evidence_Log", "Fee_Entries", "CD_Unverified_Candidates", "Data_Dictionary"]
    assert wb_del["Course_Deletions"].freeze_panes == "A2"


def test_real_two_colleges_stage7_export_preserves_sources(tmp_path: Path) -> None:
    """Integration test on real AVVM (1) and IIT Hyderabad (25356) offline DB + Parquet data."""
    settings = get_settings()
    parquet_path = settings.output_dir / "cleaned_courses.parquet"
    if not parquet_path.exists() or not settings.audit_db_path.exists():
        pytest.skip("Real Parquet or audit.db not present")

    csv_hash_before = hashlib.sha256(settings.input_csv_path.read_bytes()).hexdigest()
    parquet_hash_before = hashlib.sha256(parquet_path.read_bytes()).hexdigest()

    store = StateStore(settings.audit_db_path)
    bundle = run_diff_from_storage(
        college_ids=[1, 25356],
        store=store,
        parquet_path=parquet_path,
        provider=None,
    )
    export_res = export_audit_workbooks(bundle, output_dir=tmp_path)

    assert export_res.additions_xlsx_path.exists()
    assert export_res.deletions_xlsx_path.exists()
    # Neither AVVM (crawl_partial + scanned PDF) nor IITH (scrape_ok/crawl_ok without full specialization pages? check!)
    assert export_res.sheet_counts["Summary"] == 2
    assert export_res.sheet_counts["Evidence_Log"] > 0

    # Original CSV and cleaned Parquet remain 100% untouched
    assert hashlib.sha256(settings.input_csv_path.read_bytes()).hexdigest() == csv_hash_before
    assert hashlib.sha256(parquet_path.read_bytes()).hexdigest() == parquet_hash_before


def test_parent_degree_matching_cases() -> None:
    """Test single/multiple CSV specializations, unrepresented parent degree, different degrees, and different specs."""
    # 1. Parent degree with ONE CSV specialization: M.Sc (Mathematics) vs external M.Sc
    b1 = build_college_diff(
        college_id=10,
        college_name="Parent Single",
        csv_records=[
            {"course_id": 1, "course_name": "Master of Science [M.Sc] (Mathematics)", "courses_could_be": "Full Time", "level": "Post Graduation", "duplicate_classification": "unique", "duplicate_group_id": ""},
        ],
        collegedunia_courses=[],
        collegedunia_cutoffs=[],
        official_courses=[{"course_name": "Master of Science (M.Sc)", "degree_name": "M.Sc", "degree_level": "PG", "source_url": "https://u.edu/prog", "retrieved_at": "2026-11-27T00:00:00Z"}],
        official_fees=[],
        official_pdfs=[],
        ai_extracted_courses=[],
        official_site_status="crawl_ok",
        collegedunia_status="scrape_ok",
        collegedunia_url="https://collegedunia.com/college/10",
        official_website_url="https://u.edu/",
    )
    assert len(b1.deletions) == 0
    assert len(b1.additions) == 0
    assert len(b1.manual_reviews) == 1
    assert "Parent degree confirmed" in b1.manual_reviews[0].reason
    assert "https://u.edu/prog" in b1.manual_reviews[0].source_urls

    # 2. Parent degree with MULTIPLE CSV specializations + unrepresented parent degree (B.Des -> genuine addition)
    b2 = build_college_diff(
        college_id=11,
        college_name="Parent Multi",
        csv_records=[
            {"course_id": 10, "course_name": "Bachelor of Technology [B.Tech] (CSE)", "courses_could_be": "Full Time", "level": "Graduation", "duplicate_classification": "unique", "duplicate_group_id": ""},
            {"course_id": 11, "course_name": "Bachelor of Technology [B.Tech] (ECE)", "courses_could_be": "Full Time", "level": "Graduation", "duplicate_classification": "unique", "duplicate_group_id": ""},
        ],
        collegedunia_courses=[],
        collegedunia_cutoffs=[],
        official_courses=[
            {"course_name": "Bachelors of Technology (B.Tech)", "degree_name": "B.Tech", "degree_level": "UG", "source_url": "https://u.edu/prog", "retrieved_at": "2026-11-27T00:00:00Z"},
            {"course_name": "Bachelors of Design (B.Des)", "degree_name": "B.Des", "degree_level": "UG", "source_url": "https://u.edu/prog", "retrieved_at": "2026-11-27T00:00:00Z"},
        ],
        official_fees=[],
        official_pdfs=[],
        ai_extracted_courses=[],
        official_site_status="crawl_ok",
        collegedunia_status="scrape_ok",
        collegedunia_url="https://collegedunia.com/college/11",
        official_website_url="https://u.edu/",
    )
    assert len(b2.deletions) == 0
    assert [a.course_name for a in b2.additions] == ["Bachelors of Design (B.Des)"]
    assert len(b2.manual_reviews) == 2

    # 3. Different degree (CSV B.Tech CSE vs external M.Tech) must NOT parent-match; same degree diff spec must NOT parent-match
    b3 = build_college_diff(
        college_id=12,
        college_name="No False Parent",
        csv_records=[
            {"course_id": 20, "course_name": "Bachelor of Technology [B.Tech] (CSE)", "courses_could_be": "Full Time", "level": "Graduation", "duplicate_classification": "unique", "duplicate_group_id": ""},
            {"course_id": 21, "course_name": "Bachelor of Science [B.Sc] (Physics)", "courses_could_be": "Full Time", "level": "Graduation", "duplicate_classification": "unique", "duplicate_group_id": ""},
        ],
        collegedunia_courses=[],
        collegedunia_cutoffs=[],
        official_courses=[
            {"course_name": "Master of Technology (M.Tech)", "degree_name": "M.Tech", "degree_level": "PG", "source_url": "https://u.edu/prog", "retrieved_at": "2026-11-27T00:00:00Z"},
            {"course_name": "B.Sc (Chemistry)", "degree_name": "B.Sc", "specialization": "Chemistry", "degree_level": "UG", "source_url": "https://u.edu/prog", "retrieved_at": "2026-11-27T00:00:00Z"},
        ],
        official_fees=[],
        official_pdfs=[],
        ai_extracted_courses=[],
        official_site_status="crawl_ok",
        collegedunia_status="scrape_ok",
        collegedunia_url="https://collegedunia.com/college/12",
        official_website_url="https://u.edu/",
    )
    assert all("Parent degree confirmed" not in m.reason for m in b3.manual_reviews)
    assert any(m.classification == "different_specialization" and m.csv_course_id == 21 for m in b3.manual_reviews)


def test_coverage_limits_and_unvisited_pages_block_deletions() -> None:
    """Verify hit_page_limit, hit_pdf_limit, remaining pages, and inaccessible dept pages block deletions."""
    csv_records = [
        {"course_id": 99, "course_name": "Diploma in Epigraphy", "courses_could_be": "Full Time", "level": "10+2", "duplicate_classification": "unique", "duplicate_group_id": ""},
    ]
    base_kwargs = dict(
        college_id=20,
        college_name="Coverage Guard",
        csv_records=csv_records,
        collegedunia_courses=[{"course_name": "B.A.", "source_url": "https://cd.com/20", "retrieved_at": "2026-11-27T00:00:00Z"}],
        collegedunia_cutoffs=[],
        official_courses=[{"course_name": "B.A.", "source_url": "https://u.edu/prog", "retrieved_at": "2026-11-27T00:00:00Z"}],
        official_fees=[],
        official_pdfs=[],
        ai_extracted_courses=[],
        official_site_status="crawl_ok",
        collegedunia_status="scrape_ok",
        collegedunia_url="https://cd.com/20",
        official_website_url="https://u.edu/",
    )

    for bad_meta in (
        {"hit_page_limit": True, "hit_pdf_limit": False, "relevant_pages_remaining": 3, "inaccessible_relevant_pages": 0, "crawl_completion_reason": "hit_page_limit"},
        {"hit_page_limit": False, "hit_pdf_limit": True, "relevant_pages_remaining": 0, "inaccessible_relevant_pages": 0, "crawl_completion_reason": "hit_pdf_limit"},
        {"hit_page_limit": False, "hit_pdf_limit": False, "relevant_pages_remaining": 2, "inaccessible_relevant_pages": 0, "crawl_completion_reason": "hit_page_limit"},
        {"hit_page_limit": False, "hit_pdf_limit": False, "relevant_pages_remaining": 1, "inaccessible_relevant_pages": 1, "crawl_completion_reason": "partial_fetch_errors"},
    ):
        b = build_college_diff(**base_kwargs, coverage_metadata=bad_meta)
        assert len(b.deletions) == 0
        assert b.college_summaries[0].adequate_coverage_for_deletion is False
        assert any(m.classification == "manual_review" and m.csv_course_id == 99 for m in b.manual_reviews)

    # Exhausted eligible queue allows possible_deletion when crawl_ok & scrape_ok
    good_meta = {"hit_page_limit": False, "hit_pdf_limit": False, "relevant_pages_remaining": 0, "inaccessible_relevant_pages": 0, "crawl_completion_reason": "exhausted_eligible_queue"}
    b_ok = build_college_diff(**base_kwargs, coverage_metadata=good_meta)
    assert len(b_ok.deletions) == 1
    assert b_ok.college_summaries[0].adequate_coverage_for_deletion is True


def test_cross_source_addition_deduplication_and_provenance() -> None:
    """Test Stage 7.2 cross-source deduplication across CSV, Official Site, and CollegeDunia."""
    # 1. Same course across all 3 sources: CSV B.Des matches Official B.Des -> CollegeDunia B.Des must NOT appear as addition
    b_three = build_college_diff(
        college_id=301,
        college_name="Design Institute",
        csv_records=[
            {"course_id": 1, "course_name": "Bachelor of Design [B.Des]", "courses_could_be": "Full Time", "level": "Graduation", "duplicate_classification": "unique", "duplicate_group_id": ""},
        ],
        collegedunia_courses=[
            {"course_name": "B.Des", "course_url": "https://cd.com/bdes", "source_url": "https://cd.com/301", "retrieved_at": "2026-11-27T00:00:00Z"},
        ],
        collegedunia_cutoffs=[],
        official_courses=[
            {"course_name": "Bachelors of Design (B.Des)", "degree_name": "B.Des", "degree_level": "UG", "source_url": "https://u.edu/prog", "retrieved_at": "2026-11-27T00:00:00Z"},
        ],
        official_fees=[],
        official_pdfs=[],
        ai_extracted_courses=[],
        official_site_status="crawl_ok",
        collegedunia_status="scrape_ok",
        collegedunia_url="https://cd.com/301",
        official_website_url="https://u.edu/",
    )
    assert len(b_three.additions) == 0
    assert b_three.matched_count == 1
    # Separate source provenance preserved in Evidence_Log
    src_types = {e.source_type for e in b_three.evidence_logs}
    assert "collegedunia_course" in src_types
    assert any(st != "collegedunia_course" for st in src_types)

    # 2. Equivalent names absent from CSV across Official + CollegeDunia -> single deduplicated addition preserving both URLs
    b_equiv_add = build_college_diff(
        college_id=302,
        college_name="Design Institute 2",
        csv_records=[
            {"course_id": 2, "course_name": "Bachelor of Technology [B.Tech] (Civil)", "courses_could_be": "Full Time", "level": "Graduation", "duplicate_classification": "unique", "duplicate_group_id": ""},
        ],
        collegedunia_courses=[
            {"course_name": "B.Des", "course_url": "https://cd.com/bdes", "source_url": "https://cd.com/302", "retrieved_at": "2026-11-27T00:00:00Z"},
        ],
        collegedunia_cutoffs=[],
        official_courses=[
            {"course_name": "Bachelors of Design (B.Des)", "degree_name": "B.Des", "degree_level": "UG", "source_url": "https://u.edu/prog", "retrieved_at": "2026-11-27T00:00:00Z"},
            {"course_name": "B.Tech (Civil)", "degree_name": "B.Tech", "specialization": "Civil", "degree_level": "UG", "source_url": "https://u.edu/prog", "retrieved_at": "2026-11-27T00:00:00Z"},
        ],
        official_fees=[],
        official_pdfs=[],
        ai_extracted_courses=[],
        official_site_status="crawl_ok",
        collegedunia_status="scrape_ok",
        collegedunia_url="https://cd.com/302",
        official_website_url="https://u.edu/",
    )
    assert len(b_equiv_add.additions) == 1
    assert b_equiv_add.additions[0].course_name == "Bachelors of Design (B.Des)"
    assert "https://u.edu/prog" in b_equiv_add.additions[0].source_url
    assert "https://cd.com/bdes" in b_equiv_add.additions[0].source_url

    # 3. Different specializations, degree levels, and study modes MUST NOT be merged
    b_distinct = build_college_diff(
        college_id=303,
        college_name="Distinct Guard",
        csv_records=[],
        collegedunia_courses=[
            {"course_name": "B.Tech (ECE)", "study_mode": "Full Time", "course_url": "https://cd.com/ece", "retrieved_at": "2026-11-27T00:00:00Z"},
            {"course_name": "M.Tech (AI)", "study_mode": "Part Time", "course_url": "https://cd.com/mtech-pt", "retrieved_at": "2026-11-27T00:00:00Z"},
        ],
        collegedunia_cutoffs=[],
        official_courses=[
            {"course_name": "B.Tech (CSE)", "study_mode": "Full Time", "degree_name": "B.Tech", "specialization": "CSE", "degree_level": "UG", "source_url": "https://u.edu/cse", "retrieved_at": "2026-11-27T00:00:00Z"},
            {"course_name": "M.Tech (AI)", "study_mode": "Full Time", "degree_name": "M.Tech", "specialization": "AI", "degree_level": "PG", "source_url": "https://u.edu/mtech-ft", "retrieved_at": "2026-11-27T00:00:00Z"},
            {"course_name": "B.Tech (AI)", "study_mode": "Full Time", "degree_name": "B.Tech", "specialization": "AI", "degree_level": "UG", "source_url": "https://u.edu/btech-ai", "retrieved_at": "2026-11-27T00:00:00Z"},
        ],
        official_fees=[],
        official_pdfs=[],
        ai_extracted_courses=[],
        official_site_status="crawl_ok",
        collegedunia_status="scrape_ok",
        collegedunia_url="https://cd.com/303",
        official_website_url="https://u.edu/",
    )
    assert len(b_distinct.additions) == 3
    assert len(b_distinct.cd_unverified_candidates) == 2

    # 4. Parent degree must NOT suppress specialized addition; uncertain cross-source equivalence goes to manual_review
    b_parent_uncertain = build_college_diff(
        college_id=304,
        college_name="Parent & Uncertain Guard",
        csv_records=[
            {"course_id": 10, "course_name": "Master of Technology [M.Tech] (Artificial Intelligence)", "courses_could_be": "Full Time", "level": "Post Graduation", "duplicate_classification": "unique", "duplicate_group_id": ""},
        ],
        collegedunia_courses=[
            {"course_name": "M.Tech (Robotics)", "course_url": "https://cd.com/rob", "retrieved_at": "2026-11-27T00:00:00Z"},
            {"course_name": "M.Sc Applied Physics", "course_url": "https://cd.com/apphys", "retrieved_at": "2026-11-27T00:00:00Z"},
        ],
        collegedunia_cutoffs=[],
        official_courses=[
            {"course_name": "Master of Technology (M.Tech)", "degree_name": "M.Tech", "degree_level": "PG", "source_url": "https://u.edu/prog", "retrieved_at": "2026-11-27T00:00:00Z"},
            {"course_name": "M.Sc Physics", "degree_name": "M.Sc", "specialization": "Physics", "degree_level": "PG", "source_url": "https://u.edu/phys", "retrieved_at": "2026-11-27T00:00:00Z"},
        ],
        official_fees=[],
        official_pdfs=[],
        ai_extracted_courses=[],
        official_site_status="crawl_ok",
        collegedunia_status="scrape_ok",
        collegedunia_url="https://cd.com/304",
        official_website_url="https://u.edu/",
    )
    assert b_parent_uncertain.additions == ()
    assert [c.course_name for c in b_parent_uncertain.cd_unverified_candidates] == ["M.Tech (Robotics)"]
    assert any(m.collegedunia_course_name == "M.Tech (Robotics)" for m in b_parent_uncertain.manual_reviews)
    assert any("Parent degree confirmed" in m.reason for m in b_parent_uncertain.manual_reviews)
    assert any("Uncertain cross-source equivalence" in m.reason and "M.Sc Physics" in (m.official_course_name or "") for m in b_parent_uncertain.manual_reviews)


def test_fee_entries_excluded_from_course_additions_and_exported(tmp_path: Path) -> None:
    """Fee cohorts, totals, and refundable charges go to Fee_Entries; unclassified rows go to Manual_Review."""
    bundle = build_college_diff(
        college_id=401,
        college_name="Fee Audit College",
        csv_records=[],
        collegedunia_courses=[],
        collegedunia_cutoffs=[],
        official_courses=[
            {"course_name": "Bachelors of Design (B.Des)", "degree_name": "B.Des", "degree_level": "UG", "source_url": "https://u.edu/prog", "retrieved_at": "2026-11-27T00:00:00Z"},
            {"course_name": "PhD Newly Enrolled Students in July 2026", "degree_name": "Ph.D", "evidence_type": "official_pdf", "source_url": "https://u.edu/fee.pdf", "retrieved_at": "2026-11-27T00:00:00Z"},
            {"course_name": "MTech (All Categories)", "degree_name": "M.Tech", "evidence_type": "official_pdf", "source_url": "https://u.edu/fee.pdf", "retrieved_at": "2026-11-27T00:00:00Z"},
            {"course_name": "Total Fee payable for two years for M.Tech Program (excluding refundable charges)", "degree_name": "M.Tech", "evidence_type": "official_pdf", "source_url": "https://u.edu/fee.pdf", "retrieved_at": "2026-11-27T00:00:00Z"},
        ],
        official_fees=[
            {
                "course_or_program": "Total Fee payable for two years for M.Tech Program (excluding refundable charges)",
                "amount_text": "Rs. 1,40,000",
                "amount_inr": 140000.0,
                "currency": "INR",
                "academic_year": "2026",
                "billing_period": "total",
                "fee_category": "total_or_combined",
                "needs_manual_review": False,
                "evidence_type": "official_pdf",
                "source_url": "https://u.edu/fee.pdf",
                "pdf_page_number": 2,
                "retrieved_at": "2026-11-27T00:00:00Z",
                "entry_classification": "fee_summary_or_total",
                "linked_degree": "M.Tech",
            },
            {
                "course_or_program": "Caution Deposit (Refundable)",
                "amount_text": "Rs. 10,000",
                "amount_inr": 10000.0,
                "currency": "INR",
                "academic_year": "2026",
                "billing_period": "one_time",
                "fee_category": "other_charges",
                "needs_manual_review": False,
                "evidence_type": "official_pdf",
                "source_url": "https://u.edu/fee.pdf",
                "pdf_page_number": 2,
                "retrieved_at": "2026-11-27T00:00:00Z",
                "entry_classification": "refundable_or_other_charge",
                "linked_degree": None,
            },
            {
                "course_or_program": "General Levy Head",
                "amount_text": "Rs. 1,500",
                "amount_inr": 1500.0,
                "currency": "INR",
                "academic_year": "2026",
                "billing_period": "unknown",
                "fee_category": "unknown",
                "needs_manual_review": True,
                "evidence_type": "official_pdf",
                "source_url": "https://u.edu/fee.pdf",
                "pdf_page_number": 2,
                "retrieved_at": "2026-11-27T00:00:00Z",
                "entry_classification": "unclassified",
                "linked_degree": None,
            },
        ],
        official_pdfs=[],
        ai_extracted_courses=[],
        official_site_status="crawl_ok",
        collegedunia_status="scrape_ok",
        collegedunia_url="https://cd.com/401",
        official_website_url="https://u.edu/",
    )

    assert [a.course_name for a in bundle.additions] == ["Bachelors of Design (B.Des)"]
    # Preserve 'total' explicitly without guessing annual/semester, keep Caution Deposit unlinked, route unclassified to Manual_Review
    total_row = next(fe for fe in bundle.fee_entries if "Total Fee payable" in fe.entry_text)
    assert total_row.billing_period == "total"
    assert total_row.entry_classification == "fee_summary_or_total"
    assert total_row.linked_degree == "M.Tech"
    deposit_row = next(fe for fe in bundle.fee_entries if "Caution Deposit" in fe.entry_text)
    assert deposit_row.linked_degree is None
    assert any("General Levy Head" in (m.official_course_name or "") for m in bundle.manual_reviews)

    export_res = export_audit_workbooks(bundle, output_dir=tmp_path)
    wb = load_workbook(export_res.additions_xlsx_path)
    assert "Fee_Entries" in wb.sheetnames
    assert wb["Fee_Entries"].max_row == 1 + len(bundle.fee_entries)


def test_stage73_programme_normalization_umbrella_and_cd_context_guards(tmp_path: Path) -> None:
    """Verify Stage 7.3 umbrella routing, Design (MDes) normalization, CD bare specs, and Fee_Entries grouping."""
    b = build_college_diff(
        college_id=501,
        college_name="Stage 7.3 Institute",
        csv_records=[
            {"course_id": 1, "course_name": "Master of Design [M.Des] (Product Design)", "courses_could_be": "Full Time", "level": "Post Graduation", "duplicate_classification": "unique", "duplicate_group_id": ""},
            {"course_id": 2, "course_name": "Master of Technology [M.Tech] (Artificial Intelligence)", "courses_could_be": "Full Time", "level": "Post Graduation", "duplicate_classification": "unique", "duplicate_group_id": ""},
        ],
        collegedunia_courses=[
            {
                "course_name": "Data Science",
                "course_url": "https://cd.com/501/mtech-data-science",
                "parent_category": "M.Tech Specializations",
                "course_slug": "mtech-data-science",
                "page_context": "heading=M.Tech Specializations | department=CSE",
                "study_mode": "Full Time",
                "source_url": "https://cd.com/501/courses-fees",
                "retrieved_at": "2026-11-27T00:00:00Z",
            },
            {
                "course_name": "EV Technology",
                "course_url": None,
                "parent_category": "Does Institute offer online courses?",
                "course_slug": None,
                "page_context": "context=Some online MTech/MDes programs | department=CIP",
                "study_mode": "Online",
                "source_url": "https://cd.com/501/courses-fees",
                "retrieved_at": "2026-11-27T00:00:00Z",
            },
        ],
        collegedunia_cutoffs=[],
        official_courses=[
            {"course_name": "Online M Tech and MDes Programs", "degree_name": "M.Tech", "degree_level": "PG", "source_url": "https://u.edu/prog", "retrieved_at": "2026-11-27T00:00:00Z"},
            {"course_name": "Regular MTech/MDes Programs", "degree_name": "M.Tech", "degree_level": "PG", "source_url": "https://u.edu/prog", "retrieved_at": "2026-11-27T00:00:00Z"},
            {"course_name": "MTech / MDes Regular", "degree_name": "M.Tech", "degree_level": "PG", "source_url": "https://u.edu/pg", "retrieved_at": "2026-11-27T00:00:00Z"},
            {"course_name": "Design (MDes)", "degree_name": "M.Des", "specialization": "MDes", "degree_level": "PG", "source_url": "https://u.edu/pg", "retrieved_at": "2026-11-27T00:00:00Z"},
            {"course_name": "Master of Design [M.Des] (System Design)", "degree_name": "M.Des", "specialization": "System Design", "degree_level": "PG", "source_url": "https://u.edu/pg", "retrieved_at": "2026-11-27T00:00:00Z"},
        ],
        official_fees=[
            {
                "course_or_program": "Tuition Fee",
                "amount_text": "Rs. 45,000",
                "amount_inr": 45000.0,
                "currency": "INR",
                "academic_year": "2026-27",
                "billing_period": "semester",
                "fee_category": "tuition",
                "needs_manual_review": True,
                "evidence_type": "official_pdf",
                "source_url": "https://u.edu/fee.pdf",
                "pdf_page_number": 2,
                "retrieved_at": "2026-11-27T00:00:00Z",
                "entry_classification": "unclassified",
                "linked_degree": "M.Tech",
                "table_section_heading": "M.Tech Fee Structure",
                "parent_program_heading": "M.Tech (All Specializations)",
            }
        ],
        official_pdfs=[],
        ai_extracted_courses=[],
        official_site_status="crawl_ok",
        collegedunia_status="scrape_ok",
        collegedunia_url="https://cd.com/501",
        official_website_url="https://u.edu/",
    )

    # 1. Umbrella phrases never enter Course_Additions; Design (MDes) does not add bogus Design addition;
    #    bare specialization WITH explicit parent context ('Data Science' -> 'M.Tech (Data Science)') AND
    #    genuine 'System Design' specialization stay accurate additions; EV Technology (ambiguous context) goes to Manual_Review!
    add_names = [a.course_name for a in b.additions]
    cd_cand_by_name = {c.course_name: c for c in b.cd_unverified_candidates}
    assert "Online M Tech and MDes Programs" not in add_names
    assert "Regular MTech/MDes Programs" not in add_names
    assert "Design (MDes)" not in add_names
    assert "EV Technology" not in add_names
    assert "Data Science" not in add_names  # CollegeDunia-only NEVER enters Course_Additions
    assert "Master of Design [M.Des] (System Design)" in add_names
    assert "Data Science" in cd_cand_by_name
    ds_cand = cd_cand_by_name["Data Science"]
    assert ds_cand.normalized_course_name == "M.Tech (Data Science)"
    assert ds_cand.degree_name == "M.Tech" and ds_cand.specialization == "Data Science"
    assert "parent=M.Tech Specializations" in ds_cand.evidence_snippet
    assert any(m.collegedunia_course_name == "Data Science" for m in b.manual_reviews)

    # 2. CSV specializations are NEVER marked confirmed solely by parent degrees
    assert b.matched_count == 0
    assert any("Online M Tech and MDes Programs" in (m.official_course_name or "") for m in b.manual_reviews)
    assert any("Regular MTech/MDes Programs" in (m.official_course_name or "") for m in b.manual_reviews)
    assert any("Parent degree confirmed" in m.reason for m in b.manual_reviews)
    assert any(m.collegedunia_course_name == "EV Technology" and m.study_mode == "Online" for m in b.manual_reviews)

    # 3. Export workbooks verify Fee_Entries exposes Source URL, PDF Page Number, Table/Section Heading, Parent Programme Heading
    out = export_audit_workbooks(b, output_dir=tmp_path)
    wb = load_workbook(out.additions_xlsx_path)
    fe_headers = [c.value for c in wb["Fee_Entries"][1]]
    assert "Table / Section Heading" in fe_headers
    assert "Parent Programme Heading" in fe_headers
    fe_row = [c.value for c in wb["Fee_Entries"][2]]
    assert "https://u.edu/fee.pdf" in fe_row
    assert "M.Tech Fee Structure" in fe_row
    assert "M.Tech (All Specializations)" in fe_row


def test_stage74_avvm_matching_fee_subjects_and_safe_excel_export(tmp_path: Path, monkeypatch) -> None:
    """Verify AVVM Roman sequence headers, AIDED/S.F qualifiers, COM. APPLICATION, subjects, and safe export."""
    b = build_college_diff(
        college_id=1,
        college_name="AVVM Stage 7.4",
        csv_records=[
            {"course_id": 1, "course_name": "Bachelor of Arts [BA]", "courses_could_be": "Full Time", "level": "Graduation", "duplicate_classification": "unique", "duplicate_group_id": ""},
            {"course_id": 3695, "course_name": "Bachelor of Commerce [B.Com]", "courses_could_be": "Full Time", "level": "Graduation", "duplicate_classification": "unique", "duplicate_group_id": ""},
            {"course_id": 3712, "course_name": "Bachelor of Commerce [B.Com] (Banking Management)", "courses_could_be": "Full Time", "level": "Graduation", "duplicate_classification": "unique", "duplicate_group_id": ""},
            {"course_id": 3721, "course_name": "Bachelor of Commerce [B.Com] (Computer Applications)", "courses_could_be": "Full Time", "level": "Graduation", "duplicate_classification": "unique", "duplicate_group_id": ""},
        ],
        collegedunia_courses=[
            {"course_name": "Bachelor of Commerce [B.Com]", "course_url": "https://cd.com/bcom", "retrieved_at": "2026-11-27T00:00:00Z"},
        ],
        collegedunia_cutoffs=[],
        official_courses=[
            {
                "course_name": "B.A (AIDED)",
                "normalized_course_name": "BA",
                "normalization_note": "Removed administrative qualifier 'AIDED' -> 'BA' (original 'B.A (AIDED)' preserved).",
                "degree_name": "BA",
                "specialization": None,
                "degree_level": "UG",
                "source_url": "https://avvm.edu/fees.pdf",
                "pdf_page_number": 1,
                "retrieved_at": "2026-11-27T00:00:00Z",
            },
            {
                "course_name": "II B.COM (AIDED & S.F)",
                "normalized_course_name": "B.Com",
                "normalization_note": "Stripped document sequence/year marker 'II'; Removed administrative qualifier 'AIDED & S.F' -> 'B.Com' (original 'II B.COM (AIDED & S.F)' preserved).",
                "degree_name": "B.Com",
                "specialization": None,
                "degree_level": "UG",
                "source_url": "https://avvm.edu/fees.pdf",
                "pdf_page_number": 1,
                "retrieved_at": "2026-11-27T00:00:00Z",
            },
            {
                "course_name": "B.COM. COM. APPLICATION",
                "normalized_course_name": "B.Com (Computer Applications)",
                "normalization_note": "Expanded 'COM. APPLICATION' -> 'Computer Applications'.",
                "degree_name": "B.Com",
                "specialization": "Computer Applications",
                "degree_level": "UG",
                "source_url": "https://avvm.edu/fees.pdf",
                "pdf_page_number": 1,
                "retrieved_at": "2026-11-27T00:00:00Z",
            },
            {
                "course_name": "B.Com (Corporate Secretaryship)",
                "normalized_course_name": "B.Com (Corporate Secretaryship)",
                "degree_name": "B.Com",
                "specialization": "Corporate Secretaryship",
                "degree_level": "UG",
                "source_url": "https://avvm.edu/prog",
                "retrieved_at": "2026-11-27T00:00:00Z",
            },
        ],
        official_fees=[
            {
                "course_or_program": "HISTORY",
                "amount_text": "3000",
                "amount_inr": 3000.0,
                "currency": "INR",
                "academic_year": "2024 - 2025",
                "billing_period": "semester",
                "fee_category": "unknown",
                "needs_manual_review": False,
                "evidence_type": "official_pdf",
                "source_url": "https://avvm.edu/fees.pdf",
                "pdf_page_number": 1,
                "retrieved_at": "2026-11-27T00:00:00Z",
                "entry_classification": "fee_subject_row",
                "linked_degree": "BA",
                "table_section_heading": "FEE PARTICULARS FOR U.G. COURSES 2024 - 2025",
                "parent_program_heading": "B.A (AIDED)",
            },
            {
                "course_or_program": "Ambiguous Structure Row",
                "amount_text": "1000",
                "amount_inr": 1000.0,
                "currency": "INR",
                "academic_year": "2024 - 2025",
                "billing_period": "unknown",
                "fee_category": "unknown",
                "needs_manual_review": True,
                "evidence_type": "official_pdf",
                "source_url": "https://avvm.edu/fees.pdf",
                "pdf_page_number": 1,
                "retrieved_at": "2026-11-27T00:00:00Z",
                "entry_classification": "unclassified",
                "linked_degree": None,
            },
        ],
        official_pdfs=[],
        ai_extracted_courses=[],
        official_site_status="crawl_ok",
        collegedunia_status="scrape_ok",
        collegedunia_url="https://cd.com/1",
        official_website_url="https://avvm.edu/",
    )

    # 1. Existing BA, B.Com (and CollegeDunia B.Com), and B.Com (Computer Applications) matched; genuine distinct B.Com specialization stays as addition!
    assert [a.course_name for a in b.additions] == ["B.Com (Corporate Secretaryship)"]
    assert b.matched_count == 3  # BA, B.Com (+CD B.Com deduped), B.Com (Computer Applications)

    # 2. Original source names preserved in Evidence_Log; HISTORY stayed fee_subject_row (not Manual_Review), Ambiguous Structure Row routed to Manual_Review
    ev_refs = {e.item_reference for e in b.evidence_logs}
    assert "II B.COM (AIDED & S.F)" in ev_refs
    assert "B.COM. COM. APPLICATION" in ev_refs
    assert any(fe.entry_text == "HISTORY" and fe.entry_classification == "fee_subject_row" and fe.parent_program_heading == "B.A (AIDED)" for fe in b.fee_entries)
    assert all(m.official_course_name != "HISTORY" for m in b.manual_reviews)
    assert any(m.official_course_name == "Ambiguous Structure Row" for m in b.manual_reviews)

    # 3. Safe Excel export fallback when canonical file is locked (PermissionError)
    import src.reporting.excel_exporter as exp_mod

    orig_replace = exp_mod.os.replace
    def guarded_replace(src, dst):
        if Path(dst).name in ("Course_Additions.xlsx", "Course_Deletions.xlsx"):
            raise PermissionError("Simulated Excel lock")
        return orig_replace(src, dst)

    monkeypatch.setattr(exp_mod.os, "replace", guarded_replace)
    out = export_audit_workbooks(b, output_dir=tmp_path)
    assert out.additions_xlsx_path.exists()
    assert out.additions_xlsx_path.name.startswith("Course_Additions_")
    assert out.deletions_xlsx_path.exists()
    assert out.deletions_xlsx_path.name.startswith("Course_Deletions_")


def test_stage75_addition_status_labels_combined_cd_protection_and_no_auto_split() -> None:
    """Verify clear 4-tier addition review_status labels and combined CollegeDunia multi-subject protection."""
    b = build_college_diff(
        college_id=701,
        college_name="Stage 7.5 Status Institute",
        csv_records=[],
        collegedunia_courses=[
            {"course_name": "BA History, Economics, Tamil and English", "course_url": "https://cd.com/ba-bundle", "retrieved_at": "2026-11-27T00:00:00Z"},
            {"course_name": "B.Sc Chemistry, Botany and Zoology", "course_url": "https://cd.com/bsc-bundle", "retrieved_at": "2026-11-27T00:00:00Z"},
            {"course_name": "B.Com General and Bank Management", "course_url": "https://cd.com/bcom-bundle", "retrieved_at": "2026-11-27T00:00:00Z"},
            {"course_name": "M.Com General", "course_url": "https://cd.com/mcom", "retrieved_at": "2026-11-27T00:00:00Z"},
        ],
        collegedunia_cutoffs=[],
        official_courses=[
            {
                "course_name": "M.Sc (Data Science)",
                "degree_name": "M.Sc",
                "specialization": "Data Science",
                "degree_level": "PG",
                "study_mode": "Full Time",
                "academic_year": "2026-27",
                "source_url": "https://u.edu/prog",
                "evidence_type": "html_page",
                "retrieved_at": "2026-11-27T00:00:00Z",
            }
        ],
        official_fees=[
            {
                "course_or_program": "M.Sc (Data Science)",
                "amount_text": "Rs. 40,000 per semester",
                "amount_inr": 40000.0,
                "currency": "INR",
                "billing_period": "semester",
                "fee_category": "tuition",
                "needs_manual_review": False,
                "evidence_type": "html_page",
                "source_url": "https://u.edu/prog",
                "retrieved_at": "2026-11-27T00:00:00Z",
                "entry_classification": "actual_course",
                "linked_degree": "M.Sc",
            }
        ],
        official_pdfs=[],
        ai_extracted_courses=[
            {
                "course_name": "M.Tech (Robotics)",
                "degree_name": "M.Tech",
                "specialization": "Robotics",
                "degree_level": "PG",
                "study_mode": "Full Time",
                "year_wise_fees": [
                    {
                        "amount_inr": 50000.0,
                        "billing_period": "semester",
                        "fee_category": "tuition",
                        "needs_manual_review": False,
                    }
                ],
                "evidence_snippet": "M.Tech (Robotics) programme",
                "confidence": "medium",
                "needs_manual_review": False,
                "source_url": "https://u.edu/ai.pdf",
                "retrieved_at": "2026-11-27T00:00:00Z",
            },
            {
                "course_name": "M.Des (Automotive)",
                "degree_name": "M.Des",
                "specialization": "Automotive",
                "degree_level": "PG",
                "study_mode": "Full Time",
                "evidence_snippet": "M.Des (Automotive)",
                "confidence": "low",
                "needs_manual_review": True,
                "source_url": "https://u.edu/ai.pdf",
                "retrieved_at": "2026-11-27T00:00:00Z",
            },
        ],
        official_site_status="crawl_ok",
        collegedunia_status="scrape_ok",
        collegedunia_url="https://cd.com/701",
        official_website_url="https://u.edu/",
    )

    by_name = {a.course_name: a for a in b.additions}
    cd_by_name = {c.course_name: c for c in b.cd_unverified_candidates}
    # Combined CD labels & CD-only candidates stay OUT of Course_Additions and in CD_Unverified_Candidates + Manual_Review
    assert "BA History, Economics, Tamil and English" not in by_name
    assert "B.Sc Chemistry, Botany and Zoology" not in by_name
    assert "B.Com General and Bank Management" not in by_name
    assert "M.Com General" not in by_name
    assert cd_by_name["BA History, Economics, Tamil and English"].review_status == "CollegeDunia-Only Unverified Combined Label (Manual Review Required)"
    assert cd_by_name["B.Sc Chemistry, Botany and Zoology"].review_status == "CollegeDunia-Only Unverified Combined Label (Manual Review Required)"
    assert cd_by_name["B.Com General and Bank Management"].review_status == "CollegeDunia-Only Unverified Combined Label (Manual Review Required)"
    assert cd_by_name["M.Com General"].review_status == "CollegeDunia-Only Unverified Candidate (Manual Review Required)"
    assert any(m.collegedunia_course_name == "M.Com General" for m in b.manual_reviews)

    # Official verified vs AI awaiting verification vs AI manual review clearly distinguished
    assert by_name["M.Sc (Data Science)"].review_status == "Official-Site Verified Addition"
    assert by_name["M.Tech (Robotics)"].review_status == "AI-Extracted Candidate (Awaiting Verification)"
    assert by_name["M.Des (Automotive)"].review_status == "AI-Extracted Candidate (Manual Review Required)"
    assert "fees_missing" in by_name["M.Des (Automotive)"].missing_fields_flags
    assert all(a.source_url for a in b.additions)
    assert len(b.deletions) == 0
