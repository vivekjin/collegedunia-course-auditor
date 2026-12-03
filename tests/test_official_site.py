"""Offline unit tests for Stage 5 official site verification, HTML/PDF extraction, and SQLite storage."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import httpx
import pandas as pd
import pymupdf

from src.audit.state_store import StateStore
from src.scrapers.official_site import (
    _detect_academic_year,
    _extract_courses_and_fees_from_pdf,
    _score_priority_link,
    analyze_programme_label,
    classify_fee_table_entry,
    crawl_official_website,
    normalize_academic_course_name,
    normalize_crawl_url,
    normalize_year_prefix_course_name,
    split_degree_and_specialization,
    strip_administrative_qualifiers,
)
from src.scrapers.pdf_extractor import extract_pdf_bytes
from src.utils.browser import PoliteHttpFetcher
from src.utils.retry import RetryPolicy


def _make_fetcher(tmp_path: Path, handler) -> PoliteHttpFetcher:
    return PoliteHttpFetcher(
        cache_pages_dir=tmp_path / "cache" / "pages",
        timeout_seconds=5.0,
        rate_limit_delay_seconds=0.0,
        max_concurrency=2,
        cache_ttl_hours=24,
        retry_policy=RetryPolicy(max_retries=1, base_delay_seconds=0.01, jitter_seconds=0.0),
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _s: None,
    )


def _build_text_pdf_bytes() -> bytes:
    """Create a 2-page PDF with text on page 1 and a fee table on page 2."""
    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text(
        (72, 72),
        "AVVM Sri Pushpam College Prospectus 2026-27\n"
        "Programs Offered:\n"
        "Bachelor of Science [B.Sc] (Computer Science) - 3 Years\n"
        "Master of Business Administration [MBA]\n",
    )
    page2 = doc.new_page()
    # Draw bordered table for find_tables()
    rect_x0, rect_y0, col_w, row_h = 50, 70, 150, 28
    rows = [
        ["Programme", "Tuition Fee (INR)", "Billing Period"],
        ["B.Sc (Computer Science)", "Rs. 13,000", "Per Semester 2026-27"],
        ["Hostel Charges", "Rs. 25,000", "2026-27"],
    ]
    for r_idx, r in enumerate(rows):
        for c_idx, val in enumerate(r):
            x0 = rect_x0 + c_idx * col_w
            y0 = rect_y0 + r_idx * row_h
            page2.draw_rect(pymupdf.Rect(x0, y0, x0 + col_w, y0 + row_h))
            page2.insert_text((x0 + 6, y0 + 18), val)
    data = doc.tobytes()
    doc.close()
    return data


def _build_scanned_image_pdf_bytes() -> bytes:
    """Create an image-only PDF with zero selectable text to trigger scanned-OCR detection."""
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 100), False)
    pix.set_rect(pix.irect, (220, 220, 220))
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_image(pymupdf.Rect(50, 50, 250, 150), pixmap=pix)
    data = doc.tobytes()
    doc.close()
    return data


def test_degree_and_specialization_splitting() -> None:
    deg, spec, lvl = split_degree_and_specialization("Bachelor of Science [B.Sc] (Computer Science)")
    assert deg == "B.Sc"
    assert spec == "Computer Science"
    assert lvl == "UG"

    deg2, spec2, lvl2 = split_degree_and_specialization("Master of Technology (M.Tech) in Data Science")
    assert deg2 == "M.Tech"
    assert spec2 == "Data Science"
    assert lvl2 == "PG"


def test_pdf_extractor_handles_text_tables_scanned_and_invalid(tmp_path: Path) -> None:
    text_pdf = _build_text_pdf_bytes()
    res = extract_pdf_bytes(text_pdf, source_url="https://avvmspc.ac.in/fees.pdf", retrieved_at="2026-11-26T18:00:00Z")
    assert res.status == "extracted"
    assert res.page_count == 2
    assert res.is_scanned_ocr_required is False
    assert res.pages[0].page_number == 1 and "Prospectus" in res.pages[0].text
    assert res.pages[1].page_number == 2 and len(res.pages[1].tables) >= 1

    scanned_pdf = _build_scanned_image_pdf_bytes()
    scan_res = extract_pdf_bytes(scanned_pdf, source_url="https://college.edu/scan.pdf", retrieved_at="2026-11-26T18:00:00Z")
    assert scan_res.status == "ocr_required"
    assert scan_res.is_scanned_ocr_required is True

    bad_res = extract_pdf_bytes(b"<html>404 Not Found</html>", source_url="https://college.edu/bad.pdf", retrieved_at="2026-11-26T18:00:00Z")
    assert bad_res.status == "invalid_or_corrupt_pdf"


def test_official_site_crawl_extracts_courses_contextual_fees_and_pdf_pages(tmp_path: Path) -> None:
    pdf_bytes = _build_text_pdf_bytes()
    home_html = """
    <html><head><title>AVVM Sri Pushpam College, Thanjavur</title></head>
    <body>
      <h1>AVVM Sri Pushpam College (Autonomous)</h1>
      <p>Poondi, Thanjavur, Tamil Nadu. Contact: principal@avvmspc.ac.in</p>
      <a href="/programmes">Programmes Offered</a>
      <a href="/public/fees.pdf">Fee Structure 2026-27</a>
      <a href="/news/campus-festival">Campus News</a>
    </body></html>
    """
    prog_html = """
    <html><head><title>Programmes Offered | AVVM</title></head>
    <body>
      <main>
        <h2>Department of Computer Science</h2>
        <ul>
          <li>B.Sc (Computer Science) - 3 Years Full Time</li>
          <li>Master of Computer Applications [MCA] - 2 Years</li>
        </ul>
        <table>
          <tr><th>Course</th><th>Unclear Fee</th></tr>
          <tr><td>B.Com (General)</td><td>Rs. 14,000</td></tr>
        </table>
      </main>
    </body></html>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/robots.txt"):
            return httpx.Response(404)
        if url == "https://avvmspc.ac.in/":
            return httpx.Response(200, text=home_html)
        if url == "https://avvmspc.ac.in/programmes":
            return httpx.Response(200, text=prog_html)
        if url == "https://avvmspc.ac.in/public/fees.pdf":
            return httpx.Response(200, content=pdf_bytes, headers={"Content-Type": "application/pdf"})
        return httpx.Response(404)

    with _make_fetcher(tmp_path, handler) as fetcher:
        crawl = crawl_official_website(
            college_id=1,
            college_name="AVVM Sri Pushpam College [AVVM]",
            city_name="Thanjavur",
            state_name="Tamil Nadu",
            official_website_url="https://avvmspc.ac.in/",
            fetcher=fetcher,
            max_pages=5,
        )

    assert crawl.status == "crawl_ok"
    assert crawl.verification.status == "verified"
    # Irrelevant /news/campus-festival should NOT be crawled
    assert all("campus-festival" not in u for u in crawl.crawled_urls)

    # Check HTML courses with department & degree/spec split
    html_courses = [c for c in crawl.courses if c.evidence_type == "html_page"]
    assert any(c.degree_name == "B.Sc" and c.specialization == "Computer Science" and c.department_name == "Department of Computer Science" for c in html_courses)

    # Check unclear fee period is NEVER assumed annual and is flagged for manual review
    html_fees = [f for f in crawl.fees if f.evidence_type == "html_page"]
    assert len(html_fees) == 1
    assert html_fees[0].billing_period == "unknown"
    assert html_fees[0].needs_manual_review is True

    # Check PDF fees preserve page number 2, semester period, and tuition vs other_charges
    pdf_fees = [f for f in crawl.fees if f.evidence_type == "official_pdf"]
    assert any(f.pdf_page_number == 2 and f.billing_period == "semester" and f.fee_category == "tuition" for f in pdf_fees)
    assert any(f.pdf_page_number == 2 and f.billing_period == "unknown" and f.needs_manual_review is True for f in pdf_fees)


def test_official_site_rejects_unrelated_redirect_inaccessible_and_conflicting_info(tmp_path: Path) -> None:
    # 1. Cross-domain redirect to unrelated domain -> needs_review, 0 extra pages crawled
    def redirect_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/robots.txt"):
            return httpx.Response(404)
        if str(request.url) == "https://oldcollege.edu.in/":
            return httpx.Response(302, headers={"Location": "https://unrelated-ads.com/"})
        return httpx.Response(200, text="<html><head><title>Buy Cheap Loans Online</title></head><body>Loans</body></html>")

    with _make_fetcher(tmp_path / "redir", redirect_handler) as fetcher:
        res = crawl_official_website(
            college_id=10,
            college_name="Old Sample College",
            city_name="Chennai",
            state_name="Tamil Nadu",
            official_website_url="https://oldcollege.edu.in/",
            fetcher=fetcher,
        )
    assert res.status == "needs_review"
    assert res.pages_crawled == 0

    # 2. Inaccessible website (500 / timeout) -> inaccessible, not falsely marked empty/completed
    def down_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/robots.txt"):
            return httpx.Response(404)
        return httpx.Response(500, text="Down")

    with _make_fetcher(tmp_path / "down", down_handler) as fetcher:
        res_down = crawl_official_website(
            college_id=11,
            college_name="Down College",
            city_name="Pune",
            state_name="Maharashtra",
            official_website_url="https://downcollege.ac.in/",
            fetcher=fetcher,
        )
    assert res_down.status == "inaccessible"

    # 3. Conflicting website identity (domain resolves, but page is a completely different institute/city)
    def conflict_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/robots.txt"):
            return httpx.Response(404)
        return httpx.Response(
            200,
            text="<html><head><title>XYZ Institute of Fashion, Jaipur</title></head><body>Jaipur Rajasthan</body></html>",
        )

    with _make_fetcher(tmp_path / "conflict", conflict_handler) as fetcher:
        res_conf = crawl_official_website(
            college_id=12,
            college_name="ABC Medical College",
            city_name="Nagpur",
            state_name="Maharashtra",
            official_website_url="https://abcmedical.edu.in/",
            fetcher=fetcher,
        )
    assert res_conf.status == "needs_review"


def test_sqlite_stage5_preserves_stage4_and_never_marks_completed(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "cache" / "audit.db")
    store.populate_colleges(
        pd.DataFrame(
            {
                "college_id": [1],
                "college_name": ["AVVM Sri Pushpam College"],
                "state_name": ["Tamil Nadu"],
                "city_name": ["Thanjavur"],
                "course_count": [130],
            }
        )
    )
    store.mark_in_progress(1)
    store.save_collegedunia_scrape(
        college_id=1,
        collegedunia_url="https://collegedunia.com/college/1-avvm",
        scrape_status="scrape_ok",
        official_website_url="https://avvmspc.ac.in/",
        courses=[
            {
                "course_name": "B.Com",
                "course_url": "https://collegedunia.com/college/1-avvm/bcom",
                "study_mode": "Full Time",
                "duration_text": "3 Years",
                "fee_text": "₹ 42,000",
                "source_url": "https://collegedunia.com/college/1-avvm/courses-fees",
                "retrieved_at": "2026-11-26T18:00:00Z",
            }
        ],
        cutoffs=[],
        cutoff_check_status="no_link_found",
        cutoff_check_reason="None",
    )

    store.save_official_site_crawl(
        college_id=1,
        official_site_status="crawl_ok",
        verified_url="https://avvmspc.ac.in/",
        courses=[
            {
                "course_name": "B.Sc (Computer Science)",
                "degree_name": "B.Sc",
                "specialization": "Computer Science",
                "degree_level": "UG",
                "study_mode": "Full Time",
                "duration_text": "3 Years",
                "academic_year": "2026-27",
                "admission_status": "mentioned",
                "department_name": "Department of Computer Science",
                "evidence_type": "html_page",
                "source_url": "https://avvmspc.ac.in/programmes",
                "page_title": "Programmes",
                "pdf_page_number": None,
                "retrieved_at": "2026-11-26T18:15:00Z",
            }
        ],
        fees=[],
        pdf_records=[],
        manual_review_notes=["No structured fee entries could be extracted."],
    )

    col = store.get_college(1)
    assert col is not None
    assert col.status == "in_progress"  # Never marked completed in Stage 5
    assert col.official_site_status == "crawl_ok"
    # Stage 4 and Stage 5 tables remain cleanly separated
    assert len(store.get_scraped_courses(1)) == 1
    assert len(store.get_official_courses(1)) == 1


def test_stage5_regression_url_normalization_underscore_year_and_priority(tmp_path: Path) -> None:
    """Regression test: duplicate slashes, underscore academic years, and academic/fee link priority."""
    assert normalize_crawl_url("https://www.iith.ac.in/academics//index.html#top") == "https://www.iith.ac.in/academics/index.html"
    assert normalize_crawl_url("https://www.iith.ac.in//academics///fee-structure/") == "https://www.iith.ac.in/academics/fee-structure/"
    assert _detect_academic_year("https://avvmspc.ac.in/public/pdf/Fees_Structure_2024_2025.pdf") == "2024-2025"

    fee_score = _score_priority_link("Fee Structure", "https://www.iith.ac.in/academics/fee-structure/")
    prog_score = _score_priority_link("Programmes Offered", "https://www.iith.ac.in/academics/programmes-offered/")
    brochure_score = _score_priority_link("IITH Brochure", "https://www.iith.ac.in/assets/files/brochures/IITH-Amar-Chitra-Katha.pdf")
    event_score = _score_priority_link("PhD Event", "https://www.iith.ac.in/events/2026/11/25/product-phd/")
    assert fee_score > brochure_score
    assert prog_score > brochure_score
    assert event_score < 0

    # Ensure duplicate slash URLs are only crawled once and "Naveed M.A." / "will be able" do not trigger courses
    home_html = """
    <html><head><title>IIT Hyderabad</title></head>
    <body>
      <h1>Indian Institute of Technology Hyderabad</h1>
      <p>Hyderabad, Telangana. contact@iith.ac.in</p>
      <a href="/academics/index.html">Academics</a>
      <a href="/academics//index.html">Academics Duplicate</a>
      <a href="/academics/fee-structure/">Fee Structure</a>
      <a href="/about/brochure.pdf">Institute Brochure</a>
    </body></html>
    """
    acad_html = """
    <html><head><title>Academics | IIT Hyderabad</title></head>
    <body><main>
      <ul>
        <li>Naveed M.A.</li>
        <li>What you will be able to learn</li>
        <li>Bachelor of Technology (B.Tech)</li>
      </ul>
    </main></body></html>
    """
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        if url.endswith("/robots.txt"):
            return httpx.Response(404)
        if url == "https://www.iith.ac.in/":
            return httpx.Response(200, text=home_html)
        if url == "https://www.iith.ac.in/academics/index.html":
            return httpx.Response(200, text=acad_html)
        if url == "https://www.iith.ac.in/academics/fee-structure/":
            return httpx.Response(200, text="<html><title>Fee Structure</title><body></body></html>")
        return httpx.Response(404)

    with _make_fetcher(tmp_path, handler) as fetcher:
        res = crawl_official_website(
            college_id=25356,
            college_name="IIT Hyderabad",
            city_name="Hyderabad",
            state_name="Telangana",
            official_website_url="https://www.iith.ac.in/",
            fetcher=fetcher,
            max_pages=4,
        )

    # Duplicate //academics//index.html was normalized and fetched only once
    assert calls.count("https://www.iith.ac.in/academics/index.html") == 1
    assert "https://www.iith.ac.in/academics/fee-structure/" in res.crawled_urls
    # Personal initials "Naveed M.A." and English "be" no longer match as courses
    course_names = [c.course_name for c in res.courses]
    assert "Bachelor of Technology (B.Tech)" in course_names
    assert all("Naveed" not in n and "able" not in n for n in course_names)


def test_crawl_coverage_states_exhausted_max_pages_max_pdfs_and_inaccessible_dept(tmp_path: Path) -> None:
    """Test natural queue exhaustion vs max_pages limit, max_pdfs limit, and inaccessible department page."""
    pdf_bytes = _build_text_pdf_bytes()
    home_html = """
    <html><head><title>Sample University, Pune</title></head>
    <body>
      <h1>Sample University</h1>
      <p>Pune, Maharashtra. info@sampleu.edu.in</p>
      <a href="/programmes">Programmes</a>
      <a href="/departments">Departments</a>
      <a href="/fees1.pdf">Fee Structure 1</a>
      <a href="/fees2.pdf">Fee Structure 2</a>
    </body></html>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/robots.txt"):
            return httpx.Response(404)
        if url == "https://sampleu.edu.in/":
            return httpx.Response(200, text=home_html)
        if url == "https://sampleu.edu.in/programmes":
            return httpx.Response(200, text="<html><title>Programmes</title><body><main><ul><li>B.Sc (Physics)</li></ul></main></body></html>")
        if url == "https://sampleu.edu.in/departments":
            return httpx.Response(200, text="<html><title>Departments</title><body><main><h2>Department of Physics</h2></main></body></html>")
        if url.endswith(".pdf"):
            return httpx.Response(200, content=pdf_bytes, headers={"Content-Type": "application/pdf"})
        return httpx.Response(404)

    # 1. Exhausted eligible queue cleanly
    with _make_fetcher(tmp_path / "full", handler) as fetcher:
        r_full = crawl_official_website(
            college_id=1, college_name="Sample University", city_name="Pune", state_name="Maharashtra",
            official_website_url="https://sampleu.edu.in/", fetcher=fetcher, max_pages=10, max_pdfs=5,
        )
    assert r_full.coverage is not None
    assert r_full.coverage.crawl_completion_reason == "exhausted_eligible_queue"
    assert r_full.coverage.hit_page_limit is False
    assert r_full.coverage.hit_pdf_limit is False
    assert r_full.coverage.relevant_pages_remaining == 0
    assert r_full.coverage.department_pages_visited == 1
    assert r_full.coverage.programme_pages_visited == 1

    # 2. Stops at max_pages=2 while departments remain unvisited
    with _make_fetcher(tmp_path / "p_limit", handler) as fetcher:
        r_plim = crawl_official_website(
            college_id=1, college_name="Sample University", city_name="Pune", state_name="Maharashtra",
            official_website_url="https://sampleu.edu.in/", fetcher=fetcher, max_pages=2, max_pdfs=5,
        )
    assert r_plim.coverage is not None
    assert r_plim.coverage.hit_page_limit is True
    assert r_plim.coverage.relevant_pages_remaining >= 1
    assert r_plim.coverage.crawl_completion_reason == "hit_page_limit"

    # 3. Stops at max_pdfs=1 while second fee PDF remains
    with _make_fetcher(tmp_path / "pdf_limit", handler) as fetcher:
        r_pdflim = crawl_official_website(
            college_id=1, college_name="Sample University", city_name="Pune", state_name="Maharashtra",
            official_website_url="https://sampleu.edu.in/", fetcher=fetcher, max_pages=10, max_pdfs=1,
        )
    assert r_pdflim.coverage is not None
    assert r_pdflim.coverage.hit_pdf_limit is True
    assert r_pdflim.coverage.crawl_completion_reason == "hit_pdf_limit"

    # 4. Inaccessible /departments page -> partial_fetch_errors & inaccessible_relevant_pages == 1
    def dept_down_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://sampleu.edu.in/departments":
            return httpx.Response(500, text="Server Error")
        return handler(request)

    with _make_fetcher(tmp_path / "dept_down", dept_down_handler) as fetcher:
        r_down = crawl_official_website(
            college_id=1, college_name="Sample University", city_name="Pune", state_name="Maharashtra",
            official_website_url="https://sampleu.edu.in/", fetcher=fetcher, max_pages=10, max_pdfs=5,
        )
    assert r_down.status == "crawl_partial"
    assert r_down.coverage is not None
    assert r_down.coverage.inaccessible_relevant_pages == 1
    assert r_down.coverage.relevant_pages_remaining >= 1


def test_roman_numeral_year_prefix_normalization_and_preservation() -> None:
    """Strip year-of-study Roman prefix only with fee/year evidence; preserve legitimate & ambiguous Roman numerals."""
    # Safe year-of-study normalization in fee table context
    norm1, note1, rev1 = normalize_year_prefix_course_name("II B.COM (AIDED & S.F)", is_pdf_fee_table=True)
    assert norm1 == "B.COM (AIDED & S.F)"
    assert note1 is not None and "II" in note1
    assert rev1 is False

    norm2, note2, rev2 = normalize_year_prefix_course_name("IV B.B.A., (S.F)", is_pdf_fee_table=True)
    assert norm2 == "B.B.A., (S.F)"
    assert rev2 is False

    # Ambiguous leading Roman numeral ('I' or without fee/year context) -> preserved + manual review
    norm_amb, note_amb, rev_amb = normalize_year_prefix_course_name("I B.A. (History)", is_pdf_fee_table=False)
    assert norm_amb == "I B.A. (History)"
    assert rev_amb is True and note_amb is not None

    # Legitimate mid/trailing Roman numerals must NEVER be stripped
    for legit in ("B.A. Part II", "Diploma in Music II", "Paper III", "Level II"):
        norm_l, note_l, rev_l = normalize_year_prefix_course_name(legit, is_pdf_fee_table=True)
        assert norm_l == legit
        assert note_l is None
        assert rev_l is False


def test_fee_table_entry_classification_and_extraction(tmp_path: Path) -> None:
    """Fee cohorts, totals, refundable deposits, and unclassified headers must not become courses."""
    cls1, deg1, _ = classify_fee_table_entry("PhD Newly Enrolled Students in July 2026", in_fee_context=True)
    assert cls1 == "fee_cohort_or_category"
    assert deg1 == "Ph.D"

    cls2, deg2, _ = classify_fee_table_entry("MTech (All Categories)", in_fee_context=True)
    assert cls2 == "fee_cohort_or_category"
    assert deg2 == "M.Tech"

    cls3, deg3, _ = classify_fee_table_entry(
        "Total Fee payable for two years for M.Tech Program (excluding refundable charges)",
        in_fee_context=True,
    )
    assert cls3 == "fee_summary_or_total"
    assert deg3 == "M.Tech"

    cls4, deg4, _ = classify_fee_table_entry("Caution Deposit (Refundable)", in_fee_context=True)
    assert cls4 == "refundable_or_other_charge"
    assert deg4 is None

    cls5, deg5, _ = classify_fee_table_entry("Certificate Charges", in_fee_context=False)
    assert cls5 == "refundable_or_other_charge"
    assert deg5 is None

    cls6, deg6, _ = classify_fee_table_entry("Bachelor of Technology (B.Tech)", in_fee_context=True)
    assert cls6 == "actual_course"
    assert deg6 == "B.Tech"

    cls7, deg7, _ = classify_fee_table_entry("Executive M. Tech", in_fee_context=True)
    assert cls7 == "actual_course"
    assert deg7 == "M.Tech"

    cls8, deg8, _ = classify_fee_table_entry("Miscellaneous Head", in_fee_context=True)
    assert cls8 == "unclassified"
    assert deg8 is None

    home_html = """
    <html><head><title>Sample Institute, Pune</title></head>
    <body>
      <h1>Sample Institute Pune</h1>
      <p>Pune, Maharashtra. contact@sampleinst.edu.in</p>
      <a href="/academics/fee-structure/">Fee Structure</a>
    </body></html>
    """
    fee_html = """
    <html><head><title>Fee Structure 2026 | Sample Institute</title></head>
    <body><main>
      <table>
        <tr><th>Category / Programme</th><th>Amount</th></tr>
        <tr><td>PhD Newly Enrolled Students in July 2026</td><td>Rs. 32,000</td></tr>
        <tr><td>MTech (All Categories)</td><td>Rs. 48,000</td></tr>
        <tr><td>Total Fee payable for two years for M.Tech Program (excluding refundable charges)</td><td>Rs. 1,20,000</td></tr>
        <tr><td>Caution Deposit (Refundable)</td><td>Rs. 10,000</td></tr>
        <tr><td>General Levy Head</td><td>Rs. 2,500</td></tr>
        <tr><td>Master of Science (M.Sc)</td><td>Rs. 25,000</td></tr>
      </table>
    </main></body></html>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/robots.txt"):
            return httpx.Response(404)
        if url == "https://sampleinst.edu.in/":
            return httpx.Response(200, text=home_html)
        if url == "https://sampleinst.edu.in/academics/fee-structure/":
            return httpx.Response(200, text=fee_html)
        return httpx.Response(404)

    with _make_fetcher(tmp_path, handler) as fetcher:
        res = crawl_official_website(
            college_id=99,
            college_name="Sample Institute",
            city_name="Pune",
            state_name="Maharashtra",
            official_website_url="https://sampleinst.edu.in/",
            fetcher=fetcher,
            max_pages=4,
        )

    extracted_course_names = {c.course_name for c in res.courses}
    assert extracted_course_names == {"Master of Science (M.Sc)"}
    by_entry = {f.course_or_program: f for f in res.fees}
    assert by_entry["PhD Newly Enrolled Students in July 2026"].entry_classification == "fee_cohort_or_category"
    assert by_entry["PhD Newly Enrolled Students in July 2026"].linked_degree == "Ph.D"
    assert by_entry["MTech (All Categories)"].entry_classification == "fee_cohort_or_category"
    assert by_entry["Total Fee payable for two years for M.Tech Program (excluding refundable charges)"].entry_classification == "fee_summary_or_total"
    assert by_entry["Caution Deposit (Refundable)"].entry_classification == "refundable_or_other_charge"
    assert by_entry["Caution Deposit (Refundable)"].linked_degree is None
    assert by_entry["General Levy Head"].entry_classification == "unclassified"
    assert by_entry["General Levy Head"].needs_manual_review is True


def test_programme_label_normalization_multi_degree_and_design() -> None:
    """Test multi-degree splitting, umbrella review routing, and Design (MDes) vs real Design specs."""
    a_online = analyze_programme_label("Online M Tech and MDes Programs")
    assert a_online.kind == "ambiguous_umbrella"
    assert a_online.degrees == ("M.Tech", "M.Des")
    assert a_online.study_mode == "Online"
    assert a_online.needs_manual_review is True

    a_reg_prog = analyze_programme_label("Regular MTech/MDes Programs")
    assert a_reg_prog.kind == "ambiguous_umbrella"
    assert a_reg_prog.degrees == ("M.Tech", "M.Des")
    assert a_reg_prog.study_mode == "Full Time"
    assert a_reg_prog.needs_manual_review is True

    a_reg_split = analyze_programme_label("MTech / MDes Regular")
    assert a_reg_split.kind == "split_candidates"
    assert a_reg_split.candidate_labels == ("M.Tech", "M.Des")
    assert a_reg_split.study_mode == "Full Time"
    assert a_reg_split.needs_manual_review is True

    # 'Design (MDes)' is normalized cleanly without treating 'Design' or 'MDes' as specialization
    deg_d, spec_d, lvl_d = split_degree_and_specialization("Design (MDes)")
    assert deg_d == "M.Des" and spec_d is None and lvl_d == "PG"
    a_design = analyze_programme_label("Design (MDes)")
    assert a_design.kind == "single" and a_design.candidate_labels == ("M.Des",)

    # Genuine standalone Design specialization MUST be preserved
    deg_pd, spec_pd, _ = split_degree_and_specialization("Master of Design (Product Design)")
    assert deg_pd == "M.Des" and spec_pd == "Product Design"
    deg_de, spec_de, _ = split_degree_and_specialization("M.Tech (Design Engineering)")
    assert deg_de == "M.Tech" and spec_de == "Design Engineering"


def test_pdf_fee_document_context_preceding_headings_and_multiple_programmes() -> None:
    """Fee rows inherit preceding degree headings when structurally supported; separate pages never leak."""
    doc = pymupdf.open()
    # Page 1: Hierarchical fee table with spanned banner, column header, Roman parent row, and numbered sub-row
    p1 = doc.new_page()
    p1.draw_rect(pymupdf.Rect(30, 40, 540, 62))
    p1.insert_text((34, 55), "FEE PARTICULARS FOR U.G. COURSES 2024 - 2025", fontsize=8)
    y = 62
    for row_vals in (
        ["S.NO.", "PROGRAMMES", "AMOUNT / SEMESTER"],
        ["I", "B.A (AIDED)", ""],
        ["1", "HISTORY", "Rs. 5,000"],
        ["", "Caution Deposit (Refundable)", "Rs. 2,000"],
    ):
        for col_i, val in enumerate(row_vals):
            r = pymupdf.Rect(30 + col_i * 170, y, 200 + col_i * 170, y + 22)
            p1.draw_rect(r)
            if val:
                p1.insert_text((34 + col_i * 170, y + 15), val, fontsize=8)
        y += 22

    # Page 2: Independent PG programme fee table (must NOT inherit Page 1's 'B.A (AIDED)')
    p2 = doc.new_page()
    p2.draw_rect(pymupdf.Rect(30, 40, 540, 62))
    p2.insert_text((34, 55), "M.Tech Fee Structure 2026", fontsize=8)
    y2 = 62
    for row_vals in (
        ["Programme", "Fee Details", "Remarks"],
        ["M.Tech Computer Science", "Rs. 45,000 per semester", "Tuition"],
        ["Unnamed Levy", "Rs. 1,200", "Check"],
    ):
        for col_i, val in enumerate(row_vals):
            r = pymupdf.Rect(30 + col_i * 170, y2, 200 + col_i * 170, y2 + 22)
            p2.draw_rect(r)
            if val:
                p2.insert_text((34 + col_i * 170, y2 + 15), val, fontsize=8)
        y2 += 22

    pdf_res = extract_pdf_bytes(doc.tobytes(), source_url="https://u.edu/fees.pdf", retrieved_at="2026-11-27T00:00:00Z")
    _courses, fees = _extract_courses_and_fees_from_pdf(pdf_res, college_id=77)

    hist = next(f for f in fees if f.course_or_program == "HISTORY")
    assert hist.pdf_page_number == 1
    assert hist.table_section_heading == "FEE PARTICULARS FOR U.G. COURSES 2024 - 2025"
    assert hist.parent_program_heading == "B.A (AIDED)"
    assert hist.linked_degree == "BA"
    assert hist.billing_period == "semester"

    dep = next(f for f in fees if "Caution Deposit" in f.course_or_program)
    assert dep.parent_program_heading is None and dep.linked_degree is None

    levy = next(f for f in fees if f.course_or_program == "Unnamed Levy")
    assert levy.pdf_page_number == 2
    assert levy.table_section_heading == "M.Tech Fee Structure 2026"
    assert levy.linked_degree == "M.Tech"  # Inherited from Page 2 M.Tech banner, NEVER Page 1 BA!
    assert levy.billing_period == "unknown"  # Never guessed!
    assert levy.needs_manual_review is True

    # Page 1 numbered child subject 'HISTORY' under confirmed 'B.A (AIDED)' is fee_subject_row, not unclassified!
    assert hist.entry_classification == "fee_subject_row"


def test_avvm_document_structure_roman_sequences_admin_qualifiers_and_subjects() -> None:
    """Test AVVM-style hierarchical fee PDF: sequence Romans, AIDED/S.F qualifiers, subjects, and intact titles."""
    # 1. Context-aware Roman & administrative qualifier normalization
    no_admin, qual = strip_administrative_qualifiers("II B.COM (AIDED & S.F)")
    assert no_admin == "II B.COM" and qual == "AIDED & S.F"
    deg_bcom, spec_bcom, _ = split_degree_and_specialization("II B.COM (AIDED & S.F)")
    assert deg_bcom == "B.Com" and spec_bcom is None

    norm_bcom, note_bcom, rev_bcom = normalize_academic_course_name(
        "II B.COM (AIDED & S.F)", is_pdf_fee_table=True, has_sequence_column=True
    )
    assert norm_bcom == "B.Com" and rev_bcom is False
    assert note_bcom is not None and "II" in note_bcom and "AIDED & S.F" in note_bcom

    norm_comapp, _, rev_ca = normalize_academic_course_name(
        "B.COM. COM. APPLICATION", is_pdf_fee_table=True, has_sequence_column=True
    )
    assert norm_comapp == "B.Com (Computer Applications)" and rev_ca is False

    # Genuine Roman numerals in academic titles are NEVER stripped, and ambiguous leading 'I' without sequence context stays flagged
    for intact in ("B.A. Part II", "Diploma in Music II", "Paper III"):
        n_ok, _, r_ok = normalize_academic_course_name(intact, is_pdf_fee_table=False, has_sequence_column=False)
        assert n_ok == intact and r_ok is False
    n_amb, _, r_amb = normalize_academic_course_name("I B.A. (History)", is_pdf_fee_table=False, has_sequence_column=False)
    assert n_amb == "I B.A. (History)" and r_amb is True

    # 2. Full synthetic AVVM-style PDF extraction
    doc = pymupdf.open()
    pg = doc.new_page()
    pg.draw_rect(pymupdf.Rect(30, 30, 540, 52))
    pg.insert_text((34, 45), "FEE PARTICULARS FOR U.G. COURSES 2024 - 2025", fontsize=8)
    y = 52
    rows = [
        ["S.NO.", "PROGRAMMES", "AMOUNT / SEMESTER"],
        ["I", "B.A (AIDED)", ""],
        ["1", "HISTORY", "Rs. 3,000"],
        ["2", "ECONOMICS", "Rs. 3,000"],
        ["3", "TAMIL", "Rs. 3,000"],
        ["II", "B.COM (AIDED & S.F)", ""],
        ["4", "B.COM. COM. APPLICATION", "Rs. 6,500"],
        ["", "Unlinked Misc Charge", "Rs. 1,500"],
    ]
    for rvals in rows:
        for ci, val in enumerate(rvals):
            pg.draw_rect(pymupdf.Rect(30 + ci * 170, y, 200 + ci * 170, y + 20))
            if val:
                pg.insert_text((34 + ci * 170, y + 14), val, fontsize=8)
        y += 20

    pdf_res = extract_pdf_bytes(doc.tobytes(), source_url="https://avvm.edu/fees.pdf", retrieved_at="2026-11-27T00:00:00Z")
    courses, fees = _extract_courses_and_fees_from_pdf(pdf_res, college_id=1)

    course_raw_names = [c.course_name for c in courses]
    assert "HISTORY" not in course_raw_names
    assert "ECONOMICS" not in course_raw_names
    assert "TAMIL" not in course_raw_names
    assert "Unlinked Misc Charge" not in course_raw_names

    subj_map = {f.course_or_program: f for f in fees}
    for subj in ("HISTORY", "ECONOMICS", "TAMIL"):
        assert subj_map[subj].entry_classification == "fee_subject_row"
        assert subj_map[subj].parent_program_heading == "B.A (AIDED)"
        assert subj_map[subj].linked_degree == "BA"
        assert subj_map[subj].needs_manual_review is False

    assert subj_map["Unlinked Misc Charge"].entry_classification == "unclassified"
    assert subj_map["Unlinked Misc Charge"].needs_manual_review is True


def test_stage75_specialization_roman_consistency_in_pdf_extraction() -> None:
    """Verify official_courses.specialization never retains sequence Romans like III while preserving intact titles."""
    doc = pymupdf.open()
    pg = doc.new_page()
    pg.draw_rect(pymupdf.Rect(30, 30, 540, 52))
    pg.insert_text((34, 45), "FEE PARTICULARS FOR U.G. COURSES 2024 - 2025", fontsize=8)
    y = 52
    rows = [
        ["S.NO.", "PROGRAMMES", "AMOUNT / SEMESTER"],
        ["III", "B.Sc (AIDED & S.F)", ""],
        ["1", "B.COM. COM. APPLICATION", "Rs. 6,500"],
        ["2", "B.A. Part II", "Rs. 3,500"],
        ["3", "Diploma in Music II", "Rs. 4,000"],
    ]
    for rvals in rows:
        for ci, val in enumerate(rvals):
            pg.draw_rect(pymupdf.Rect(30 + ci * 170, y, 200 + ci * 170, y + 20))
            if val:
                pg.insert_text((34 + ci * 170, y + 14), val, fontsize=8)
        y += 20

    # Force a combined row just like PyMuPDF produced for 'III B.Sc (AIDED & S.F)'
    from src.scrapers.pdf_extractor import PdfExtractionResult, PdfPageContent
    synthetic_res = PdfExtractionResult(
        source_url="https://avvm.edu/fees.pdf",
        retrieved_at="2026-11-27T00:00:00Z",
        title="AVVM Fees",
        page_count=1,
        status="extracted",
        is_scanned_ocr_required=False,
        pages=(
            PdfPageContent(
                page_number=1,
                text="FEE PARTICULARS FOR U.G. COURSES 2024 - 2025",
                tables=(
                    (
                        ("FEE PARTICULARS FOR U.G. COURSES 2024 - 2025", "", ""),
                        ("S.NO.", "PROGRAMMES", "AMOUNT / SEMESTER"),
                        ("III B.Sc (AIDED & S.F)", "", ""),
                        ("1", "B.COM. COM. APPLICATION", "6500"),
                        ("2", "B.A. Part II", "3500"),
                        ("3", "Diploma in Music II", "4000"),
                    ),
                ),
                char_count=200,
                image_count=0,
                likely_scanned=False,
            ),
        ),
    )
    courses, _fees = _extract_courses_and_fees_from_pdf(synthetic_res, college_id=1)
    by_raw = {c.course_name: c for c in courses}

    bsc = by_raw["III B.Sc (AIDED & S.F)"]
    assert bsc.degree_name == "B.Sc"
    assert bsc.normalized_course_name == "B.Sc"
    assert bsc.specialization is None  # No leftover 'III'!

    bcom_ca = by_raw["B.COM. COM. APPLICATION"]
    assert bcom_ca.degree_name == "B.Com"
    assert bcom_ca.normalized_course_name == "B.Com (Computer Applications)"
    assert bcom_ca.specialization == "Computer Applications"

    assert by_raw["B.A. Part II"].specialization == "Part II"
    assert by_raw["Diploma in Music II"].specialization == "Music II"
