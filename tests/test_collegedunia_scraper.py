"""Offline unit tests for Stage 4 utilities, URL resolver, CollegeDunia scraper, and SQLite persistence."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import httpx
import pandas as pd

from src.audit.state_store import StateStore
from src.scrapers.college_url_resolver import resolve_college_url
from src.scrapers.collegedunia import scrape_collegedunia_college
from src.utils.browser import PoliteHttpFetcher
from src.utils.retry import RetryPolicy


def _make_fetcher(tmp_path: Path, handler, *, max_retries: int = 2) -> PoliteHttpFetcher:
    transport = httpx.MockTransport(handler)
    return PoliteHttpFetcher(
        cache_pages_dir=tmp_path / "cache" / "pages",
        timeout_seconds=5.0,
        rate_limit_delay_seconds=0.0,
        max_concurrency=2,
        cache_ttl_hours=24,
        retry_policy=RetryPolicy(max_retries=max_retries, base_delay_seconds=0.01, jitter_seconds=0.0),
        transport=transport,
        sleep_fn=lambda _s: None,
    )


def _sample_overview_html(
    *,
    name: str = "AVVM Sri Pushpam College [AVVM], Thanjavur",
    official_url: str = "https://avvmspc.ac.in/",
    breadcrumb_city: str = "Thanjavur",
) -> str:
    ld = json.dumps(
        {
            "@context": "http://schema.org/",
            "@type": "CollegeOrUniversity",
            "name": name,
            "url": official_url,
        }
    )
    return f"""
    <html>
      <head>
        <title>{name}: Courses, Fees &amp; Admission 2026</title>
        <script type="application/ld+json">{ld}</script>
      </head>
      <body>
        <h1>{name}</h1>
        <nav>{breadcrumb_city}, Tamil Nadu</nav>
        <a href="/college/1-avvm-sri-pushpam-college-avvm-thanjavur/courses-fees">Courses &amp; Fees</a>
        <a href="/college/1-avvm-sri-pushpam-college-avvm-thanjavur/cutoff">CutOff</a>
      </body>
    </html>
    """


def test_url_resolver_verifies_identity_without_guessing_and_caches_html(tmp_path: Path) -> None:
    """Resolver discovers candidate via public directory, verifies name/location, and caches HTML."""
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        if url.endswith("/robots.txt"):
            return httpx.Response(200, text="User-agent: *\nDisallow: /web-api/*\n")
        if url == "https://collegedunia.com/thanjavur-colleges":
            html = '<a href="https://collegedunia.com/college/1-avvm-sri-pushpam-college-avvm-thanjavur">AVVM Sri Pushpam College</a>'
            return httpx.Response(200, text=html)
        if url == "https://collegedunia.com/college/1-avvm-sri-pushpam-college-avvm-thanjavur":
            return httpx.Response(200, text=_sample_overview_html())
        return httpx.Response(404, text="Not Found")

    with _make_fetcher(tmp_path, handler) as fetcher:
        res1 = resolve_college_url(
            college_id=1,
            college_name="AVVM Sri Pushpam College [AVVM]",
            city_name="Thanjavur",
            state_name="Tamil Nadu",
            fetcher=fetcher,
        )
        assert res1.status == "verified"
        assert res1.resolved_url == "https://collegedunia.com/college/1-avvm-sri-pushpam-college-avvm-thanjavur"
        assert res1.identity_score is not None and res1.identity_score >= 78.0
        assert res1.verification is not None and res1.verification.location_matched is True

        # Second call for the same URL must hit local disk cache rather than network
        calls_before = len(calls)
        cached_fetch = fetcher.fetch(res1.resolved_url, college_id=1)
        assert cached_fetch.from_cache is True
        assert len(calls) == calls_before
        assert cached_fetch.cache_html_path is not None and cached_fetch.cache_html_path.exists()
        assert cached_fetch.cache_meta_path is not None and cached_fetch.cache_meta_path.exists()


def test_url_resolver_marks_uncertain_identity_for_manual_review(tmp_path: Path) -> None:
    """If candidate page has wrong name/city, resolver returns needs_review instead of guessing."""
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/robots.txt"):
            return httpx.Response(200, text="User-agent: *\n")
        if url == "https://collegedunia.com/pune-colleges":
            return httpx.Response(
                200,
                text='<a href="https://collegedunia.com/college/999-completely-different-institute-mumbai">Completely Different Institute</a>',
            )
        if url == "https://collegedunia.com/college/999-completely-different-institute-mumbai":
            return httpx.Response(
                200,
                text=_sample_overview_html(
                    name="Unrelated Engineering College, Mumbai",
                    official_url="https://unrelated.edu",
                    breadcrumb_city="Mumbai",
                ),
            )
        return httpx.Response(404)

    with _make_fetcher(tmp_path, handler) as fetcher:
        res = resolve_college_url(
            college_id=77,
            college_name="Alpha Arts College",
            city_name="Pune",
            state_name="Maharashtra",
            fetcher=fetcher,
            known_candidate_urls=["https://collegedunia.com/college/999-completely-different-institute-mumbai"],
        )
        assert res.status == "needs_review"
        assert res.resolved_url is None


def test_scraper_extracts_courses_official_url_and_distinguishes_cutoff_outcomes(tmp_path: Path) -> None:
    """Verify course extraction, 2025/2026 cutoff filtering (ignoring generic admission links), and 404 cutoff."""
    base = "https://collegedunia.com/college/1-avvm-sri-pushpam-college-avvm-thanjavur"
    courses_html = f"""
    <html><body>
      <div>
        <a href="{base}/bachelor-of-computer-applications-bca-5105">Bachelor of Computer Applications [BCA]</a>
        <span>3 Years | Full Time | ₹ 39,000</span>
      </div>
      <table>
        <tr><th>Course or subject</th><th>Fee per semester, 2026-27 (INR)</th></tr>
        <tr><td>B.Com Computer Applications</td><td>7,900</td></tr>
      </table>
    </body></html>
    """
    cutoff_html_with_links = """
    <html><body>
      <a href="/admission">Admission Alerts 2026</a>
      <a href="https://collegedunia.com/college/1-avvm/admission">Admissions 2025</a>
      <h2>AVVM TANCET Cutoff 2026</h2>
      <a href="#tancet-2026">TANCET MBA Cutoff 2026 Category-wise</a>
      <a href="https://static.tn-mbamca.com/docs/MBA-ALLOTMENT-2025.pdf">Official 2025 MBA Provisional Allotment List</a>
    </body></html>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/robots.txt"):
            return httpx.Response(200, text="User-agent: *\n")
        if url == base:
            return httpx.Response(200, text=_sample_overview_html())
        if url == f"{base}/courses-fees":
            return httpx.Response(200, text=courses_html)
        if url == f"{base}/cutoff":
            return httpx.Response(200, text=cutoff_html_with_links)
        return httpx.Response(404)

    with _make_fetcher(tmp_path, handler) as fetcher:
        scrape = scrape_collegedunia_college(college_id=1, collegedunia_url=base, fetcher=fetcher)

    assert scrape.status == "scrape_ok"
    assert scrape.official_website_url == "https://avvmspc.ac.in/"
    assert scrape.official_website_source_url == base
    assert len(scrape.courses) == 2
    assert scrape.courses[0].course_name == "Bachelor of Computer Applications [BCA]"
    assert scrape.courses[0].source_url == f"{base}/courses-fees"

    assert scrape.cutoff_check_status == "verified_cutoff_link"
    years = {c.academic_year for c in scrape.cutoffs_2025_2026}
    assert years == {2025, 2026}
    # Generic admission links must NOT be included
    assert all("/admission" not in c.cutoff_url for c in scrape.cutoffs_2025_2026)


def test_cutoff_no_link_found_vs_page_inaccessible(tmp_path: Path) -> None:
    """Cutoff checker must distinguish HTTP 200 (no link) from HTTP 404/403 (inaccessible)."""
    base = "https://collegedunia.com/college/2-sample"

    # Case A: Cutoff returns 200 with only generic admission link -> no_link_found
    def handler_no_cutoff(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/robots.txt"):
            return httpx.Response(200, text="User-agent: *\n")
        if url == base:
            return httpx.Response(200, text=_sample_overview_html(name="Sample College, Pune"))
        if url == f"{base}/courses-fees":
            return httpx.Response(200, text="<html><body></body></html>")
        if url == f"{base}/cutoff":
            return httpx.Response(200, text='<html><body><a href="/admission">Admissions 2026</a></body></html>')
        return httpx.Response(404)

    with _make_fetcher(tmp_path / "case_a", handler_no_cutoff) as fetcher:
        res_a = scrape_collegedunia_college(college_id=2, collegedunia_url=base, fetcher=fetcher)
    assert res_a.cutoff_check_status == "no_link_found"
    assert res_a.status == "scrape_ok"

    # Case B: Cutoff returns 404 -> page_inaccessible & scrape_partial
    def handler_404_cutoff(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/robots.txt"):
            return httpx.Response(200, text="User-agent: *\n")
        if url == base:
            return httpx.Response(200, text=_sample_overview_html(name="Sample College, Pune"))
        if url == f"{base}/courses-fees":
            return httpx.Response(200, text="<html><body></body></html>")
        return httpx.Response(404)

    with _make_fetcher(tmp_path / "case_b", handler_404_cutoff) as fetcher:
        res_b = scrape_collegedunia_college(college_id=2, collegedunia_url=base, fetcher=fetcher)
    assert res_b.cutoff_check_status == "page_inaccessible"
    assert res_b.status == "scrape_partial"


def test_http_errors_retries_timeouts_robots_and_bot_block(tmp_path: Path) -> None:
    """Verify retries on 429/500/timeout, no retry on 403/404, robots.txt enforcement, and CAPTCHA stop."""
    attempt_counts = {"flaky_500": 0, "rate_429": 0, "forbidden_403": 0, "timeout": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/robots.txt"):
            return httpx.Response(200, text="User-agent: *\nDisallow: /web-api/\nDisallow: /*?course_id=\n")
        if url.endswith("/flaky-500"):
            attempt_counts["flaky_500"] += 1
            if attempt_counts["flaky_500"] < 3:
                return httpx.Response(500, text="Server Error")
            return httpx.Response(200, text="<html>Recovered</html>")
        if url.endswith("/rate-429"):
            attempt_counts["rate_429"] += 1
            if attempt_counts["rate_429"] == 1:
                return httpx.Response(429, headers={"Retry-After": "0"}, text="Slow down")
            return httpx.Response(200, text="<html>OK after 429</html>")
        if url.endswith("/forbidden-403"):
            attempt_counts["forbidden_403"] += 1
            return httpx.Response(403, text="Forbidden")
        if url.endswith("/timeout-url"):
            attempt_counts["timeout"] += 1
            raise httpx.ReadTimeout("Simulated timeout")
        if url.endswith("/captcha-url"):
            return httpx.Response(403, text="<html>Please verify you are human (cf-turnstile)</html>")
        return httpx.Response(404)

    with _make_fetcher(tmp_path, handler, max_retries=2) as fetcher:
        r500 = fetcher.fetch("https://example.org/flaky-500", college_id=10)
        assert r500.ok and r500.attempts == 3

        r429 = fetcher.fetch("https://example.org/rate-429", college_id=10)
        assert r429.ok and r429.attempts == 2

        r403 = fetcher.fetch("https://example.org/forbidden-403", college_id=10)
        assert not r403.ok and r403.category == "forbidden_403" and r403.attempts == 1

        r_to = fetcher.fetch("https://example.org/timeout-url", college_id=10)
        assert not r_to.ok and r_to.category == "timeout" and r_to.attempts == 3

        r_rob = fetcher.fetch("https://example.org/courses?course_id=5", college_id=10)
        assert not r_rob.ok and r_rob.category == "robots_disallowed" and r_rob.attempts == 0

        r_cap = fetcher.fetch("https://example.org/captcha-url", college_id=10)
        assert not r_cap.ok and r_cap.category == "captcha_or_bot_block" and r_cap.attempts == 1


def test_sqlite_persists_stage4_without_marking_completed_and_retry_failed(tmp_path: Path) -> None:
    """Verify Stage 4 SQLite persistence keeps audit status != completed and supports --retry-failed."""
    store = StateStore(tmp_path / "cache" / "audit.db")
    store.populate_colleges(
        pd.DataFrame(
            {
                "college_id": [1, 2, 3],
                "college_name": ["C1", "C2", "C3"],
                "state_name": ["TN", "MH", "KA"],
                "city_name": ["Thanjavur", "Pune", "Bangalore"],
                "course_count": [10, 20, 30],
            }
        )
    )

    store.mark_in_progress(1)
    store.save_resolution_result(
        college_id=1,
        resolution_status="verified",
        resolved_url="https://collegedunia.com/college/1-c1",
        identity_score=95.0,
        reason="Verified",
    )
    store.save_collegedunia_scrape(
        college_id=1,
        collegedunia_url="https://collegedunia.com/college/1-c1",
        scrape_status="scrape_ok",
        official_website_url="https://c1.edu.in",
        courses=[
            {
                "course_name": "B.Sc CS",
                "course_url": "https://collegedunia.com/college/1-c1/bsc-cs",
                "study_mode": "Full Time",
                "duration_text": "3 Years",
                "fee_text": "₹ 30,000",
                "source_url": "https://collegedunia.com/college/1-c1/courses-fees",
                "retrieved_at": "2026-11-26T18:00:00+00:00",
            }
        ],
        cutoffs=[],
        cutoff_check_status="no_link_found",
        cutoff_check_reason="No 2025/2026 link found.",
    )
    c1 = store.get_college(1)
    assert c1 is not None
    assert c1.status == "in_progress"  # Never marked completed in Stage 4!
    assert c1.scrape_status == "scrape_ok"
    assert len(store.get_scraped_courses(1)) == 1
    assert store.get_scraped_cutoffs(1)[0]["cutoff_status"] == "no_link_found"

    # College 2 failed; verify --resume skips it while --retry-failed selects it
    store.mark_in_progress(2)
    store.save_resolution_result(
        college_id=2,
        resolution_status="failed",
        resolved_url=None,
        identity_score=None,
        reason="Timeout",
    )
    assert [c.college_id for c in store.select_colleges(resume=True)] == [1, 3]
    assert [c.college_id for c in store.select_colleges(retry_failed=True)] == [2]
    assert [c.college_id for c in store.select_colleges(resume=True, retry_failed=True)] == [1, 3, 2]


def test_collegedunia_preserves_parent_category_slug_and_context(tmp_path: Path) -> None:
    """Verify CollegeDunia scraper captures parent_category, course_slug, page_context, and study_mode."""
    courses_html = """
    <html><body>
      <h2>M.Tech Specializations</h2>
      <p>Full-Time M.Tech postgraduate disciplines at Institute X.</p>
      <table>
        <tr><th>Course</th><th>Department</th></tr>
        <tr><td><a href="/university/99-inst-x/mtech-data-science">Data Science</a></td><td>CSE</td></tr>
      </table>
      <h2>Does Institute X offer online courses?</h2>
      <p>Some of the top online MTech/MDes programs include:</p>
      <table>
        <tr><th>Course</th><th>Offering Department</th></tr>
        <tr><td>EV Technology</td><td>Interdisciplinary Centre</td></tr>
      </table>
    </body></html>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/robots.txt"):
            return httpx.Response(404)
        if url == "https://collegedunia.com/university/99-inst-x":
            return httpx.Response(200, text="<html><head><title>Institute X</title></head><body><a href='/university/99-inst-x/courses-fees'>Courses</a></body></html>")
        if url == "https://collegedunia.com/university/99-inst-x/courses-fees":
            return httpx.Response(200, text=courses_html)
        return httpx.Response(404)

    with _make_fetcher(tmp_path, handler) as fetcher:
        res = scrape_collegedunia_college(
            college_id=99,
            collegedunia_url="https://collegedunia.com/university/99-inst-x",
            fetcher=fetcher,
        )

    by_name = {c.course_name: c for c in res.courses}
    ds = by_name["Data Science"]
    assert ds.parent_category == "M.Tech Specializations"
    assert ds.course_slug == "mtech-data-science"
    assert ds.course_url == "https://collegedunia.com/university/99-inst-x/mtech-data-science"

    ev = by_name["EV Technology"]
    assert ev.parent_category == "Does Institute X offer online courses?"
    assert ev.study_mode == "Online"
    assert ev.page_context is not None and "Interdisciplinary Centre" in ev.page_context

    # Persist into StateStore and verify columns round-trip cleanly
    store = StateStore(tmp_path / "cache" / "audit.db")
    store.populate_colleges(
        pd.DataFrame(
            {
                "college_id": [99],
                "college_name": ["Institute X"],
                "state_name": ["TS"],
                "city_name": ["Hyderabad"],
                "course_count": [1],
            }
        )
    )
    from dataclasses import asdict
    store.mark_in_progress(99)
    store.save_collegedunia_scrape(
        college_id=99,
        collegedunia_url=res.collegedunia_url,
        scrape_status=res.status,
        official_website_url=res.official_website_url,
        courses=[asdict(c) for c in res.courses],
        cutoffs=[],
        cutoff_check_status=res.cutoff_check_status,
        cutoff_check_reason=res.cutoff_check_reason,
    )
    stored = {r["course_name"]: r for r in store.get_scraped_courses(99)}
    assert stored["Data Science"]["parent_category"] == "M.Tech Specializations"
    assert stored["Data Science"]["course_slug"] == "mtech-data-science"
    assert "Interdisciplinary Centre" in (stored["EV Technology"]["page_context"] or "")
