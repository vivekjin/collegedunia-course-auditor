"""Public CollegeDunia HTML scraper for courses, official website URL, and 2025/2026 cutoffs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from typing import Literal
from urllib.parse import parse_qs, urljoin, urlparse

from bs4 import BeautifulSoup

from src.utils.browser import FetchResult, PoliteHttpFetcher
from src.utils.logger import get_logger

logger = get_logger(__name__)

CutoffCheckStatus = Literal[
    "verified_cutoff_link",
    "candidate_links_broken",
    "candidate_links_inaccessible",
    "candidate_links_unverified",
    "no_link_found",
    "page_inaccessible",
]
CutoffLinkValidationStatus = Literal["valid", "broken", "inaccessible", "not_checked"]
ScrapeOutcomeStatus = Literal["scrape_ok", "scrape_partial", "scrape_failed", "blocked_or_robots"]

_SOCIAL_OR_APP_DOMAINS: tuple[str, ...] = (
    "collegedunia.com",
    "clgd.in",
    "facebook.com",
    "twitter.com",
    "x.com",
    "linkedin.com",
    "instagram.com",
    "youtube.com",
    "play.google.com",
    "apps.apple.com",
    "whatsapp.com",
    "t.me",
)

_NON_COURSE_PATH_SEGMENTS: tuple[str, ...] = (
    "/profile",
    "/community",
    "/department",
    "/articles",
    "/overview",
    "/reviews",
    "/ranking",
    "/gallery",
    "/faculty",
    "/placement",
    "/scholarship",
    "/hostel",
    "/news",
    "/cutoff",
    "/admission",
    "/infrastructure",
    "/campus",
    "/qna",
    "/compare",
)

_CUTOFF_KEYWORDS_RE = re.compile(
    r"\b(cut[\s\-]?off|closing\s+rank|opening\s+rank|merit\s+list|allotment)\b",
    re.IGNORECASE,
)
_GENERIC_ADMISSION_RE = re.compile(r"\badmission\s*(alerts?|updates?|202[56])?\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(2025|2026)\b")


@dataclass(frozen=True)
class ScrapedCourseItem:
    """Single course extracted from a public CollegeDunia college page."""

    college_id: int
    course_name: str
    course_url: str | None
    study_mode: str | None
    duration_text: str | None
    fee_text: str | None
    source_url: str
    retrieved_at: str
    parent_category: str | None = None
    course_slug: str | None = None
    page_context: str | None = None


@dataclass(frozen=True)
class ScrapedCutoffItem:
    """Verified or candidate 2025/2026 cutoff link found on CollegeDunia with destination check."""

    college_id: int
    academic_year: int
    link_text: str
    cutoff_url: str
    course_or_category: str | None
    source_url: str
    retrieved_at: str
    validation_status: CutoffLinkValidationStatus = "not_checked"
    http_status_code: int | None = None
    validation_reason: str | None = None


@dataclass(frozen=True)
class CollegeDuniaScrapeResult:
    """Complete Stage 4 scrape result for one verified CollegeDunia college URL."""

    college_id: int
    collegedunia_url: str
    status: ScrapeOutcomeStatus
    official_website_url: str | None
    official_website_source_url: str | None
    official_website_retrieved_at: str | None
    courses: tuple[ScrapedCourseItem, ...] = field(default_factory=tuple)
    cutoff_check_status: CutoffCheckStatus = "no_link_found"
    cutoff_check_reason: str = ""
    cutoffs_2025_2026: tuple[ScrapedCutoffItem, ...] = field(default_factory=tuple)
    page_outcomes: dict[str, str] = field(default_factory=dict)
    error_message: str | None = None


def _is_external_official_candidate(href: str) -> bool:
    parsed = urlparse(href)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False
    host = parsed.netloc.lower()
    return not any(dom in host for dom in _SOCIAL_OR_APP_DOMAINS)


def _extract_official_website(html: str, source_url: str, retrieved_at: str) -> tuple[str | None, str | None, str | None]:
    """Extract the college's listed official website URL from JSON-LD or official anchor links."""
    soup = BeautifulSoup(html, "lxml")

    # 1. Structured schema.org CollegeOrUniversity.url
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = (script.string or script.get_text() or "").strip()
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        items = payload if isinstance(payload, list) else [payload]
        for item in items:
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("@type", ""))
            if "CollegeOrUniversity" in item_type or "EducationalOrganization" in item_type:
                url_val = item.get("url")
                if isinstance(url_val, str) and _is_external_official_candidate(url_val.strip()):
                    return url_val.strip(), source_url, retrieved_at

    # 2. Explicit "official website" / "official portal" external link
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not _is_external_official_candidate(href):
            continue
        text = a.get_text(" ", strip=True).lower()
        if any(kw in text for kw in ("official website", "official portal", "visit website", "official site")):
            return href, source_url, retrieved_at

    return None, None, None


def _discover_tab_url(html: str, base_url: str, tab_suffix: str) -> str:
    """Find an explicit `/courses-fees` or `/cutoff` link on the overview page, falling back cleanly."""
    soup = BeautifulSoup(html, "lxml")
    base_parsed = urlparse(base_url)
    base_prefix = base_parsed.path.rstrip("/")

    for a in soup.find_all("a", href=True):
        full = urljoin(base_url, a["href"].strip())
        parsed = urlparse(full)
        if parsed.netloc != base_parsed.netloc:
            continue
        if parsed.path.rstrip("/") == f"{base_prefix}/{tab_suffix.lstrip('/')}":
            return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"

    return f"{base_url.rstrip('/')}/{tab_suffix.lstrip('/')}"


def _extract_course_slug(course_url: str | None) -> str | None:
    if not course_url:
        return None
    parsed = urlparse(course_url)
    qs = parse_qs(parsed.query)
    if "slug" in qs and qs["slug"]:
        return qs["slug"][0].strip() or None
    if "course_id" in qs and qs["course_id"]:
        return f"course_id={qs['course_id'][0].strip()}"
    seg = parsed.path.rstrip("/").split("/")[-1].strip()
    return seg or None


_PORTAL_ONLINE_NOISE_RE = re.compile(
    r"\b(?:apply|application|admission|registration|fee|fees|payment|pay|portal|form|counselling|counseling)\s+online\b"
    r"|\bonline\s+(?:apply|application|admission|registration|fee|fees|payment|portal|form|counselling|counseling)\b",
    re.IGNORECASE,
)


def _infer_study_mode(text: str, course_slug: str | None = None, section_context: str = "") -> str | None:
    """Infer explicit study mode from text/heading context without guessing ambiguous or absent modes."""
    combined = f"{text} {course_slug or ''} {section_context}".strip()
    cleaned = _PORTAL_ONLINE_NOISE_RE.sub(" ", combined).lower()

    found: set[str] = set()
    if re.search(r"\b(?:part[\s\-]?time|executive|evening(?:\s+(?:programme|program|course|shift|classes))?)\b", cleaned):
        found.add("Part Time")
    if re.search(
        r"\b(?:full[\s\-]?time|regular(?:\s+(?:programme|program|course|mode|degree|campus|b\.?tech|m\.?tech|mba|mca|llb))?)\b",
        cleaned,
    ):
        found.add("Full Time")
    if re.search(r"\b(?:distance(?:\s+(?:learning|education|mode))?|correspondence)\b", cleaned):
        found.add("Distance")
    if re.search(r"\bonline\b", cleaned):
        found.add("Online")

    if len(found) == 1:
        return next(iter(found))
    return None


def _extract_courses(
    html: str,
    *,
    college_id: int,
    base_college_url: str,
    source_url: str,
    retrieved_at: str,
) -> list[ScrapedCourseItem]:
    """Extract course links, names, parent category headings, slugs, and surrounding context."""
    soup = BeautifulSoup(html, "lxml")
    page_h1 = soup.find("h1")
    page_title_ctx = re.sub(r"\s+", " ", (soup.title.get_text(" ", strip=True) if soup.title else "")).strip()
    h1_ctx = re.sub(r"\s+", " ", page_h1.get_text(" ", strip=True)).strip() if page_h1 else ""
    page_level_mode = _infer_study_mode(f"{page_title_ctx} {h1_ctx}")
    base_path = urlparse(base_college_url).path.rstrip("/")
    extracted: list[ScrapedCourseItem] = []
    seen_keys: set[tuple[str, str]] = set()

    # 1. Course detail and course-slug links inside the college's namespace
    for a in soup.find_all("a", href=True):
        raw_href = a["href"].strip()
        full_url = urljoin(base_college_url, raw_href)
        parsed = urlparse(full_url)
        if "collegedunia.com" not in parsed.netloc:
            continue
        if not parsed.path.startswith(base_path + "/"):
            continue

        sub_path = parsed.path[len(base_path):].lower()
        if any(sub_path == seg or sub_path.startswith(seg + "/") for seg in _NON_COURSE_PATH_SEGMENTS):
            continue
        if "cutoff" in sub_path or "admission" in sub_path:
            continue

        # Accept either `/courses-fees?slug=...`/`?course_id=...` or dedicated course slug paths
        is_course_query = sub_path == "/courses-fees" and ("slug=" in parsed.query or "course_id=" in parsed.query)
        is_course_slug = sub_path != "/courses-fees" and len(sub_path.strip("/")) > 2
        if not (is_course_query or is_course_slug):
            continue

        text = a.get_text(" ", strip=True)
        if not text or len(text) < 2 or text.lower() in {"read more", "view all", "apply now", "check eligibility"}:
            continue

        # Look for duration, fee, parent heading, and slug cues around the link
        parent_text = a.parent.get_text(" | ", strip=True) if a.parent else ""
        prev_h = a.find_previous(["h2", "h3", "h4"])
        parent_cat = re.sub(r"\s+", " ", prev_h.get_text(" ", strip=True)).strip() if prev_h else None
        if parent_cat and len(parent_cat) > 140:
            parent_cat = parent_cat[:140]
        slug = _extract_course_slug(full_url)
        duration_match = re.search(r"\b(\d+(?:\.\d+)?\s*(?:Years?|Months?))\b", parent_text, re.IGNORECASE)
        row_or_sec_mode = _infer_study_mode(f"{text} {parent_text}", slug, parent_cat or "")
        study_mode = row_or_sec_mode or (page_level_mode if _infer_study_mode(parent_cat or "") is None else None)
        fee_match = re.search(r"((?:₹|INR|Rs\.?)\s*[\d,]+(?:\.\d+)?(?:\s*(?:Lakh|Lakhs|K|Cr))?)", parent_text, re.IGNORECASE)
        page_ctx = re.sub(r"\s+", " ", parent_text).strip()[:220] or None

        dedup_key = (text.lower(), full_url)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        extracted.append(
            ScrapedCourseItem(
                college_id=college_id,
                course_name=text,
                course_url=full_url,
                study_mode=study_mode,
                duration_text=duration_match.group(1) if duration_match else None,
                fee_text=fee_match.group(1) if fee_match else None,
                source_url=source_url,
                retrieved_at=retrieved_at,
                parent_category=parent_cat,
                course_slug=slug,
                page_context=page_ctx,
            )
        )

    # 2. Course/Fee tables on the page with preceding heading & paragraph context
    for table in soup.find_all("table"):
        headers = [th.get_text(" ", strip=True).lower() for th in table.find_all("th")]
        if not headers:
            first_tr = table.find("tr")
            if first_tr:
                headers = [c.get_text(" ", strip=True).lower() for c in first_tr.find_all(["th", "td"])]

        if not headers:
            continue
        first_hdr = headers[0]
        if not any(kw in first_hdr for kw in ("course", "program", "programme", "degree", "specialization", "subject")):
            continue

        prev_h = table.find_previous(["h2", "h3", "h4"])
        table_heading = re.sub(r"\s+", " ", prev_h.get_text(" ", strip=True)).strip()[:140] if prev_h else None
        prev_p = table.find_previous("p")
        preceding_p = re.sub(r"\s+", " ", prev_p.get_text(" ", strip=True)).strip()[:200] if prev_p else ""

        fee_col_idx = next((i for i, h in enumerate(headers) if "fee" in h or "tuition" in h), None)
        dur_col_idx = next((i for i, h in enumerate(headers) if "duration" in h), None)
        dept_col_idx = next((i for i, h in enumerate(headers) if "department" in h or "discipline" in h or "category" in h), None)

        for tr in table.find_all("tr")[1:]:
            cells = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
            if not cells or not cells[0]:
                continue
            course_label = cells[0]
            if len(course_label) < 2 or course_label.lower() == first_hdr:
                continue

            link_tag = tr.find("a", href=True)
            course_url = urljoin(base_college_url, link_tag["href"].strip()) if link_tag else None
            slug = _extract_course_slug(course_url)
            fee_val = cells[fee_col_idx] if fee_col_idx is not None and fee_col_idx < len(cells) else None
            dur_val = cells[dur_col_idx] if dur_col_idx is not None and dur_col_idx < len(cells) else None
            dept_val = cells[dept_col_idx] if dept_col_idx is not None and dept_col_idx < len(cells) else None

            ctx_parts = [
                f"heading={table_heading}" if table_heading else "",
                f"context={preceding_p}" if preceding_p else "",
                f"department={dept_val}" if dept_val else "",
            ]
            row_context = " | ".join(p for p in ctx_parts if p)[:260] or None
            row_or_sec_mode = _infer_study_mode(
                f"{course_label} {dept_val or ''}",
                slug,
                f"{table_heading or ''} {preceding_p}",
            )
            study_mode = row_or_sec_mode or page_level_mode

            dedup_key = (course_label.lower(), course_url or "")
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            extracted.append(
                ScrapedCourseItem(
                    college_id=college_id,
                    course_name=course_label,
                    course_url=course_url,
                    study_mode=study_mode,
                    duration_text=dur_val,
                    fee_text=fee_val,
                    source_url=source_url,
                    retrieved_at=retrieved_at,
                    parent_category=table_heading,
                    course_slug=slug,
                    page_context=row_context,
                )
            )

    return extracted


def _infer_course_or_category(text: str, heading_context: str) -> str | None:
    combined = f"{text} {heading_context}".strip()
    exam_match = re.search(
        r"\b(JEE(?:\s+Main|\s+Advanced)?|GATE|CAT|MAT|XAT|CMAT|NEET|CLAT|TANCET|KCET|COMEDK|CUET|MHT[\s\-]?CET|NIMCET)\b",
        combined,
        re.IGNORECASE,
    )
    degree_match = re.search(
        r"\b(B\.?Tech|M\.?Tech|MBA|MCA|B\.?Sc|M\.?Sc|B\.?Com|M\.?Com|BA|MA|LLB|BBA|BCA|MBBS|Ph\.?D)\b",
        combined,
        re.IGNORECASE,
    )
    parts = [p for p in (exam_match.group(1) if exam_match else None, degree_match.group(1) if degree_match else None) if p]
    if parts:
        return " / ".join(dict.fromkeys(parts))
    return heading_context[:80] if heading_context else None


def _extract_2025_2026_cutoffs(
    html: str,
    *,
    college_id: int,
    source_url: str,
    retrieved_at: str,
) -> list[ScrapedCutoffItem]:
    """Extract verified 2025 and 2026 cutoff links, ignoring generic admission links."""
    soup = BeautifulSoup(html, "lxml")
    items: list[ScrapedCutoffItem] = []
    seen: set[tuple[int, str]] = set()

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href or href.lower().startswith("javascript:"):
            continue
        link_text = a.get_text(" ", strip=True)
        full_url = urljoin(source_url, href)

        # Explicitly reject generic admission alerts/pages that do not mention cutoff/merit/allotment
        combined_text = f"{link_text} {href}"
        has_cutoff_signal = bool(_CUTOFF_KEYWORDS_RE.search(combined_text))
        is_generic_admission = bool(_GENERIC_ADMISSION_RE.search(link_text)) or urlparse(full_url).path.rstrip("/").endswith("/admission")
        if not has_cutoff_signal:
            if is_generic_admission:
                continue
            continue

        # Check immediate heading context above/around the link for year if link text lacks year
        prev_heading = a.find_previous(["h1", "h2", "h3", "h4"])
        heading_text = prev_heading.get_text(" ", strip=True) if prev_heading else ""

        years_found = _YEAR_RE.findall(f"{link_text} {href}")
        if not years_found and heading_text:
            years_found = _YEAR_RE.findall(heading_text)

        for yr_str in dict.fromkeys(years_found):
            yr = int(yr_str)
            if yr not in (2025, 2026):
                continue
            dedup_key = (yr, full_url)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            items.append(
                ScrapedCutoffItem(
                    college_id=college_id,
                    academic_year=yr,
                    link_text=link_text or f"Cutoff {yr}",
                    cutoff_url=full_url,
                    course_or_category=_infer_course_or_category(link_text, heading_text),
                    source_url=source_url,
                    retrieved_at=retrieved_at,
                )
            )

    return items


def _validate_cutoff_links(
    items: list[ScrapedCutoffItem],
    *,
    college_id: int,
    fetcher: PoliteHttpFetcher,
    loaded_200_urls: set[str],
    max_checks: int = 5,
) -> tuple[list[ScrapedCutoffItem], CutoffCheckStatus, str]:
    """Politely check up to `max_checks` unique 2025/2026 cutoff URLs respecting robots & blocks."""
    validated: list[ScrapedCutoffItem] = []
    dest_cache: dict[str, tuple[CutoffLinkValidationStatus, int | None, str]] = {}
    checked_count = 0

    for item in items:
        parsed = urlparse(item.cutoff_url)
        clean_dest = item.cutoff_url.split("#", 1)[0].rstrip("/")

        # Same-page hash section on a cutoff/overview URL that already loaded HTTP 200
        if clean_dest in loaded_200_urls and "#" in item.cutoff_url:
            validated.append(
                replace(
                    item,
                    validation_status="valid",
                    http_status_code=200,
                    validation_reason="In-page cutoff section on loaded HTTP 200 page.",
                )
            )
            continue

        if clean_dest in dest_cache:
            vstat, hcode, vreason = dest_cache[clean_dest]
            validated.append(
                replace(
                    item,
                    validation_status=vstat,
                    http_status_code=hcode,
                    validation_reason=vreason,
                )
            )
            continue

        if checked_count >= max_checks:
            validated.append(
                replace(
                    item,
                    validation_status="not_checked",
                    http_status_code=None,
                    validation_reason=f"Skipped live validation beyond per-college cutoff check limit ({max_checks}).",
                )
            )
            continue

        checked_count += 1
        if parsed.path.lower().endswith(".pdf"):
            bres = fetcher.fetch_bytes(
                item.cutoff_url,
                college_id=college_id,
                extension=".pdf",
                use_cache=True,
                check_robots=True,
            )
            if bres.ok:
                outcome = ("valid", int(bres.status_code or 200), "HTTP 200 cutoff PDF reachable.")
            elif bres.category == "not_found" or bres.status_code in (404, 410):
                outcome = ("broken", bres.status_code, f"Broken cutoff PDF ({bres.status_code or bres.category}).")
            else:
                outcome = (
                    "inaccessible",
                    bres.status_code,
                    f"Inaccessible cutoff PDF ({bres.category}: {bres.error_message}).",
                )
        else:
            fres = fetcher.fetch(
                item.cutoff_url,
                college_id=college_id,
                use_cache=True,
                check_robots=True,
            )
            if fres.ok:
                outcome = ("valid", int(fres.status_code or 200), "HTTP 200 cutoff page reachable.")
            elif fres.category == "not_found" or fres.status_code in (404, 410):
                outcome = ("broken", fres.status_code, f"Broken cutoff page ({fres.status_code or fres.category}).")
            else:
                outcome = (
                    "inaccessible",
                    fres.status_code,
                    f"Inaccessible cutoff page ({fres.category}: {fres.error_message}).",
                )

        dest_cache[clean_dest] = outcome  # type: ignore[assignment]
        vstat, hcode, vreason = outcome
        validated.append(
            replace(
                item,
                validation_status=vstat,  # type: ignore[arg-type]
                http_status_code=hcode,
                validation_reason=vreason,
            )
        )

    valid_cnt = sum(1 for c in validated if c.validation_status == "valid")
    broken_cnt = sum(1 for c in validated if c.validation_status == "broken")
    inacc_cnt = sum(1 for c in validated if c.validation_status == "inaccessible")
    unck_cnt = sum(1 for c in validated if c.validation_status == "not_checked")

    if valid_cnt > 0:
        return (
            validated,
            "verified_cutoff_link",
            f"Validated {valid_cnt} working 2025/2026 cutoff link(s) "
            f"(broken={broken_cnt}, inaccessible={inacc_cnt}, not_checked={unck_cnt}).",
        )
    if broken_cnt > 0 and inacc_cnt == 0 and unck_cnt == 0:
        return (
            validated,
            "candidate_links_broken",
            f"Found {len(validated)} candidate 2025/2026 cutoff link(s), but all checked destinations failed (broken={broken_cnt}).",
        )
    if inacc_cnt > 0 and unck_cnt == 0:
        return (
            validated,
            "candidate_links_inaccessible",
            f"Found {len(validated)} candidate 2025/2026 cutoff link(s), but destinations were inaccessible (inaccessible={inacc_cnt}, broken={broken_cnt}).",
        )
    return (
        validated,
        "candidate_links_unverified",
        f"Found {len(validated)} candidate 2025/2026 cutoff link(s), none confirmed working "
        f"(broken={broken_cnt}, inaccessible={inacc_cnt}, not_checked={unck_cnt}).",
    )


def scrape_collegedunia_college(
    *,
    college_id: int,
    collegedunia_url: str,
    fetcher: PoliteHttpFetcher,
) -> CollegeDuniaScrapeResult:
    """Scrape overview, courses-fees, and cutoff pages for a verified CollegeDunia URL."""
    base_url = collegedunia_url.rstrip("/")
    page_outcomes: dict[str, str] = {}

    overview_res: FetchResult = fetcher.fetch(base_url, college_id=college_id, use_cache=True, check_robots=True)
    page_outcomes["overview"] = f"{overview_res.category}:{overview_res.status_code}"

    if not overview_res.ok:
        blocked = overview_res.category in ("forbidden_403", "robots_disallowed", "captcha_or_bot_block")
        return CollegeDuniaScrapeResult(
            college_id=college_id,
            collegedunia_url=base_url,
            status="blocked_or_robots" if blocked else "scrape_failed",
            official_website_url=None,
            official_website_source_url=None,
            official_website_retrieved_at=None,
            cutoff_check_status="page_inaccessible",
            cutoff_check_reason=f"Overview page inaccessible ({overview_res.category}: {overview_res.error_message})",
            page_outcomes=page_outcomes,
            error_message=overview_res.error_message,
        )

    official_url, official_src, official_ts = _extract_official_website(
        overview_res.html, source_url=overview_res.final_url, retrieved_at=overview_res.retrieved_at
    )

    courses_url = _discover_tab_url(overview_res.html, overview_res.final_url, "courses-fees")
    courses_res: FetchResult = fetcher.fetch(courses_url, college_id=college_id, use_cache=True, check_robots=True)
    page_outcomes["courses_fees"] = f"{courses_res.category}:{courses_res.status_code}"

    courses: list[ScrapedCourseItem] = []
    if courses_res.ok:
        courses = _extract_courses(
            courses_res.html,
            college_id=college_id,
            base_college_url=overview_res.final_url,
            source_url=courses_res.final_url,
            retrieved_at=courses_res.retrieved_at,
        )
    else:
        # Fallback to whatever courses appear on overview, but mark overall scrape partial
        courses = _extract_courses(
            overview_res.html,
            college_id=college_id,
            base_college_url=overview_res.final_url,
            source_url=overview_res.final_url,
            retrieved_at=overview_res.retrieved_at,
        )

    cutoff_url = _discover_tab_url(overview_res.html, overview_res.final_url, "cutoff")
    cutoff_res: FetchResult = fetcher.fetch(cutoff_url, college_id=college_id, use_cache=True, check_robots=True)
    page_outcomes["cutoff"] = f"{cutoff_res.category}:{cutoff_res.status_code}"

    cutoffs: list[ScrapedCutoffItem] = []
    if not cutoff_res.ok:
        cutoff_status: CutoffCheckStatus = "page_inaccessible"
        cutoff_reason = f"Cutoff page could not be accessed ({cutoff_res.category}, HTTP {cutoff_res.status_code})."
    else:
        cutoffs = _extract_2025_2026_cutoffs(
            cutoff_res.html,
            college_id=college_id,
            source_url=cutoff_res.final_url,
            retrieved_at=cutoff_res.retrieved_at,
        )
        # Also include any verified 2025/2026 cutoff links directly on overview
        overview_cutoffs = _extract_2025_2026_cutoffs(
            overview_res.html,
            college_id=college_id,
            source_url=overview_res.final_url,
            retrieved_at=overview_res.retrieved_at,
        )
        seen_c = {(c.academic_year, c.cutoff_url) for c in cutoffs}
        for oc in overview_cutoffs:
            if (oc.academic_year, oc.cutoff_url) not in seen_c:
                cutoffs.append(oc)
                seen_c.add((oc.academic_year, oc.cutoff_url))

        if cutoffs:
            loaded_urls = {
                cutoff_res.final_url.split("#", 1)[0].rstrip("/"),
                overview_res.final_url.split("#", 1)[0].rstrip("/"),
            }
            cutoffs, cutoff_status, cutoff_reason = _validate_cutoff_links(
                cutoffs,
                college_id=college_id,
                fetcher=fetcher,
                loaded_200_urls=loaded_urls,
            )
        else:
            cutoff_status = "no_link_found"
            cutoff_reason = "Cutoff page loaded (HTTP 200), but no verified 2025 or 2026 cutoff link was found."

    if not courses_res.ok or not cutoff_res.ok:
        overall_status: ScrapeOutcomeStatus = "scrape_partial"
        err_parts = []
        if not courses_res.ok:
            err_parts.append(f"courses-fees: {courses_res.error_message}")
        if not cutoff_res.ok:
            err_parts.append(f"cutoff: {cutoff_res.error_message}")
        error_msg = "; ".join(err_parts)
    else:
        overall_status = "scrape_ok"
        error_msg = None

    return CollegeDuniaScrapeResult(
        college_id=college_id,
        collegedunia_url=overview_res.final_url.rstrip("/"),
        status=overall_status,
        official_website_url=official_url,
        official_website_source_url=official_src,
        official_website_retrieved_at=official_ts,
        courses=tuple(courses),
        cutoff_check_status=cutoff_status,
        cutoff_check_reason=cutoff_reason,
        cutoffs_2025_2026=tuple(cutoffs),
        page_outcomes=page_outcomes,
        error_message=error_msg,
    )
