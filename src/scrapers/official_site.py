"""Official college website identity verifier, bounded crawler, and course/fee extractor."""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import unquote, urljoin, urlparse, urlunparse

from bs4 import BeautifulSoup
from rapidfuzz import fuzz

from src.scrapers.pdf_extractor import PdfExtractionResult, extract_pdf_bytes
from src.utils.browser import PoliteHttpFetcher
from src.utils.logger import get_logger

logger = get_logger(__name__)

OfficialVerifyStatus = Literal["verified", "needs_review", "inaccessible", "blocked"]
OfficialCrawlStatus = Literal[
    "crawl_ok",
    "crawl_partial",
    "needs_review",
    "inaccessible",
    "blocked",
]
BillingPeriod = Literal["annual", "semester", "one_time", "total", "unknown"]
FeeCategory = Literal["tuition", "other_charges", "total_or_combined", "unknown"]
EntryClassification = Literal[
    "actual_course",
    "fee_subject_row",
    "fee_cohort_or_category",
    "fee_summary_or_total",
    "refundable_or_other_charge",
    "unclassified",
]
EvidenceType = Literal["html_page", "official_pdf"]

_SKIP_EXTENSIONS: tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".svg",
    ".webp",
    ".mp4",
    ".mp3",
    ".zip",
    ".rar",
    ".doc",
    ".docx",
    ".xls",
    ".xlsx",
    ".ppt",
    ".pptx",
    ".css",
    ".js",
)

_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")

_STRICT_NON_CATALOG_KEYWORDS: tuple[str, ...] = (
    "stakeholder",
    "feedback",
    "analysis&atr",
    "analysis_atr",
    "_atr",
    "-atr",
    "annual-report",
    "annual_report",
    "annual report",
    "white-coat",
    "white_coat",
    "ceremony",
    "date-sheet",
    "date_sheet",
    "datesheet",
    "time-table",
    "timetable",
    "practical-exam",
    "practical_exam",
    "supplementary",
    "supple.",
    "suppl_",
    "supple-",
    "examination-fee",
    "examination_fee",
    "exam-fee",
    "captcha",
    "webform",
    "grievance",
    "anti-ragging",
    "antiragging",
    "i-card",
    "icard",
    "mock-test",
    "mock_test",
    "newsletter",
    "refund-policy",
    "amar-chitra",
    "tender",
    "recruitment",
    "vacancy",
    "hr_department",
    "alumni",
    "login",
    "wp-login",
    "portal",
    "webmail",
    "discourse",
    "rti",
    "iqac",
    "naac",
    "nirf",
)

_NEGATIVE_LINK_KEYWORDS: tuple[str, ...] = (
    "news",
    "event",
    "/events/",
    "gallery",
    "photo",
    "career",
    "publication",
    "conference",
    "seminar",
    "workshop",
    "scholarship",
    "orientation",
    "internship",
    "cme",
)

# Short 2-letter abbreviations (BE, BA, ME, MA) are matched case-sensitively or with dots
# so normal English words like "be", "me", "ma" never match as degrees.
_DEGREE_PATTERNS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"\b(?:b\.?\s*tech|bachelor(?:s)?\s+of\s+technology)\b", re.I), "B.Tech", "UG"),
    (re.compile(r"(?:\bB\.\s*E\.?(?=\b|(?=\s|\())|\bBE(?=\s*\()|(?i:\bbachelor(?:s)?\s+of\s+engineering\b))"), "B.E.", "UG"),
    (re.compile(r"\b(?:b\.?\s*des|bachelor(?:s)?\s+of\s+design)\b", re.I), "B.Des", "UG"),
    (re.compile(r"\b(?:b\.?\s*sc|bachelor(?:s)?\s+of\s+science)\b", re.I), "B.Sc", "UG"),
    (re.compile(r"\b(?:b\.?\s*voc|bachelor(?:s)?\s+of\s+vocation(?:al\s+studies)?)\b", re.I), "B.Voc", "UG"),
    (re.compile(r"\b(?:b\.?\s*com|bachelor(?:s)?\s+of\s+commerce)\b", re.I), "B.Com", "UG"),
    (re.compile(r"\b(?:b\.?\s*b\.?\s*a|bachelor(?:s)?\s+of\s+business\s+administration)\b", re.I), "BBA", "UG"),
    (re.compile(r"\b(?:b\.?\s*c\.?\s*a|bachelor(?:s)?\s+of\s+computer\s+applications?)\b", re.I), "BCA", "UG"),
    (re.compile(r"\b(?:b\.?\s*pharm|bachelor(?:s)?\s+of\s+pharmacy)\b", re.I), "B.Pharm", "UG"),
    (re.compile(r"\b(?:b\.?\s*l\.?\s*i\.?\s*s|bachelor(?:s)?\s+of\s+library(?:\s+(?:and|&))?\s+information\s+sciences?)\b", re.I), "B.L.I.S", "UG"),
    (re.compile(r"\b(?:ba\s+llb|bba\s+llb|ll\.?\s*b|bachelor(?:s)?\s+of\s+laws?)\b", re.I), "LLB", "UG"),
    (re.compile(r"\b(?:m\.?\s*b\.?\s*b\.?\s*s|bachelor(?:s)?\s+of\s+medicine(?:\s+and\s+bachelor\s+of\s+surgery)?)\b", re.I), "MBBS", "UG"),
    (re.compile(r"(?:\bB\.?\s*A\.?\b|(?i:\bbachelor(?:s)?\s+(?:of|in)\s+arts\b))"), "BA", "UG"),
    (re.compile(r"\b(?:m\.?\s*tech|master(?:s)?\s+of\s+technology)\b", re.I), "M.Tech", "PG"),
    (re.compile(r"(?:\bM\.\s*E\.?(?=\b|(?=\s|\())|\bME(?=\s*\()|(?i:\bmaster(?:s)?\s+of\s+engineering\b))"), "M.E.", "PG"),
    (re.compile(r"\b(?:m\.?\s*des|master(?:s)?\s+of\s+design)\b", re.I), "M.Des", "PG"),
    (re.compile(r"\b(?:m\.?\s*sc|master(?:s)?\s+of\s+science)\b", re.I), "M.Sc", "PG"),
    (re.compile(r"\b(?:m\.?\s*com|master(?:s)?\s+of\s+commerce)\b", re.I), "M.Com", "PG"),
    (re.compile(r"\b(?:m\.?\s*b\.?\s*a|master(?:s)?\s+of\s+business\s+administration)\b", re.I), "MBA", "PG"),
    (re.compile(r"\b(?:m\.?\s*c\.?\s*a|master(?:s)?\s+of\s+computer\s+applications?)\b", re.I), "MCA", "PG"),
    (re.compile(r"\b(?:m\.?\s*l\.?\s*i\.?\s*s|master(?:s)?\s+of\s+library(?:\s+(?:and|&))?\s+information\s+sciences?)\b", re.I), "M.L.I.S", "PG"),
    (re.compile(r"(?:\bMD\s*/\s*MS\b|\(\s*M\.?\s*D\.?\s*\)|\(\s*M\.?\s*S\.?\s*\)|(?i:\b(?:doctor\s+of\s+medicine|master\s+of\s+surgery)\b))"), "MD/MS", "PG"),
    (re.compile(r"(?:\bM\.?\s*A\.?\b|(?i:\bmaster(?:s)?\s+(?:of|in)\s+arts\b))"), "MA", "PG"),
    (re.compile(r"(?:\bM\.?\s*Ch\.?\b|(?i:\bmaster\s+of\s+chirurgiae\b))"), "M.Ch", "Doctorate"),
    (re.compile(r"(?:\(\s*D\.?\s*M\.?\s*\)|(?i:\bdoctorate\s+of\s+medicine\b))"), "DM", "Doctorate"),
    (re.compile(r"\b(?:ph\.?\s*d|doctor\s+of\s+philosophy)\b", re.I), "Ph.D", "Doctorate"),
    (re.compile(r"\b(?:m\.?\s*phil|master(?:s)?\s+of\s+philosophy)\b", re.I), "M.Phil", "Doctorate"),
    (re.compile(r"\b(?:pg\s*diploma|post\s+graduate\s+diploma|diploma)\b", re.I), "Diploma", "Diploma"),
    (re.compile(r"\bcertificate\b", re.I), "Certificate", "Certificate"),
)

_CURRENCY_AMOUNT_RE = re.compile(
    r"(?:(₹|INR|Rs\.?|US\$|USD|\$)\s*([\d,]+(?:\.\d+)?))|(?:(?<![A-Za-z])([\d,]{3,})(?:\.\d+)?\s*(?:/\-|INR|Rs\.?|USD)?)",
    re.IGNORECASE,
)

_FEE_EVIDENCE_WORD_RE = re.compile(
    r"(?:₹|US\$|\$\s*\d|/\-|\b(?:fee|fees|tuition|charge|charges|deposit|payable|amount|inr|rs\.?|usd|hostel|mess|caution)\b)",
    re.IGNORECASE,
)

_NON_FEE_COLUMN_RE = re.compile(
    r"\b(?:course\s*code|catalog\s*(?:course\s*)?code|subject\s*code|code|credits?|total\s*credits?|"
    r"marks?|total\s*marks?|continuous\s*assessment|term\s*end\s*(?:exam|examination)|"
    r"internal\s*assessment|external\s*marks?|hours?|lecture|tutorial|practical|seats?|intake|"
    r"s\.?\s*no\.?|sl\.?\s*no\.?|sr\.?\s*no\.?|"
    r"generic\s*elective|flexi[\s\-]*credit|category\s*of\s*courses?|percentage)\b",
    re.IGNORECASE,
)

_NON_FEE_ROW_OR_SECTION_RE = re.compile(
    r"\b(?:classification\s+of\s+credits?|programme\s+structure|program\s+structure|"
    r"course\s+catalogue|catalog\s+course\s+code|semester\s+wise\s+credit|"
    r"distribution\s+of\s+credits?|total\s+credits?|generic\s+elective|"
    r"continuous\s+assessment|term\s+end\s+examination)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class OfficialVerificationResult:
    """Verification outcome before crawling an official college website."""

    college_id: int
    requested_url: str
    final_url: str | None
    status: OfficialVerifyStatus
    name_score: float | None
    location_matched: bool
    same_base_domain: bool
    has_contact_signal: bool
    page_title: str | None
    reason: str


@dataclass(frozen=True)
class CrawlCoverageMetadata:
    """Explicit crawl completeness metrics distinguishing queue exhaustion from limits/errors."""

    hit_page_limit: bool
    hit_pdf_limit: bool
    eligible_pages_discovered: int
    eligible_pages_visited: int
    relevant_pages_remaining: int
    department_pages_visited: int
    programme_pages_visited: int
    inaccessible_relevant_pages: int
    crawl_completion_reason: str


@dataclass(frozen=True)
class OfficialCourseRecord:
    """Structured course extracted from an official HTML page or official PDF."""

    college_id: int
    course_name: str
    degree_name: str | None
    specialization: str | None
    degree_level: str | None
    study_mode: str
    duration_text: str | None
    academic_year: str | None
    admission_status: str | None
    department_name: str | None
    evidence_type: EvidenceType
    source_url: str
    page_title: str | None
    pdf_page_number: int | None
    retrieved_at: str
    normalized_course_name: str | None = None
    normalization_note: str | None = None
    needs_manual_review: bool = False


@dataclass(frozen=True)
class OfficialFeeRecord:
    """Contextualized fee record preserving period, fee category, and manual-review flags."""

    college_id: int
    course_or_program: str
    specialization: str | None
    amount_text: str
    amount_inr: float | None
    currency: str | None
    academic_year: str | None
    billing_period: BillingPeriod
    fee_category: FeeCategory
    needs_manual_review: bool
    review_reason: str | None
    evidence_type: EvidenceType
    source_url: str
    page_title: str | None
    pdf_page_number: int | None
    retrieved_at: str
    entry_classification: EntryClassification = "unclassified"
    linked_degree: str | None = None
    table_section_heading: str | None = None
    parent_program_heading: str | None = None


@dataclass(frozen=True)
class OfficialPdfRecord:
    """Summary of an official PDF downloaded and inspected during Stage 5."""

    college_id: int
    pdf_url: str
    pdf_title: str | None
    page_count: int
    extraction_status: str
    is_scanned_ocr_required: bool
    error_message: str | None
    retrieved_at: str
    sample_text: str


@dataclass(frozen=True)
class OfficialSiteCrawlResult:
    """Complete Stage 5 verification, HTML/PDF crawl, and extraction output."""

    college_id: int
    status: OfficialCrawlStatus
    verification: OfficialVerificationResult
    pages_crawled: int = 0
    pdfs_processed: int = 0
    courses: tuple[OfficialCourseRecord, ...] = field(default_factory=tuple)
    fees: tuple[OfficialFeeRecord, ...] = field(default_factory=tuple)
    pdf_records: tuple[OfficialPdfRecord, ...] = field(default_factory=tuple)
    manual_review_notes: tuple[str, ...] = field(default_factory=tuple)
    crawled_urls: tuple[str, ...] = field(default_factory=tuple)
    coverage: CrawlCoverageMetadata | None = None
    error_message: str | None = None


def _base_domain(url: str) -> str:
    host = urlparse(url).netloc.lower().split(":")[0]
    if host.startswith("www."):
        host = host[4:]
    parts = host.split(".")
    if len(parts) >= 3 and parts[-2] in ("ac", "edu", "gov", "org", "co", "res"):
        return ".".join(parts[-3:])
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return host


def _expand_college_aliases(name: str) -> list[str]:
    """Generate clean normalized variants (expanding IIT/NIT/acronym hints) for matching."""
    no_brackets = re.sub(r"\[[^\]]+\]", " ", name)
    variants = [name, no_brackets]
    if "iit " in name.lower():
        variants.append(re.sub(r"\biit\b", "Indian Institute of Technology", no_brackets, flags=re.I))
    if "nit " in name.lower():
        variants.append(re.sub(r"\bnit\b", "National Institute of Technology", no_brackets, flags=re.I))
    # Strip trailing city suffix like "- Hyderabad" for cleaner homepage title comparisons
    clean_variants: list[str] = []
    for v in variants:
        cleaned = re.sub(r"[^a-z0-9\s]", " ", v.lower())
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if cleaned and cleaned not in clean_variants:
            clean_variants.append(cleaned)
    return clean_variants


def _extract_homepage_signals(html: str) -> tuple[str | None, str, bool]:
    soup = BeautifulSoup(html, "lxml")
    title = soup.title.get_text(" ", strip=True) if soup.title else None
    h1 = soup.find("h1").get_text(" ", strip=True) if soup.find("h1") else ""
    og_site = ""
    meta_og = soup.find("meta", attrs={"property": "og:site_name"})
    if meta_og and meta_og.get("content"):
        og_site = str(meta_og["content"]).strip()
    meta_desc = ""
    meta_d = soup.find("meta", attrs={"name": "description"})
    if meta_d and meta_d.get("content"):
        meta_desc = str(meta_d["content"]).strip()

    body_text = soup.get_text(" ", strip=True)[:8000]
    has_contact = bool(
        re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", body_text)
        or re.search(r"(?:\+91[\-\s]?)?0?\d{2,5}[\-\s]\d{5,8}", body_text)
        or any(tok in body_text.lower() for tok in ("contact us", "admission", "academics", "principal", "director"))
    )
    identity_text = " | ".join(p for p in (title or "", h1, og_site, meta_desc, body_text[:1500]) if p)
    return title, identity_text, has_contact


def verify_official_website(
    *,
    college_id: int,
    college_name: str,
    city_name: str,
    state_name: str,
    official_website_url: str,
    fetcher: PoliteHttpFetcher,
) -> tuple[OfficialVerificationResult, str | None, str | None]:
    """Verify that `official_website_url` is accessible and genuinely belongs to the college.

    Returns `(OfficialVerificationResult, homepage_html, retrieved_at)`.
    """
    res = fetcher.fetch(official_website_url, college_id=college_id, use_cache=True, check_robots=True)
    if not res.ok:
        is_blocked = res.category in ("forbidden_403", "robots_disallowed", "captcha_or_bot_block")
        status: OfficialVerifyStatus = "blocked" if is_blocked else "inaccessible"
        return (
            OfficialVerificationResult(
                college_id=college_id,
                requested_url=official_website_url,
                final_url=res.final_url,
                status=status,
                name_score=None,
                location_matched=False,
                same_base_domain=_base_domain(official_website_url) == _base_domain(res.final_url),
                has_contact_signal=False,
                page_title=None,
                reason=f"Official site could not be verified ({res.category}: {res.error_message}).",
            ),
            None,
            None,
        )

    same_dom = _base_domain(official_website_url) == _base_domain(res.final_url)
    title, identity_text, has_contact = _extract_homepage_signals(res.html)

    norm_identity = re.sub(r"[^a-z0-9\s]", " ", identity_text.lower())
    norm_identity = re.sub(r"\s+", " ", norm_identity).strip()
    norm_title = re.sub(r"[^a-z0-9\s]", " ", (title or "").lower())
    norm_title = re.sub(r"\s+", " ", norm_title).strip()

    best_score = 0.0
    for variant in _expand_college_aliases(college_name):
        if norm_title:
            best_score = max(
                best_score,
                float(fuzz.token_set_ratio(variant, norm_title)),
                float(fuzz.partial_ratio(variant, norm_title)) * 0.95,
            )
        best_score = max(best_score, float(fuzz.token_set_ratio(variant, norm_identity[:600])))
    best_score = round(best_score, 2)

    low_all = f"{identity_text} {res.final_url}".lower()
    loc_matched = any(
        term and re.search(rf"\b{re.escape(term.lower())}\b", low_all)
        for term in (city_name, state_name)
    )
    edu_domain = any(_base_domain(res.final_url).endswith(tld) for tld in (".ac.in", ".edu.in", ".edu", ".res.in"))

    if not same_dom and best_score < 85.0:
        return (
            OfficialVerificationResult(
                college_id=college_id,
                requested_url=official_website_url,
                final_url=res.final_url,
                status="needs_review",
                name_score=best_score,
                location_matched=loc_matched,
                same_base_domain=False,
                has_contact_signal=has_contact,
                page_title=title,
                reason=(
                    f"Redirected to different domain ({_base_domain(official_website_url)} -> "
                    f"{_base_domain(res.final_url)}) with insufficient identity score ({best_score:.1f}%)."
                ),
            ),
            None,
            None,
        )

    verified_ok = best_score >= 70.0 and (loc_matched or (same_dom and (edu_domain or has_contact)))
    if not verified_ok:
        return (
            OfficialVerificationResult(
                college_id=college_id,
                requested_url=official_website_url,
                final_url=res.final_url,
                status="needs_review",
                name_score=best_score,
                location_matched=loc_matched,
                same_base_domain=same_dom,
                has_contact_signal=has_contact,
                page_title=title,
                reason=(
                    f"Official site identity unconfirmed for {college_name!r}: "
                    f"name_score={best_score:.1f}%, location_matched={loc_matched}, title={title!r}."
                ),
            ),
            None,
            None,
        )

    return (
        OfficialVerificationResult(
            college_id=college_id,
            requested_url=official_website_url,
            final_url=res.final_url,
            status="verified",
            name_score=best_score,
            location_matched=loc_matched,
            same_base_domain=same_dom,
            has_contact_signal=has_contact,
            page_title=title,
            reason=f"Verified official site ({best_score:.1f}% match, domain={_base_domain(res.final_url)}).",
        ),
        res.html,
        res.retrieved_at,
    )


_ADMIN_QUALIFIER_PAREN_RE = re.compile(
    r"\(\s*(?:aided(?:\s*(?:&|and|/)\s*s\.?\s*f\.?)?|s\.?\s*f\.?|sf|"
    r"grant[\s\-\u2013\u2014]*in[\s\-\u2013\u2014]*aid|non[\s\-\u2013\u2014]*grant|"
    r"self[\s\-]?financ(?:ed|ing)|un[\-\s]?aided|regular\s*&\s*self[\-\s]?financ(?:ed|ing))\s*\)",
    re.IGNORECASE,
)


def strip_administrative_qualifiers(raw_text: str) -> tuple[str, str | None]:
    """Strip administrative funding qualifiers like '(AIDED)', '(S.F)', '(AIDED & S.F)' without losing provenance."""
    cleaned = re.sub(r"\s+", " ", raw_text or "").strip()
    found: list[str] = []

    def _collect(m: re.Match[str]) -> str:
        inner = m.group(0).strip("() ").strip()
        if inner:
            found.append(inner)
        return " "

    stripped = _ADMIN_QUALIFIER_PAREN_RE.sub(_collect, cleaned)
    if not found:
        return cleaned, None
    stripped = re.sub(r"\s+", " ", stripped).strip(" ,.-–:|")
    return stripped or cleaned, ", ".join(dict.fromkeys(found))


def _canon_degree_key(label: str) -> str:
    return re.sub(r"[\s.\-]", "", label).lower()


_DEGREE_TITLE_WORDS: dict[str, set[str]] = {
    "B.Des": {"design"},
    "M.Des": {"design"},
    "B.Tech": {"technology"},
    "M.Tech": {"technology"},
    "B.E.": {"engineering"},
    "M.E.": {"engineering"},
    "B.Sc": {"science"},
    "M.Sc": {"science"},
    "BA": {"arts"},
    "MA": {"arts"},
    "B.Com": {"commerce"},
    "M.Com": {"commerce"},
}


def split_degree_and_specialization(raw_text: str) -> tuple[str | None, str | None, str | None]:
    """Separate degree name, specialization, and education level when present.

    Normalizes spaced/dotless abbreviations (`M Tech`, `MTech`, `MDes`) and never treats
    the degree title's own generic word (e.g. `Design` in `Design (MDes)`) as a specialization.
    """
    text = re.sub(r"\s+", " ", raw_text).strip()
    if not text:
        return None, None, None
    text_no_admin, _qual = strip_administrative_qualifiers(text)
    if text_no_admin:
        text = text_no_admin
    # Guard against personal names with initials like "Naveed M.A." or "S. K. B.A."
    if re.fullmatch(r"(?:(?:Dr|Prof|Mr|Ms|Mrs)\.?\s+)?[A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20})?\s+(?:[A-Z]\.){2,}", text):
        return None, None, None

    matched_degree: str | None = None
    matched_level: str | None = None
    matched_span: tuple[int, int] | None = None

    for pattern, degree_label, level_label in _DEGREE_PATTERNS:
        m = pattern.search(text)
        if m:
            matched_degree = degree_label
            matched_level = level_label
            matched_span = m.span()
            break

    if matched_degree is None:
        return None, None, None

    deg_canon = _canon_degree_key(matched_degree)
    title_words = _DEGREE_TITLE_WORDS.get(matched_degree, set())

    # Look for specialization in parentheses or after "in " / " - "
    spec: str | None = None
    paren_matches = re.findall(r"\(([^)]+)\)", text)
    for pm in paren_matches:
        clean_pm = pm.strip()
        pm_low = clean_pm.lower()
        if (
            _canon_degree_key(clean_pm) == deg_canon
            or pm_low in {"full time", "part time", "online", "regular", "autonomous", "aided", "sf", "s.f", "aided & sf", "aided & s.f", "aided&s.f", "self financed", "self financing"}
            or re.fullmatch(r"(?:interdisciplinary\s+)?(?:b\.?\s*tech|m\.?\s*tech|b\.?\s*des|m\.?\s*des)\s+program(?:me)?", pm_low)
        ):
            continue
        if not re.fullmatch(r"[\d.\s]+", clean_pm):
            spec = clean_pm
            break

    if spec is None and matched_span is not None:
        prefix = text[: matched_span[0]].strip(" .-–:|,()")
        remainder = text[matched_span[1]:].strip()
        # Drop an inline degree-abbreviation tag like "(M.Tech)" or "[B.Sc]" right after full degree words
        remainder = re.sub(r"^[\(\[]\s*[A-Za-z.\s]{2,14}\s*[\)\]]", "", remainder).strip()
        remainder = remainder.strip(" .-–:|,()")
        remainder = re.sub(r"^(?:in|of)\s+", "", remainder, flags=re.I).strip()
        # Drop trailing generic parenthetical tag when specialization sits in prefix (e.g. "Computational Engineering (Interdisciplinary BTech Program)")
        if prefix and (not remainder or remainder.lower() in {"program", "programme", "programs", "programmes", "full time", "part time"}):
            prefix_clean = re.sub(r"\(\s*(?:interdisciplinary|online|regular)\s*$", "", prefix, flags=re.I)
            prefix_clean = re.sub(r"\b(?:regular|online|full[\s\-]?time|part[\s\-]?time)\b", "", prefix_clean, flags=re.I).strip(" .-–:|,()")
            if prefix_clean and len(prefix_clean) > 2 and prefix_clean.lower() not in title_words:
                spec = prefix_clean
        elif remainder and len(remainder) > 2 and remainder.lower() not in {
            "full time",
            "part time",
            "online",
            "regular",
            "program",
            "programme",
            "programs",
            "programmes",
            "course",
            "courses",
        }:
            spec = remainder

    if spec and (spec.strip().lower() in title_words or _canon_degree_key(spec) == deg_canon):
        spec = None

    return matched_degree, spec, matched_level


@dataclass(frozen=True)
class ProgrammeLabelAnalysis:
    """Normalized analysis of single-degree, splittable multi-degree, or ambiguous umbrella labels."""

    original_text: str
    kind: Literal["single", "split_candidates", "ambiguous_umbrella", "no_degree"]
    degrees: tuple[str, ...]
    candidate_labels: tuple[str, ...]
    study_mode: str
    specialization: str | None
    needs_manual_review: bool
    reason: str | None = None


def analyze_programme_label(raw_text: str, *, context_text: str = "") -> ProgrammeLabelAnalysis:
    """Detect multi-degree & umbrella programme labels, normalize abbreviations, and guard splits.

    - Normalizes `MTech / M Tech` -> `M.Tech`, `MDes` -> `M.Des`, `Design (MDes)` -> `M.Des`.
    - Splits into separate candidate degrees ONLY when the source cleanly enumerates distinct
      degrees without plural umbrella bundling (`Programs`/`Programmes`/`Courses`) or cross-degree
      modifier ambiguity.
    - Routes ambiguous umbrella labels (e.g. `Online M Tech and MDes Programs`,
      `Regular MTech/MDes Programs`) to `Manual_Review` while preserving original text.
    """
    cleaned = re.sub(r"\s+", " ", raw_text or "").strip()
    if not cleaned:
        return ProgrammeLabelAnalysis(
            original_text=cleaned,
            kind="no_degree",
            degrees=(),
            candidate_labels=(),
            study_mode="Unknown",
            specialization=None,
            needs_manual_review=True,
            reason="Empty programme label.",
        )

    found_degrees: list[tuple[int, str]] = []
    for pattern, degree_label, _lvl in _DEGREE_PATTERNS:
        m = pattern.search(cleaned)
        if m and degree_label not in {d for _, d in found_degrees}:
            # Prevent 'Diploma' double-matching when 'Certificate' or similar didn't overlap, or check actual span overlap
            if any(
                max(m.start(), existing_m.start()) < min(m.end(), existing_m.end())
                for pat2, dl2, _ in _DEGREE_PATTERNS
                if dl2 in {d for _, d in found_degrees}
                for existing_m in [pat2.search(cleaned)]
                if existing_m is not None
            ):
                continue
            found_degrees.append((m.start(), degree_label))
    found_degrees.sort(key=lambda item: item[0])
    degrees = tuple(d for _, d in found_degrees)

    low = cleaned.lower()
    if re.search(r"\bonline\b", low):
        mode = "Online"
    elif re.search(r"\bpart[\s\-]?time\b", low):
        mode = "Part Time"
    elif re.search(r"\b(?:regular|full[\s\-]?time)\b", low):
        mode = "Full Time"
    else:
        mode = "Unknown"

    if not degrees:
        return ProgrammeLabelAnalysis(
            original_text=cleaned,
            kind="no_degree",
            degrees=(),
            candidate_labels=(),
            study_mode=mode,
            specialization=None,
            needs_manual_review=True,
            reason="No explicit degree detected in programme label.",
        )

    has_plural_umbrella = bool(re.search(r"\b(?:programs?|programmes?|courses?|degrees?)\b", low))
    has_track_qualifier = bool(re.search(r"\b(?:online|regular|sponsored|external|executive|interdisciplinary)\b", low))
    deg0, spec0, _lvl0 = split_degree_and_specialization(cleaned)

    if len(degrees) == 1:
        single_deg = degrees[0]
        if has_plural_umbrella and not spec0:
            return ProgrammeLabelAnalysis(
                original_text=cleaned,
                kind="ambiguous_umbrella",
                degrees=degrees,
                candidate_labels=(single_deg,),
                study_mode=mode,
                specialization=None,
                needs_manual_review=True,
                reason=f"Broad/umbrella track heading '{cleaned}' normalized to {single_deg}; verify specific programmes before adding.",
            )
        norm_label = f"{single_deg} ({spec0})" if spec0 else single_deg
        return ProgrammeLabelAnalysis(
            original_text=cleaned,
            kind="single",
            degrees=degrees,
            candidate_labels=(norm_label,),
            study_mode=mode,
            specialization=spec0,
            needs_manual_review=False,
            reason=None,
        )

    # Multi-degree label (e.g. 'Online M Tech and MDes Programs', 'Regular MTech/MDes Programs', 'MTech / MDes Regular')
    # Strip recognized degrees + connectors + track tokens to see if an ambiguous shared specialization remains
    stripped = cleaned
    for pat, _dl, _ in _DEGREE_PATTERNS:
        stripped = pat.sub(" ", stripped)
    stripped = re.sub(
        r"\b(?:and|or|online|regular|full[\s\-]?time|part[\s\-]?time|programs?|programmes?|courses?|in|of|the)\b",
        " ",
        stripped,
        flags=re.I,
    )
    residual = re.sub(r"[^a-zA-Z0-9]+", " ", stripped).strip()

    # Clear split ONLY when cleanly enumerated degrees without plural 'Programs/Courses' bundling or residual ambiguous specs
    if not has_plural_umbrella and not residual:
        return ProgrammeLabelAnalysis(
            original_text=cleaned,
            kind="split_candidates",
            degrees=degrees,
            candidate_labels=degrees,
            study_mode=mode,
            specialization=None,
            needs_manual_review=True,
            reason=(
                f"Multi-degree label '{cleaned}' cleanly normalized/split into candidate parent degrees "
                f"{', '.join(degrees)} (mode={mode}); specializations still require verification."
            ),
        )

    # Plural umbrella ('Programs') or residual words or vague track bundles -> ambiguous_umbrella -> Manual_Review
    return ProgrammeLabelAnalysis(
        original_text=cleaned,
        kind="ambiguous_umbrella",
        degrees=degrees,
        candidate_labels=degrees,
        study_mode=mode,
        specialization=None,
        needs_manual_review=True,
        reason=(
            f"Multi-degree umbrella/track label '{cleaned}' ({'/'.join(degrees)}, mode={mode}"
            + (", track bundle" if has_track_qualifier else "")
            + "); routed to manual review without auto-splitting or confirming specializations."
        ),
    )


_LEADING_ROMAN_DEGREE_RE = re.compile(
    r"^(I{1,3}|IV|V|VI)\s+((?:B\.?\s*Com|B\.?\s*Sc|B\.?\s*B\.?\s*A|B\.?\s*C\.?\s*A|B\.?\s*A|B\.?\s*Tech|M\.?\s*Com|M\.?\s*Sc|M\.?\s*B\.?\s*A|M\.?\s*A|M\.?\s*Tech)\b.*)$",
    re.IGNORECASE,
)


def normalize_year_prefix_course_name(
    raw_name: str,
    *,
    context_text: str = "",
    is_pdf_fee_table: bool = False,
) -> tuple[str, str | None, bool]:
    """Cautiously normalize leading year-of-study Roman numerals (e.g. 'II B.COM') while preserving raw name.

    Returns `(normalized_name, normalization_note, needs_manual_review)`.
    Legitimate mid/trailing Roman numerals (e.g., 'Part II', 'Paper III', 'Level II') are never altered.
    """
    cleaned = re.sub(r"\s+", " ", raw_name).strip()
    m = _LEADING_ROMAN_DEGREE_RE.match(cleaned)
    if not m:
        return cleaned, None, False

    roman = m.group(1).upper()
    rest = m.group(2).strip()
    combined_ctx = f"{cleaned} {context_text}".lower()
    has_year_or_fee_evidence = is_pdf_fee_table or any(
        tok in combined_ctx
        for tok in ("fee", "aided", "s.f", "semester", "year", "tuition", "i ", "ii ", "iii ", "iv ")
    )

    # 'II', 'III', 'IV' before a degree inside a fee/year table clearly denote 2nd/3rd/4th year
    if roman in ("II", "III", "IV") and has_year_or_fee_evidence:
        return (
            rest,
            f"Normalized leading year-of-study prefix '{roman}' -> '{rest}' (original '{cleaned}' preserved).",
            False,
        )

    # Ambiguous leading numeral ('I', 'V', 'VI', or missing year/fee context): preserve and flag review
    return (
        cleaned,
        f"Ambiguous leading Roman numeral '{roman}' preserved without stripping; requires manual review.",
        True,
    )


def normalize_academic_course_name(
    raw_name: str,
    *,
    context_text: str = "",
    is_pdf_fee_table: bool = False,
    has_sequence_column: bool = False,
) -> tuple[str, str | None, bool]:
    """Context-aware normalization removing document sequence Roman numerals, funding tags, and std abbrevs.

    Unlike blind global regexes, Roman numerals are only stripped when fee/sequence structure confirms
    they are numbering markers (`has_sequence_column=True` or `II`/`III`/`IV` in a fee table).
    """
    cleaned = re.sub(r"\s+", " ", raw_name).strip()
    notes: list[str] = []
    needs_rev = False

    # 1. Leading Roman sequence/year marker when supported by document structure
    m = _LEADING_ROMAN_DEGREE_RE.match(cleaned)
    working = cleaned
    if m:
        roman = m.group(1).upper()
        rest = m.group(2).strip()
        if (has_sequence_column and roman in ("I", "II", "III", "IV", "V", "VI")) or (
            is_pdf_fee_table and roman in ("II", "III", "IV")
        ):
            working = rest
            notes.append(f"Stripped document sequence/year marker '{roman}'")
        else:
            needs_rev = True
            notes.append(f"Ambiguous leading Roman numeral '{roman}' preserved for review")
            return cleaned, "; ".join(notes) + ".", True

    # 2. Administrative/funding qualifiers ('AIDED', 'S.F', 'AIDED & S.F')
    no_admin, admin_qual = strip_administrative_qualifiers(working)
    if admin_qual:
        working = no_admin
        notes.append(f"Removed administrative qualifier '{admin_qual}'")

    # 3. Clean degree/specialization canonical form ONLY when normalization actually occurred
    deg, spec, _lvl = split_degree_and_specialization(working)
    changed = False
    if deg:
        if spec:
            spec_norm = re.sub(r"\bcom\.?\s+application(?:s)?\b", "Computer Applications", spec, flags=re.I)
            spec_norm = re.sub(r"\bcomp\.?\s+app(?:lications?)?\b", "Computer Applications", spec_norm, flags=re.I)
            if spec_norm != spec:
                notes.append(f"Expanded '{spec}' -> '{spec_norm}'")
                working = f"{deg} ({spec_norm})"
                changed = True
            elif admin_qual or m:
                working = f"{deg} ({spec})"
                changed = True
        elif admin_qual or m:
            working = deg
            changed = True

    if changed or notes or working != cleaned:
        note_str = f"{'; '.join(notes) or 'Normalized label'} -> '{working}' (original '{cleaned}' preserved)."
        return working, note_str, needs_rev
    return cleaned, None, False


def normalize_crawl_url(url: str) -> str:
    """Collapse duplicate path slashes and strip fragments while preserving `https://`."""
    parsed = urlparse(url.strip())
    clean_path = re.sub(r"/{2,}", "/", parsed.path or "/")
    if clean_path != "/" and clean_path.endswith("/"):
        # Keep directory trailing slash only when no file extension is present? Actually preserve path minus duplicate slashes
        pass
    return urlunparse((parsed.scheme, parsed.netloc, clean_path, parsed.params, parsed.query, ""))


def _visit_key(url: str) -> str:
    """Canonical deduplication key for visited/queued URLs."""
    return normalize_crawl_url(url).rstrip("/")


def _score_priority_link(link_text: str, full_url: str) -> int:
    """Rank internal URLs so academic programmes and fee pages beat admin notices & feedback PDFs."""
    parsed = urlparse(full_url)
    path_low = unquote(parsed.path).lower()
    filename_low = path_low.rsplit("/", 1)[-1]
    text_low = (link_text or "").lower()
    combined = f"{text_low} {path_low}"
    filename_and_text = f"{text_low} {filename_low}"

    # Hard rejection: administrative forms, stakeholder feedback/ATR, ceremonies, date sheets, exam-fee notices
    if any(strict in combined for strict in _STRICT_NON_CATALOG_KEYWORDS):
        return -100

    has_strong_catalogue_signal = any(
        pos in filename_and_text
        for pos in (
            "fee-structure",
            "fees-structure",
            "fees_structure",
            "fee_structure",
            "tuition-fee",
            "programmes-offered",
            "programs-offered",
            "courses-offered",
            "course-catalogue",
            "prospectus",
            "programme-structure",
            "program-structure",
        )
    )
    if any(neg in combined for neg in _NEGATIVE_LINK_KEYWORDS):
        if "/events/" in combined or not has_strong_catalogue_signal:
            return -100

    score = 0
    for kw, pts in (
        ("fee-structure", 110),
        ("fees-structure", 110),
        ("fees_structure", 110),
        ("fee_structure", 110),
        ("tuition-fee", 95),
        ("programmes-offered", 100),
        ("programs-offered", 100),
        ("courses-offered", 100),
        ("programme-structure", 95),
        ("program-structure", 95),
        ("programme structure", 95),
        ("program structure", 95),
        ("course-catalogue", 95),
        ("undergraduate-admission", 75),
        ("admission-postgraduate", 75),
        ("super-specialty", 65),
        ("prospectus", 85),
        ("syllabus", 70),
        ("handbook", 55),
        ("fee", 55),
        ("course", 50),
        ("programme", 45),
        ("program", 35),
        ("academics", 45),
        ("admission", 40),
        ("department", 30),
        ("academic", 25),
        ("brochure", 15),
    ):
        if kw in combined:
            score += pts

    # Extra filename boost for explicit academic catalogue/degree PDFs (e.g., PS_SLS, BA LLB, MBBS)
    if path_low.endswith(".pdf") and any(
        tok in filename_and_text
        for tok in (
            "ps_",
            "ba llb",
            "ba-llb",
            "ballb",
            "bba llb",
            "bba-llb",
            "bballb",
            "ll.b",
            "ll.m",
            "mbbs",
            "md",
            "b.tech",
            "m.tech",
            "b.sc",
            "m.sc",
            "b.com",
            "m.com",
        )
    ):
        score += 35

    # Prefer shorter, cleaner academic URLs over deep query strings
    if parsed.query:
        score -= 10
    return score


def _detect_academic_year(text: str) -> str | None:
    """Detect academic year ranges or single years, including underscore filenames like 2024_2025."""
    m = re.search(
        r"(?<!\d)(202[4-7]\s*[-–/_]\s*(?:20)?2[5-8]|(?:Jul|Jan)[a-z]*\s*[-–_]\s*(?:Dec|Jun)[a-z]*\s*202[4-7]|202[4-7])(?!\d)",
        text,
        re.I,
    )
    return m.group(1).replace("_", "-").strip() if m else None


_PORTAL_ONLINE_NOISE_RE = re.compile(
    r"\b(?:apply|application|admission|registration|fee|fees|payment|pay|portal|form|counselling|counseling)\s+online\b"
    r"|\bonline\s+(?:apply|application|admission|registration|fee|fees|payment|portal|form|counselling|counseling)\b",
    re.IGNORECASE,
)


def _extract_explicit_study_mode(text: str | None) -> str | None:
    """Extract an unambiguous study mode string from text/heading context, or None if absent/mixed."""
    if not text or not text.strip():
        return None
    cleaned = _PORTAL_ONLINE_NOISE_RE.sub(" ", text).lower()
    modes: set[str] = set()
    if re.search(r"\b(?:part[\s\-]?time|executive|evening(?:\s+(?:programme|program|course|shift|classes))?)\b", cleaned):
        modes.add("Part Time")
    if re.search(
        r"\b(?:full[\s\-]?time|regular(?:\s+(?:programme|program|course|mode|degree|campus|b\.?tech|m\.?tech|b\.?sc|m\.?sc|mba|mca|llb))?)\b",
        cleaned,
    ):
        modes.add("Full Time")
    if re.search(r"\b(?:distance(?:\s+(?:learning|education|mode))?|correspondence)\b", cleaned):
        modes.add("Distance")
    if re.search(r"\bonline\b", cleaned):
        modes.add("Online")

    if len(modes) == 1:
        return next(iter(modes))
    return None


def _resolve_contextual_study_mode(*candidates: str | None) -> str:
    """Resolve explicit study mode from narrowest to broadest non-conflicting context, else 'Unknown'."""
    for cand in candidates:
        mode = _extract_explicit_study_mode(cand)
        if mode is not None:
            return mode
    return "Unknown"


def _detect_billing_period(context: str) -> tuple[BillingPeriod, bool, str | None]:
    low = context.lower()
    if any(k in low for k in ("per semester", "semester", "per sem", "sem ", "jul-dec", "jul - dec", "jan-jun")):
        return "semester", False, None
    if any(k in low for k in ("per annum", "annual", "per year", "/year", "yearly", "p.a.")):
        return "annual", False, None
    if any(k in low for k in ("one-time", "one time", "one_time", "admission fee", "caution deposit", "registration fee")):
        return "one_time", False, None
    if any(k in low for k in ("total fee", "full programme", "full program", "grand total")):
        return "total", False, None
    return "unknown", True, "Fee billing period not explicitly specified on source; not assumed annual."


def _detect_fee_category(context: str) -> FeeCategory:
    low = context.lower()
    if any(k in low for k in ("non-judicial", "non judicial", "stamp paper", "surety bond", "notary")):
        return "other_charges"
    if "tuition" in low:
        return "tuition"
    if any(k in low for k in ("total", "grand total", "all inclusive")):
        return "total_or_combined"
    if any(k in low for k in ("hostel", "mess", "exam", "lab", "caution", "library", "gymkhana", "registration", "medical", "alumni", "other")):
        return "other_charges"
    return "unknown"


_REFUNDABLE_OR_CHARGE_RE = re.compile(
    r"\b(?:caution\s+deposit|security\s+deposit|refundable(?:\s+deposit|\s+charges?)?|"
    r"convocation\s+fee|alumni\s+(?:fee|fund|membership)|certificate\s+(?:charges?|fee)|"
    r"(?:id|identity)\s*card(?:\s+fee|\s+charges?)?|medical\s+(?:insurance|fee)|"
    r"student\s+(?:welfare|aid|insurance|activity|council|gymkhana)|gymkhana|"
    r"hostel\s+(?:deposit|fee|rent|charges?|seat\s+rent)|"
    r"mess\s+(?:advance|deposit|fee|charges?)|library\s+(?:deposit|fee)|"
    r"laboratory\s+deposit|thesis\s+(?:submission|evaluation)\s+fee|"
    r"transcript\s+fee|migration\s+fee|celebrations?\s+charges?|seat\s+acceptance\s+fee|"
    r"non[\s\-]?judicial|stamp\s+paper|notary\s+public|bond\s+amount|"
    r"other\s+charges?|miscellaneous\s+charges?)\b",
    re.IGNORECASE,
)

_FEE_SUMMARY_RE = re.compile(
    r"\b(?:grand\s+total|sub[\-\s]?total|net\s+payable|"
    r"total\s+(?:fee|fees|tuition|payable|semester\s+fee|annual\s+fee|charges?|amount)|"
    r"fee\s+payable(?:\s+for)?|excluding\s+refundable|including\s+refundable|aggregate\s+fee)\b",
    re.IGNORECASE,
)

_COHORT_HEADER_RE = re.compile(
    r"\b(?:newly\s+enrolled|new\s+(?:entrants?|admissions?|students?|batch)|"
    r"continuing\s+(?:students?|batch|scholars?)|existing\s+(?:students?|batch)|"
    r"old\s+students?|incoming\s+students?|students?\s+admitted|"
    r"all\s+categories|iccr\s+students?|foreign\s+nationals?|international\s+students?|"
    r"(?:fee\s+structure|tuition\s+fee|semester\s+fee|annual\s+fee|one[\-\s]?time\s+fee)\s+for|"
    r"regular\s*&\s*sponsored|(?:self|govt\.?\s*lab|industry)\s*[/\-]?\s*sponsored|"
    r"hostellers?|day\s+scholars?)\b",
    re.IGNORECASE,
)

_ADMIN_NOISE_RE = re.compile(
    r"\b(?:phd\s+cell|verification\s+of|office\s+of|dean\s+of|fee\s+policy|"
    r"fee\s+structure|particulars|installment|waiver|concession|"
    r"scholarship|stipend|exempt(?:ion)?|due\s+date|late\s+fee|refund\s+rules?)\b",
    re.IGNORECASE,
)

_NOTICE_DOCUMENT_TITLE_RE = re.compile(
    r"\b(?:surety[\s\-]*bond(?:for)?|bulletin\s+of\s+information|instructions?\s+(?:for|regarding|to)|"
    r"admission\s+(?:notification|notice|process|schedule|helpdesk|procedure)|circular|list\s+of\s+documents|"
    r"(?:kb|mb)\s+download|date[\s\-]?sheet|commencement\s+of|shall\s+commence|"
    r"notice\s+regarding|office\s+order|provisional\s+allotment|allotment\s+list|"
    r"merit[\s\-]*list|rank[\s\-]*list|undertaking\s+form|bond\s+format|"
    r"(?:1st|2nd|3rd|4th|#rd|first|second|third|fourth|final)\s+round\b|round\s+notice|"
    r"result\s+notice|lecture\s+commencement|foundation\s+course|non[\s\-]?judicial|stamp\s+paper|to\s+be\s+typed)\b",
    re.IGNORECASE,
)

_NAVIGATION_OR_CATEGORY_HEADING_RE = re.compile(
    r"\b(?:click\s+here(?:\s+to\s+view)?|stakeholder\s+feedback|feedback\s+analysis|"
    r"award\s+of\s+degree|program(?:me)?\s+structure)\b"
    r"|^\s*academics\s+"
    r"|^\s*diploma\s*(?:&|and)\s*certificat(?:es|ions)\s*$",
    re.IGNORECASE,
)


def classify_fee_table_entry(
    text: str,
    *,
    context_text: str = "",
    in_fee_context: bool = False,
) -> tuple[EntryClassification, str | None, str | None]:
    """Classify an extracted table/list label so fee cohorts, totals, and deposits are never emitted as courses.

    Returns `(entry_classification, linked_degree, classification_reason)`.
    `linked_degree` is populated only when the entry text itself supports an unambiguous degree link.
    """
    clean_txt = re.sub(r"\s+", " ", text or "").strip()
    if not clean_txt:
        return "unclassified", None, "Empty fee/course label."

    low = clean_txt.lower()
    deg, _spec, _lvl = split_degree_and_specialization(clean_txt)
    linked_deg: str | None = deg
    if linked_deg == "Certificate" and not re.search(
        r"\b(?:certificate\s+(?:in|of|on|course|program|programme)|pg\s+certificate)\b",
        low,
    ):
        linked_deg = None

    # 1. Totals and summary payable rows (checked before refundable phrases like '(excluding refundable charges)')
    if _FEE_SUMMARY_RE.search(clean_txt) or (
        low.startswith("total") and (in_fee_context or any(k in low for k in ("fee", "payable", "charge", "amount")))
    ):
        return (
            "fee_summary_or_total",
            linked_deg,
            "Fee summary or total payable row (not a standalone programme).",
        )

    # 2. Refundable deposits and auxiliary non-tuition charges
    if _REFUNDABLE_OR_CHARGE_RE.search(clean_txt):
        if linked_deg == "Certificate":
            linked_deg = None
        return (
            "refundable_or_other_charge",
            linked_deg,
            "Refundable deposit or auxiliary non-programme charge.",
        )

    # 3. Student cohorts, admission categories, and fee-schedule headers
    has_cohort_words = bool(_COHORT_HEADER_RE.search(clean_txt)) or bool(
        re.search(r"\b(?:students?|batch|cohort|categor(?:y|ies)|scholars?)\b", low)
        and (in_fee_context or re.search(r"\b202[0-9]\b", low) or "fee" in f"{low} {context_text.lower()}")
    )
    if has_cohort_words or (
        in_fee_context
        and re.search(r"\(\s*(?:all\s+categories|regular|sponsored|govt\.?|self[\-\s]?sponsored|iccr|nri|dasa)\b", low)
    ):
        return (
            "fee_cohort_or_category",
            linked_deg,
            "Student cohort, admission category, or fee-schedule grouping.",
        )

    # 4. Administrative/cell/policy labels, notice/circular/bond titles, nav links, and dangling fragments
    if _NOTICE_DOCUMENT_TITLE_RE.search(clean_txt):
        return (
            "unclassified",
            None,
            "Admission notice, circular, surety bond, or document title (not an academic programme).",
        )

    if _NAVIGATION_OR_CATEGORY_HEADING_RE.search(clean_txt):
        return (
            "unclassified",
            None,
            "Navigation link, feedback heading, or generic category heading (not a standalone course).",
        )

    if _ADMIN_NOISE_RE.search(clean_txt) or clean_txt.endswith((":", "(", ",")):
        return (
            "unclassified",
            linked_deg if any(k in low for k in ("b.tech", "btech", "m.tech", "mtech", "ph.d", "phd", "b.des", "m.des", "m.sc", "msc")) else None,
            "Administrative heading or incomplete label; requires manual review.",
        )

    # 5. Actual academic course / programme
    if linked_deg and not any(
        w in low for w in ("tuition fee", "semester fee", "annual fee", "registration fee", "examination fee")
    ):
        if len(clean_txt.split()) <= 12 and not any(
            k in low for k in ("excluding refundable", "including refundable", "fee payable")
        ):
            return "actual_course", linked_deg, None

    return (
        "unclassified",
        None,
        "Unclassified label in fee/academic context; routed to manual review.",
    )


def _parse_amount_inr(text: str) -> tuple[str | None, float | None, str | None]:
    m = _CURRENCY_AMOUNT_RE.search(text)
    if not m:
        return None, None, None
    currency_tok = m.group(1)
    num_str = m.group(2) or m.group(3)
    if not num_str:
        return None, None, None
    try:
        val = float(num_str.replace(",", ""))
    except ValueError:
        return None, None, None
    if val <= 0:
        return None, None, None
    # Guard against mistaking a year like 2025/2026 for a fee unless currency symbol is present
    if currency_tok is None and 1990 <= val <= 2035:
        return None, None, None
    usd_match = bool(
        (currency_tok and ("$" in currency_tok or "usd" in currency_tok.lower()))
        or re.search(r"US\$|\$\s*\d|\bUSD\b", text, re.IGNORECASE)
    )
    inr_match = bool(
        "₹" in text
        or (currency_tok and ("₹" in currency_tok or "inr" in currency_tok.lower() or "rs" in currency_tok.lower()))
        or re.search(r"\b(?:INR|Rs\.?)\b|/\-", text, re.IGNORECASE)
    )
    currency = "USD" if usd_match else ("INR" if inr_match else None)
    return m.group(0).strip(), val, currency


def _should_extract_table_fee_cell(
    *,
    col_hdr: str,
    headers_low: str,
    row_label: str,
    section_heading: str | None,
    amt_txt: str,
    amt_num: float,
    curr: str | None,
) -> bool:
    """Require explicit fee/currency evidence and exclude curriculum code/credit/marks columns."""
    if amt_num <= 0:
        return False
    # Leading-zero 6+ digit catalog codes (e.g. '0101250101') without explicit currency are never fees.
    if curr is None and re.match(r"^0\d{5,}$", amt_txt.strip()):
        return False
    if col_hdr and _NON_FEE_COLUMN_RE.search(col_hdr) and not _FEE_EVIDENCE_WORD_RE.search(col_hdr):
        return False

    min_threshold = 100 if curr is not None else 500
    if amt_num < min_threshold:
        return False

    if curr is not None:
        return True

    section_hdr_ctx = f"{section_heading or ''} {headers_low}"
    is_curriculum_ctx = bool(
        _NON_FEE_ROW_OR_SECTION_RE.search(section_hdr_ctx)
        or _NON_FEE_ROW_OR_SECTION_RE.search(row_label)
    )
    col_has_fee = bool(col_hdr and _FEE_EVIDENCE_WORD_RE.search(col_hdr))
    if is_curriculum_ctx and not col_has_fee:
        return False

    return bool(col_has_fee or _FEE_EVIDENCE_WORD_RE.search(f"{section_hdr_ctx} {row_label}"))


def _extract_courses_from_html(
    html: str,
    *,
    college_id: int,
    source_url: str,
    retrieved_at: str,
) -> tuple[list[OfficialCourseRecord], list[OfficialFeeRecord]]:
    soup = BeautifulSoup(html, "lxml")
    page_title = soup.title.get_text(" ", strip=True) if soup.title else None
    page_year = _detect_academic_year(f"{page_title or ''} {source_url}")
    courses: list[OfficialCourseRecord] = []
    fees: list[OfficialFeeRecord] = []
    seen_courses: set[tuple[str, str | None]] = set()

    # Remove chrome regions before inspecting content lists/headings
    content_soup = BeautifulSoup(html, "lxml")
    for chrome in content_soup.find_all(["nav", "footer", "script", "style"]):
        chrome.decompose()

    main_container = content_soup.find("main") or content_soup.body or content_soup
    h1_tag = main_container.find("h1")
    h1_text = re.sub(r"\s+", " ", h1_tag.get_text(" ", strip=True)).strip() if h1_tag else ""
    page_heading_modes = {
        m
        for h in main_container.find_all(["h1", "h2", "h3", "h4"])
        if (m := _extract_explicit_study_mode(h.get_text(" ", strip=True))) is not None
    }
    # Only inherit page title/H1 mode when the page does NOT mix conflicting modes in subheadings
    page_mode: str | None = (
        _extract_explicit_study_mode(f"{page_title or ''} {h1_text}")
        if len(page_heading_modes) <= 1
        else None
    )
    admission_mentioned = bool(re.search(r"\badmission(?:s)?\s+(?:open|202[56]|notice|schedule)", main_container.get_text(" ", strip=True), re.I))
    admission_status = "mentioned" if admission_mentioned else None

    # 1. Extract from tables (courses and/or fee tables)
    for table in main_container.find_all("table"):
        caption = table.find("caption")
        prev_h = table.find_previous(["h1", "h2", "h3", "h4"])
        table_section_heading = (
            re.sub(r"\s+", " ", caption.get_text(" ", strip=True)).strip()
            if caption and caption.get_text(strip=True)
            else (
                re.sub(r"\s+", " ", prev_h.get_text(" ", strip=True)).strip()
                if prev_h and prev_h.get_text(strip=True) and len(prev_h.get_text(" ", strip=True)) <= 140
                else None
            )
        )
        parent_prog_from_hdr: str | None = None
        if table_section_heading:
            h_ana = analyze_programme_label(table_section_heading)
            if len(h_ana.degrees) == 1:
                parent_prog_from_hdr = h_ana.degrees[0]

        headers = [th.get_text(" ", strip=True) for th in table.find_all("th")]
        if not headers and table.find("tr"):
            headers = [c.get_text(" ", strip=True) for c in table.find("tr").find_all(["th", "td"])]
        headers_low = " | ".join(h.lower() for h in headers)
        course_col_idx = 0
        for h_idx, hdr_txt in enumerate(headers):
            if re.search(
                r"\b(?:course(?:\s+name)?|programme(?:\s+name)?|program(?:\s+name)?|"
                r"name\s+of\s+(?:the\s+)?(?:course|programme|program))\b",
                hdr_txt,
                re.I,
            ):
                course_col_idx = h_idx
                break
        else:
            if headers and re.fullmatch(r"\s*(?:s\.?\s*no\.?|sl\.?\s*no\.?|sr\.?\s*no\.?|#)\s*", headers[0], re.I) and len(headers) > 1:
                course_col_idx = 1

        has_fee_hdr = (
            bool(_FEE_EVIDENCE_WORD_RE.search(f"{table_section_heading or ''} {headers_low}"))
            or "fee" in source_url.lower()
            or "fee" in (page_title or "").lower()
        )
        table_period, table_needs_rev, table_rev_reason = _detect_billing_period(
            f"{page_title or ''} {table_section_heading or ''} {headers_low}"
        )
        table_year = _detect_academic_year(f"{table_section_heading or ''} {headers_low}") or page_year

        for tr in table.find_all("tr")[1:]:
            cells = [re.sub(r"\s+", " ", td.get_text(" ", strip=True)).strip() for td in tr.find_all(["td", "th"])]
            if not cells or not any(cells):
                continue
            row_text = " | ".join(cells)
            first_cell = cells[0]
            course_cell = cells[course_col_idx] if course_col_idx < len(cells) else first_cell
            deg, spec, lvl = split_degree_and_specialization(course_cell)
            entry_cls, linked_deg, cls_reason = classify_fee_table_entry(
                course_cell,
                context_text=f"{headers_low} {page_title or ''}",
                in_fee_context=has_fee_hdr,
            )
            if entry_cls == "actual_course" and deg and (course_cell.lower(), None) not in seen_courses:
                seen_courses.add((course_cell.lower(), None))
                dur_m = re.search(r"\b(\d+(?:\.\d+)?\s*(?:Years?|Semesters?|Months?))\b", row_text, re.I)
                resolved_mode = _resolve_contextual_study_mode(
                    row_text,
                    table_section_heading,
                    headers_low,
                    page_mode,
                )
                courses.append(
                    OfficialCourseRecord(
                        college_id=college_id,
                        course_name=course_cell,
                        degree_name=deg,
                        specialization=spec,
                        degree_level=lvl,
                        study_mode=resolved_mode,
                        duration_text=dur_m.group(1) if dur_m else None,
                        academic_year=table_year,
                        admission_status=admission_status,
                        department_name=None,
                        evidence_type="html_page",
                        source_url=source_url,
                        page_title=page_title,
                        pdf_page_number=None,
                        retrieved_at=retrieved_at,
                    )
                )

            table_has_fee_evidence = bool(_FEE_EVIDENCE_WORD_RE.search(f"{table_section_heading or ''} {headers_low}"))
            if table_has_fee_evidence or (
                has_fee_hdr and not _NON_FEE_ROW_OR_SECTION_RE.search(f"{table_section_heading or ''} {headers_low}")
            ):
                for idx, cell_val in enumerate(cells[1:], start=1):
                    amt_txt, amt_num, curr = _parse_amount_inr(cell_val)
                    col_hdr = headers[idx] if idx < len(headers) else ""
                    if amt_txt and amt_num and _should_extract_table_fee_cell(
                        col_hdr=col_hdr,
                        headers_low=headers_low,
                        row_label=first_cell,
                        section_heading=table_section_heading,
                        amt_txt=amt_txt,
                        amt_num=amt_num,
                        curr=curr,
                    ):
                        row_ctx = f"{col_hdr} {row_text} {page_title or ''}"
                        period, needs_rev, rev_reason = _detect_billing_period(row_ctx)
                        if period == "unknown" and table_period != "unknown":
                            period, needs_rev, rev_reason = table_period, table_needs_rev, table_rev_reason
                        eff_needs_rev = needs_rev or entry_cls == "unclassified"
                        eff_reason = rev_reason
                        if entry_cls == "unclassified" and cls_reason:
                            eff_reason = f"{rev_reason} | {cls_reason}" if rev_reason else cls_reason
                        fees.append(
                            OfficialFeeRecord(
                                college_id=college_id,
                                course_or_program=first_cell,
                                specialization=spec,
                                amount_text=amt_txt,
                                amount_inr=amt_num,
                                currency=curr or "INR",
                                academic_year=_detect_academic_year(row_ctx) or table_year,
                                billing_period=period,
                                fee_category=_detect_fee_category(row_ctx),
                                needs_manual_review=eff_needs_rev,
                                review_reason=eff_reason,
                                evidence_type="html_page",
                                source_url=source_url,
                                page_title=page_title,
                                pdf_page_number=None,
                                retrieved_at=retrieved_at,
                                entry_classification=entry_cls,
                                linked_degree=linked_deg or parent_prog_from_hdr,
                                table_section_heading=table_section_heading,
                                parent_program_heading=parent_prog_from_hdr if parent_prog_from_hdr else None,
                            )
                        )

    # 2. Extract courses & departments from headings and main content lists/cards
    is_dept_page = "department" in source_url.lower() or "department" in (page_title or "").lower()
    is_fee_page = "fee" in source_url.lower() or "fee" in (page_title or "").lower()
    for elem in main_container.find_all(["li", "h2", "h3", "h4"]):
        txt = re.sub(r"\s+", " ", elem.get_text(" ", strip=True)).strip()
        # Skip long announcement/news prose sentences
        if not txt or len(txt) < 3 or len(txt) > 95 or "deadline" in txt.lower() or "congratulates" in txt.lower():
            continue

        deg, spec, lvl = split_degree_and_specialization(txt)
        entry_cls, _ld, _cr = classify_fee_table_entry(
            txt,
            context_text=page_title or "",
            in_fee_context=is_fee_page,
        )
        prev_h_tag = elem.find_previous(["h2", "h3", "h4"])
        sec_heading_txt = (
            re.sub(r"\s+", " ", prev_h_tag.get_text(" ", strip=True)).strip()
            if prev_h_tag is not None
            else None
        )
        dept_name: str | None = None
        if is_dept_page and elem.name in ("h2", "h3", "h4", "li") and "department" in txt.lower():
            dept_name = txt
        elif elem.find_previous(["h2", "h3"]) is not None:
            prev_h = re.sub(r"\s+", " ", elem.find_previous(["h2", "h3"]).get_text(" ", strip=True)).strip()
            if "department" in prev_h.lower() and len(prev_h) < 100:
                dept_name = prev_h

        if entry_cls == "actual_course" and deg and (txt.lower(), dept_name) not in seen_courses:
            seen_courses.add((txt.lower(), dept_name))
            dur_m = re.search(r"\b(\d+(?:\.\d+)?\s*(?:Years?|Semesters?|Months?))\b", txt, re.I)
            resolved_mode = _resolve_contextual_study_mode(txt, sec_heading_txt, page_mode)
            courses.append(
                OfficialCourseRecord(
                    college_id=college_id,
                    course_name=txt,
                    degree_name=deg,
                    specialization=spec,
                    degree_level=lvl,
                    study_mode=resolved_mode,
                    duration_text=dur_m.group(1) if dur_m else None,
                    academic_year=_detect_academic_year(txt) or page_year,
                    admission_status=admission_status,
                    department_name=dept_name,
                    evidence_type="html_page",
                    source_url=source_url,
                    page_title=page_title,
                    pdf_page_number=None,
                    retrieved_at=retrieved_at,
                )
            )

    return courses, fees


def _find_pdf_header_and_banners(tbl: Sequence[Sequence[str]]) -> tuple[int, list[str], str | None]:
    """Identify banner/section rows above the real column-header row inside a PDF table."""
    hdr_keywords = (
        "sl. no",
        "sl.no",
        "s.no",
        "sr. no",
        "programmes",
        "programme",
        "program",
        "course",
        "fee particulars",
        "particulars",
        "category",
        "fee details",
        "amount",
        "remarks",
    )
    hdr_idx = 0
    best_hdr_score = -1
    for r_idx in range(min(6, len(tbl))):
        non_empty = [re.sub(r"\s+", " ", c).strip() for c in tbl[r_idx] if c and c.strip()]
        joined_low = " ".join(non_empty).lower()
        # Title banners ("FEE PARTICULARS FOR ...", "FEE STRUCTURE FOR ...") are section rows, not column headers
        if len(non_empty) == 1 or any(b in joined_low for b in ("fee particulars for", "fee structure for", "indian institute of")):
            continue
        col_matches = sum(
            1 for cell in non_empty if len(cell) <= 32 and any(kw in cell.lower() for kw in hdr_keywords)
        )
        if col_matches >= 2 and col_matches > best_hdr_score:
            best_hdr_score = col_matches
            hdr_idx = r_idx

    banner_parts: list[str] = []
    for b_idx in range(hdr_idx):
        non_empty = [re.sub(r"\s+", " ", c).strip() for c in tbl[b_idx] if c and c.strip()]
        # Merge spanned single banner lines split only by column grid boundaries
        if len(non_empty) >= 2 and sum(len(x) for x in non_empty) <= 75 and not any(
            x.lower() in ("s.no.", "programmes", "category", "fee details") for x in non_empty
        ):
            row_s = "".join(non_empty) if len(non_empty[0]) >= 25 else " ".join(non_empty)
        else:
            row_s = " | ".join(dict.fromkeys(non_empty))
        if row_s and row_s not in banner_parts:
            banner_parts.append(row_s)

    headers = [re.sub(r"\s+", " ", c).strip() for c in tbl[hdr_idx]]
    section_heading = " | ".join(banner_parts) if banner_parts else None
    return hdr_idx, headers, section_heading


def _extract_courses_and_fees_from_pdf(
    pdf_res: PdfExtractionResult,
    *,
    college_id: int,
) -> tuple[list[OfficialCourseRecord], list[OfficialFeeRecord]]:
    """Extract course and contextualized fee records from a parsed PDF with exact page numbers and headings."""
    courses: list[OfficialCourseRecord] = []
    fees: list[OfficialFeeRecord] = []
    seen_courses: set[tuple[str, int]] = set()
    doc_year = _detect_academic_year(f"{pdf_res.title or ''} {pdf_res.source_url}")

    for page in pdf_res.pages:
        doc_ctx = f"{pdf_res.title or ''} {pdf_res.source_url}"
        page_lines = [
            re.sub(r"\s+", " ", ln).strip()
            for ln in page.text.splitlines()
            if ln.strip() and not re.fullmatch(r"Page\s+\d+\s+of\s+\d+", ln.strip(), re.I)
        ]
        page_heading_ctx = " | ".join(page_lines[:3])[:200] if page_lines else None
        page_year = _detect_academic_year(f"{doc_ctx} {page.text[:500]}") or doc_year

        # Extract standalone programme title from cover page (Page 1) of genuine programme/prospectus PDFs
        doc_ctx_norm = re.sub(r"[-_]+", " ", doc_ctx)
        doc_is_notice_pdf = bool(
            _NOTICE_DOCUMENT_TITLE_RE.search(doc_ctx_norm)
            or _FEE_EVIDENCE_WORD_RE.search(doc_ctx_norm)
        )
        if page.page_number == 1 and not doc_is_notice_pdf:
            for raw_idx, raw_hdr_line in enumerate(page_lines[:6]):
                cand_hdr = re.sub(r"\b20\d{2}\s*[-–/]\s*(?:20)?\d{2}\b", "", raw_hdr_line).strip(" :-|")
                if raw_idx + 1 < len(page_lines):
                    nxt_line = page_lines[raw_idx + 1].strip()
                    if (
                        re.fullmatch(r"[A-Za-z][A-Za-z&()]{2,20}", nxt_line)
                        and nxt_line.lower() not in {"objective", "objectives", "prospectus", "syllabus", "structure", "contents"}
                        and len(cand_hdr) + len(nxt_line) + 1 <= 95
                    ):
                        cand_hdr = f"{cand_hdr} {nxt_line}".strip()
                if not cand_hdr or len(cand_hdr) < 4 or len(cand_hdr) > 95:
                    continue
                if any(k in cand_hdr.lower() for k in ("college", "university", "school", "institute", "objective", "pune", "delhi")):
                    continue
                h_cls, _h_ld, _h_r = classify_fee_table_entry(cand_hdr, context_text=doc_ctx, in_fee_context=False)
                h_deg, h_spec, h_lvl = split_degree_and_specialization(cand_hdr)
                if h_cls == "actual_course" and h_deg and (cand_hdr.lower(), 1) not in seen_courses:
                    seen_courses.add((cand_hdr.lower(), 1))
                    cover_mode = _resolve_contextual_study_mode(cand_hdr, page_heading_ctx)
                    courses.append(
                        OfficialCourseRecord(
                            college_id=college_id,
                            course_name=cand_hdr,
                            degree_name=h_deg,
                            specialization=h_spec,
                            degree_level=h_lvl,
                            study_mode=cover_mode,
                            duration_text=None,
                            academic_year=page_year,
                            admission_status=None,
                            department_name=None,
                            evidence_type="official_pdf",
                            source_url=pdf_res.source_url,
                            page_title=pdf_res.title,
                            pdf_page_number=1,
                            retrieved_at=pdf_res.retrieved_at,
                        )
                    )
                    break

        # Extract from structured PDF tables without leaking headings across pages or unrelated tables
        for tbl in page.tables:
            if len(tbl) < 2:
                continue
            hdr_idx, headers, banner_heading = _find_pdf_header_and_banners(tbl)
            data_rows = tbl[hdr_idx + 1 :] if hdr_idx + 1 < len(tbl) else tbl[1:]
            headers_low = " | ".join(h.lower() for h in headers if h)
            table_section_heading = banner_heading or page_heading_ctx
            is_fee_doc = any(
                k in f"{doc_ctx.lower()} {headers_low} {(table_section_heading or '').lower()}"
                for k in ("fee", "tuition", "charge", "deposit", "payable", "iccr", "policy")
            )
            tbl_period, tbl_needs_rev, tbl_rev_reason = _detect_billing_period(
                f"{doc_ctx} {table_section_heading or ''} {headers_low}"
            )
            tbl_year = _detect_academic_year(f"{table_section_heading or ''} {headers_low}") or page_year
            has_serial_col = any(k in headers_low for k in ("s.no", "sl. no", "sl.no", "sr. no"))

            # Preceding heading inside banner/page only sets unambiguous parent program when single degree
            active_parent_program: str | None = None
            active_parent_deg: str | None = None
            if table_section_heading:
                sec_ana = analyze_programme_label(table_section_heading)
                if len(sec_ana.degrees) == 1:
                    active_parent_deg = sec_ana.degrees[0]
                    active_parent_program = table_section_heading

            for row in data_rows:
                if not row or not any(row):
                    continue
                cleaned_cells = [re.sub(r"\s+", " ", c).strip() for c in row]
                row_text = " | ".join(c for c in cleaned_cells if c)
                non_serial_cells = [
                    c for c in cleaned_cells if c and not re.fullmatch(r"(?:\d+(?:\.\d+)*|[IVXLCDM]{1,4})\.?", c)
                ]
                first_col = non_serial_cells[0] if non_serial_cells else next((c for c in cleaned_cells if c), "")
                if not first_col:
                    continue

                # Track structural child serial number (e.g. col0='1' or merged '5 INDIAN CULTURE' in S.NO. tables)
                row_serial: str | None = None
                has_child_serial = False
                if has_serial_col:
                    if cleaned_cells[0] and re.fullmatch(r"\d{1,3}\.?", cleaned_cells[0]):
                        row_serial = cleaned_cells[0].rstrip(".")
                        has_child_serial = True
                    else:
                        merged_m = re.match(r"^(\d{1,3})\s+([A-Za-z].+)$", first_col)
                        if merged_m and (len(cleaned_cells) < 2 or not cleaned_cells[1]):
                            row_serial = merged_m.group(1)
                            first_col = merged_m.group(2).strip()
                            has_child_serial = True

                deg, spec, lvl = split_degree_and_specialization(first_col)
                entry_cls, linked_deg, cls_reason = classify_fee_table_entry(
                    first_col,
                    context_text=f"{doc_ctx} {table_section_heading or ''} {headers_low} {row_text}",
                    in_fee_context=is_fee_doc,
                )
                row_amounts = [
                    (col_idx, *_parse_amount_inr(cell))
                    for col_idx, cell in enumerate(cleaned_cells)
                ]
                has_row_fee_amount = any(
                    amt_txt
                    and amt_num
                    and _should_extract_table_fee_cell(
                        col_hdr=headers[col_idx] if col_idx < len(headers) else "",
                        headers_low=headers_low,
                        row_label=first_col,
                        section_heading=table_section_heading,
                        amt_txt=amt_txt,
                        amt_num=amt_num,
                        curr=curr,
                    )
                    for col_idx, amt_txt, amt_num, curr in row_amounts
                )

                # Confirm child subject-wise fee rows only when document structure confirms a numbered child row
                # under a valid parent programme heading (never assuming random unlinked rows are fee subjects).
                if (
                    entry_cls == "unclassified"
                    and has_child_serial
                    and active_parent_program
                    and active_parent_deg
                    and has_row_fee_amount
                ):
                    subj_clean, _subj_qual = strip_administrative_qualifiers(first_col)
                    if (
                        len(subj_clean) <= 60
                        and re.fullmatch(r"[A-Za-z][A-Za-z\s.&/\-]+", subj_clean)
                        and not re.search(
                            r"\b(?:fee|fees|levy|charge|charges|deposit|head|tax|fine|total|misc|tuition|hostel|mess|other|unnamed)\b",
                            subj_clean,
                            re.I,
                        )
                    ):
                        entry_cls = "fee_subject_row"
                        linked_deg = active_parent_deg
                        cls_reason = f"Subject-wise fee row (#{row_serial}) under confirmed parent programme '{active_parent_program}'."

                # If this row is a pure structural programme/section heading row (no fee amounts on row),
                # update the structural parent programme for subsequent indented/numbered sub-rows.
                if not has_row_fee_amount:
                    if entry_cls == "actual_course" and deg:
                        active_parent_program = first_col
                        active_parent_deg = deg
                    elif entry_cls in ("fee_cohort_or_category", "fee_summary_or_total"):
                        row_ana = analyze_programme_label(first_col)
                        active_parent_program = first_col
                        active_parent_deg = row_ana.degrees[0] if len(row_ana.degrees) == 1 else linked_deg
                    elif re.search(r"\b(?:UG|PG|Ph\.?D)\b", first_col):
                        # Ambiguous group header (e.g. UG Newly Enrolled Students): reset degree link, keep heading
                        row_ana = analyze_programme_label(first_col)
                        active_parent_program = first_col
                        active_parent_deg = row_ana.degrees[0] if len(row_ana.degrees) == 1 else None
                elif entry_cls == "actual_course" and deg and deg != active_parent_deg:
                    # Explicit different programme on a data row overrides previous sub-table parent heading
                    active_parent_program = first_col
                    active_parent_deg = deg

                if entry_cls == "actual_course" and deg and (first_col.lower(), page.page_number) not in seen_courses:
                    seen_courses.add((first_col.lower(), page.page_number))
                    norm_cname, norm_note, needs_rev = normalize_academic_course_name(
                        first_col,
                        context_text=f"{doc_ctx} {table_section_heading or ''} {headers_low} {row_text}",
                        is_pdf_fee_table=is_fee_doc,
                        has_sequence_column=has_serial_col,
                    )
                    if norm_cname != first_col and not needs_rev:
                        eff_deg, eff_spec, eff_lvl = split_degree_and_specialization(norm_cname)
                    else:
                        eff_deg, eff_spec, eff_lvl = deg, spec, lvl
                    pdf_mode = _resolve_contextual_study_mode(
                        row_text,
                        active_parent_program if active_parent_deg else None,
                        table_section_heading,
                        headers_low,
                        page_heading_ctx if _extract_explicit_study_mode(table_section_heading) is None else None,
                        doc_ctx if len({m for ln in page_lines[:15] if (m := _extract_explicit_study_mode(ln))}) <= 1 else None,
                    )
                    courses.append(
                        OfficialCourseRecord(
                            college_id=college_id,
                            course_name=first_col,
                            degree_name=eff_deg or deg,
                            specialization=eff_spec,
                            degree_level=eff_lvl or lvl,
                            study_mode=pdf_mode,
                            duration_text=None,
                            academic_year=tbl_year,
                            admission_status=None,
                            department_name=None,
                            evidence_type="official_pdf",
                            source_url=pdf_res.source_url,
                            page_title=pdf_res.title,
                            pdf_page_number=page.page_number,
                            retrieved_at=pdf_res.retrieved_at,
                            normalized_course_name=norm_cname,
                            normalization_note=norm_note,
                            needs_manual_review=needs_rev,
                        )
                    )

                eff_parent_program = (
                    first_col
                    if (entry_cls == "actual_course" and deg)
                    else (
                        active_parent_program
                        if entry_cls in ("actual_course", "fee_subject_row", "unclassified", "fee_summary_or_total", "fee_cohort_or_category")
                        else None
                    )
                )
                eff_linked_deg = linked_deg or (
                    active_parent_deg
                    if entry_cls in ("fee_subject_row", "unclassified", "fee_summary_or_total", "fee_cohort_or_category")
                    else None
                )

                for col_idx, amt_txt, amt_num, curr in row_amounts:
                    col_hdr = headers[col_idx] if col_idx < len(headers) else ""
                    if amt_txt and amt_num and _should_extract_table_fee_cell(
                        col_hdr=col_hdr,
                        headers_low=headers_low,
                        row_label=first_col,
                        section_heading=table_section_heading,
                        amt_txt=amt_txt,
                        amt_num=amt_num,
                        curr=curr,
                    ):
                        ctx = f"{col_hdr} {first_col} {row_text} {table_section_heading or ''} {doc_ctx}"
                        period, needs_rev, rev_reason = _detect_billing_period(ctx)
                        if period == "unknown" and tbl_period != "unknown":
                            period, needs_rev, rev_reason = tbl_period, tbl_needs_rev, tbl_rev_reason
                        eff_needs_rev = needs_rev or entry_cls == "unclassified"
                        eff_reason = rev_reason
                        if entry_cls == "unclassified" and cls_reason:
                            eff_reason = f"{rev_reason} | {cls_reason}" if rev_reason else cls_reason
                        if page.needs_manual_review:
                            eff_needs_rev = True
                            ocr_note = (
                                f"OCR-assisted PDF page (confidence={page.ocr_confidence}); verify manually."
                                if page.extraction_source == "ocr"
                                else f"PDF page requires manual verification ({page.extraction_source})."
                            )
                            eff_reason = f"{eff_reason} | {ocr_note}" if eff_reason else ocr_note
                        fees.append(
                            OfficialFeeRecord(
                                college_id=college_id,
                                course_or_program=first_col,
                                specialization=spec,
                                amount_text=amt_txt,
                                amount_inr=amt_num,
                                currency=curr or "INR",
                                academic_year=_detect_academic_year(ctx) or tbl_year,
                                billing_period=period,
                                fee_category=_detect_fee_category(ctx),
                                needs_manual_review=eff_needs_rev,
                                review_reason=eff_reason,
                                evidence_type="official_pdf",
                                source_url=pdf_res.source_url,
                                page_title=pdf_res.title,
                                pdf_page_number=page.page_number,
                                retrieved_at=pdf_res.retrieved_at,
                                entry_classification=entry_cls,
                                linked_degree=eff_linked_deg,
                                table_section_heading=table_section_heading,
                                parent_program_heading=eff_parent_program,
                            )
                        )

        # Fallback line scan on page text when PDF tables are not cleanly bordered
        if not page.tables and page.text:
            line_parent_program: str | None = None
            line_parent_deg: str | None = None
            for line in page.text.splitlines():
                clean_line = re.sub(r"\s+", " ", line).strip()
                if len(clean_line) < 4 or len(clean_line) > 160:
                    continue
                amt_txt, amt_num, curr = _parse_amount_inr(clean_line)
                if not (amt_txt and amt_num):
                    # Preceding standalone degree heading line above unbordered fee lines
                    l_cls, l_deg, _ = classify_fee_table_entry(clean_line, context_text=page_heading_ctx or "", in_fee_context=True)
                    if l_cls in ("actual_course", "fee_cohort_or_category") and l_deg:
                        line_parent_program = clean_line
                        line_parent_deg = l_deg
                    continue

                if (
                    amt_num >= (100 if curr is not None else 500)
                    and not (curr is None and re.match(r"^0\d{5,}$", amt_txt.strip()))
                    and not _NON_FEE_ROW_OR_SECTION_RE.search(clean_line)
                    and not _NON_FEE_COLUMN_RE.search(clean_line)
                    and (curr is not None or _FEE_EVIDENCE_WORD_RE.search(clean_line))
                ):
                    ctx = f"{clean_line} {page_heading_ctx or ''} {doc_ctx}"
                    period, needs_rev, rev_reason = _detect_billing_period(ctx)
                    label = re.sub(_CURRENCY_AMOUNT_RE, "", clean_line).strip(" :-|/") or "Fee Line Item"
                    _, spec, _ = split_degree_and_specialization(label)
                    line_cls, line_deg, line_reason = classify_fee_table_entry(
                        label,
                        context_text=clean_line,
                        in_fee_context=True,
                    )
                    eff_needs_rev = needs_rev or line_cls == "unclassified"
                    eff_reason = rev_reason
                    if line_cls == "unclassified" and line_reason:
                        eff_reason = f"{rev_reason} | {line_reason}" if rev_reason else line_reason
                    if any(k in clean_line.lower() for k in ("non-judicial", "non judicial", "stamp paper", "surety bond")):
                        eff_needs_rev = True
                        doc_amt_note = "Document/surety-bond stamp-paper requirement (not course tuition)."
                        eff_reason = f"{eff_reason} | {doc_amt_note}" if eff_reason else doc_amt_note
                    if page.needs_manual_review:
                        eff_needs_rev = True
                        ocr_note = (
                            f"OCR-assisted PDF page (confidence={page.ocr_confidence}); verify manually."
                            if page.extraction_source == "ocr"
                            else f"PDF page requires manual verification ({page.extraction_source})."
                        )
                        eff_reason = f"{eff_reason} | {ocr_note}" if eff_reason else ocr_note
                    row_cat = _detect_fee_category(clean_line)
                    fees.append(
                        OfficialFeeRecord(
                            college_id=college_id,
                            course_or_program=label[:120],
                            specialization=spec,
                            amount_text=amt_txt,
                            amount_inr=amt_num,
                            currency=curr or "INR",
                            academic_year=_detect_academic_year(ctx) or page_year,
                            billing_period=period,
                            fee_category=row_cat if row_cat != "unknown" else _detect_fee_category(ctx),
                            needs_manual_review=eff_needs_rev,
                            review_reason=eff_reason,
                            evidence_type="official_pdf",
                            source_url=pdf_res.source_url,
                            page_title=pdf_res.title,
                            pdf_page_number=page.page_number,
                            retrieved_at=pdf_res.retrieved_at,
                            entry_classification=line_cls,
                            linked_degree=line_deg or (line_parent_deg if line_cls != "refundable_or_other_charge" else None),
                            table_section_heading=page_heading_ctx,
                            parent_program_heading=line_parent_program if line_cls != "refundable_or_other_charge" else None,
                        )
                    )

    return courses, fees


def crawl_official_website(
    *,
    college_id: int,
    college_name: str,
    city_name: str,
    state_name: str,
    official_website_url: str,
    fetcher: PoliteHttpFetcher,
    max_pages: int = 12,
    max_pdfs: int = 5,
) -> OfficialSiteCrawlResult:
    """Verify an official college domain and perform a bounded priority crawl of HTML & PDF pages."""
    verification, home_html, home_ts = verify_official_website(
        college_id=college_id,
        college_name=college_name,
        city_name=city_name,
        state_name=state_name,
        official_website_url=official_website_url,
        fetcher=fetcher,
    )

    if verification.status != "verified" or not verification.final_url or home_html is None or home_ts is None:
        status_map: dict[OfficialVerifyStatus, OfficialCrawlStatus] = {
            "needs_review": "needs_review",
            "inaccessible": "inaccessible",
            "blocked": "blocked",
        }
        return OfficialSiteCrawlResult(
            college_id=college_id,
            status=status_map.get(verification.status, "needs_review"),
            verification=verification,
            manual_review_notes=(verification.reason,),
            coverage=CrawlCoverageMetadata(
                hit_page_limit=False,
                hit_pdf_limit=False,
                eligible_pages_discovered=0,
                eligible_pages_visited=0,
                relevant_pages_remaining=0,
                department_pages_visited=0,
                programme_pages_visited=0,
                inaccessible_relevant_pages=1 if verification.status in ("inaccessible", "blocked") else 0,
                crawl_completion_reason=f"verification_{verification.status}",
            ),
            error_message=verification.reason,
        )

    verified_base = normalize_crawl_url(verification.final_url)
    base_dom = _base_domain(verified_base)
    verified_host = urlparse(verified_base).netloc.lower().removeprefix("www.")

    visited_html: set[str] = {_visit_key(verified_base)}
    discovered_html: set[str] = {_visit_key(verified_base)}
    queued_html: dict[str, tuple[int, str]] = {}
    pdf_candidates: dict[str, int] = {}
    image_fee_posters: set[str] = set()

    all_courses: list[OfficialCourseRecord] = []
    all_fees: list[OfficialFeeRecord] = []
    all_pdfs: list[OfficialPdfRecord] = []
    review_notes: list[str] = []
    crawled_urls: list[str] = [verified_base]
    partial_errors: list[str] = []
    inaccessible_relevant_pages = 0

    def _is_allowed_college_host(candidate_url: str) -> bool:
        host = urlparse(candidate_url).netloc.lower().removeprefix("www.")
        if host == verified_host:
            return True
        return _base_domain(candidate_url) == base_dom and any(
            host.startswith(prefix) for prefix in ("academics.", "academic.", "admissions.", "admission.")
        )

    def _collect_links(html: str, current_url: str) -> None:
        soup = BeautifulSoup(html, "lxml")
        for a in soup.find_all("a", href=True):
            raw_href = a["href"].strip()
            if not raw_href or raw_href.startswith(("#", "mailto:", "tel:", "javascript:")):
                continue
            full_url = normalize_crawl_url(urljoin(current_url, raw_href))
            parsed = urlparse(full_url)
            if parsed.scheme not in ("http", "https"):
                continue
            if not _is_allowed_college_host(full_url):
                continue

            low_path = parsed.path.lower()
            link_text = a.get_text(" ", strip=True)
            low_combo = f"{link_text} {low_path}".lower()

            if low_path.endswith(".pdf"):
                score = _score_priority_link(link_text, full_url)
                if score > 0 or (
                    score == 0
                    and any(k in low_combo for k in ("fee", "prospectus", "brochure", "programme", "course", "admission"))
                ):
                    pdf_candidates[full_url] = max(pdf_candidates.get(full_url, 0), max(score, 10))
                continue

            if low_path.endswith(_IMAGE_EXTENSIONS):
                if any(k in low_combo for k in ("fee", "prospectus", "brochure", "admission")):
                    image_fee_posters.add(full_url)
                continue

            if low_path.endswith(_SKIP_EXTENSIONS):
                continue

            vkey = _visit_key(full_url)
            if vkey in visited_html:
                continue
            score = _score_priority_link(link_text, full_url)
            if score > 0:
                discovered_html.add(vkey)
                prev_score = queued_html[vkey][0] if vkey in queued_html else -1
                if score > prev_score:
                    queued_html[vkey] = (score, full_url)

    # Process homepage first
    home_courses, home_fees = _extract_courses_from_html(
        home_html, college_id=college_id, source_url=verified_base, retrieved_at=home_ts
    )
    all_courses.extend(home_courses)
    all_fees.extend(home_fees)
    _collect_links(home_html, verified_base)

    # Crawl highest-priority HTML pages up to `max_pages`
    pages_crawled = 1
    while queued_html and pages_crawled < max_pages:
        next_key, (_score, next_url) = max(queued_html.items(), key=lambda kv: kv[1][0])
        del queued_html[next_key]
        if next_key in visited_html:
            continue
        visited_html.add(next_key)

        page_res = fetcher.fetch(next_url, college_id=college_id, use_cache=True, check_robots=True)
        if not page_res.ok:
            inaccessible_relevant_pages += 1
            partial_errors.append(f"{next_url} -> {page_res.category}")
            continue

        pages_crawled += 1
        norm_final = normalize_crawl_url(page_res.final_url)
        visited_html.add(_visit_key(norm_final))
        crawled_urls.append(norm_final)
        c_items, f_items = _extract_courses_from_html(
            page_res.html,
            college_id=college_id,
            source_url=norm_final,
            retrieved_at=page_res.retrieved_at,
        )
        all_courses.extend(c_items)
        all_fees.extend(f_items)
        _collect_links(page_res.html, norm_final)

    # Download & extract top priority PDFs up to `max_pdfs`
    top_pdfs = [u for u, _ in sorted(pdf_candidates.items(), key=lambda kv: kv[1], reverse=True)][:max_pdfs]
    for pdf_url in top_pdfs:
        bin_res = fetcher.fetch_bytes(pdf_url, college_id=college_id, extension=".pdf", use_cache=True, check_robots=True)
        if not bin_res.ok:
            partial_errors.append(f"{pdf_url} -> {bin_res.category}")
            all_pdfs.append(
                OfficialPdfRecord(
                    college_id=college_id,
                    pdf_url=pdf_url,
                    pdf_title=None,
                    page_count=0,
                    extraction_status=f"fetch_{bin_res.category}",
                    is_scanned_ocr_required=False,
                    error_message=bin_res.error_message,
                    retrieved_at=bin_res.retrieved_at,
                    sample_text="",
                )
            )
            continue

        pdf_ext = extract_pdf_bytes(
            bin_res.content,
            source_url=bin_res.final_url,
            retrieved_at=bin_res.retrieved_at,
            enable_ocr=True,
        )
        sample_txt = (pdf_ext.pages[0].text[:300] if pdf_ext.pages else "").replace("\n", " ").strip()
        all_pdfs.append(
            OfficialPdfRecord(
                college_id=college_id,
                pdf_url=bin_res.final_url,
                pdf_title=pdf_ext.title,
                page_count=pdf_ext.page_count,
                extraction_status=pdf_ext.status,
                is_scanned_ocr_required=pdf_ext.is_scanned_ocr_required,
                error_message=pdf_ext.error_message,
                retrieved_at=bin_res.retrieved_at,
                sample_text=sample_txt,
            )
        )
        if pdf_ext.is_scanned_ocr_required:
            review_notes.append(f"OCR required ({pdf_ext.ocr_status}) for scanned PDF: {bin_res.final_url}")
        elif pdf_ext.ocr_status == "ocr_completed":
            review_notes.append(f"Scanned PDF recovered via OCR (verify fees manually): {bin_res.final_url}")
        if pdf_ext.status in ("invalid_or_corrupt_pdf", "encrypted_pdf"):
            review_notes.append(f"PDF extraction incomplete ({pdf_ext.status}): {bin_res.final_url}")

        if pdf_ext.pages:
            p_courses, p_fees = _extract_courses_and_fees_from_pdf(pdf_ext, college_id=college_id)
            all_courses.extend(p_courses)
            all_fees.extend(p_fees)

    for img_url in sorted(image_fee_posters):
        review_notes.append(f"Image fee/prospectus poster detected (OCR/visual review needed): {img_url}")

    if not all_fees:
        review_notes.append("No structured fee entries could be extracted from crawled HTML/PDFs; manual check advised.")
    elif any(f.needs_manual_review for f in all_fees):
        unclear_cnt = sum(1 for f in all_fees if f.needs_manual_review)
        review_notes.append(f"{unclear_cnt} fee record(s) lacked explicit billing period and were flagged for manual review.")

    hit_page_limit = (pages_crawled >= max_pages) and bool(queued_html)
    hit_pdf_limit = len(pdf_candidates) > max_pdfs
    relevant_pages_remaining = len(queued_html) + inaccessible_relevant_pages
    department_pages_visited = sum(
        1 for u in crawled_urls if any(k in u.lower() for k in ("department", "/dept"))
    )
    programme_pages_visited = sum(
        1 for u in crawled_urls if any(k in u.lower() for k in ("programme", "program", "course", "academics"))
    )

    if hit_page_limit and hit_pdf_limit:
        completion_reason = "hit_page_and_pdf_limits"
    elif hit_page_limit:
        completion_reason = "hit_page_limit"
    elif hit_pdf_limit:
        completion_reason = "hit_pdf_limit"
    elif partial_errors:
        completion_reason = "partial_fetch_errors"
    else:
        completion_reason = "exhausted_eligible_queue"

    coverage_meta = CrawlCoverageMetadata(
        hit_page_limit=hit_page_limit,
        hit_pdf_limit=hit_pdf_limit,
        eligible_pages_discovered=len(discovered_html),
        eligible_pages_visited=pages_crawled,
        relevant_pages_remaining=relevant_pages_remaining,
        department_pages_visited=department_pages_visited,
        programme_pages_visited=programme_pages_visited,
        inaccessible_relevant_pages=inaccessible_relevant_pages,
        crawl_completion_reason=completion_reason,
    )

    overall_status: OfficialCrawlStatus = "crawl_partial" if (partial_errors or any(p.is_scanned_ocr_required for p in all_pdfs)) else "crawl_ok"
    return OfficialSiteCrawlResult(
        college_id=college_id,
        status=overall_status,
        verification=verification,
        pages_crawled=pages_crawled,
        pdfs_processed=len(all_pdfs),
        courses=tuple(all_courses),
        fees=tuple(all_fees),
        pdf_records=tuple(all_pdfs),
        manual_review_notes=tuple(dict.fromkeys(review_notes)),
        crawled_urls=tuple(crawled_urls),
        coverage=coverage_meta,
        error_message="; ".join(partial_errors) if partial_errors else None,
    )
