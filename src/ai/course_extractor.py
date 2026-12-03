"""Chunked, evidence-grounded LLM course & fee extraction from cached HTML/PDF artifacts."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from bs4 import BeautifulSoup
from pydantic import BaseModel, ConfigDict, Field
from rapidfuzz import fuzz

from src.ai.llm_provider import LLMBudgetExceededError, LLMProvider
from src.scrapers.official_site import _score_priority_link, analyze_programme_label
from src.scrapers.pdf_extractor import extract_pdf_bytes
from src.utils.logger import get_logger

logger = get_logger(__name__)

PROMPT_VERSION = "course_extractor_v1"

EXTRACTOR_SYSTEM_PROMPT = """You are a strict academic catalog auditor extracting structured college course and fee data.
Rules you MUST follow:
1. Extract ONLY courses, degrees, specializations, modes, durations, departments, and fees explicitly supported by the provided source text.
2. NEVER invent, guess, or fill in missing fields. If duration, study mode, specialization, academic year, admission availability, or fees are not clearly stated in the text, output null (or "Unknown" for enum fields).
3. NEVER infer that an unspecified fee is annual; set billing_period="unknown" and needs_manual_review=true when the billing period is unclear.
4. IGNORE personal names with degree-like initials (e.g., "Naveed M.A.", "Dr. R. K. B.A."), staff rosters, news articles, event dates, or unrelated page numbers.
5. For EVERY extracted course, include an exact verbatim `evidence_snippet` copied from the provided source text.
6. NEVER blindly split combined multi-subject labels (e.g., "BA History, Economics, Tamil and English"); split only when individual courses have direct evidence in the text, and retain the original grouped phrasing in `evidence_snippet`."""


class YearWiseFeeEntry(BaseModel):
    """Structured fee record extracted by the LLM with explicit period and review flags."""

    model_config = ConfigDict(str_strip_whitespace=True)

    year_or_period_label: str | None = None
    amount_inr: float | None = Field(default=None, ge=0)
    currency: str | None = None
    billing_period: Literal["annual", "semester", "one_time", "total", "unknown"] = "unknown"
    fee_category: Literal["tuition", "other_charges", "total_or_combined", "unknown"] = "unknown"
    academic_year: str | None = None
    needs_manual_review: bool = False
    review_reason: str | None = None


class ExtractedCourseEntry(BaseModel):
    """Single course extracted from a chunk, carrying mandatory source evidence."""

    model_config = ConfigDict(str_strip_whitespace=True)

    course_name: str = Field(min_length=1)
    degree_name: str | None = None
    specialization: str | None = None
    degree_level: Literal["UG", "PG", "Doctorate", "Diploma", "Certificate", "Unknown"] = "Unknown"
    study_mode: Literal["Full Time", "Part Time", "Online", "Both", "Unknown"] = "Unknown"
    duration_years: float | None = Field(default=None, ge=0, le=10)
    academic_year: str | None = None
    department: str | None = None
    admission_availability: str | None = None
    year_wise_fees: list[YearWiseFeeEntry] = Field(default_factory=list)
    evidence_snippet: str = Field(min_length=1)
    confidence: Literal["high", "medium", "low"] = "medium"
    needs_manual_review: bool = False
    review_reason: str | None = None

    # Populated deterministically from the source chunk metadata (not trusted from LLM)
    source_url: str = ""
    page_title: str | None = None
    pdf_page_number: int | None = None
    retrieved_at: str = ""
    normalized_course_name: str | None = None
    extraction_status: Literal["extracted", "grounded", "needs_review", "failed"] = "grounded"
    model_name: str | None = None
    prompt_version: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float | None = None


class ChunkExtractionOutput(BaseModel):
    """JSON wrapper schema requested from the LLM for one evidence chunk."""

    courses: list[ExtractedCourseEntry] = Field(default_factory=list)


@dataclass(frozen=True)
class EvidenceChunk:
    """Bounded, relevant text section prepared from a cached HTML page or PDF page."""

    college_id: int
    source_type: Literal["html_page", "official_pdf"]
    source_url: str
    page_title: str | None
    pdf_page_number: int | None
    retrieved_at: str
    text: str


def _clean_html_for_llm(html: str) -> tuple[str | None, str]:
    soup = BeautifulSoup(html, "lxml")
    title = soup.title.get_text(" ", strip=True) if soup.title else None
    for tag in soup.find_all(["nav", "footer", "script", "style", "noscript", "svg"]):
        tag.decompose()
    main = soup.find("main") or soup.body or soup
    text = re.sub(r"[ \t]+", " ", main.get_text("\n", strip=True))
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return title, text


def _chunk_text(text: str, *, max_chars: int = 5500, overlap: int = 200) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            newline_pos = text.rfind("\n", start + max_chars // 2, end)
            if newline_pos > start:
                end = newline_pos
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


_EXCLUDED_CHUNK_URL_TOKENS = (
    "amar-chitra",
    "/events/",
    "hr_department",
    "collegedunia.com",
    "static.tn-mbamca.com",
    "provisional-allotment",
    "allotment-list",
    "merit-list",
    "rank-list",
    "stakeholder",
    "feedback",
    "analysis&atr",
    "ceremony",
    "date_sheet",
    "date-sheet",
    "surety_bond",
    "surety-bond",
    "refund-policy",
    "refund_policy",
    "image-captcha-refresh",
)


def _is_relevant_chunk(text: str, url: str) -> bool:
    url_low = url.lower()
    if any(skip in url_low for skip in _EXCLUDED_CHUNK_URL_TOKENS):
        return False
    head_low = text[:800].lower()
    if any(
        noise in head_low
        for noise in (
            "provisional allotment list",
            "surety bond",
            "date-sheet",
            "date sheet",
            "stakeholder feedback",
        )
    ):
        return False
    low = f"{url} {text[:2000]}".lower()
    return any(
        kw in low
        for kw in (
            "b.tech",
            "b.sc",
            "b.com",
            "m.tech",
            "m.sc",
            "mba",
            "mca",
            "ph.d",
            "phd",
            "programme",
            "program",
            "course",
            "tuition",
            "fee",
            "semester",
            "admission",
            "department",
        )
    )


def _score_chunk_asset(source_url: str, suffix: str) -> int:
    """Rank cached official assets so fee structures and course catalogues beat extraneous PDFs."""
    url_low = source_url.lower()
    if any(skip in url_low for skip in _EXCLUDED_CHUNK_URL_TOKENS):
        return -1000
    prio = _score_priority_link("", source_url)
    if prio < 0:
        return -1000
    if suffix.lower() == ".pdf" and any(k in url_low for k in ("fee", "tuition", "prospectus", "programme", "program", "course")):
        prio += 25
    elif suffix.lower() != ".pdf" and any(k in url_low for k in ("programme", "program", "course", "fee", "department", "academics")):
        prio += 15
    return prio


def chunk_official_evidence(
    *,
    college_id: int,
    pages_cache_dir: Path,
    allowed_urls: set[str] | None = None,
    max_chunks: int = 6,
    max_chars_per_chunk: int = 5500,
) -> list[EvidenceChunk]:
    """Load cached official HTML/PDF files for a college into relevant, prioritized, bounded chunks."""
    college_dir = pages_cache_dir / str(college_id)
    if not college_dir.is_dir():
        return []

    seen_normalized_urls: set[str] = set()
    candidates: list[tuple[int, str, str, Path, str]] = []

    for meta_path in sorted(college_dir.glob("*.meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if meta.get("status_code") != 200:
            continue

        source_url = str(meta.get("final_url") or meta.get("requested_url") or "")
        if not source_url or "collegedunia.com" in source_url.lower():
            continue
        if allowed_urls is not None and source_url not in allowed_urls and meta.get("requested_url") not in allowed_urls:
            continue
        # Deduplicate legacy double-slash URLs (e.g. /academics//index.html vs /academics/index.html)
        norm_src = re.sub(r"(?<!:)//+", "/", source_url).rstrip("/")
        if norm_src in seen_normalized_urls:
            continue

        base_name = meta_path.name[:-len(".meta.json")]
        candidate_path = college_dir / (base_name if base_name.endswith(".pdf") else f"{base_name}.html")
        if not candidate_path.exists():
            continue

        asset_score = _score_chunk_asset(source_url, candidate_path.suffix)
        if asset_score < 0:
            continue
        seen_normalized_urls.add(norm_src)
        retrieved_at = str(meta.get("retrieved_at", ""))
        candidates.append((asset_score, norm_src, source_url, candidate_path, retrieved_at))

    # Process highest-priority academic/fee assets first instead of alphabetical cache filenames.
    candidates.sort(key=lambda item: (-item[0], item[1]))

    chunks: list[EvidenceChunk] = []
    for _score, _norm_src, source_url, candidate_path, retrieved_at in candidates:
        if len(chunks) >= max_chunks:
            break

        if candidate_path.suffix.lower() == ".pdf":
            pdf_res = extract_pdf_bytes(
                candidate_path.read_bytes(),
                source_url=source_url,
                retrieved_at=retrieved_at,
                max_pages=15,
            )
            if pdf_res.is_scanned_ocr_required and pdf_res.total_chars < 50:
                continue
            for page in pdf_res.pages:
                if len(chunks) >= max_chunks:
                    break
                table_text = "\n".join(
                    " | ".join(cell for cell in row)
                    for tbl in page.tables
                    for row in tbl
                )
                combined_page_text = f"{page.text}\n{table_text}".strip()
                if not combined_page_text or not _is_relevant_chunk(combined_page_text, source_url):
                    continue
                for piece in _chunk_text(combined_page_text, max_chars=max_chars_per_chunk):
                    chunks.append(
                        EvidenceChunk(
                            college_id=college_id,
                            source_type="official_pdf",
                            source_url=source_url,
                            page_title=pdf_res.title,
                            pdf_page_number=page.page_number,
                            retrieved_at=retrieved_at,
                            text=piece,
                        )
                    )
                    if len(chunks) >= max_chunks:
                        break
        else:
            html = candidate_path.read_text(encoding="utf-8")
            title, clean_text = _clean_html_for_llm(html)
            if not clean_text or not _is_relevant_chunk(clean_text, source_url):
                continue
            for piece in _chunk_text(clean_text, max_chars=max_chars_per_chunk):
                chunks.append(
                    EvidenceChunk(
                        college_id=college_id,
                        source_type="html_page",
                        source_url=source_url,
                        page_title=title,
                        pdf_page_number=None,
                        retrieved_at=retrieved_at,
                        text=piece,
                    )
                )
                if len(chunks) >= max_chunks:
                    break

    return chunks


def _verify_evidence_grounding(course: ExtractedCourseEntry, chunk_text: str) -> ExtractedCourseEntry:
    """Verify the LLM's evidence_snippet actually exists in the chunk; flag if unverified."""
    norm_chunk = re.sub(r"\s+", " ", chunk_text).lower()
    norm_snip = re.sub(r"\s+", " ", course.evidence_snippet).strip().lower()

    grounded = bool(norm_snip) and (
        norm_snip in norm_chunk or fuzz.partial_ratio(norm_snip, norm_chunk) >= 82.0
    )

    # Guard against fee period uncertainty even if LLM forgot to flag
    fixed_fees: list[YearWiseFeeEntry] = []
    any_unclear_fee = False
    for fee in course.year_wise_fees:
        if fee.billing_period == "unknown" and not fee.needs_manual_review:
            any_unclear_fee = True
            fixed_fees.append(
                fee.model_copy(
                    update={
                        "needs_manual_review": True,
                        "review_reason": fee.review_reason or "Fee billing period not specified; flagged for review.",
                    }
                )
            )
        else:
            fixed_fees.append(fee)

    if not grounded:
        return course.model_copy(
            update={
                "year_wise_fees": fixed_fees,
                "confidence": "low",
                "needs_manual_review": True,
                "review_reason": (
                    (course.review_reason + "; " if course.review_reason else "")
                    + "Evidence snippet could not be verified verbatim in source chunk."
                ),
            }
        )

    if any_unclear_fee and not course.needs_manual_review:
        return course.model_copy(
            update={
                "year_wise_fees": fixed_fees,
                "needs_manual_review": True,
                "review_reason": "One or more fee entries have unclear billing period.",
            }
        )

    return course.model_copy(update={"year_wise_fees": fixed_fees})


def extract_courses_from_chunks(
    *,
    chunks: list[EvidenceChunk],
    provider: LLMProvider,
) -> tuple[list[ExtractedCourseEntry], list[str]]:
    """Run structured LLM extraction over bounded evidence chunks with grounding checks."""
    extracted: list[ExtractedCourseEntry] = []
    errors: list[str] = []

    for chunk in chunks:
        user_prompt = (
            f"Source Type: {chunk.source_type}\n"
            f"Source URL: {chunk.source_url}\n"
            f"Page Title: {chunk.page_title or 'N/A'}\n"
            f"PDF Page Number: {chunk.pdf_page_number if chunk.pdf_page_number is not None else 'N/A'}\n"
            f"Retrieved At: {chunk.retrieved_at}\n\n"
            f"--- SOURCE CONTENT ---\n{chunk.text}\n--- END SOURCE CONTENT ---"
        )
        try:
            res = provider.generate_structured(
                system_prompt=EXTRACTOR_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                response_schema=ChunkExtractionOutput,
                prompt_version=PROMPT_VERSION,
            )
        except LLMBudgetExceededError as exc:
            errors.append(f"BUDGET_EXCEEDED: {exc}")
            break

        if not res.ok or res.parsed is None:
            errors.append(f"{chunk.source_url} (p.{chunk.pdf_page_number}): {res.error}")
            continue

        for raw_course in res.parsed.courses:
            norm_info = analyze_programme_label(raw_course.course_name)
            norm_label = (
                norm_info.candidate_labels[0]
                if norm_info.candidate_labels
                else norm_info.original_text
            )
            anchored = raw_course.model_copy(
                update={
                    "source_url": chunk.source_url,
                    "page_title": chunk.page_title,
                    "pdf_page_number": chunk.pdf_page_number,
                    "retrieved_at": chunk.retrieved_at,
                    "normalized_course_name": norm_label,
                    "model_name": res.model_name,
                    "prompt_version": PROMPT_VERSION,
                    "input_tokens": res.usage.input_tokens,
                    "output_tokens": res.usage.output_tokens,
                    "estimated_cost_usd": res.usage.estimated_cost_usd,
                }
            )
            verified = _verify_evidence_grounding(anchored, chunk.text)
            verified = verified.model_copy(
                update={
                    "extraction_status": "needs_review" if verified.needs_manual_review else "grounded",
                }
            )
            extracted.append(verified)

    return extracted, errors
