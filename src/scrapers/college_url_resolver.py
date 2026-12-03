"""Discover and verify CollegeDunia college URLs against CSV name and location."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup
from rapidfuzz import fuzz

from src.utils.browser import PoliteHttpFetcher
from src.utils.logger import get_logger

logger = get_logger(__name__)

ResolutionStatus = Literal["verified", "needs_review", "failed"]

COLLEGEDUNIA_ORIGIN = "https://collegedunia.com"

_CITY_ALIASES: dict[str, tuple[str, ...]] = {
    "bangalore": ("bangalore", "bengaluru"),
    "bengaluru": ("bengaluru", "bangalore"),
    "new delhi": ("new-delhi", "delhi"),
    "delhi": ("delhi", "new-delhi"),
    "delhi ncr": ("delhi-ncr", "new-delhi", "delhi"),
    "mumbai": ("mumbai", "navi-mumbai"),
    "ernakulam": ("ernakulam", "kochi"),
    "kochi": ("kochi", "ernakulam"),
    "kolkata": ("kolkata", "calcutta"),
    "chennai": ("chennai", "madras"),
    "pune": ("pune",),
    "hyderabad": ("hyderabad",),
    "thanjavur": ("thanjavur",),
    "nagpur": ("nagpur",),
}

_CITY_TEXT_ALIASES: dict[str, tuple[str, ...]] = {
    "bangalore": ("bangalore", "bengaluru"),
    "bengaluru": ("bengaluru", "bangalore"),
    "new delhi": ("new delhi", "delhi"),
    "ernakulam": ("ernakulam", "kochi", "cochin"),
    "kochi": ("kochi", "ernakulam"),
    "chennai": ("chennai", "madras"),
    "kolkata": ("kolkata", "calcutta"),
}

_PROFILE_URL_RE = re.compile(r"^https?://(?:www\.)?collegedunia\.com/(college|university)/([^/?#]+)")


@dataclass(frozen=True)
class CandidateIdentityCheck:
    """Detailed verification metrics for a single candidate CollegeDunia page."""

    candidate_url: str
    page_college_name: str
    name_similarity: float
    location_matched: bool
    matched_location_terms: tuple[str, ...]
    retrieved_at: str
    status_code: int | None
    from_cache: bool


@dataclass(frozen=True)
class CollegeResolutionResult:
    """Result of resolving and verifying a college's CollegeDunia URL."""

    college_id: int
    status: ResolutionStatus
    resolved_url: str | None
    identity_score: float | None
    reason: str
    candidate_urls_checked: tuple[str, ...] = field(default_factory=tuple)
    verification: CandidateIdentityCheck | None = None
    error_category: str | None = None


def _slugify_place(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s-]", " ", text.lower())
    return re.sub(r"[\s-]+", "-", cleaned).strip("-")


def _normalize_college_name(name: str) -> tuple[str, str]:
    """Return `(normalized_full, normalized_without_brackets)` for robust fuzzy comparison."""
    no_brackets = re.sub(r"\[[^\]]+\]", " ", name)
    norm_full = re.sub(r"[^a-z0-9\s]", " ", name.lower())
    norm_full = re.sub(r"\s+", " ", norm_full).strip()
    norm_plain = re.sub(r"[^a-z0-9\s]", " ", no_brackets.lower())
    norm_plain = re.sub(r"\s+", " ", norm_plain).strip()
    return norm_full, norm_plain


def _extract_shortcode(name: str) -> str | None:
    m = re.search(r"\[([A-Za-z0-9.\-&\s]{2,15})\]", name)
    return m.group(1).strip().lower() if m else None


def _name_similarity(csv_name: str, page_name: str) -> float:
    csv_full, csv_plain = _normalize_college_name(csv_name)
    page_full, page_plain = _normalize_college_name(page_name)
    if not csv_plain or not page_plain:
        return 0.0

    scores = [
        fuzz.token_sort_ratio(csv_plain, page_plain),
        fuzz.token_set_ratio(csv_plain, page_plain),
        fuzz.token_set_ratio(csv_full, page_full),
    ]
    # Penalize pure subset hits when the page name is much shorter/longer unless ratio is high
    weighted = (0.45 * scores[0]) + (0.35 * scores[1]) + (0.20 * scores[2])

    csv_short = _extract_shortcode(csv_name)
    if csv_short and csv_short in page_full.split():
        weighted = min(100.0, weighted + 8.0)

    return round(float(weighted), 2)


def _extract_page_identity(html: str) -> tuple[str, str]:
    """Extract the primary college name and location/context text from a CollegeDunia HTML page."""
    soup = BeautifulSoup(html, "lxml")

    ld_names: list[str] = []
    breadcrumb_parts: list[str] = []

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
                if item.get("name"):
                    ld_names.append(str(item["name"]))
            bc = item.get("breadcrumb")
            if isinstance(bc, dict):
                for elem in bc.get("itemListElement", []):
                    if isinstance(elem, dict) and elem.get("name"):
                        breadcrumb_parts.append(str(elem["name"]))

    h1 = soup.find("h1")
    h1_text = h1.get_text(" ", strip=True) if h1 else ""
    title_text = soup.title.get_text(" ", strip=True) if soup.title else ""

    # Prefer CollegeOrUniversity JSON-LD name, then cleaned H1 / title prefix
    primary_name = ld_names[0] if ld_names else (h1_text or title_text)
    # Strip trailing ", City" or ": Courses, Fees..." suffixes
    primary_name = re.split(r"\s*[:|]\s*", primary_name)[0].strip()

    location_context = " | ".join(
        part for part in [ld_names[0] if ld_names else "", h1_text, title_text, " ".join(breadcrumb_parts)] if part
    )
    return primary_name, location_context


def _verify_location(city_name: str, state_name: str, context_text: str, candidate_url: str) -> tuple[bool, tuple[str, ...]]:
    haystack = f"{context_text} {candidate_url}".lower()
    city_key = city_name.strip().lower()
    city_terms = _CITY_TEXT_ALIASES.get(city_key, (city_key,))
    state_term = state_name.strip().lower()

    matched: list[str] = []
    for term in city_terms:
        if term and re.search(rf"\b{re.escape(term)}\b", haystack):
            matched.append(term)
    if state_term and re.search(rf"\b{re.escape(state_term)}\b", haystack):
        matched.append(state_term)

    return bool(matched), tuple(dict.fromkeys(matched))


def _directory_urls_for_college(city_name: str, state_name: str, max_pages_per_listing: int = 2) -> list[str]:
    """Generate allowed public CollegeDunia city/state directory URLs for candidate discovery."""
    urls: list[str] = []
    city_key = city_name.strip().lower()
    city_slugs = _CITY_ALIASES.get(city_key, (_slugify_place(city_name),))
    state_slug = _slugify_place(state_name)

    for slug in city_slugs:
        if slug:
            base = f"{COLLEGEDUNIA_ORIGIN}/{slug}-colleges"
            urls.append(base)
            for page_no in range(2, max_pages_per_listing + 1):
                urls.append(f"{base}?page={page_no}")

    if state_slug:
        urls.append(f"{COLLEGEDUNIA_ORIGIN}/{state_slug}-colleges")

    return list(dict.fromkeys(urls))


def _extract_profile_candidates(html: str, college_name: str) -> list[tuple[float, str, str]]:
    """Extract and rank `(pre_score, anchor_text, canonical_profile_url)` from a directory HTML page."""
    soup = BeautifulSoup(html, "lxml")
    seen_urls: dict[str, str] = {}

    for a in soup.find_all("a", href=True):
        full_href = urljoin(COLLEGEDUNIA_ORIGIN, a["href"].strip())
        match = _PROFILE_URL_RE.match(full_href)
        if not match:
            continue
        canonical_url = f"{COLLEGEDUNIA_ORIGIN}/{match.group(1)}/{match.group(2)}"
        text = a.get_text(" ", strip=True)
        # Keep the longest descriptive anchor text per profile URL
        if canonical_url not in seen_urls or len(text) > len(seen_urls[canonical_url]):
            seen_urls[canonical_url] = text

    ranked: list[tuple[float, str, str]] = []
    for url, text in seen_urls.items():
        slug_words = url.rsplit("/", 1)[-1].replace("-", " ")
        # Strip leading numeric prefix from slug text purely when scoring an already-discovered link
        slug_name = re.sub(r"^\d+\s+", "", slug_words)
        score = max(
            _name_similarity(college_name, text) if text else 0.0,
            _name_similarity(college_name, slug_name),
        )
        ranked.append((score, text, url))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked


def resolve_college_url(
    *,
    college_id: int,
    college_name: str,
    city_name: str,
    state_name: str,
    fetcher: PoliteHttpFetcher,
    known_candidate_urls: list[str] | None = None,
    max_candidates_to_verify: int = 3,
    min_verify_score: float = 78.0,
) -> CollegeResolutionResult:
    """Resolve and verify a CollegeDunia URL without guessing URLs from `college_id`.

    Discovery uses explicit candidate URLs (if previously saved) or public CollegeDunia
    city/state directory pages, then fetches each candidate page to verify college
    name and location against the CSV. Uncertain matches return `needs_review`.
    """
    candidates_to_check: list[str] = []
    if known_candidate_urls:
        for url in known_candidate_urls:
            if url and url not in candidates_to_check:
                candidates_to_check.append(url.rstrip("/"))

    failed_categories: list[str] = []
    any_directory_succeeded = False

    if not candidates_to_check:
        dir_urls = _directory_urls_for_college(city_name=city_name, state_name=state_name)
        seen_candidates: dict[str, float] = {}

        for dir_url in dir_urls:
            res = fetcher.fetch(dir_url, college_id=None, use_cache=True, check_robots=True)
            if not res.ok:
                if res.category not in ("not_found_404", "robots_disallowed"):
                    failed_categories.append(f"{dir_url}: {res.category}")
                continue
            any_directory_succeeded = True

            ranked = _extract_profile_candidates(res.html, college_name=college_name)
            for score, _text, prof_url in ranked:
                if score >= 55.0:
                    seen_candidates[prof_url] = max(seen_candidates.get(prof_url, 0.0), score)

            # Stop paging early if a very strong candidate already surfaced
            if any(sc >= 88.0 for sc in seen_candidates.values()):
                break

        candidates_to_check = [
            url for url, _ in sorted(seen_candidates.items(), key=lambda kv: kv[1], reverse=True)
        ][:max_candidates_to_verify]

    if not candidates_to_check:
        if failed_categories and not any_directory_succeeded:
            return CollegeResolutionResult(
                college_id=college_id,
                status="failed",
                resolved_url=None,
                identity_score=None,
                reason=f"Directory lookup failed due to request errors: {'; '.join(failed_categories[:2])}",
                error_category="directory_fetch_failed",
            )
        return CollegeResolutionResult(
            college_id=college_id,
            status="needs_review",
            resolved_url=None,
            identity_score=None,
            reason=(
                f"No matching college link found in public city/state directories for "
                f"{college_name!r} ({city_name}, {state_name}); queued for manual review."
            ),
        )

    best_check: CandidateIdentityCheck | None = None
    checked_urls: list[str] = []
    fetch_errors: list[str] = []

    for candidate_url in candidates_to_check[:max_candidates_to_verify]:
        checked_urls.append(candidate_url)
        page_res = fetcher.fetch(candidate_url, college_id=college_id, use_cache=True, check_robots=True)
        if not page_res.ok:
            fetch_errors.append(f"{candidate_url} -> {page_res.category} ({page_res.status_code})")
            continue

        page_name, location_context = _extract_page_identity(page_res.html)
        sim = _name_similarity(college_name, page_name)
        loc_ok, matched_locs = _verify_location(city_name, state_name, location_context, page_res.final_url)

        check = CandidateIdentityCheck(
            candidate_url=page_res.final_url.rstrip("/"),
            page_college_name=page_name,
            name_similarity=sim,
            location_matched=loc_ok,
            matched_location_terms=matched_locs,
            retrieved_at=page_res.retrieved_at,
            status_code=page_res.status_code,
            from_cache=page_res.from_cache,
        )

        if best_check is None or check.name_similarity > best_check.name_similarity:
            best_check = check

        if sim >= min_verify_score and loc_ok:
            return CollegeResolutionResult(
                college_id=college_id,
                status="verified",
                resolved_url=check.candidate_url,
                identity_score=sim,
                reason=(
                    f"Verified college identity ({sim:.1f}% match to {page_name!r}; "
                    f"matched location: {', '.join(matched_locs)})."
                ),
                candidate_urls_checked=tuple(checked_urls),
                verification=check,
            )

    if best_check is None and fetch_errors:
        return CollegeResolutionResult(
            college_id=college_id,
            status="failed",
            resolved_url=None,
            identity_score=None,
            reason=f"Candidate page fetch failed: {'; '.join(fetch_errors)}",
            candidate_urls_checked=tuple(checked_urls),
            error_category="candidate_fetch_failed",
        )

    score_msg = f"{best_check.name_similarity:.1f}%" if best_check else "N/A"
    loc_msg = f"location_matched={best_check.location_matched}" if best_check else "no candidate page parsed"
    page_msg = f"page_name={best_check.page_college_name!r}" if best_check else ""
    return CollegeResolutionResult(
        college_id=college_id,
        status="needs_review",
        resolved_url=None,
        identity_score=best_check.name_similarity if best_check else None,
        reason=(
            f"Uncertain identity for {college_name!r} ({city_name}, {state_name}): "
            f"best_score={score_msg}, {loc_msg}, {page_msg}. Skipped scraping."
        ),
        candidate_urls_checked=tuple(checked_urls),
        verification=best_check,
    )
