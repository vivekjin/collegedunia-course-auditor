"""Hybrid RapidFuzz + LLM course matcher across CSV, CollegeDunia, and Official Website sources."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from rapidfuzz import fuzz

from src.ai.llm_provider import LLMBudgetExceededError, LLMProvider
from src.scrapers.official_site import analyze_programme_label
from src.utils.logger import get_logger

logger = get_logger(__name__)

MATCHER_PROMPT_VERSION = "course_matcher_v1"

MatchClassification = Literal[
    "exact_match",
    "equivalent_different_naming",
    "different_specialization",
    "different_degree_level",
    "possible_addition",
    "possible_deletion",
    "conflicting_information",
    "manual_review",
]

MATCHER_SYSTEM_PROMPT = """You are an academic course equivalence auditor comparing two course names for the same college.
Classify each candidate pair strictly using the evidence provided:
- "equivalent_different_naming": Same degree, same level, same specialization/scope, just phrased differently (e.g. "BE CSE" vs "B.Tech Computer Science and Engineering").
- "different_specialization": Same degree and level, but genuinely different specializations (e.g. "B.Sc Physics" vs "B.Sc Chemistry").
- "different_degree_level": Different degree level (e.g. UG B.Sc vs PG M.Sc vs Doctorate Ph.D).
- "conflicting_information": Refers to the same course, but study mode (Full Time vs Part Time), duration, or fee attributes conflict.
- "manual_review": Ambiguous or insufficient detail to decide safely."""


class AmbiguousPairDecision(BaseModel):
    """LLM judgment for one ambiguous deterministic candidate pair."""

    model_config = ConfigDict(str_strip_whitespace=True)

    pair_id: str
    classification: Literal[
        "equivalent_different_naming",
        "different_specialization",
        "different_degree_level",
        "conflicting_information",
        "manual_review",
    ]
    rationale: str = Field(min_length=1)


class BatchMatchDecisions(BaseModel):
    """Batch response schema so multiple borderline pairs fit in a single LLM call."""

    decisions: list[AmbiguousPairDecision] = Field(default_factory=list)


@dataclass(frozen=True)
class CourseMatchResult:
    """Final comparison row linking CSV, CollegeDunia, and Official Website findings."""

    college_id: int
    classification: MatchClassification
    csv_course_id: int | None
    csv_course_name: str | None
    collegedunia_course_name: str | None
    official_course_name: str | None
    study_mode: str | None
    similarity_score: float | None
    used_llm: bool
    reason: str
    evidence_urls: tuple[str, ...] = field(default_factory=tuple)
    normalized_course_name: str | None = None
    match_status: str = "completed"
    evidence_snippet: str | None = None
    pdf_page_number: int | None = None
    model_name: str | None = None
    prompt_version: str = MATCHER_PROMPT_VERSION
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float | None = None


@dataclass(frozen=True)
class CourseMatchReport:
    """Summary and item-level match results for one college."""

    college_id: int
    results: tuple[CourseMatchResult, ...]
    counts_by_classification: dict[str, int]
    llm_disambiguations_used: int
    warnings: tuple[str, ...] = field(default_factory=tuple)
    ambiguous_pairs_count: int = 0


DEFAULT_MATCH_BATCH_SIZE = 15


_DEGREE_SYNONYMS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"(?:\b(?:b\.?\s*tech|bachelor(?:s)?\s+of\s+technology|b\.\s*e\.?|bachelor(?:s)?\s+of\s+engineering)\b|\bBE(?=\s*\())", re.I), "btech", "UG"),
    (re.compile(r"\b(?:b\.?\s*sc|bachelor(?:s)?\s+of\s+science)\b", re.I), "bsc", "UG"),
    (re.compile(r"\b(?:b\.?\s*voc|bachelor(?:s)?\s+of\s+vocation(?:al\s+studies)?)\b", re.I), "bvoc", "UG"),
    (re.compile(r"\b(?:b\.?\s*com|bachelor(?:s)?\s+of\s+commerce)\b", re.I), "bcom", "UG"),
    (re.compile(r"\b(?:b\.?\s*b\.?\s*a|bachelor(?:s)?\s+of\s+business\s+administration)\b", re.I), "bba", "UG"),
    (re.compile(r"\b(?:b\.?\s*c\.?\s*a|bachelor(?:s)?\s+of\s+computer\s+applications?)\b", re.I), "bca", "UG"),
    (re.compile(r"\b(?:b\.?\s*des|bachelor(?:s)?\s+of\s+design)\b", re.I), "bdes", "UG"),
    (re.compile(r"\b(?:b\.?\s*pharm|bachelor(?:s)?\s+of\s+pharmacy)\b", re.I), "bpharm", "UG"),
    (re.compile(r"\b(?:b\.?\s*l\.?\s*i\.?\s*s|bachelor(?:s)?\s+of\s+library(?:\s+(?:and|&))?\s+information\s+sciences?)\b", re.I), "blis", "UG"),
    (re.compile(r"\b(?:ba\s+llb|bba\s+llb|ll\.?\s*b|bachelor(?:s)?\s+of\s+laws?)\b", re.I), "llb", "UG"),
    (re.compile(r"(?:\bB\.?\s*A\.?\b|(?i:\bbachelor(?:s)?\s+(?:of|in)\s+arts\b))"), "ba", "UG"),
    (re.compile(r"\b(?:m\.?\s*tech|master(?:s)?\s+of\s+technology|m\.?\s*e\.?|(?i:\bmaster(?:s)?\s+of\s+engineering\b))\b", re.I), "mtech", "PG"),
    (re.compile(r"\b(?:m\.?\s*sc|master(?:s)?\s+of\s+science)\b", re.I), "msc", "PG"),
    (re.compile(r"\b(?:m\.?\s*com|master(?:s)?\s+of\s+commerce)\b", re.I), "mcom", "PG"),
    (re.compile(r"\b(?:m\.?\s*b\.?\s*a|master(?:s)?\s+of\s+business\s+administration)\b", re.I), "mba", "PG"),
    (re.compile(r"\b(?:m\.?\s*c\.?\s*a|master(?:s)?\s+of\s+computer\s+applications?)\b", re.I), "mca", "PG"),
    (re.compile(r"\b(?:m\.?\s*des|master(?:s)?\s+of\s+design)\b", re.I), "mdes", "PG"),
    (re.compile(r"\b(?:m\.?\s*l\.?\s*i\.?\s*s|master(?:s)?\s+of\s+library(?:\s+(?:and|&))?\s+information\s+sciences?)\b", re.I), "mlis", "PG"),
    (re.compile(r"(?:\bM\.?\s*A\.?\b|(?i:\bmaster(?:s)?\s+(?:of|in)\s+arts\b))"), "ma", "PG"),
    (re.compile(r"\b(?:ph\.?\s*d|doctor\s+of\s+philosophy)\b", re.I), "phd", "Doctorate"),
    (re.compile(r"\b(?:m\.?\s*phil|master(?:s)?\s+of\s+philosophy)\b", re.I), "mphil", "Doctorate"),
    (re.compile(r"\bdiploma\b", re.I), "diploma", "Diploma"),
    (re.compile(r"\bcertificate\b", re.I), "certificate", "Certificate"),
)

_SPEC_ABBREVS: dict[str, str] = {
    "cse": "computer science engineering",
    "cs": "computer science",
    "it": "information technology",
    "ece": "electronics communication engineering",
    "eee": "electrical electronics engineering",
    "ai": "artificial intelligence",
    "ml": "machine learning",
    "ds": "data science",
    "ca": "computer applications",
}


def normalize_course_signature(name: str, explicit_level: str | None = None) -> tuple[str, str | None, str | None, str]:
    """Return `(canonical_string, degree_token, level_token, spec_tokens_str)`."""
    raw = re.sub(r"\s+", " ", name).strip()
    degree_tok: str | None = None
    level_tok: str | None = explicit_level if explicit_level and explicit_level != "Unknown" else None

    for pat, deg_code, lvl_code in _DEGREE_SYNONYMS:
        if pat.search(raw):
            degree_tok = deg_code
            level_tok = level_tok or lvl_code
            break

    # Remove redundant [B.Com] / (Full Time) / administrative funding tags ((AIDED), (S.F), (AIDED & S.F))
    cleaned = re.sub(r"\[[^\]]+\]", " ", raw)
    cleaned = re.sub(
        r"\(\s*(?:aided(?:\s*(?:&|and|/)\s*s\.?\s*f\.?)?|s\.?\s*f\.?|sf|self[\s\-]?financ(?:ed|ing)|un[\-\s]?aided)\s*\)",
        " ",
        cleaned,
        flags=re.I,
    )
    cleaned = re.sub(r"\b(?:full[\s\-]?time|part[\s\-]?time|lateral|interdisciplinary\s+(?:b\.?\s*tech|m\.?\s*tech)\s+program(?:me)?)\b", " ", cleaned, flags=re.I)
    for pat, deg_code, _ in _DEGREE_SYNONYMS:
        cleaned = pat.sub(f" {deg_code} ", cleaned)

    cleaned = re.sub(r"\bcom\.?\s+application(?:s)?\b", " computer applications ", cleaned, flags=re.I)
    cleaned = re.sub(r"\bcomp\.?\s+app(?:lications?)?\b", " computer applications ", cleaned, flags=re.I)
    cleaned = cleaned.replace("&", " and ")
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned.lower())
    tokens = [_SPEC_ABBREVS.get(t, t) for t in cleaned.split() if t not in {"in", "of", "the", "with", "by"}]
    # Deduplicate adjacent/repeated degree tokens and strip degree title word when standing alone (e.g. 'Design (MDes)')
    if degree_tok in ("bdes", "mdes") and [t for t in tokens if t != degree_tok] == ["design"]:
        tokens = [degree_tok]
    elif degree_tok in ("btech", "mtech") and [t for t in tokens if t != degree_tok] == ["technology"]:
        tokens = [degree_tok]
    elif degree_tok in ("ba", "ma") and [t for t in tokens if t != degree_tok] == ["arts"]:
        tokens = [degree_tok]
    elif degree_tok in ("bsc", "msc") and [t for t in tokens if t != degree_tok] == ["science"]:
        tokens = [degree_tok]

    dedup_tokens: list[str] = []
    seen_deg = False
    for tok in tokens:
        if tok == degree_tok:
            if seen_deg:
                continue
            seen_deg = True
        dedup_tokens.append(tok)

    canonical = " ".join(dedup_tokens)
    spec_tokens = " ".join(t for t in dedup_tokens if t != degree_tok)
    return canonical, degree_tok, level_tok, spec_tokens


def _modes_conflict(mode_a: str | None, mode_b: str | None) -> bool:
    if not mode_a or not mode_b:
        return False
    a = mode_a.strip().lower()
    b = mode_b.strip().lower()
    if "unknown" in (a, b) or "both" in (a, b):
        return False
    return ("full" in a and "part" in b) or ("part" in a and "full" in b)


_GENERIC_SPEC_TOKENS = frozenset(
    {
        "and",
        "engineering",
        "technology",
        "science",
        "sciences",
        "studies",
        "arts",
        "commerce",
        "management",
        "design",
        "program",
        "programme",
        "programs",
        "programmes",
        "course",
        "courses",
        "honours",
        "hons",
    }
)


def _clean_spec_for_compare(spec_tokens: str) -> str:
    return " ".join(t for t in spec_tokens.split() if t != "and")


def _targets_equivalent(
    sig_a: tuple[str, str | None, str | None, str],
    mode_a: str | None,
    sig_b: tuple[str, str | None, str | None, str],
    mode_b: str | None,
) -> bool:
    """Return True only when two normalized course signatures represent the same programme.

    Never equates broad parent degrees (`not spec`) with specialized programmes (`spec`),
    different degree levels, different degrees, or conflicting study modes.
    """
    if _modes_conflict(mode_a, mode_b):
        return False
    canon_a, deg_a, lvl_a, spec_a = sig_a
    canon_b, deg_b, lvl_b, spec_b = sig_b
    if lvl_a and lvl_b and lvl_a != lvl_b:
        return False
    if deg_a and deg_b and deg_a != deg_b:
        return False
    if bool(spec_a) != bool(spec_b):
        return False
    if not spec_a and not spec_b:
        return bool(deg_a and deg_b and deg_a == deg_b) or (canon_a == canon_b)
    sa = _clean_spec_for_compare(spec_a)
    sb = _clean_spec_for_compare(spec_b)
    if not sa or not sb:
        return False
    if (deg_a and deg_b and deg_a != deg_b) or ((not deg_a or not deg_b) and canon_a != canon_b):
        return False
    return sa == sb or float(fuzz.token_sort_ratio(sa, sb)) >= 92.0


def _has_spec_overlap(spec_a: str, spec_b: str) -> bool:
    """Return True if two specialization token strings share at least one non-generic content word."""
    sa = _clean_spec_for_compare(spec_a)
    sb = _clean_spec_for_compare(spec_b)
    toks_a = {t for t in sa.split() if t not in _GENERIC_SPEC_TOKENS and len(t) > 1}
    toks_b = {t for t in sb.split() if t not in _GENERIC_SPEC_TOKENS and len(t) > 1}
    return bool(toks_a & toks_b)


def _targets_uncertain_equivalent(
    sig_a: tuple[str, str | None, str | None, str],
    mode_a: str | None,
    sig_b: tuple[str, str | None, str | None, str],
    mode_b: str | None,
) -> tuple[bool, float]:
    """Detect borderline cross-source equivalence (same degree/level/mode, overlapping spec < 92%)."""
    if _targets_equivalent(sig_a, mode_a, sig_b, mode_b):
        return False, 100.0
    if _modes_conflict(mode_a, mode_b):
        return False, 0.0
    _ca, deg_a, lvl_a, spec_a = sig_a
    _cb, deg_b, lvl_b, spec_b = sig_b
    if lvl_a and lvl_b and lvl_a != lvl_b:
        return False, 0.0
    if not (deg_a and deg_b and deg_a == deg_b):
        return False, 0.0
    if not (spec_a and spec_b):
        return False, 0.0
    sa = _clean_spec_for_compare(spec_a)
    sb = _clean_spec_for_compare(spec_b)
    toks_a = {t for t in sa.split() if t not in _GENERIC_SPEC_TOKENS and len(t) > 1}
    toks_b = {t for t in sb.split() if t not in _GENERIC_SPEC_TOKENS and len(t) > 1}
    if not (toks_a & toks_b):
        return False, 0.0
    sim = float(fuzz.token_sort_ratio(sa, sb))
    return (sim >= 60.0), sim


def match_college_courses(
    *,
    college_id: int,
    csv_records: list[dict[str, Any]],
    collegedunia_courses: list[dict[str, Any]],
    official_courses: list[dict[str, Any]],
    official_site_reliable: bool = True,
    provider: LLMProvider | None = None,
) -> CourseMatchReport:
    """Compare CSV, CollegeDunia, and Official Website courses using RapidFuzz + LLM tie-breakers.

    Handles Stage 2 `conflicting_record` duplicate groups safely so conflicting CSV IDs
    are flagged as `conflicting_information` instead of false deletions.
    """
    results: list[CourseMatchResult] = []
    warnings: list[str] = []

    # 1. Pre-index Stage 2 conflicting CSV groups so conflicting course_ids are never marked deleted
    conflict_groups: dict[str, list[dict[str, Any]]] = {}
    non_conflict_csv: list[dict[str, Any]] = []
    for rec in csv_records:
        dup_cls = str(rec.get("duplicate_classification", "unique"))
        dup_gid = str(rec.get("duplicate_group_id", ""))
        if dup_cls == "conflicting_record" and dup_gid:
            conflict_groups.setdefault(dup_gid, []).append(rec)
        else:
            non_conflict_csv.append(rec)

    for gid, grp in conflict_groups.items():
        ids_str = ", ".join(str(r.get("course_id")) for r in grp)
        results.append(
            CourseMatchResult(
                college_id=college_id,
                classification="conflicting_information",
                csv_course_id=int(grp[0]["course_id"]) if grp[0].get("course_id") is not None else None,
                csv_course_name=str(grp[0].get("course_name")),
                collegedunia_course_name=None,
                official_course_name=None,
                study_mode=str(grp[0].get("courses_could_be") or "Unknown"),
                similarity_score=None,
                used_llm=False,
                reason=(
                    f"Stage 2 conflicting CSV duplicate group ({gid}) across course_ids [{ids_str}]: "
                    f"{grp[0].get('duplicate_diff_details') or 'conflicting attributes'}. "
                    "Preserved as conflict rather than deletion."
                ),
            )
        )

    # Combine verified official courses and CollegeDunia courses as external reference targets
    external_targets: list[dict[str, Any]] = []
    for oc in official_courses:
        match_label = str(oc.get("normalized_course_name") or oc["course_name"])
        external_targets.append(
            {
                "source": "official",
                "course_name": str(oc["course_name"]),
                "match_name": match_label,
                "study_mode": oc.get("study_mode"),
                "level": oc.get("degree_level"),
                "url": oc.get("source_url"),
                "evidence_snippet": oc.get("evidence_snippet"),
                "pdf_page_number": oc.get("pdf_page_number"),
            }
        )
    for cd in collegedunia_courses:
        external_targets.append(
            {
                "source": "collegedunia",
                "course_name": str(cd["course_name"]),
                "match_name": str(cd.get("match_name") or cd["course_name"]),
                "study_mode": cd.get("study_mode"),
                "level": cd.get("degree_level"),
                "url": cd.get("course_url") or cd.get("source_url"),
                "evidence_snippet": cd.get("raw_snippet") or cd.get("evidence_snippet"),
                "pdf_page_number": None,
            }
        )

    # Pre-index broad external parent degrees (no specialization, e.g. "Master of Science (M.Sc)")
    # and CSV degrees so parent-degree listings never become false additions or cause false deletions.
    parent_externals_by_deg: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for idx, ext in enumerate(external_targets):
        _ec, e_deg, _el, e_spec = normalize_course_signature(
            ext["match_name"], explicit_level=ext.get("level")
        )
        ext["_sig"] = (_ec, e_deg, _el, e_spec)
        if e_deg and not e_spec:
            parent_externals_by_deg.setdefault(e_deg, []).append((idx, ext))

    csv_degrees_all: set[str] = set()
    csv_degrees_with_specs: set[str] = set()
    for csv_rec in non_conflict_csv:
        _cc, c_deg, _cl, c_spec = normalize_course_signature(str(csv_rec.get("course_name", "")))
        if c_deg:
            csv_degrees_all.add(c_deg)
            if c_spec:
                csv_degrees_with_specs.add(c_deg)

    matched_external_indices: set[int] = set()
    matched_ext_csv_names: dict[int, str] = {}
    ambiguous_pairs: list[tuple[dict[str, Any], int, dict[str, Any], float]] = []

    def _collect_equivalent_external_matches(
        anchor_idx: int,
        anchor_ext: dict[str, Any],
        csv_name: str,
        csv_mode: str | None,
        csv_lvl: str | None,
    ) -> tuple[str | None, str | None, tuple[str, ...]]:
        """Collect all external indices equivalent to an already-matched course across sources."""
        cd_name: str | None = anchor_ext["course_name"] if anchor_ext["source"] == "collegedunia" else None
        off_name: str | None = anchor_ext["course_name"] if anchor_ext["source"] == "official" else None
        urls: list[str] = [str(anchor_ext["url"])] if anchor_ext.get("url") else []
        matched_external_indices.add(anchor_idx)
        matched_ext_csv_names[anchor_idx] = csv_name

        for oidx, oext in enumerate(external_targets):
            if oidx == anchor_idx:
                continue
            o_lvl = oext["_sig"][2]
            if csv_lvl and o_lvl and csv_lvl != o_lvl:
                continue
            if _modes_conflict(csv_mode, oext.get("study_mode")):
                continue
            if _targets_equivalent(
                anchor_ext["_sig"],
                anchor_ext.get("study_mode"),
                oext["_sig"],
                oext.get("study_mode"),
            ):
                matched_external_indices.add(oidx)
                matched_ext_csv_names[oidx] = csv_name
                if oext["source"] == "collegedunia" and cd_name is None:
                    cd_name = oext["course_name"]
                elif oext["source"] == "official" and off_name is None:
                    off_name = oext["course_name"]
                if oext.get("url"):
                    urls.append(str(oext["url"]))
        return cd_name, off_name, tuple(dict.fromkeys(urls))

    for csv_rec in non_conflict_csv:
        csv_name = str(csv_rec.get("course_name", ""))
        csv_id = int(csv_rec["course_id"]) if csv_rec.get("course_id") is not None else None
        csv_mode = str(csv_rec.get("courses_could_be") or "Unknown")
        csv_level_raw = str(csv_rec.get("level") or "")
        csv_level_map = {
            "Graduation": "UG",
            "Post Graduation": "PG",
            "Doctorate/M.Phil": "Doctorate",
        }.get(csv_level_raw)

        c_canon, c_deg, c_lvl, c_spec = normalize_course_signature(csv_name, explicit_level=csv_level_map)

        best_idx: int | None = None
        best_score = -1.0
        best_target: dict[str, Any] | None = None

        for idx, ext in enumerate(external_targets):
            e_canon, e_deg, e_lvl, e_spec = ext["_sig"]
            score = float(fuzz.token_sort_ratio(c_canon, e_canon))
            # Boost when degree tokens match and specs are close
            if c_deg and e_deg and c_deg == e_deg and c_spec and e_spec:
                spec_score = float(fuzz.token_sort_ratio(c_spec, e_spec))
                score = max(score, 0.35 * 100.0 + 0.65 * spec_score)
            # Prioritize official matches on ties
            tie_bonus = 0.5 if ext["source"] == "official" else 0.0
            if score + tie_bonus > best_score:
                best_score = score + tie_bonus
                best_idx = idx
                best_target = ext

        if best_target is None or best_idx is None:
            classification: MatchClassification = "possible_deletion" if official_site_reliable else "manual_review"
            results.append(
                CourseMatchResult(
                    college_id=college_id,
                    classification=classification,
                    csv_course_id=csv_id,
                    csv_course_name=csv_name,
                    collegedunia_course_name=None,
                    official_course_name=None,
                    study_mode=csv_mode,
                    similarity_score=None,
                    used_llm=False,
                    reason=(
                        "Not found on verified official website or CollegeDunia."
                        if official_site_reliable
                        else "Not found in extracted data, and official site coverage was incomplete/uncertain."
                    ),
                )
            )
            continue

        raw_score = round(min(100.0, best_score), 2)
        e_canon, e_deg, e_lvl, e_spec = best_target["_sig"]

        # Check exact match first (e.g. bare B.Sc in CSV matching bare B.Sc externally)
        if raw_score >= 92.0 and not _modes_conflict(csv_mode, best_target.get("study_mode")) and not (c_lvl and e_lvl and c_lvl != e_lvl):
            cd_matched, off_matched, ev_urls = _collect_equivalent_external_matches(
                best_idx,
                best_target,
                csv_name,
                csv_mode,
                c_lvl,
            )
            results.append(
                CourseMatchResult(
                    college_id=college_id,
                    classification="exact_match",
                    csv_course_id=csv_id,
                    csv_course_name=csv_name,
                    collegedunia_course_name=cd_matched,
                    official_course_name=off_matched,
                    study_mode=csv_mode,
                    similarity_score=raw_score,
                    used_llm=False,
                    reason=f"Deterministic RapidFuzz match ({raw_score:.1f}%).",
                    evidence_urls=ev_urls,
                )
            )
            continue

        # Parent-Degree Rule: CSV has a specialization under `c_deg`, and an external source lists
        # the broad parent degree (no specialization), with no overlapping/close specialized match found.
        best_spec_sim = (
            float(fuzz.token_sort_ratio(c_spec, e_spec)) if (c_spec and e_spec) else raw_score
        )
        no_spec_match = (
            not e_spec
            or raw_score < 60.0
            or (c_deg == e_deg and not _has_spec_overlap(c_spec, e_spec) and best_spec_sim < 65.0)
        )
        if c_deg and c_spec and c_deg in parent_externals_by_deg and no_spec_match:
            parent_entries = parent_externals_by_deg[c_deg]
            parent_urls: list[str] = []
            parent_cd_name: str | None = None
            parent_off_name: str | None = None
            for p_idx, p_ext in parent_entries:
                matched_external_indices.add(p_idx)
                if p_ext.get("url"):
                    parent_urls.append(str(p_ext["url"]))
                if p_ext["source"] == "official" and parent_off_name is None:
                    parent_off_name = p_ext["course_name"]
                elif p_ext["source"] == "collegedunia" and parent_cd_name is None:
                    parent_cd_name = p_ext["course_name"]

            # Keep individual CSV specialization in manual_review with parent-degree provenance
            results.append(
                CourseMatchResult(
                    college_id=college_id,
                    classification="manual_review",
                    csv_course_id=csv_id,
                    csv_course_name=csv_name,
                    collegedunia_course_name=parent_cd_name,
                    official_course_name=parent_off_name,
                    study_mode=csv_mode,
                    similarity_score=raw_score,
                    used_llm=False,
                    reason=(
                        f"Parent degree confirmed ({parent_off_name or parent_cd_name}); "
                        "specialization requires verification on department or programme pages."
                    ),
                    evidence_urls=tuple(dict.fromkeys(parent_urls)),
                )
            )
            continue

        # Deterministic checks before calling LLM
        spec_overlap = (
            float(fuzz.token_sort_ratio(c_spec, e_spec)) if (c_spec and e_spec) else raw_score
        )
        if c_lvl and e_lvl and c_lvl != e_lvl and (spec_overlap >= 60.0 or raw_score >= 55.0):
            results.append(
                CourseMatchResult(
                    college_id=college_id,
                    classification="different_degree_level",
                    csv_course_id=csv_id,
                    csv_course_name=csv_name,
                    collegedunia_course_name=best_target["course_name"] if best_target["source"] == "collegedunia" else None,
                    official_course_name=best_target["course_name"] if best_target["source"] == "official" else None,
                    study_mode=csv_mode,
                    similarity_score=raw_score,
                    used_llm=False,
                    reason=f"Degree level mismatch: CSV is {c_lvl} vs external {e_lvl}.",
                    evidence_urls=(best_target["url"],) if best_target.get("url") else (),
                )
            )
            continue

        if _modes_conflict(csv_mode, best_target.get("study_mode")):
            matched_external_indices.add(best_idx)
            results.append(
                CourseMatchResult(
                    college_id=college_id,
                    classification="conflicting_information",
                    csv_course_id=csv_id,
                    csv_course_name=csv_name,
                    collegedunia_course_name=best_target["course_name"] if best_target["source"] == "collegedunia" else None,
                    official_course_name=best_target["course_name"] if best_target["source"] == "official" else None,
                    study_mode=csv_mode,
                    similarity_score=raw_score,
                    used_llm=False,
                    reason=f"Study mode conflict: CSV has {csv_mode!r} vs external {best_target.get('study_mode')!r}.",
                    evidence_urls=(best_target["url"],) if best_target.get("url") else (),
                )
            )
            continue

        # Clearly different specialization on the same degree (low spec overlap) -> deterministic
        if c_deg and e_deg and c_deg == e_deg and c_spec and e_spec:
            spec_sim = float(fuzz.token_sort_ratio(c_spec, e_spec))
            if spec_sim < 45.0:
                results.append(
                    CourseMatchResult(
                        college_id=college_id,
                        classification="different_specialization",
                        csv_course_id=csv_id,
                        csv_course_name=csv_name,
                        collegedunia_course_name=best_target["course_name"] if best_target["source"] == "collegedunia" else None,
                        official_course_name=best_target["course_name"] if best_target["source"] == "official" else None,
                        study_mode=csv_mode,
                        similarity_score=raw_score,
                        used_llm=False,
                        reason=f"Same degree ({c_deg}) but different specialization ({c_spec!r} vs {e_spec!r}).",
                        evidence_urls=(best_target["url"],) if best_target.get("url") else (),
                    )
                )
                continue

        if 60.0 <= raw_score < 92.0:
            ambiguous_pairs.append((csv_rec, best_idx, best_target, raw_score))
        else:
            classification = "possible_deletion" if official_site_reliable else "manual_review"
            results.append(
                CourseMatchResult(
                    college_id=college_id,
                    classification=classification,
                    csv_course_id=csv_id,
                    csv_course_name=csv_name,
                    collegedunia_course_name=None,
                    official_course_name=None,
                    study_mode=csv_mode,
                    similarity_score=raw_score,
                    used_llm=False,
                    reason=(
                        f"Best candidate {best_target['course_name']!r} scored {raw_score:.1f}% (<60%); "
                        + ("marked possible deletion." if official_site_reliable else "requires manual review.")
                    ),
                )
            )

    # 2. Call LLM in batches ONLY for genuinely ambiguous candidate pairs
    llm_used = 0
    if ambiguous_pairs:
        if provider is None:
            for csv_rec, _bidx, best_target, raw_score in ambiguous_pairs:
                results.append(
                    CourseMatchResult(
                        college_id=college_id,
                        classification="manual_review",
                        csv_course_id=int(csv_rec["course_id"]) if csv_rec.get("course_id") is not None else None,
                        csv_course_name=str(csv_rec.get("course_name", "")),
                        collegedunia_course_name=best_target["course_name"] if best_target["source"] == "collegedunia" else None,
                        official_course_name=best_target["course_name"] if best_target["source"] == "official" else None,
                        study_mode=str(csv_rec.get("courses_could_be") or "Unknown"),
                        similarity_score=raw_score,
                        used_llm=False,
                        reason=f"Ambiguous RapidFuzz match ({raw_score:.1f}%) with no LLM provider configured.",
                        evidence_urls=(best_target["url"],) if best_target.get("url") else (),
                    )
                )
        else:
            batch_size = DEFAULT_MATCH_BATCH_SIZE
            budget_exhausted = False
            for start in range(0, len(ambiguous_pairs), batch_size):
                batch = ambiguous_pairs[start : start + batch_size]
                if budget_exhausted:
                    for csv_rec, _bidx, best_target, raw_score in batch:
                        results.append(
                            CourseMatchResult(
                                college_id=college_id,
                                classification="manual_review",
                                csv_course_id=int(csv_rec["course_id"]) if csv_rec.get("course_id") is not None else None,
                                csv_course_name=str(csv_rec.get("course_name", "")),
                                collegedunia_course_name=best_target["course_name"] if best_target["source"] == "collegedunia" else None,
                                official_course_name=best_target["course_name"] if best_target["source"] == "official" else None,
                                study_mode=str(csv_rec.get("courses_could_be") or "Unknown"),
                                similarity_score=raw_score,
                                used_llm=False,
                                reason="LLM budget exhausted before disambiguating this pair; flagged for manual review.",
                                evidence_urls=(best_target["url"],) if best_target.get("url") else (),
                                match_status="budget_exceeded",
                                evidence_snippet=best_target.get("evidence_snippet"),
                                pdf_page_number=best_target.get("pdf_page_number"),
                                model_name=getattr(provider, "model_name", None),
                                prompt_version=MATCHER_PROMPT_VERSION,
                            )
                        )
                    continue

                lines = []
                for p_i, (csv_rec, _bidx, best_target, raw_score) in enumerate(batch):
                    pid = f"pair_{start + p_i}"
                    lines.append(
                        f"- {pid}: CSV={csv_rec.get('course_name')!r} (mode={csv_rec.get('courses_could_be')}, "
                        f"level={csv_rec.get('level')}) vs {best_target['source'].upper()}="
                        f"{best_target['course_name']!r} (mode={best_target.get('study_mode')}, fuzzy={raw_score:.1f}%)"
                    )
                prompt = "Classify each candidate course pair:\n" + "\n".join(lines)
                try:
                    llm_res = provider.generate_structured(
                        system_prompt=MATCHER_SYSTEM_PROMPT,
                        user_prompt=prompt,
                        response_schema=BatchMatchDecisions,
                        prompt_version=MATCHER_PROMPT_VERSION,
                    )
                except LLMBudgetExceededError as exc:
                    budget_exhausted = True
                    warnings.append(f"BUDGET_EXCEEDED: {exc}")
                    for csv_rec, _bidx, best_target, raw_score in batch:
                        results.append(
                            CourseMatchResult(
                                college_id=college_id,
                                classification="manual_review",
                                csv_course_id=int(csv_rec["course_id"]) if csv_rec.get("course_id") is not None else None,
                                csv_course_name=str(csv_rec.get("course_name", "")),
                                collegedunia_course_name=best_target["course_name"] if best_target["source"] == "collegedunia" else None,
                                official_course_name=best_target["course_name"] if best_target["source"] == "official" else None,
                                study_mode=str(csv_rec.get("courses_could_be") or "Unknown"),
                                similarity_score=raw_score,
                                used_llm=False,
                                reason="LLM budget exhausted before disambiguating this pair; flagged for manual review.",
                                evidence_urls=(best_target["url"],) if best_target.get("url") else (),
                                match_status="budget_exceeded",
                                evidence_snippet=best_target.get("evidence_snippet"),
                                pdf_page_number=best_target.get("pdf_page_number"),
                                model_name=getattr(provider, "model_name", None),
                                prompt_version=MATCHER_PROMPT_VERSION,
                            )
                        )
                    continue

                llm_used += 1
                decisions_by_id = (
                    {d.pair_id: d for d in llm_res.parsed.decisions}
                    if llm_res.ok and llm_res.parsed
                    else {}
                )
                if not llm_res.ok:
                    warnings.append(f"LLM disambiguation failed: {llm_res.error}")

                for p_i, (csv_rec, bidx, best_target, raw_score) in enumerate(batch):
                    pid = f"pair_{start + p_i}"
                    dec = decisions_by_id.get(pid)
                    cls: MatchClassification = dec.classification if dec else "manual_review"
                    reason = dec.rationale if dec else f"LLM unavailable/unmatched for {pid}; flagged for manual review."
                    cd_matched = best_target["course_name"] if best_target["source"] == "collegedunia" else None
                    off_matched = best_target["course_name"] if best_target["source"] == "official" else None
                    ev_urls: tuple[str, ...] = (best_target["url"],) if best_target.get("url") else ()
                    if cls in ("equivalent_different_naming", "exact_match"):
                        csv_lbl = str(csv_rec.get("course_name", ""))
                        csv_md = str(csv_rec.get("courses_could_be") or "Unknown")
                        csv_lv = {
                            "Graduation": "UG",
                            "Post Graduation": "PG",
                            "Doctorate/M.Phil": "Doctorate",
                        }.get(str(csv_rec.get("level") or ""))
                        cd_matched, off_matched, ev_urls = _collect_equivalent_external_matches(
                            bidx, best_target, csv_lbl, csv_md, csv_lv
                        )
                    elif cls == "conflicting_information":
                        matched_external_indices.add(bidx)
                    results.append(
                        CourseMatchResult(
                            college_id=college_id,
                            classification=cls,
                            csv_course_id=int(csv_rec["course_id"]) if csv_rec.get("course_id") is not None else None,
                            csv_course_name=str(csv_rec.get("course_name", "")),
                            collegedunia_course_name=cd_matched,
                            official_course_name=off_matched,
                            study_mode=str(csv_rec.get("courses_could_be") or "Unknown"),
                            similarity_score=raw_score,
                            used_llm=dec is not None,
                            reason=reason,
                            evidence_urls=ev_urls,
                            match_status="failed" if not llm_res.ok else ("completed" if dec is not None else "manual_review"),
                            evidence_snippet=best_target.get("evidence_snippet"),
                            pdf_page_number=best_target.get("pdf_page_number"),
                            model_name=llm_res.model_name,
                            prompt_version=MATCHER_PROMPT_VERSION,
                            input_tokens=llm_res.usage.input_tokens if p_i == 0 else 0,
                            output_tokens=llm_res.usage.output_tokens if p_i == 0 else 0,
                            estimated_cost_usd=llm_res.usage.estimated_cost_usd if p_i == 0 else None,
                        )
                    )

    # 3. Unmatched external courses:
    #    - Route uncertain cross-source equivalence (against matched CSV or another source) to manual_review
    #    - Deduplicate equivalent external courses across Official Website & CollegeDunia into one possible_addition
    #    - Skip broad parent degrees already represented by CSV specializations
    handled_addition_indices: set[int] = set(matched_external_indices)
    for idx, ext in enumerate(external_targets):
        if idx in handled_addition_indices:
            continue
        _ec, e_deg, _el, e_spec = ext["_sig"]
        if e_deg and not e_spec and e_deg in csv_degrees_with_specs:
            # Guard: parent degree already represented by CSV specializations
            handled_addition_indices.add(idx)
            continue

        # Check uncertain equivalence against any already-matched external course in the OTHER source
        uncertain_against_matched: tuple[dict[str, Any], str, float] | None = None
        for m_idx, m_csv_name in matched_ext_csv_names.items():
            m_ext = external_targets[m_idx]
            if m_ext["source"] == ext["source"]:
                continue
            is_uncertain, sim = _targets_uncertain_equivalent(
                m_ext["_sig"],
                m_ext.get("study_mode"),
                ext["_sig"],
                ext.get("study_mode"),
            )
            if is_uncertain:
                uncertain_against_matched = (m_ext, m_csv_name, sim)
                break

        if uncertain_against_matched is not None:
            m_ext, m_csv_name, sim = uncertain_against_matched
            handled_addition_indices.add(idx)
            urls = [str(u) for u in (m_ext.get("url"), ext.get("url")) if u]
            results.append(
                CourseMatchResult(
                    college_id=college_id,
                    classification="manual_review",
                    csv_course_id=None,
                    csv_course_name=m_csv_name,
                    collegedunia_course_name=(
                        ext["course_name"] if ext["source"] == "collegedunia" else m_ext["course_name"] if m_ext["source"] == "collegedunia" else None
                    ),
                    official_course_name=(
                        ext["course_name"] if ext["source"] == "official" else m_ext["course_name"] if m_ext["source"] == "official" else None
                    ),
                    study_mode=str(ext.get("study_mode") or "Unknown"),
                    similarity_score=round(sim, 2),
                    used_llm=False,
                    reason=(
                        f"Uncertain cross-source equivalence ({sim:.1f}%) between {ext['source']} "
                        f"{ext['course_name']!r} and already-matched {m_ext['source']} {m_ext['course_name']!r}; "
                        "verify before adding."
                    ),
                    evidence_urls=tuple(dict.fromkeys(urls)),
                )
            )
            continue

        # Cluster clearly equivalent unmatched external courses across Official Website & CollegeDunia
        cluster_indices = [idx]
        cluster_cd_name: str | None = ext["course_name"] if ext["source"] == "collegedunia" else None
        cluster_off_name: str | None = ext["course_name"] if ext["source"] == "official" else None
        cluster_urls: list[str] = [str(ext["url"])] if ext.get("url") else []

        uncertain_peer: tuple[int, dict[str, Any], float] | None = None
        for j, other in enumerate(external_targets):
            if j <= idx or j in handled_addition_indices:
                continue
            _oc, o_deg, _ol, o_spec = other["_sig"]
            if o_deg and not o_spec and o_deg in csv_degrees_with_specs:
                continue
            if _targets_equivalent(ext["_sig"], ext.get("study_mode"), other["_sig"], other.get("study_mode")):
                cluster_indices.append(j)
                if other["source"] == "collegedunia" and cluster_cd_name is None:
                    cluster_cd_name = other["course_name"]
                elif other["source"] == "official" and cluster_off_name is None:
                    cluster_off_name = other["course_name"]
                if other.get("url"):
                    cluster_urls.append(str(other["url"]))
            elif other["source"] != ext["source"] and uncertain_peer is None:
                is_uncertain, sim = _targets_uncertain_equivalent(
                    ext["_sig"],
                    ext.get("study_mode"),
                    other["_sig"],
                    other.get("study_mode"),
                )
                if is_uncertain:
                    uncertain_peer = (j, other, sim)

        for c_idx in cluster_indices:
            handled_addition_indices.add(c_idx)

        if uncertain_peer is not None and len(cluster_indices) == 1:
            p_idx, peer, sim = uncertain_peer
            handled_addition_indices.add(p_idx)
            urls = [u for u in (*cluster_urls, str(peer.get("url") or "")) if u]
            off_n = ext["course_name"] if ext["source"] == "official" else peer["course_name"]
            cd_n = ext["course_name"] if ext["source"] == "collegedunia" else peer["course_name"]
            results.append(
                CourseMatchResult(
                    college_id=college_id,
                    classification="manual_review",
                    csv_course_id=None,
                    csv_course_name=None,
                    collegedunia_course_name=cd_n,
                    official_course_name=off_n,
                    study_mode=str(ext.get("study_mode") or peer.get("study_mode") or "Unknown"),
                    similarity_score=round(sim, 2),
                    used_llm=False,
                    reason=(
                        f"Uncertain cross-source equivalence ({sim:.1f}%) between Official {off_n!r} "
                        f"and CollegeDunia {cd_n!r}; review before adding."
                    ),
                    evidence_urls=tuple(dict.fromkeys(urls)),
                )
            )
            continue

        if cluster_off_name and cluster_cd_name:
            add_reason = "Listed on both Official Website and CollegeDunia and not matched to any CSV course."
        else:
            add_reason = f"Listed on {ext['source']} source and not matched to any CSV course."

        results.append(
            CourseMatchResult(
                college_id=college_id,
                classification="possible_addition",
                csv_course_id=None,
                csv_course_name=None,
                collegedunia_course_name=cluster_cd_name,
                official_course_name=cluster_off_name,
                study_mode=str(ext.get("study_mode") or "Unknown"),
                similarity_score=None,
                used_llm=False,
                reason=add_reason,
                evidence_urls=tuple(dict.fromkeys(cluster_urls)),
            )
        )

    enriched_results: list[CourseMatchResult] = []
    for r in results:
        raw_label = r.official_course_name or r.collegedunia_course_name or r.csv_course_name or ""
        if r.normalized_course_name is not None:
            norm_label = r.normalized_course_name
        elif raw_label:
            label_info = analyze_programme_label(raw_label)
            norm_label = (
                label_info.candidate_labels[0]
                if label_info.candidate_labels
                else label_info.original_text
            )
        else:
            norm_label = None
        enriched_results.append(
            replace(
                r,
                normalized_course_name=norm_label,
                model_name=r.model_name or (getattr(provider, "model_name", None) if r.used_llm and provider else "deterministic"),
                match_status=r.match_status if r.match_status != "completed" or r.classification != "manual_review" else "manual_review",
            )
        )

    counts: dict[str, int] = {}
    for r in enriched_results:
        counts[r.classification] = counts.get(r.classification, 0) + 1

    return CourseMatchReport(
        college_id=college_id,
        results=tuple(enriched_results),
        counts_by_classification=counts,
        llm_disambiguations_used=llm_used,
        warnings=tuple(warnings),
        ambiguous_pairs_count=len(ambiguous_pairs),
    )
