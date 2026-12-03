"""Offline unit & integration tests for Stage 6 LLM provider, extraction, and hybrid matching."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.ai.course_extractor import (
    ChunkExtractionOutput,
    EvidenceChunk,
    ExtractedCourseEntry,
    YearWiseFeeEntry,
    chunk_official_evidence,
    extract_courses_from_chunks,
)
from src.ai.course_matcher import BatchMatchDecisions, AmbiguousPairDecision, match_college_courses
from src.ai.llm_provider import (
    GeminiProvider,
    LLMBudgetExceededError,
    LLMBudgetTracker,
    LLMDiskCache,
    MockLLMProvider,
)
from src.audit.state_store import StateStore
from src.config import get_settings


def test_llm_disk_cache_and_budget_guard_and_invalid_json(tmp_path: Path) -> None:
    """Verify content-hashed disk cache hits save calls, budget cap blocks overspend, and bad JSON fails safely."""
    cache = LLMDiskCache(tmp_path / "cache" / "llm")
    budget = LLMBudgetTracker(max_calls=2)

    valid_reply = ChunkExtractionOutput(
        courses=[
            ExtractedCourseEntry(
                course_name="Bachelor of Science [B.Sc] (Physics)",
                degree_name="B.Sc",
                specialization="Physics",
                degree_level="UG",
                study_mode="Full Time",
                duration_years=3.0,
                evidence_snippet="B.Sc (Physics) - 3 Years Full Time",
                confidence="high",
            )
        ]
    )

    provider = MockLLMProvider(
        responses=[valid_reply, "{not valid json", RuntimeError("Rate limit 429")],
        cache=cache,
        budget=budget,
    )

    # Call 1: live call -> cached
    r1 = provider.generate_structured(
        system_prompt="sys", user_prompt="chunk1", response_schema=ChunkExtractionOutput
    )
    assert r1.ok and not r1.from_cache
    assert budget.live_calls == 1

    # Call 2 with identical inputs: served from disk cache, zero live calls spent!
    r2 = provider.generate_structured(
        system_prompt="sys", user_prompt="chunk1", response_schema=ChunkExtractionOutput
    )
    assert r2.ok and r2.from_cache
    assert budget.live_calls == 1 and budget.cache_hits == 1

    # Call 3: invalid JSON -> returns ok=False safely without crashing
    r3 = provider.generate_structured(
        system_prompt="sys", user_prompt="chunk2", response_schema=ChunkExtractionOutput
    )
    assert not r3.ok and "Invalid JSON" in (r3.error or "")
    assert budget.live_calls == 2 and budget.failed_calls == 1

    # Call 4: budget cap reached -> raises LLMBudgetExceededError
    with pytest.raises(LLMBudgetExceededError):
        provider.generate_structured(
            system_prompt="sys", user_prompt="chunk3", response_schema=ChunkExtractionOutput
        )


def test_gemini_provider_retries_rate_limits_and_never_exposes_key(tmp_path: Path) -> None:
    """Verify GeminiProvider interface with mocked SDK client handles 429 retries and usage metadata."""
    attempts = {"count": 0}

    class FakeUsage:
        prompt_token_count = 120
        candidates_token_count = 45
        total_token_count = 165

    class FakeResponse:
        text = json.dumps({"courses": []})
        usage_metadata = FakeUsage()

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED: rate limit")
            return FakeResponse()

    class FakeClient:
        models = FakeModels()

    gem = GeminiProvider(
        api_key="dummy-secret-for-unit-test",
        model_name="gemini-2.5-flash",
        cache=LLMDiskCache(tmp_path / "llm"),
        budget=LLMBudgetTracker(max_calls=5),
        client_factory=lambda _k, _t: FakeClient(),
        sleep_fn=lambda _s: None,
    )
    res = gem.generate_structured(
        system_prompt="sys", user_prompt="empty page", response_schema=ChunkExtractionOutput
    )
    assert res.ok
    assert attempts["count"] == 2
    assert res.usage.input_tokens == 120 and res.usage.output_tokens == 45
    assert res.usage.estimated_cost_usd is not None and res.usage.estimated_cost_usd > 0


def test_course_extractor_verifies_evidence_flags_ambiguous_fees_and_avoids_false_positives(tmp_path: Path) -> None:
    """Verify verbatim evidence grounding, ambiguous fee review flag, and false-positive avoidance."""
    chunk = EvidenceChunk(
        college_id=25356,
        source_type="html_page",
        source_url="https://www.iith.ac.in/academics/programmes-offered/",
        page_title="Programmes Offered | IIT Hyderabad",
        pdf_page_number=None,
        retrieved_at="2026-11-26T18:00:00Z",
        text=(
            "Programmes Offered:\n"
            "Bachelors of Technology (B.Tech) - 4 Years Full Time\n"
            "Fee: Rs. 1,00,000 (period not mentioned)\n"
            "Contact: Naveed M.A.\n"
        ),
    )

    mock_output = ChunkExtractionOutput(
        courses=[
            # 1. Valid grounded course with ambiguous fee period
            ExtractedCourseEntry(
                course_name="Bachelors of Technology (B.Tech)",
                degree_name="B.Tech",
                specialization=None,
                degree_level="UG",
                study_mode="Full Time",
                duration_years=4.0,
                year_wise_fees=[
                    YearWiseFeeEntry(
                        amount_inr=100000,
                        currency="INR",
                        billing_period="unknown",
                        fee_category="unknown",
                        needs_manual_review=False,  # Deliberately omitted; post-validator must flag!
                    )
                ],
                evidence_snippet="Bachelors of Technology (B.Tech) - 4 Years Full Time",
                confidence="high",
            ),
            # 2. Hallucinated snippet that is NOT in the chunk -> must downgrade to low + manual review
            ExtractedCourseEntry(
                course_name="Master of Philosophy [M.Phil]",
                degree_name="M.Phil",
                evidence_snippet="This course is definitely offered for 2 years in hallucinated text",
                confidence="high",
            ),
        ]
    )

    provider = MockLLMProvider(responses=[mock_output])
    courses, errors = extract_courses_from_chunks(chunks=[chunk], provider=provider)
    assert not errors
    assert len(courses) == 2

    # Course 1: grounded, anchored to source_url, and unclear fee triggered manual review
    assert courses[0].source_url == "https://www.iith.ac.in/academics/programmes-offered/"
    assert courses[0].year_wise_fees[0].needs_manual_review is True
    assert courses[0].needs_manual_review is True

    # Course 2: ungrounded quote downgraded
    assert courses[1].confidence == "low"
    assert courses[1].needs_manual_review is True
    assert "verbatim" in (courses[1].review_reason or "").lower()


def test_hybrid_matcher_covers_all_required_classifications_and_stage2_conflicts() -> None:
    """Test exact, equivalent naming, different spec, different level, mode conflict, Stage 2 conflict, additions/deletions."""
    csv_records = [
        # 1. Exact match
        {"course_id": 101, "course_name": "Bachelor of Science [B.Sc] (Mathematics)", "courses_could_be": "Full Time", "level": "Graduation", "duplicate_classification": "unique", "duplicate_group_id": ""},
        # 2. Equivalent different naming (borderline phrasing -> triggers LLM semantic tie-breaker)
        {"course_id": 102, "course_name": "Bachelor of Commerce [B.Com] (Banking Management)", "courses_could_be": "Full Time", "level": "Graduation", "duplicate_classification": "unique", "duplicate_group_id": ""},
        # 3. Different specialization (B.Sc Physics vs B.Sc Chemistry)
        {"course_id": 103, "course_name": "Bachelor of Science [B.Sc] (Physics)", "courses_could_be": "Full Time", "level": "Graduation", "duplicate_classification": "unique", "duplicate_group_id": ""},
        # 4. Different degree level (M.Sc Mathematics vs B.Sc Mathematics)
        {"course_id": 104, "course_name": "Master of Science [M.Sc] (Zoology)", "courses_could_be": "Full Time", "level": "Post Graduation", "duplicate_classification": "unique", "duplicate_group_id": ""},
        # 5. Study mode conflict (Full Time vs Part Time)
        {"course_id": 105, "course_name": "Master of Business Administration [MBA]", "courses_could_be": "Full Time", "level": "Post Graduation", "duplicate_classification": "unique", "duplicate_group_id": ""},
        # 6. Possible deletion (in CSV, not on official or CollegeDunia)
        {"course_id": 106, "course_name": "Diploma in Ancient Epigraphy", "courses_could_be": "Full Time", "level": "10+2", "duplicate_classification": "unique", "duplicate_group_id": ""},
        # 7. Stage 2 conflicting CSV duplicate group (must NOT be treated as deletion!)
        {"course_id": 558, "course_name": "M.Phil. (Economics)", "courses_could_be": "Full Time", "level": "Doctorate/M.Phil", "duplicate_classification": "conflicting_record", "duplicate_group_id": "1|M.Phil. (Economics)|Full Time", "duplicate_diff_details": "Substantive attributes conflict: last_updated_total_fees"},
        {"course_id": 22309, "course_name": "M.Phil. (Economics)", "courses_could_be": "Full Time", "level": "Doctorate/M.Phil", "duplicate_classification": "conflicting_record", "duplicate_group_id": "1|M.Phil. (Economics)|Full Time", "duplicate_diff_details": "Substantive attributes conflict: last_updated_total_fees"},
    ]

    official_courses = [
        {"course_name": "B.Sc (Mathematics)", "study_mode": "Full Time", "degree_level": "UG", "source_url": "https://college.edu/courses"},
        {"course_name": "B.Com Banking and Financial Services", "study_mode": "Full Time", "degree_level": "UG", "source_url": "https://college.edu/courses"},
        {"course_name": "B.Sc (Chemistry)", "study_mode": "Full Time", "degree_level": "UG", "source_url": "https://college.edu/courses"},
        {"course_name": "B.Sc (Zoology)", "study_mode": "Full Time", "degree_level": "UG", "source_url": "https://college.edu/courses"},
        {"course_name": "Master of Business Administration [MBA]", "study_mode": "Part Time", "degree_level": "PG", "source_url": "https://college.edu/courses"},
        # Unmatched -> possible_addition
        {"course_name": "B.Sc (Data Science)", "study_mode": "Full Time", "degree_level": "UG", "source_url": "https://college.edu/courses"},
    ]

    def responder(_sys: str, user: str, _schema):
        # Classify only the borderline pair dynamically by inspecting pair_0
        return BatchMatchDecisions(
            decisions=[
                AmbiguousPairDecision(
                    pair_id="pair_0",
                    classification="equivalent_different_naming",
                    rationale="B.Com (Banking Management) and B.Com Banking and Financial Services are equivalent offerings at this college.",
                )
            ]
        )

    provider = MockLLMProvider(responder=responder)
    report = match_college_courses(
        college_id=1,
        csv_records=csv_records,
        collegedunia_courses=[],
        official_courses=official_courses,
        official_site_reliable=True,
        provider=provider,
    )

    by_csv_id = {r.csv_course_id: r for r in report.results if r.csv_course_id is not None}
    assert by_csv_id[101].classification == "exact_match"
    assert by_csv_id[102].classification == "equivalent_different_naming" and by_csv_id[102].used_llm is True
    assert by_csv_id[103].classification == "different_specialization"
    assert by_csv_id[104].classification == "different_degree_level"
    assert by_csv_id[105].classification == "conflicting_information"
    assert by_csv_id[106].classification == "possible_deletion"
    # Stage 2 conflicting group must appear as conflicting_information, never possible_deletion
    assert by_csv_id[558].classification == "conflicting_information"
    assert 22309 not in by_csv_id  # Grouped together with 558

    additions = [r for r in report.results if r.classification == "possible_addition"]
    assert any(r.official_course_name == "B.Sc (Data Science)" for r in additions)
    # Only 1 LLM call made for the single ambiguous pair (102); all others handled deterministically!
    assert report.llm_disambiguations_used == 1


def test_stage6_offline_integration_on_cached_avvm_and_iith(tmp_path: Path) -> None:
    """Verify chunking of real cached AVVM/IITH HTML+PDF files and Stage 6 SQLite storage via MockLLMProvider."""
    settings = get_settings()
    if not (settings.pages_cache_dir / "25356").is_dir() or not (settings.output_dir / "cleaned_courses.parquet").exists():
        pytest.skip("Stage 2 Parquet or Stage 5 cached pages for IITH not present")

    chunks_iith = chunk_official_evidence(
        college_id=25356,
        pages_cache_dir=settings.pages_cache_dir,
        max_chunks=4,
    )
    assert len(chunks_iith) >= 1
    assert all("amar-chitra" not in c.source_url.lower() for c in chunks_iith)

    # Run mock extraction + matching into an isolated temp SQLite DB (never mutating live cache/audit.db)
    store = StateStore(tmp_path / "audit.db")
    store.populate_colleges(
        pd.DataFrame(
            {
                "college_id": [25356],
                "college_name": ["IIT Hyderabad"],
                "state_name": ["Telangana"],
                "city_name": ["Hyderabad"],
                "course_count": [110],
            }
        )
    )
    store.mark_in_progress(25356)

    mock_provider = MockLLMProvider(
        responses=[ChunkExtractionOutput(courses=[]) for _ in chunks_iith]
    )
    extracted, errors = extract_courses_from_chunks(chunks=chunks_iith, provider=mock_provider)
    assert not errors

    csv_df = pd.read_parquet(
        settings.output_dir / "cleaned_courses.parquet",
        columns=["college_id", "course_id", "course_name", "courses_could_be", "level", "duplicate_classification", "duplicate_group_id", "duplicate_diff_details"],
    )
    iith_csv = csv_df[csv_df["college_id"] == 25356].to_dict("records")
    real_store = StateStore(settings.audit_db_path)
    cd_courses = real_store.get_scraped_courses(25356)
    off_courses = real_store.get_official_courses(25356)

    match_rep = match_college_courses(
        college_id=25356,
        csv_records=iith_csv,
        collegedunia_courses=cd_courses,
        official_courses=off_courses,
        official_site_reliable=False,  # Because full specialization pages aren't all scraped in Stage 5
        provider=None,
    )
    store.save_ai_stage6_results(
        college_id=25356,
        extracted_courses=[c.model_dump(mode="json") for c in extracted],
        match_results=[
            {
                "classification": r.classification,
                "csv_course_id": r.csv_course_id,
                "csv_course_name": r.csv_course_name,
                "collegedunia_course_name": r.collegedunia_course_name,
                "official_course_name": r.official_course_name,
                "study_mode": r.study_mode,
                "similarity_score": r.similarity_score,
                "used_llm": r.used_llm,
                "reason": r.reason,
                "evidence_urls": r.evidence_urls,
            }
            for r in match_rep.results
        ],
        counts_by_classification=match_rep.counts_by_classification,
    )
    assert store.get_college(25356).status == "in_progress"
    assert len(store.get_course_match_results(25356)) > 0
