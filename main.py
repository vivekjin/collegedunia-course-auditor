"""CLI entry point for queue management and Stage 4 CollegeDunia scraping."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import math
from pathlib import Path
import re
from typing import Sequence

import pandas as pd

from src.ai.course_extractor import (
    PROMPT_VERSION as EXTRACTOR_PROMPT_VERSION,
    chunk_official_evidence,
    extract_courses_from_chunks,
)
from src.ai.course_matcher import DEFAULT_MATCH_BATCH_SIZE, MATCHER_PROMPT_VERSION, match_college_courses
from src.ai.llm_provider import (
    LLMBudgetTracker,
    LLMDiskCache,
    LLMProvider,
    MockLLMProvider,
    create_llm_provider,
    estimate_cost_usd,
)
from src.audit.diff_engine import run_diff_from_storage
from src.audit.state_store import (
    CollegeQueueItem,
    ConcurrentRunLockError,
    ExclusiveRunLock,
    QueueSummary,
    StateStore,
    VALID_STATUSES,
)
from src.config import Settings, ensure_directories, get_settings
from src.reporting.excel_exporter import export_audit_workbooks, export_stage8_workbooks
from src.scrapers.college_url_resolver import resolve_college_url
from src.scrapers.collegedunia import scrape_collegedunia_college
from src.scrapers.official_site import crawl_official_website
from src.utils.browser import PoliteHttpFetcher
from src.utils.retry import RetryPolicy

MAX_STAGE4_BATCH_LIMIT = 25


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="CollegeDunia Course Auditor CLI (Queue Management + Stage 4 CollegeDunia Scraper)."
    )
    parser.add_argument(
        "--college-id",
        type=int,
        default=None,
        help="Inspect or process a single college by its college_id.",
    )
    parser.add_argument(
        "--college-ids",
        type=str,
        default=None,
        help="Comma-separated list of college_ids to inspect or process (e.g., 1,25356,13).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Maximum number of sample/selected colleges to display or scrape (default: 10).",
    )
    parser.add_argument(
        "--state",
        choices=list(VALID_STATUSES),
        default=None,
        help="Filter colleges by overall audit status (pending, in_progress, completed, failed).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Select pending and recoverable interrupted (in_progress) work without completed colleges.",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Select failed colleges (can be combined with --resume without changing --resume alone).",
    )
    parser.add_argument(
        "--scrape-collegedunia",
        action="store_true",
        help="Run Stage 4 CollegeDunia URL resolution, course extraction, and 2025/2026 cutoff check.",
    )
    parser.add_argument(
        "--scrape-official",
        action="store_true",
        help="Run Stage 5 official website verification, HTML/PDF crawl, and course/fee extraction.",
    )
    parser.add_argument(
        "--max-official-pages",
        type=int,
        default=12,
        help="Maximum official HTML pages to crawl per college during Stage 5 (default: 12).",
    )
    parser.add_argument(
        "--cache-ttl-hours",
        type=int,
        default=24,
        help="Cached HTML/PDF freshness window in hours before re-fetching (default: 24).",
    )
    parser.add_argument(
        "--estimate-ai",
        action="store_true",
        help="Show Stage 6 Gemini configuration & estimated token/cost usage for selected colleges without making live API calls.",
    )
    parser.add_argument(
        "--run-ai",
        action="store_true",
        help="Run Stage 6 AI extraction and matching for selected colleges with cumulative budget tracking and disk cache.",
    )
    parser.add_argument(
        "--max-run-calls",
        type=int,
        default=None,
        help="Optional per-execution live LLM call cap (enforced strictly alongside cumulative global cap).",
    )
    parser.add_argument(
        "--mock-ai",
        action="store_true",
        help="Use deterministic offline MockLLMProvider with --run-ai instead of making live Gemini API calls.",
    )
    parser.add_argument(
        "--export-reports",
        action="store_true",
        help="Run Stage 7 offline diff engine and export Course_Additions.xlsx & Course_Deletions.xlsx for selected colleges.",
    )
    parser.add_argument(
        "--stage8-reports",
        action="store_true",
        help="Run Stage 8 diff and export Stage 8 workbooks with AI_Usage_Report.",
    )
    parser.add_argument(
        "--stage8-tag",
        type=str,
        default="Stage8",
        help="Filename tag suffix for Stage 8 workbooks (default: Stage8 -> Course_Additions_Stage8.xlsx).",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Optional override path for the SQLite audit database.",
    )
    parser.add_argument(
        "--parquet-path",
        type=Path,
        default=None,
        help="Optional override path for the cleaned courses Parquet file.",
    )
    return parser


def format_report(summary: QueueSummary, items: Sequence[CollegeQueueItem], mode_label: str) -> str:
    """Format the queue summary and selected sample colleges into readable text."""
    lines = [
        "=== College Audit Queue Summary ===",
        f"Total colleges       : {summary.total}",
        f"Pending colleges     : {summary.pending}",
        f"In-progress colleges : {summary.in_progress}",
        f"Completed colleges   : {summary.completed}",
        f"Failed colleges      : {summary.failed}",
        "",
        f"=== Selected Colleges ({mode_label}; showing {len(items)}) ===",
    ]
    if not items:
        lines.append("(No colleges matched the current filter.)")
        return "\n".join(lines)

    for item in items:
        scrape_part = f" | scrape={item.scrape_status}" if item.scrape_status else ""
        official_part = f" | official={item.official_site_status}" if item.official_site_status else ""
        err_part = f" | error={item.error_message}" if item.error_message else ""
        lines.append(
            f"- college_id={item.college_id} | status={item.status}{scrape_part}{official_part} "
            f"| courses={item.course_count} | {item.college_name} ({item.city_name}, {item.state_name}){err_part}"
        )
    return "\n".join(lines)


def _run_stage4_for_items(
    items: Sequence[CollegeQueueItem],
    store: StateStore,
    fetcher: PoliteHttpFetcher,
) -> dict[str, int]:
    """Resolve, verify, and scrape CollegeDunia pages for selected colleges."""
    counts = {"verified_and_scraped": 0, "needs_review": 0, "failed": 0}

    for item in items:
        store.mark_in_progress(item.college_id)

        known_urls = [item.collegedunia_url] if item.collegedunia_url else None
        res = resolve_college_url(
            college_id=item.college_id,
            college_name=item.college_name,
            city_name=item.city_name,
            state_name=item.state_name,
            fetcher=fetcher,
            known_candidate_urls=known_urls,
        )
        store.save_resolution_result(
            college_id=item.college_id,
            resolution_status=res.status,
            resolved_url=res.resolved_url,
            identity_score=res.identity_score,
            reason=res.reason,
        )

        if res.status == "needs_review":
            counts["needs_review"] += 1
            print(f"[MANUAL REVIEW] college_id={item.college_id} ({item.college_name}): {res.reason}")
            continue
        if res.status == "failed" or not res.resolved_url:
            counts["failed"] += 1
            print(f"[RESOLVE FAILED] college_id={item.college_id} ({item.college_name}): {res.reason}")
            continue

        scrape = scrape_collegedunia_college(
            college_id=item.college_id,
            collegedunia_url=res.resolved_url,
            fetcher=fetcher,
        )
        store.save_collegedunia_scrape(
            college_id=item.college_id,
            collegedunia_url=scrape.collegedunia_url,
            scrape_status=scrape.status,
            official_website_url=scrape.official_website_url,
            courses=[asdict(c) for c in scrape.courses],
            cutoffs=[asdict(c) for c in scrape.cutoffs_2025_2026],
            cutoff_check_status=scrape.cutoff_check_status,
            cutoff_check_reason=scrape.cutoff_check_reason,
            error_message=scrape.error_message,
        )

        if scrape.status in ("scrape_failed", "blocked_or_robots"):
            counts["failed"] += 1
        else:
            counts["verified_and_scraped"] += 1

        print(
            f"[{scrape.status.upper()}] college_id={item.college_id} | url={scrape.collegedunia_url} "
            f"| official_site={scrape.official_website_url or 'N/A'} | extracted_courses={len(scrape.courses)} "
            f"| cutoff={scrape.cutoff_check_status} ({len(scrape.cutoffs_2025_2026)} links)"
        )

    return counts


def _run_stage5_for_items(
    items: Sequence[CollegeQueueItem],
    store: StateStore,
    fetcher: PoliteHttpFetcher,
    *,
    max_pages: int,
) -> dict[str, int]:
    """Verify and crawl official websites + PDFs for colleges with a Stage 4 official URL."""
    counts = {"crawled": 0, "needs_review": 0, "inaccessible_or_blocked": 0, "skipped_no_url": 0}

    for item in items:
        if not item.official_website_url:
            counts["skipped_no_url"] += 1
            store.save_official_site_crawl(
                college_id=item.college_id,
                official_site_status="needs_review",
                verified_url=None,
                courses=[],
                fees=[],
                pdf_records=[],
                manual_review_notes=["No official_website_url saved from Stage 4; manual lookup needed."],
            )
            print(f"[OFFICIAL SKIPPED] college_id={item.college_id}: no official_website_url from Stage 4.")
            continue

        crawl = crawl_official_website(
            college_id=item.college_id,
            college_name=item.college_name,
            city_name=item.city_name,
            state_name=item.state_name,
            official_website_url=item.official_website_url,
            fetcher=fetcher,
            max_pages=max_pages,
        )
        store.save_official_site_crawl(
            college_id=item.college_id,
            official_site_status=crawl.status,
            verified_url=crawl.verification.final_url,
            courses=[asdict(c) for c in crawl.courses],
            fees=[asdict(f) for f in crawl.fees],
            pdf_records=[asdict(p) for p in crawl.pdf_records],
            manual_review_notes=list(crawl.manual_review_notes),
            coverage_metadata=asdict(crawl.coverage) if crawl.coverage else None,
            error_message=crawl.error_message,
        )

        if crawl.status in ("crawl_ok", "crawl_partial"):
            counts["crawled"] += 1
        elif crawl.status == "needs_review":
            counts["needs_review"] += 1
        else:
            counts["inaccessible_or_blocked"] += 1

        print(
            f"[OFFICIAL {crawl.status.upper()}] college_id={item.college_id} "
            f"| verified_url={crawl.verification.final_url or 'N/A'} "
            f"| pages={crawl.pages_crawled} | pdfs={crawl.pdfs_processed} "
            f"| courses={len(crawl.courses)} | fees={len(crawl.fees)}"
        )

    return counts


def _estimate_stage6_usage(
    items: Sequence[CollegeQueueItem],
    store: StateStore,
    parquet_path: Path,
    pages_cache_dir: Path,
    *,
    model_name: str,
    api_key_set: bool,
    temperature: float,
    max_calls: int,
) -> None:
    """Compute expected Stage 6 Gemini configuration and pre-flight token/cost estimate without API calls."""
    print("=== Stage 6 Expected Gemini Configuration ===")
    print(f"LLM provider          : gemini")
    print(f"Model name            : {model_name}")
    print(f"GEMINI_API_KEY set    : {api_key_set}")
    print(f"Temperature           : {temperature}")
    print(f"Max live calls / run  : {max_calls}")
    print()

    csv_df = (
        pd.read_parquet(
            parquet_path,
            columns=[
                "college_id",
                "course_id",
                "course_name",
                "courses_could_be",
                "level",
                "duplicate_classification",
                "duplicate_group_id",
                "duplicate_diff_details",
            ],
        )
        if parquet_path.exists()
        else pd.DataFrame()
    )

    total_est_in = 0
    total_est_out = 0
    total_calls = 0

    print("=== Stage 6 Pre-Flight Usage Estimate (0 Live Calls Made) ===")
    for item in items:
        chunks = chunk_official_evidence(college_id=item.college_id, pages_cache_dir=pages_cache_dir)
        chunk_chars = sum(len(c.text) for c in chunks)
        est_extract_calls = len(chunks)
        est_extract_in = (chunk_chars // 4) + (est_extract_calls * 260)
        est_extract_out = est_extract_calls * 650

        col_csv = (
            csv_df[csv_df["college_id"] == item.college_id].to_dict("records")
            if not csv_df.empty
            else []
        )
        cd_courses = store.get_scraped_courses(item.college_id)
        off_courses = store.get_official_courses(item.college_id)
        pre_match = match_college_courses(
            college_id=item.college_id,
            csv_records=col_csv,
            collegedunia_courses=cd_courses,
            official_courses=off_courses,
            official_site_reliable=(item.official_site_status == "crawl_ok"),
            provider=None,
        )
        has_external = bool(cd_courses or off_courses)
        ambiguous_cnt = pre_match.ambiguous_pairs_count if has_external else 0
        est_match_calls = math.ceil(ambiguous_cnt / DEFAULT_MATCH_BATCH_SIZE) if ambiguous_cnt > 0 else 0
        est_match_in = ambiguous_cnt * 45 + (est_match_calls * 180)
        est_match_out = ambiguous_cnt * 40

        c_in = est_extract_in + est_match_in
        c_out = est_extract_out + est_match_out
        c_cost = estimate_cost_usd(model_name, c_in, c_out)
        total_est_in += c_in
        total_est_out += c_out
        total_calls += est_extract_calls + est_match_calls

        scrape_note = " (awaiting Stage 4-5 crawl)" if (len(chunks) == 0 and not has_external) else ""
        print(
            f"- college_id={item.college_id} ({item.college_name}): status={item.official_site_status or item.status}{scrape_note} "
            f"| chunks={len(chunks)} | est_calls={est_extract_calls + est_match_calls} | est_in_tokens~{c_in} "
            f"| est_out_tokens~{c_out} | est_cost_usd~${c_cost if c_cost is not None else 'N/A'}"
        )

    tot_cost = estimate_cost_usd(model_name, total_est_in, total_est_out)
    print(
        f"Total estimated calls={total_calls} (cumulative cap={max_calls}), input_tokens~{total_est_in}, "
        f"output_tokens~{total_est_out}, estimated_cost_usd~${tot_cost if tot_cost is not None else 'N/A'}\n"
    )
    if total_calls > max_calls:
        print(
            f"[BUDGET WARNING] Estimated calls ({total_calls}) exceed configured cap ({max_calls}). "
            "Run with --resume so budget exhaustion saves completed colleges cleanly.\n"
        )


def _run_stage6_ai_for_items(
    items: Sequence[CollegeQueueItem],
    store: StateStore,
    parquet_path: Path,
    settings: Settings,
    *,
    provider: LLMProvider | None = None,
    use_mock: bool = False,
    resume: bool = False,
    budget_scope: str | None = None,
    per_run_max_calls: int | None = None,
) -> dict[str, int]:
    """Run Stage 6 AI extraction & matching across selected colleges with a persistent cumulative SQLite budget."""
    scope = budget_scope or ("stage8_mock" if use_mock else "stage8_live")
    use_live_lock = (not use_mock) and (provider is None)
    lock_ctx = ExclusiveRunLock(settings.cache_dir / "stage8_live.lock") if use_live_lock else nullcontext()

    with lock_ctx:
        return _run_stage6_ai_for_items_locked(
            items,
            store,
            parquet_path,
            settings,
            provider=provider,
            use_mock=use_mock,
            resume=resume,
            scope=scope,
            per_run_max_calls=per_run_max_calls,
        )


def _run_stage6_ai_for_items_locked(
    items: Sequence[CollegeQueueItem],
    store: StateStore,
    parquet_path: Path,
    settings: Settings,
    *,
    provider: LLMProvider | None,
    use_mock: bool,
    resume: bool,
    scope: str,
    per_run_max_calls: int | None = None,
) -> dict[str, int]:
    if provider is not None:
        active_provider = provider
        tracker = provider.budget
    else:
        eff_per_run = per_run_max_calls if per_run_max_calls is not None else settings.llm_per_run_call_limit
        tracker = LLMBudgetTracker(
            max_calls=settings.llm_max_calls_per_run,
            per_run_max_calls=eff_per_run,
            ledger=store,
            ledger_scope=scope,
        )
        if use_mock:
            active_provider = MockLLMProvider(
                cache=LLMDiskCache(settings.llm_cache_dir),
                budget=tracker,
            )
        else:
            active_provider = create_llm_provider(settings, budget=tracker, use_cache=True)

    combined_prompt_version = f"{EXTRACTOR_PROMPT_VERSION}+{MATCHER_PROMPT_VERSION}"
    csv_df = (
        pd.read_parquet(
            parquet_path,
            columns=[
                "college_id",
                "course_id",
                "course_name",
                "courses_could_be",
                "level",
                "duplicate_classification",
                "duplicate_group_id",
                "duplicate_diff_details",
            ],
        )
        if parquet_path.exists()
        else pd.DataFrame()
    )

    counts = {
        "completed": 0,
        "partial_budget": 0,
        "skipped_completed": 0,
        "failed": 0,
    }

    for item in items:
        if resume and store.is_ai_college_completed(
            item.college_id,
            model_name=active_provider.model_name,
            prompt_version=combined_prompt_version,
        ):
            counts["skipped_completed"] += 1
            print(
                f"[AI RESUME SKIP] college_id={item.college_id} ({item.college_name}) "
                f"already completed for {active_provider.model_name} ({combined_prompt_version})."
            )
            continue

        if tracker.budget_remaining <= 0:
            counts["partial_budget"] += 1
            print(
                f"[AI BUDGET STOP] Skipping college_id={item.college_id}: "
                f"cumulative budget limit ({tracker.max_calls}) exhausted."
            )
            break

        snap = tracker.snapshot()
        chunks = chunk_official_evidence(
            college_id=item.college_id,
            pages_cache_dir=settings.pages_cache_dir,
        )
        extracted, ext_errors = extract_courses_from_chunks(
            chunks=chunks,
            provider=active_provider,
        )

        col_csv = (
            csv_df[csv_df["college_id"] == item.college_id].to_dict("records")
            if not csv_df.empty
            else []
        )
        cd_courses = store.get_scraped_courses(item.college_id)
        off_courses = store.get_official_courses(item.college_id)
        combined_official = list(off_courses) + [c.model_dump(mode="json") for c in extracted]
        coverage = item.official_coverage or {}
        official_reliable = item.official_site_status == "crawl_ok" and bool(
            coverage.get("adequate_for_deletion", False)
        )

        match_provider = None if (ext_errors and not extracted) else active_provider
        match_rep = match_college_courses(
            college_id=item.college_id,
            csv_records=col_csv,
            collegedunia_courses=cd_courses,
            official_courses=combined_official,
            official_site_reliable=official_reliable,
            provider=match_provider,
        )

        delta = tracker.delta_since(snap)
        hit_budget = any(
            "BUDGET_EXCEEDED:" in str(err) for err in (*ext_errors, *match_rep.warnings)
        )
        has_match_failure = any("LLM disambiguation failed" in str(w) for w in match_rep.warnings)
        if hit_budget:
            stage_status = "partial_budget"
            counts["partial_budget"] += 1
        elif (ext_errors and not extracted and delta["failed_calls"] > 0) or has_match_failure:
            stage_status = "failed"
            counts["failed"] += 1
        else:
            stage_status = "completed"
            counts["completed"] += 1

        all_errors = [*delta["errors"], *[e for e in ext_errors if e not in delta["errors"]]]
        usage_summary = {
            "model_name": active_provider.model_name,
            "prompt_version": combined_prompt_version,
            "stage_status": stage_status,
            **delta,
            "last_run_api_calls": delta["api_calls"],
            "last_run_cache_hits": delta["cache_hits"],
            "last_run_retries_count": delta["retries_count"],
            "last_run_failed_calls": delta["failed_calls"],
            "last_run_input_tokens": delta["input_tokens"],
            "last_run_output_tokens": delta["output_tokens"],
            "last_run_estimated_cost_usd": delta["estimated_cost_usd"],
            "errors": all_errors,
        }

        store.save_ai_stage6_results(
            college_id=item.college_id,
            extracted_courses=[c.model_dump(mode="json") for c in extracted],
            match_results=[asdict(r) for r in match_rep.results],
            counts_by_classification=match_rep.counts_by_classification,
            warnings=list((*ext_errors, *match_rep.warnings)),
            usage_summary=usage_summary,
        )
        print(
            f"[AI {stage_status.upper()}] college_id={item.college_id} | chunks={len(chunks)} "
            f"| extracted={len(extracted)} | calls={delta['api_calls']} | cache_hits={delta['cache_hits']} "
            f"| budget_remaining={delta['budget_remaining']}"
        )
        if hit_budget:
            break

    return counts


def main(argv: Sequence[str] | None = None) -> int:
    """Run queue management or bounded Stage 4 CollegeDunia scraping."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if (args.resume or args.retry_failed) and args.state is not None:
        parser.error("Cannot combine --resume/--retry-failed with --state; please choose one.")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be a positive integer.")
    if args.max_run_calls is not None and args.max_run_calls <= 0:
        parser.error("--max-run-calls must be a positive integer.")
    if args.college_id is not None and args.college_ids is not None:
        parser.error("Provide either --college-id or --college-ids, not both.")

    settings = get_settings()
    ensure_directories(settings)

    db_path = args.db_path or settings.audit_db_path
    parquet_path = args.parquet_path or (settings.output_dir / "cleaned_courses.parquet")

    store = StateStore(db_path=db_path)
    if parquet_path.exists():
        store.populate_from_parquet(parquet_path)

    if args.college_ids:
        requested_ids = [int(part.strip()) for part in args.college_ids.split(",") if part.strip()]
        items = [item for cid in requested_ids if (item := store.get_college(cid)) is not None]
        if args.limit is not None:
            items = items[: args.limit]
        mode_label = f"college_ids={','.join(map(str, requested_ids))}"
    else:
        items = store.select_colleges(
            college_id=args.college_id,
            state=args.state,
            resume=args.resume,
            retry_failed=args.retry_failed,
            limit=args.limit,
        )
        if args.college_id is not None:
            mode_label = f"college_id={args.college_id}"
        elif args.resume and args.retry_failed:
            mode_label = "resume + retry-failed"
        elif args.resume:
            mode_label = "resume: in_progress + pending"
        elif args.retry_failed:
            mode_label = "retry-failed"
        elif args.state is not None:
            mode_label = f"state={args.state}"
        else:
            mode_label = "all statuses"

    if args.scrape_collegedunia or args.scrape_official:
        if len(items) > MAX_STAGE4_BATCH_LIMIT:
            parser.error(
                f"Refusing to scrape {len(items)} colleges in batch mode "
                f"(cap is {MAX_STAGE4_BATCH_LIMIT}). Pass --limit <= {MAX_STAGE4_BATCH_LIMIT} or --college-ids."
            )
        policy = RetryPolicy(max_retries=settings.max_retries)
        with PoliteHttpFetcher(
            cache_pages_dir=settings.pages_cache_dir,
            timeout_seconds=float(settings.request_timeout_seconds),
            rate_limit_delay_seconds=settings.rate_limit_delay_seconds,
            cache_ttl_hours=args.cache_ttl_hours,
            retry_policy=policy,
        ) as fetcher:
            if args.scrape_collegedunia:
                batch_counts = _run_stage4_for_items(items, store, fetcher)
                print(f"\n=== Stage 4 Batch Summary ===\n{batch_counts}\n")
                items = [store.get_college(item.college_id) or item for item in items]
            if args.scrape_official:
                s5_counts = _run_stage5_for_items(
                    items, store, fetcher, max_pages=args.max_official_pages
                )
                print(f"\n=== Stage 5 Batch Summary ===\n{s5_counts}\n")
                items = [store.get_college(item.college_id) or item for item in items]

    if args.estimate_ai:
        key_set = bool(settings.gemini_api_key and settings.gemini_api_key != "your_gemini_api_key_here")
        _estimate_stage6_usage(
            items,
            store,
            parquet_path,
            settings.pages_cache_dir,
            model_name=settings.gemini_model,
            api_key_set=key_set,
            temperature=settings.llm_temperature,
            max_calls=settings.llm_max_calls_per_run,
        )

    if args.run_ai:
        try:
            ai_counts = _run_stage6_ai_for_items(
                items,
                store,
                parquet_path,
                settings,
                use_mock=args.mock_ai,
                resume=args.resume,
                per_run_max_calls=args.max_run_calls,
            )
        except ConcurrentRunLockError as exc:
            print(f"[CONCURRENT RUN BLOCKED] {exc}")
            return 2
        print(f"\n=== Stage 6/8 AI Batch Summary ===\n{ai_counts}\n")

    if args.export_reports:
        selected_ids = [item.college_id for item in items]
        bundle = run_diff_from_storage(
            college_ids=selected_ids,
            store=store,
            parquet_path=parquet_path,
            provider=None,
        )
        export_res = export_audit_workbooks(bundle, output_dir=settings.output_dir)
        print("=== Stage 7 Excel Reports Generated ===")
        print(f"Additions workbook : {export_res.additions_xlsx_path}")
        print(f"Deletions workbook : {export_res.deletions_xlsx_path}")
        print(f"Sheet record counts: {export_res.sheet_counts}\n")

    if args.stage8_reports:
        selected_ids = [item.college_id for item in items]
        bundle = run_diff_from_storage(
            college_ids=selected_ids,
            store=store,
            parquet_path=parquet_path,
            provider=None,
        )
        tag = re.sub(r"[^A-Za-z0-9_-]", "", (args.stage8_tag or "Stage8").strip()) or "Stage8"
        export_res = export_stage8_workbooks(
            bundle,
            output_dir=settings.output_dir,
            additions_filename=f"Course_Additions_{tag}.xlsx",
            deletions_filename=f"Course_Deletions_{tag}.xlsx",
        )
        print("=== Stage 8 Excel Reports Generated ===")
        print(f"Additions workbook : {export_res.additions_xlsx_path}")
        print(f"Deletions workbook : {export_res.deletions_xlsx_path}")
        print(f"Sheet record counts: {export_res.sheet_counts}\n")

    summary = store.get_summary()
    print(format_report(summary, items, mode_label))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
