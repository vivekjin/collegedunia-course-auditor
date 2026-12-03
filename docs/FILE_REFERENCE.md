# Complete File-by-File Project Reference

This document lists **every file and directory** in `collegedunia_automation`, explaining what it is, what it does, and what classes/functions/data it contains—written so a newcomer can navigate the entire codebase effortlessly.

---

## 1. Root Files & Configuration

### [`main.py`](../main.py) *(754 lines)*
- **What it is:** The single command-line entry point (`python main.py ...`) for operating the entire pipeline.
- **How it works:** Parses flags, loads `Settings`, opens `cache/audit.db` via `StateStore`, syncs colleges read-only from `data/output/cleaned_courses.parquet`, runs any requested stages (Stage 4 scraping -> Stage 5 crawling -> Stage 6 AI estimation/execution -> Stage 7/8 Excel export), and prints human-readable queue summaries.
- **Key Functions:**
  - `build_parser()`: Defines all 19 CLI options (`--college-id`, `--college-ids`, `--limit`, `--state`, `--resume`, `--retry-failed`, `--scrape-collegedunia`, `--scrape-official`, `--max-official-pages`, `--cache-ttl-hours`, `--estimate-ai`, `--run-ai`, `--max-run-calls`, `--mock-ai`, `--export-reports`, `--stage8-reports`, `--stage8-tag`, `--db-path`, `--parquet-path`).
  - `format_report()`: Renders `QueueSummary` totals and sample selected colleges.
  - `_run_stage4_for_items()`: Runs `resolve_college_url` + `scrape_collegedunia_college` (enforcing `MAX_STAGE4_BATCH_LIMIT`).
  - `_run_stage5_for_items()`: Runs `crawl_official_website` on colleges where Stage 4 discovered an official URL.
  - `_estimate_stage6_usage()`: Computes pre-flight chunk counts and `ceil(ambiguous_pairs / 15)` matching batches **without making any API calls**.
  - `_run_stage6_ai_for_items()` / `_run_stage6_ai_for_items_locked()`: Acquires `ExclusiveRunLock` for live runs, initializes `LLMBudgetTracker(max_calls=20, per_run_max_calls=...)`, runs `chunk_official_evidence`, `extract_courses_from_chunks`, and `match_college_courses`, and persists per-college outcomes into SQLite.
  - `main()`: Validates CLI flags (`--max-run-calls > 0`, `--limit > 0`), orchestrates stages, and returns exit status (`0` success, `2` if blocked by concurrent lock).

### [`README.md`](../README.md)
- Main beginner handbook, pipeline diagram, setup steps, CLI cookbook, and quick overview.

### [`requirements.txt`](../requirements.txt) *(20 lines)*
- Pins all Python packages by stage:
  - *Data & Testing:* `pandas`, `openpyxl`, `pydantic`, `python-dotenv`, `pytest`, `pyarrow`
  - *Scraping & PDFs:* `httpx`, `beautifulsoup4`, `lxml`, `rapidfuzz`, `pymupdf`
  - *AI Integration:* `google-genai`

### [`.env.example`](../.env.example) *(15 lines) & `.env` *(secret local copy)*
- Defines environment variables (`LLM_PROVIDER`, `GEMINI_API_KEY`, `GEMINI_MODEL=gemini-3.8-flash`, `LLM_TEMPERATURE=0.0`, `LLM_MAX_CALLS_PER_RUN=20`, `LLM_TIMEOUT_SECONDS=45`, `REQUEST_TIMEOUT_SECONDS=20`, `RATE_LIMIT_DELAY_SECONDS=1.5`, `MAX_RETRIES=3`, `HEADLESS_BROWSER=true`).
- `.env` holds your real `GEMINI_API_KEY` locally and is excluded from Git by `.gitignore`.

### [`.gitignore`](../.gitignore) *(17 lines)*
- Prevents committing `.venv/`, `__pycache__/`, `.pytest_cache/`, `.env`, `cache/`, `data/output/`, `logs/`, `*.log`, `*.parquet`, and `*.xlsx`.

---

## 2. Core Configuration & Shared Models (`src/`)

| File | Lines | Purpose & Contents |
| :--- | :--- | :--- |
| [`src/__init__.py`](../src/__init__.py) | 1 | Marks `src` as a Python package. |
| [`src/config.py`](../src/config.py) | 97 | Defines frozen `Settings` dataclass, `_parse_bool()`, `get_settings()` (reads `.env` + `os.getenv`), and `ensure_directories()`. Holds all file paths, `target_cutoff_years=(2025, 2026)`, scraping limits, and LLM config (`gemini-3.8-flash`, `llm_max_calls_per_run=20`, `llm_per_run_call_limit`). |
| [`src/models.py`](../src/models.py) | 101 | Defines shared Pydantic models and type aliases (`StudyMode`, `AuditAction`, `SourceType`): `CourseRecord`, `YearWiseFee`, `EvidenceItem`, `ExtractedCourse`, `CutoffLink`, and `CourseDiffRecord`. Strips whitespace and validates positive IDs, non-negative fees, and year ranges. |

---

## 3. Data Ingestion & Cleaning (`src/ingestion/`)

| File | Lines | Purpose & Contents |
| :--- | :--- | :--- |
| [`src/ingestion/__init__.py`](../src/ingestion/__init__.py) | 11 | Re-exports `clean_and_export`, `clean_dataframe`, `inspect_raw_dataframe`, and `load_raw_csv`. |
| [`src/ingestion/csv_loader.py`](../src/ingestion/csv_loader.py) | 140 | **Read-only raw CSV reader & inspector.** Expects `EXPECTED_RAW_COLUMNS` (`18` columns including blank tail renamed to `Unnamed: 17`) and recognizes `PLACEHOLDER_NA_TOKENS` (`#N/A`, `NULL`, `N/A`, `NA`, `NONE`, `NAN`). `load_raw_csv()` reads all cells strictly as strings (`dtype=str`, `keep_default_na=False`). `_infer_value_profile()` + `inspect_raw_dataframe()` report raw column types, empty counts, placeholders, and unique value counts before any transformation. |
| [`src/ingestion/cleaner.py`](../src/ingestion/cleaner.py) | 568 | **Non-destructive cleaner & anomaly auditor.** Contains `CleaningResult` dataclass, `_append_flag()`, `_record_transformations()`, `_classify_same_mode_duplicates()`, `clean_dataframe()`, and `clean_and_export()`. Normalizes spaces (`TEXT_COLUMNS_TO_TRIM`), detects Excel-corrupted fee dates (`Jan-17`), `#N/A` placeholders, zero durations/fees, invalid years, and duplicate groups (`exact_duplicate` vs `conflicting_record`). Writes `cleaned_courses.parquet`, `data_quality_report.json`, `anomalies_review.csv`, and `transformation_log.csv` while keeping all `364,080` rows. |

---

## 4. State Persistence & Diff Engine (`src/audit/`)

| File | Lines | Purpose & Contents |
| :--- | :--- | :--- |
| [`src/audit/__init__.py`](../src/audit/__init__.py) | 35 | Re-exports `StateStore`, `ExclusiveRunLock`, `ConcurrentRunLockError`, `CollegeQueueItem`, `QueueSummary`, `build_college_diff`, `run_diff_from_storage`, `assess_source_coverage`, and diff/summary dataclasses. |
| [`src/audit/state_store.py`](../src/audit/state_store.py) | 1823 | **SQLite checkpoint engine & concurrency guard.** Defines `ConcurrentRunLockError`, `ExclusiveRunLock` (OS file lock preventing overlapping live runs), `CollegeQueueItem`, `QueueSummary`, and `StateStore`. Uses `WAL` mode, `busy_timeout=5000`, and `BEGIN IMMEDIATE` transactions. Key methods: queue population (`populate_colleges`, `populate_from_parquet`), resume selection (`select_colleges`, `recover_interrupted`), Stage 4/5 storage (`save_resolution_result`, `save_collegedunia_scrape`, `save_official_site_crawl`), Stage 6 persistence (`save_ai_stage6_results`, `save_ai_usage_log`, `is_ai_college_completed`), and atomic budget ledger (`get_or_init_budget_ledger`, `reserve_budget_slot`, `record_budget_outcome`). |
| [`src/audit/diff_engine.py`](../src/audit/diff_engine.py) | 1799 | **Three-source audit comparison engine.** Defines `DiffClassification` (all 8 categories) and dataclasses `SourceCoverageAssessment`, `EvidenceLogRecord`, `CourseAdditionRow`, `CourseDeletionRow`, `ManualReviewRow`, `CollegeDiffSummary`, `FeeEntryRow`, `AIUsageRow`, and `AuditDiffBundle`. Helpers: `_is_combined_multi_subject_label()` (guards multi-subject CollegeDunia labels), `_split_csv_degree_spec()`, `assess_source_coverage()` (strict deletion gate), `_build_missing_field_flags()` (`study_mode_unknown`, `fees_missing`, `billing_period_unknown`), `_merge_official_metadata()`, `_format_fee_summary()`, `build_college_diff()`, and `run_diff_from_storage()`. Strictly keeps CollegeDunia-only candidates out of `Course_Additions`. |

---

## 5. Scrapers & PDF Parsing (`src/scrapers/`)

| File | Lines | Purpose & Contents |
| :--- | :--- | :--- |
| [`src/scrapers/__init__.py`](../src/scrapers/__init__.py) | 50 | Re-exports Stage 4 URL resolver, Stage 4 CollegeDunia scraper, Stage 5 official site crawler, and Stage 5 PDF extractor symbols. |
| [`src/scrapers/college_url_resolver.py`](../src/scrapers/college_url_resolver.py) | 373 | **Strict identity-verified CollegeDunia URL finder.** Uses `_CITY_ALIASES` / `_CITY_TEXT_ALIASES` and `_PROFILE_URL_RE`. `resolve_college_url()` inspects public directory URLs (`_directory_urls_for_college`), ranks candidate links (`_extract_profile_candidates`), fetches each page, checks both RapidFuzz name match (`_name_similarity`) and city/state text (`_verify_location`), and classifies as `verified`, `needs_review`, or `failed` (`CandidateIdentityCheck`, `CollegeResolutionResult`). Never guesses URLs from `college_id`. |
| [`src/scrapers/collegedunia.py`](../src/scrapers/collegedunia.py) | 713 | **CollegeDunia HTML extractor.** Dataclasses: `ScrapedCourseItem`, `ScrapedCutoffItem`, `CollegeDuniaScrapeResult`. `scrape_collegedunia_college()` parses overview + `/courses-fees` + `/cutoff` pages, extracts courses (`_extract_courses`), discovers official website links (`_extract_official_website`, filtering `_SOCIAL_OR_APP_DOMAINS`), extracts 2025/2026 cutoffs (`_extract_2025_2026_cutoffs`), politely checks cutoff destinations (`_validate_cutoff_links` -> `valid`/`broken`/`inaccessible`/`not_checked`), and preserves `parent_category`, `course_slug`, `page_context`, and conservative `study_mode`. |
| [`src/scrapers/official_site.py`](../src/scrapers/official_site.py) | 2206 | **Official website verifier, bounded crawler & parser.** Dataclasses: `OfficialVerificationResult`, `CrawlCoverageMetadata`, `OfficialCourseRecord`, `OfficialFeeRecord`, `OfficialPdfRecord`, `OfficialSiteCrawlResult`, `ProgrammeLabelAnalysis`. Key components: `verify_official_website()` (`_expand_college_aliases` for IIT/NIT/acronyms), `crawl_official_website()` (bounded BFS ranked by `_score_priority_link()` avoiding feedback/ceremony/allotment docs), `strip_administrative_qualifiers()` (`(AIDED)`, `(S.F)`), `split_degree_and_specialization()`, `analyze_programme_label()` (guards umbrella labels), `normalize_year_prefix_course_name()`, `normalize_academic_course_name()`, `classify_fee_table_entry()` (separates tuition vs cohorts/totals/deposits/subjects), `_should_extract_table_fee_cell()` (rejects course codes/credits/marks/bond stamps), `_extract_courses_from_html()`, and `_extract_courses_and_fees_from_pdf()`. |
| [`src/scrapers/pdf_extractor.py`](../src/scrapers/pdf_extractor.py) | 289 | **PyMuPDF PDF text, table & OCR scanner.** Dataclasses: `PdfPageContent`, `PdfExtractionResult`. `extract_pdf_bytes()` reads PDFs page-by-page (`1`-indexed), detects encrypted/corrupt PDFs, extracts text and structured tables, flags low-text image pages (`< 35` chars), invokes optional `default_tesseract_ocr_runner()`, and marks missing or `< 60%` confidence OCR pages with `needs_manual_review=True`. |

---

## 6. Hybrid AI & Budget Guardrails (`src/ai/`)

| File | Lines | Purpose & Contents |
| :--- | :--- | :--- |
| [`src/ai/__init__.py`](../src/ai/__init__.py) | 51 | Re-exports schemas, LLM providers, budget tracker, disk cache, course extractor, and course matcher APIs. |
| [`src/ai/llm_provider.py`](../src/ai/llm_provider.py) | 712 | **Vendor-neutral LLM layer with budget & cache guarantees.** Key classes: `TokenUsage`, `LLMBudgetExceededError`, `LLMBudgetTracker` (thread-safe `RLock`, enforces **both** global SQLite cap `max_calls=20` and `per_run_max_calls`, never refunds failed calls, `snapshot()`/`delta_since()`), `LLMCallResult`, `LLMDiskCache` (content-hashed JSON files under `cache/llm/`), `LLMProvider` (abstract base), `GeminiProvider` (`google-genai` structured output, retry loop reserving slots per attempt before HTTP, safe non-secret errors), `MockLLMProvider` (zero-cost deterministic offline responder), and `create_llm_provider()`. Includes `estimate_cost_usd()` returning `None` (`N/A`) for `gemini-3.8-flash` until official pricing is verified. |
| [`src/ai/course_extractor.py`](../src/ai/course_extractor.py) | 437 | **Evidence-grounded chunk extractor.** Pydantic schemas: `YearWiseFeeEntry`, `ExtractedCourseEntry`, `ChunkExtractionOutput`; plus `EvidenceChunk`. `chunk_official_evidence()` cleans cached HTML/PDF text (`_clean_html_for_llm`, `_chunk_text`), excludes irrelevant/allotment docs (`_is_relevant_chunk`, `_score_chunk_asset`), and builds bounded chunks. `extract_courses_from_chunks()` enforces `EXTRACTOR_SYSTEM_PROMPT` and calls `_verify_evidence_grounding()` to flag any output lacking a verbatim chunk match. |
| [`src/ai/course_matcher.py`](../src/ai/course_matcher.py) | 974 | **Hybrid RapidFuzz + batched LLM matcher.** Schemas: `AmbiguousPairDecision`, `BatchMatchDecisions`; dataclasses: `CourseMatchResult`, `CourseMatchReport`. Helpers: `normalize_course_signature()`, `_modes_conflict()`, `_targets_equivalent()`, `_targets_uncertain_equivalent()`. `match_college_courses()` resolves clear matches deterministically (`>= 92%`), flags attribute/level/specialization conflicts, and sends up to **15** ambiguous pairs per LLM call under `MATCHER_SYSTEM_PROMPT`. |

---

## 7. Excel Reporting (`src/reporting/`)

| File | Lines | Purpose & Contents |
| :--- | :--- | :--- |
| [`src/reporting/__init__.py`](../src/reporting/__init__.py) | 5 | Re-exports `ExcelExportResult`, `export_audit_workbooks`, and `export_stage8_workbooks`. |
| [`src/reporting/excel_exporter.py`](../src/reporting/excel_exporter.py) | 600 | **Multi-sheet Excel formatter & safe writer.** Defines `ExcelExportResult`, styling constants, `DATA_DICTIONARY_ROWS`, `_write_formatted_sheet()` (header styling `#1F3A5F`, auto-width columns, frozen header row, AutoFilter, zebra striping), `_add_common_sheets()` (`Summary`, `Manual_Review`, `Evidence_Log`, `Fee_Entries`, `AI_Usage_Report`, `Data_Dictionary`), `_safe_save_workbook()` (temp-file atomic save with locked-file timestamp fallback), `export_audit_workbooks()`, and `export_stage8_workbooks()` (adds `Course_Additions_<TAG>.xlsx` & `Course_Deletions_<TAG>.xlsx`). |

---

## 8. Shared Utilities (`src/utils/`)

| File | Lines | Purpose & Contents |
| :--- | :--- | :--- |
| [`src/utils/__init__.py`](../src/utils/__init__.py) | 1 | Package marker. |
| [`src/utils/logger.py`](../src/utils/logger.py) | 44 | Configures `get_logger()` with `%Y-%m-%d %H:%M:%S` stdout + optional UTF-8 file handlers without duplicate handlers. |
| [`src/utils/retry.py`](../src/utils/retry.py) | 108 | Defines `HttpOutcomeCategory` (11 explicit states), `RETRYABLE_CATEGORIES` (`429`, `5xx`, `timeout`, `network_error`), `RetryPolicy`, `classify_http_status()`, `classify_exception()`, `compute_backoff_delay()` (supports `Retry-After`), and `run_with_retry()`. |
| [`src/utils/browser.py`](../src/utils/browser.py) | 700 | Implements `FetchResult`, `BinaryFetchResult`, `_slugify_url_for_cache()`, `detect_bot_or_captcha_block()` (stops cleanly without solving Cloudflare/Turnstile/hCaptcha/reCAPTCHA), `RobotsChecker` (enforces standard + `*` wildcard `Disallow:` rules per host), `HostRateLimiter` (thread-safe per-host delay), and `PoliteHttpFetcher` (context manager combining `httpx`, robots, backoff retries, and cached HTML/PDF + `.meta.json` storage under `cache/pages/`). |

---

## 9. Automated Test Suite (`tests/`) — 75 Offline Tests

All tests run cleanly offline using synthetic/temp directories (`tmp_path`) or read-only checks on existing cached/Parquet files—making **zero** live network or Gemini API calls:

| Test File | Lines | What It Verifies |
| :--- | :--- | :--- |
| [`tests/__init__.py`](../tests/__init__.py) | 1 | Test package marker. |
| [`tests/test_stage1_setup.py`](../tests/test_stage1_setup.py) | 104 | `Settings` paths/folder creation, `CourseRecord`/`ExtractedCourse`/`CourseDiffRecord` Pydantic validation, non-duplicate logger handlers (`4` tests). |
| [`tests/test_csv_loader.py`](../tests/test_csv_loader.py) | 215 | Raw string inspection, non-destructive preservation of anomalies & Excel dates, duplicate grouping (`exact` vs `conflicting`), and full read-only integration against the real 72 MB CSV (`3` tests). |
| [`tests/test_state_store.py`](../tests/test_state_store.py) | 225 | SQLite schema at 20,658-college scale, status transitions & `--resume`, non-reset on repeated Parquet sync, transaction rollback, CLI reporting flags, and real Parquet integration (`6` tests). |
| [`tests/test_collegedunia_scraper.py`](../tests/test_collegedunia_scraper.py) | 416 | Directory URL discovery + name/location verification, `needs_review` on mismatches, course/slug/parent-category extraction, 2025/2026 cutoff validation vs `404`/`403`, retry vs no-retry rules, `robots.txt`, CAPTCHA stop, and Stage 4 SQLite persistence (`7` tests). |
| [`tests/test_official_site.py`](../tests/test_official_site.py) | 818 | Degree/specialization splitting, PyMuPDF text/table/scanned PDF detection, official crawl & redirect/domain rejection, URL normalization & crawl coverage states, Roman numerals, `(AIDED)`/`(S.F)` qualifiers, fee classification, and Stage 5 SQLite isolation (`13` tests). |
| [`tests/test_matcher.py`](../tests/test_matcher.py) | 332 | `LLMDiskCache`, budget guard, mocked Gemini retries + key safety, verbatim evidence grounding, hybrid matching classifications + Stage 2 conflicts, and offline cached AVVM/IITH Stage 6 integration (`5` tests). |
| [`tests/test_diff_engine.py`](../tests/test_diff_engine.py) | 889 | Complete vs incomplete coverage gating (`possible_deletion` safety), deduplication, Excel formatting & idempotency, real AVVM/IITH export verification, cross-source additions, fee separation, umbrella labels, and 4-tier review labels (`11` tests). |
| [`tests/test_stage8_prep.py`](../tests/test_stage8_prep.py) | 2513 | Stage 8 schema upgrades, cumulative budget across `--resume` & retries, Stage 8A.1–8A.4 fixes (strict official-only `Course_Additions`, missing-field flags, `CD_Unverified_Candidates`, OCR handling, MAMC `robots.txt` & surety bond rules, Symbiosis code/feedback filtering, Fergusson notices), Stage 8B estimator batch ceiling `ceil(n/15)`, live lock, `gemini-3.8-flash` SDK schema compatibility, and Stage 8B.1 global vs per-run concurrency/retry/cache tests (`26` tests). |

---

## 10. Runtime Data, Cache & Report Artifacts (`data/`, `cache/`, `logs/`)

### Input (`data/input/`)
- [`data/input/customise_course.csv`](../data/input/customise_course.csv): Read-only master spreadsheet (**71.9 MB**, `364,080` rows, `18` columns, `20,658` colleges). **Never modified by any script.**

### Generated Outputs (`data/output/`)
- `cleaned_courses.parquet`: Cleaned, non-destructive Parquet copy (`364,080` rows preserved) with `quality_flags` and duplicate classifications.
- `data_quality_report.json`: Complete JSON summary of raw column profiles, anomaly flag counts, duplicate group stats, and transformation counts.
- `anomalies_review.csv` & `transformation_log.csv`: Exported spreadsheets of flagged anomalous CSV rows and the `9,813` cell-level normalizations applied during Stage 2.
- Versioned Excel audit pairs (`Course_Additions*.xlsx` & `Course_Deletions*.xlsx`):
  - `Course_Additions.xlsx` / `Course_Deletions.xlsx`: Default Stage 7 baseline reports.
  - `Course_Additions_Stage7_3.xlsx` / `Course_Deletions_Stage7_3.xlsx`: Stage 7.3 normalization milestone outputs.
  - `Course_Additions_Stage8.xlsx` / `Course_Deletions_Stage8.xlsx`: Initial Stage 8 pre-remediation reports.
  - `Course_Additions_Stage8A4.xlsx` / `Course_Deletions_Stage8A4.xlsx`: Cleanest 5-college verified offline benchmark reports (Symbiosis, Fergusson, MAMC, AVVM, IIT Hyderabad after Stage 8A.4 precision fixes).
  - `Course_Additions_Stage8B_AVVM_Pilot.xlsx` / `Course_Deletions_Stage8B_AVVM_Pilot.xlsx`: Initial AVVM live pilot run (`gemini-2.5-flash` 404).
  - `Course_Additions_Stage8B_AVVM_Retry.xlsx` / `Course_Deletions_Stage8B_AVVM_Retry.xlsx`: AVVM live retry (`gemini-3.8-flash` 503 before Stage 8B.1 per-run fix).
  - `Course_Additions_Stage8B2_AVVM.xlsx` / `Course_Deletions_Stage8B2_AVVM.xlsx`: Controlled AVVM live validation after Stage 8B.1 (`--max-run-calls 2` cleanly capped attempts before `503` retry #3).

### Cache & Lock Directories (`cache/`, `logs/`)
- `cache/audit.db`: Master SQLite database (12 tables storing the 20,658-college queue, scraped evidence, AI results, and `10/20` cumulative API budget ledger).
- `cache/pages/<college_id>/`: Cached HTML pages, downloaded PDFs, and `.meta.json` provenance metadata for audited colleges (folders present: `1`, `13`, `666`, `1284`, `9127`, `10720`, `25356`, plus `_shared` for cached `robots.txt`/directory pages).
- `cache/llm/`: Directory storing content-hashed JSON responses from Gemini/Mock calls (currently empty: `0` files).
- `cache/stage8_live.lock`: OS process lock file used by `ExclusiveRunLock` to block accidental concurrent live Stage 8 executions.
- `logs/`: Destination folder for optional file-backed log output (`get_logger(name, log_file=...)`).
