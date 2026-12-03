# How CollegeDunia Course Auditor Agent Works (Beginner's Deep-Dive Guide)

This guide explains **everything that happens behind the scenes**—no prior familiarity with web scraping, LLMs, or audit engines required.

---

## 1. The Problem This Project Solves

Your input file [`data/input/customise_course.csv`](../data/input/customise_course.csv) contains **364,080 course records** covering **20,658 colleges** across **35 states** and **1,234 cities**. In real-world education portals:

- Colleges launch new programs (`M.Sc Data Science`), rename degrees (`BE CSE` -> `B.Tech Computer Science and Engineering`), or close old ones.
- Raw CSV spreadsheets accumulate messy data: `#N/A` fees, corrupted Excel dates (`Jan-17` instead of fee timestamps), missing education levels, and accidental duplicate rows with conflicting fees.
- Websites may block bots, list stakeholder feedback PDFs next to fee structures, or confuse curriculum course codes (`201`, `1050`) with tuition fees.

**How this system solves it safely:**
Instead of scraping blindly or asking an AI to guess answers, the pipeline uses **three independent sources of truth**—**(1) CSV**, **(2) CollegeDunia**, and **(3) Official College Websites/PDFs**—stores every piece of proof in SQLite, and applies strict conservative rules before recommending any addition, deletion, or manual check.

---

## 2. End-to-End Architecture & Lifecycle

```mermaid
flowchart TD
    CSV[("data/input/customise_course.csv<br/>364,080 rows (READ-ONLY)")] --> S2["Stage 2: Non-Destructive Cleaner<br/>(cleaner.py + csv_loader.py)"]
    S2 --> PQ[("data/output/cleaned_courses.parquet<br/>364,080 rows preserved")]
    S2 --> QREP["data_quality_report.json<br/>anomalies_review.csv<br/>transformation_log.csv"]

    PQ --> S3["Stage 3: Work Queue Sync<br/>(state_store.py)"]
    S3 --> DB[("cache/audit.db<br/>20,658 colleges")]

    DB --> S4["Stage 4: CollegeDunia Resolver & Scraper<br/>(college_url_resolver.py + collegedunia.py)"]
    S4 -->|Discovers & verifies profile| S5["Stage 5: Official Website & PDF Crawler<br/>(official_site.py + pdf_extractor.py)"]
    S4 & S5 -->|Respects robots.txt & host delays| NET["PoliteHttpFetcher<br/>(browser.py + retry.py)"]
    NET --> PAGES[("cache/pages/<college_id>/<br/>HTML + PDF + .meta.json")]

    PAGES --> S6["Stage 6: Bounded Hybrid AI<br/>(course_extractor.py + course_matcher.py)"]
    DB <-->|Atomic slot check & ledger| S6
    S6 <--> LLMCACHE[("cache/llm/<br/>Content-hashed JSON cache")]

    DB --> S7["Stage 7: Three-Source Diff Engine<br/>(diff_engine.py)"]
    S7 --> S8["Stage 8: Excel Workbook Exporter<br/>(excel_exporter.py)"]
    S8 --> XLSX[("Course_Additions*.xlsx<br/>Course_Deletions*.xlsx")]
```

---

## 3. Stage-by-Stage Walkthrough

### Stage 1 — Configuration, Data Models & Logging
- **`src/config.py`** resolves paths relative to the repository root, reads optional environment variables from `.env`, and returns an immutable `Settings` object (`llm_max_calls_per_run=20`, `gemini_model="gemini-3.8-flash"`, `rate_limit_delay_seconds=1.5`, `max_retries=3`, etc.).
- **`src/models.py`** defines strict **Pydantic** contracts (`CourseRecord`, `ExtractedCourse`, `YearWiseFee`, `EvidenceItem`, `CutoffLink`, `CourseDiffRecord`) so malformed IDs, negative fees, or invalid study modes are caught immediately.
- **`src/utils/logger.py`** configures UTF-8 console + file logging without duplicating handlers across repeated imports.

### Stage 2 — Read-Only Raw CSV Inspection & Cleaning
Why didn't we just load the CSV normally with `pd.read_csv()`? Because standard Pandas auto-converts `"#N/A"` or `"NULL"` into `NaN` silently before you can audit what went wrong.
1. `load_raw_csv()` opens `data/input/customise_course.csv` with `dtype=str` and `keep_default_na=False` so every raw byte is inspected untouched.
2. `inspect_raw_dataframe()` profiles every single column (`18` total columns, including the trailing blank header renamed to `Unnamed: 17`), empty counts, and placeholder tokens.
3. `clean_dataframe()` normalizes surrounding/duplicate spaces, converts placeholder strings to `NA` (preserving raw values in sibling `*_raw` columns), and adds audit flags instead of deleting anything:
   - Observed totals on the real dataset: **364,080 input rows -> 364,080 cleaned rows (0 rows deleted)**.
   - **24,749 rows flagged** (`LEVEL_MISSING`: 14,978; `DURATION_ZERO`: 9,398; `FEES_EXCEL_NA`: 765; `ACADEMIC_YEAR_MISSING`: 512; `FEES_TYPE_MISSING`: 392; `FEES_TYPE_LITERAL_NULL`: 244; `ACADEMIC_YEAR_ZERO`: 204; Excel date corruptions like `Jan-17`: 103; etc.).
   - Duplicate detection (`_classify_same_mode_duplicates`) groups `(college_id, course_name, courses_could_be)` into `exact_duplicate` (**285 groups / 570 rows**) and `conflicting_record` (**111 groups / 222 rows**).
   - Outputs [`cleaned_courses.parquet`](../data/output/cleaned_courses.parquet), [`data_quality_report.json`](../data/output/data_quality_report.json), [`anomalies_review.csv`](../data/output/anomalies_review.csv), and [`transformation_log.csv`](../data/output/transformation_log.csv) (9,813 transformation records).

### Stage 3 — SQLite Queue & Persistent Checkpointing (`cache/audit.db`)
Auditing 20,658 colleges cannot happen in a single uninterrupted run. `StateStore` (`src/audit/state_store.py`) manages a WAL-mode SQLite database with `BEGIN IMMEDIATE` transactional safety:
- `populate_from_parquet()` inserts new colleges as `pending` while **preserving** already-completed or in-progress work (`ON CONFLICT DO NOTHING` / non-destructive sync).
- `--resume` picks up `pending` and interrupted `in_progress` colleges without re-doing finished work.
- Stage 4/5 updates write scraped records without prematurely marking the full audit `completed`.
- All AI budget counters and per-college AI usage logs live in SQLite (`ai_budget_ledger`, `ai_usage_logs`) so stopping and restarting across days never forgets spent calls.

### Stage 4 — Polite CollegeDunia Discovery & Scraping
How do we find a college on `collegedunia.com` **without guessing URLs**?
1. **`college_url_resolver.py` NEVER guesses** `https://collegedunia.com/college/<college_id>-...`. Instead, it looks up public CollegeDunia city/state directory pages (`_CITY_ALIASES` handles `Bangalore`/`Bengaluru`, `Kochi`/`Ernakulam`, etc.), extracts candidate profile links, fetches the candidate page, and checks **both college name similarity (RapidFuzz) and city/state presence**.
   - Strong verified match -> `status="verified"`.
   - Uncertain match -> `status="needs_review"` (never silently accepted).
2. **`collegedunia.py`** fetches `/courses-fees` and `/cutoff` tabs via `PoliteHttpFetcher`:
   - Extracts each course's name, course slug, link URL, fee/duration text, parent heading (`parent_category`), surrounding text (`page_context`), and explicit `study_mode` (only when unambiguously supported by headings/cells).
   - Extracts **the college's official website link** from JSON-LD metadata or official external anchors (ignoring social media / app store domains).
   - Extracts **2025 & 2026 cutoff links** (ignoring generic admissions announcements) and politely validates up to `max_checks` unique cutoff URLs (`valid`, `broken`, `inaccessible`, `not_checked`).
3. **`utils/browser.py` (`PoliteHttpFetcher`) & `utils/retry.py`**:
   - Reads and caches `robots.txt` per host, including wildcard (`*` and `$`) `Disallow:` rules that Python's built-in `RobotFileParser` misses.
   - Enforces thread-safe per-host spacing (`HostRateLimiter`, default `1.5s` delay).
   - Retries only transient failures (`429`, `5xx`, timeouts, network errors) with exponential backoff + jitter; **never retries or bypasses** `403`, `404`, `robots_disallowed`, or CAPTCHA/Turnstile/Cloudflare challenges.
   - Saves every fetched HTML/PDF and `.meta.json` under `cache/pages/<college_id>/` with configurable freshness (`--cache-ttl-hours`, default `24h`).

### Stage 5 — Official College Website & PDF Crawler
Once Stage 4 discovers an official website link, Stage 5 treats the **college's own domain** as the primary authoritative source:
1. **Identity Verification (`verify_official_website`)**: Confirms the URL opens without unrelated-domain redirects and matches college name/acronym aliases (`IIT`, `NIT`, etc.) on the homepage.
2. **Priority Crawl (`crawl_official_website`)**: Crawls up to `--max-official-pages` (default `12`) internal HTML pages and prioritized PDFs using `_score_priority_link()`:
   - **High priority:** curriculum, programmes, courses offered, departments, prospectus, tuition/fee structures.
   - **Filtered / deprioritized:** stakeholder feedback forms, analysis/ATR documents, convocation notices, tender circulars, hostel/exam notices, external counselling allotment PDFs.
   - **Coverage tracking (`CrawlCoverageMetadata`):** Records `crawl_ok` vs `crawl_partial`, `hit_page_limit`, `hit_pdf_limit`, `relevant_pages_remaining`, and `inaccessible_dept_pages` so Stage 7 knows whether deletion checks are safe.
3. **PDF & OCR Extraction (`pdf_extractor.py`)**:
   - Uses PyMuPDF (`pymupdf`) to extract page-by-page text and tables (`1`-indexed page numbers preserved).
   - Detects image-only scanned pages (`char_count < 35` + images). If local Tesseract OCR is installed and returns high confidence (`>= 85%`), uses it; if OCR confidence `< 60%` (`ocr_unreliable`) or Tesseract is absent (`ocr_unavailable`), flags `needs_manual_review=True` and **blocks deletions** for that college.
4. **Domain-Specific Precision Rules (`official_site.py`)**:
   - Strips administrative funding tags (`(AIDED)`, `(S.F)`) into normalized names without erasing original raw titles.
   - Cautiously handles leading Roman year prefixes (`II B.COM` when backed by year/fee tables) vs degree numbers (`M.Sc Part II`, `LL.B III`).
   - Distinguishes genuine fee tables (requiring currency/fee column evidence, rejecting syllabus course codes, credit points, or bond stamp paper amounts like `Rs. 100` stamp paper) via `classify_fee_table_entry()` into 6 explicit fee classes.
   - Prevents navigation links (`"click here to view LL.B. Program structure"`), admission round notices (`"2nd Round Notice"`), and category headings from polluting `official_courses`.

### Stage 6 — Hybrid AI Extraction & Batch Matching (`src/ai/`)
When rule-based HTML/PDF parsers encounter unstructured brochures or borderline course titles, Stage 6 steps in safely:
1. **Chunking & Prioritization (`course_extractor.py`)**:
   - `chunk_official_evidence()` cleans HTML/PDF pages cached locally on disk, filters out irrelevant pages and external allotment lists, ranks fee structures/program catalogues highest (`_score_chunk_asset`), and slices content into bounded chunks.
   - Sends each chunk to `LLMProvider.generate_structured(...)` expecting a strict Pydantic JSON response (`ChunkExtractionOutput`).
   - `_verify_evidence_grounding()` checks that the AI's quoted `evidence_snippet` **actually exists verbatim** in the chunk text; if missing, flags `needs_manual_review=True`.
   - Prompt explicitly forbids inventing study modes, durations, or annual billing periods (`billing_period="unknown"` if unspecified).
2. **Hybrid Course Matching (`course_matcher.py`)**:
   - First runs deterministic matching using `normalize_course_signature()` + **RapidFuzz**.
   - High-confidence matches (`>= 92%` compatible degree/level/mode) are resolved **at zero LLM cost** (`exact_match`).
   - Only genuine borderline/ambiguous pairs (`_targets_uncertain_equivalent`) are grouped into batches of up to **15 pairs per LLM call** (`BatchMatchDecisions`) and evaluated against `MATCHER_SYSTEM_PROMPT`.
3. **Budget & Concurrency Safety (`llm_provider.py` + `state_store.py`)**:
   ```text
   Before every HTTP call (including retries):
     1. Check LLMDiskCache (cache/llm/) -> Cache hits cost 0 calls!
     2. Acquire ExclusiveRunLock (cache/stage8_live.lock) -> Blocks 2 concurrent live runs.
     3. Inside LLMBudgetTracker._lock:
        - Check per-run cap (--max-run-calls / LLM_PER_RUN_CALL_LIMIT).
        - Atomically increment SQLite ai_budget_ledger (BEGIN IMMEDIATE) up to max_calls=20.
        - If either limit is exhausted -> raise LLMBudgetExceededError BEFORE any HTTP request!
     4. Send Gemini SDK request -> On 5xx/429 error, reserve retry slot FIRST; never refund failures.
   ```

### Stage 7 — Three-Source Diff Engine (`src/audit/diff_engine.py`)
Combines Stage 2 (`cleaned_courses.parquet` including Stage 2 conflicts), Stage 4 (`scraped_courses` & `scraped_cutoffs`), Stage 5 (`official_courses`, `official_fees`, `official_pdf_evidence`), and Stage 6 (`ai_extracted_courses`, `course_match_results`) into 8 classifications:

1. `confirmed_match` — Deterministic match (`RapidFuzz >= 92%`) with compatible level & study mode.
2. `equivalent_different_naming` — Same course confirmed semantically equivalent across phrasing variants (e.g. `BE CSE` vs `B.Tech CSE`).
3. `possible_addition` — Present externally, absent from CSV (subject to Official-Only gate for `Course_Additions` sheet!).
4. `possible_deletion` — CSV course absent from BOTH verified complete official site AND CollegeDunia.
5. `different_specialization` — Same degree, different specialization.
6. `different_degree_level` — Subject overlaps across different level (e.g., UG vs PG vs PhD).
7. `conflicting_information` — Attribute conflict (mode/duration/Stage 2 CSV duplicate conflict).
8. `manual_review` — Insufficient coverage, scanned PDFs, unverified fees/modes, combined umbrella labels, or borderline ambiguity.

#### Critical Business Rules Enforced by Stage 7
- **Strict `Course_Additions` Gate:** Only official-website (HTML/PDF/grounded AI) verified courses appear on the `Course_Additions` worksheet. CollegeDunia-only candidates are routed exclusively to **`CD_Unverified_Candidates`** + **`Manual_Review`**.
- **Strict `Course_Deletions` Gate (`assess_source_coverage`):** `adequate_for_deletion` is `True` **only** when `official_site_status == "crawl_ok"`, `hit_page_limit == False`, `hit_pdf_limit == False`, `relevant_pages_remaining == 0`, `inaccessible_dept_pages == 0`, and zero scanned PDFs failed OCR. Otherwise, `possible_deletion` is suppressed and every unverified CSV row becomes `manual_review`.
- **Missing Metadata Review Flags:** If `study_mode` is `None`/empty/`Unknown` or fee/billing period is missing/uncertain, `needs_manual_review=True` and machine-readable flags (`study_mode_unknown`, `fees_missing`, `billing_period_unknown`) are attached.
- **No Blind Umbrella Splitting:** Multi-subject showcase labels like `"BA History, Economics, Tamil and English"` are never split arbitrarily without individual programme evidence.

### Stage 8 — Excel Reporting (`src/reporting/excel_exporter.py`)
Exports paired workbooks (`Course_Additions*.xlsx` and `Course_Deletions*.xlsx`) using atomic write-to-temp-then-replace (`_safe_save_workbook`, automatically falling back to a timestamped copy if you happen to have the Excel file open!). Styled with dark navy headers (`#1F3A5F`), frozen top rows, filter dropdowns, wrapped text, zebra striping, and an embedded `Data_Dictionary` sheet.

---

## 4. SQLite Database Reference (`cache/audit.db`)

`cache/audit.db` currently stores **12 tables**:

| Table | Current Rows | Purpose |
| :--- | :--- | :--- |
| `colleges` | `20,658` | Master work queue imported from `cleaned_courses.parquet`: status, retry attempts, resolved `collegedunia_url`, `official_website_url`, `identity_score`, `official_site_status`, and JSON `official_coverage_json`. |
| `audit_events` | `140` | Append-only JSON audit trail of status transitions, Stage 4/5/6 milestones, and errors. |
| `scraped_courses` | `161` | Courses scraped from CollegeDunia (`course_name`, `course_url`, `study_mode`, `duration_text`, `fee_text`, `parent_category`, `course_slug`, `page_context`). |
| `scraped_cutoffs` | `31` | 2025/2026 cutoff links discovered on CollegeDunia plus destination HTTP validation status (`valid`/`broken`/`inaccessible`/`not_checked`). |
| `official_courses` | `150` | Rule-extracted courses from official college HTML pages & PDFs (`degree_name`, `specialization`, `study_mode`, `source_url`, `pdf_page_number`, `normalization_note`, `needs_manual_review`). |
| `official_fees` | `670` | Structured & classified fee entries (`actual_course`, `fee_subject_row`, `fee_cohort_or_category`, `fee_summary_or_total`, `refundable_or_other_charge`, `unclassified`) with currency, period, category, and PDF provenance. |
| `official_pdf_evidence` | `22` | Summary per downloaded official PDF (`page_count`, `extraction_status`, `is_scanned_ocr_required`, `sample_text`). |
| `ai_extracted_courses` | `0` | Structured courses returned by Gemini/Mock LLM with verbatim `evidence_snippet`, confidence, token telemetry, model, and prompt version. |
| `course_match_results` | `139` | Persisted hybrid matcher comparison rows linking CSV, CollegeDunia, and Official courses (`classification`, `used_llm`, `similarity_score`, `reason`, token cost). |
| `ai_usage_logs` | `1` | Per-college cumulative and last-run AI call/cache/retry/failure/token telemetry (`stage_status`: `completed`/`partial_budget`/`failed`). |
| `ai_budget_ledger` | `1` | Persistent cross-run global API ledger (`scope='stage8_live'`, `max_calls=20`, currently `live_calls=10`, `failed_calls=7`, `retries_count=3`, `cache_hits=0`). |
| `sqlite_sequence` | `7` | SQLite internal `AUTOINCREMENT` sequence tracker. |

---

## 5. Fee Entry Classifications (`Fee_Entries` Sheet)

| Classification | Meaning | Appears in `Course_Additions`? |
| :--- | :--- | :--- |
| `actual_course` | Real degree/programme row confirmed by page evidence | Yes (if official-verified & absent from CSV) |
| `fee_subject_row` | Subject-level tuition row (e.g., `HISTORY`, `ECONOMICS` under B.A.) | **No** (Fee_Entries only) |
| `fee_cohort_or_category` | Fee schedule / admission cohort row (e.g., `PhD Newly Enrolled Students`) | **No** (Fee_Entries only) |
| `fee_summary_or_total` | Payable subtotal/grand-total line | **No** (Fee_Entries only) |
| `refundable_or_other_charge` | Security/caution deposit, hostel/exam/stamp-paper non-tuition charge | **No** (Fee_Entries only) |
| `unclassified` | Ambiguous label or unclear numeric entry needing review | **No** (routed to `Manual_Review` + `Fee_Entries`) |
