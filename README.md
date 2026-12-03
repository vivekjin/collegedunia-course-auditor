# CollegeDunia Course Auditor Agent

**An AI-assisted, audit-grade Python system that verifies university and college course catalogs across three sources—your internal dataset, live CollegeDunia pages, and official college websites/PDFs—and exports verified Excel reports for human review.**

---

## 1. What Does This Project Do? (Beginner Overview)

Imagine a large education portal has a spreadsheet (`data/input/customise_course.csv`) containing **364,080 course rows** across **20,658 Indian colleges** (`35` states, `1,234` cities). Over time, colleges add new degrees, rename programs, discontinue old courses, or change fees and study modes (`Full Time` / `Part Time`). Checking 364,000 rows manually is nearly impossible.

**CollegeDunia Course Auditor Agent** automates this investigation safely without ever blindly deleting or inventing data:

1. **Reads the raw spreadsheet safely** without modifying it (`customise_course.csv` stays read-only forever) and produces a cleaned Parquet snapshot flagging messy Excel dates, missing values, and duplicate rows.
2. **Tracks progress in a local SQLite database (`cache/audit.db`)** so you can pause, stop, or resume a run at any time across thousands of colleges without losing work.
3. **Researches each college on two external sources politely:**
   - **CollegeDunia** (`collegedunia.com`): verifies the exact college page (avoiding name/city mix-ups), extracts listed courses, finds the college's official website link, and validates 2025/2026 cutoff links.
   - **The College's Official Website & PDFs**: verifies domain ownership, respects `robots.txt` and rate limits, crawls relevant academic/fee pages, and reads PDF brochures/fee tables with PyMuPDF.
4. **Uses Hybrid Matching (Rules + Optional Gemini AI)** to compare CSV vs. CollegeDunia vs. Official Website courses—handling tricky abbreviations like `BE CSE` vs. `B.Tech Computer Science and Engineering`—while enforcing strict verbatim source evidence and strict API spending limits.
5. **Exports Multi-Tab Excel Reports** (`Course_Additions*.xlsx` and `Course_Deletions*.xlsx`) where every suggestion includes clickable source URLs, PDF page numbers, quoted snippets, fee breakdowns, and explicit manual-review warnings.

> **Core Safety Principle:** This tool **never** auto-edits your source CSV and **never** guesses missing data. Unverified or incomplete findings always go to **`Manual_Review`** instead of silently approving additions or deletions.

### Main Features

- **Non-Destructive Data Auditing (`src/ingestion/`):** Reads `customise_course.csv` strictly as strings (`dtype=str`), preserves all `364,080` rows, flags Excel date/fee corruptions and duplicates, and tracks every transformation in CSV/JSON logs.
- **Resumable SQLite Work Queue (`src/audit/state_store.py`):** Manages `20,658` colleges across interrupted runs (`WAL` + `BEGIN IMMEDIATE`), persistent AI budget ledgers, and an OS-level process lock (`ExclusiveRunLock`).
- **Polite, Compliant Web & PDF Extraction (`src/scrapers/`, `src/utils/`):** Enforces `robots.txt` (including wildcard `*` query disallows), per-host rate limiting, identity verification (RapidFuzz name + city/state checks), and PyMuPDF table/text extraction without bypassing `403`/CAPTCHA gates.
- **Hybrid Rules + Gemini AI Matching (`src/ai/`):** Resolves high-confidence (`>= 92%`) course matches deterministically at zero API cost, sends only ambiguous pairs (batched `15` per call) and evidence-grounded chunks to `gemini-3.8-flash` with content-hashed disk caching (`cache/llm/`) and dual global/per-run call caps.
- **Conservative Diff Engine & Multi-Tab Excel Reports (`src/audit/diff_engine.py`, `src/reporting/`):** Separates official-verified `Course_Additions` from `CD_Unverified_Candidates`, blocks `possible_deletion` unless crawl coverage is provably complete (`crawl_ok` + zero scanned PDFs), and separates tuition vs. non-tuition `Fee_Entries`.

---

## 2. How It Works (The 8-Stage Pipeline)

```mermaid
flowchart LR
    S1["1. Config & Schemas<br/>(src/config.py, src/models.py)"] --> S2["2. Read-Only Ingestion & Cleaning<br/>(src/ingestion/)"]
    S2 --> P1[("cleaned_courses.parquet<br/>364,080 rows")]
    P1 --> S3["3. SQLite Queue & Checkpoints<br/>(src/audit/state_store.py)"]
    S3 --> DB[("cache/audit.db<br/>20,658 colleges")]
    DB --> S4["4. CollegeDunia Scraper<br/>(src/scrapers/collegedunia.py)"]
    S4 --> S5["5. Official Site & PDF Crawler<br/>(src/scrapers/official_site.py)"]
    S5 --> CACHE[("cache/pages/<college_id>/<br/>HTML + PDF + metadata")]
    CACHE --> S6["6. Hybrid AI Extractor & Matcher<br/>(src/ai/)"]
    S6 --> S7["7. Three-Source Diff Engine<br/>(src/audit/diff_engine.py)"]
    S7 --> S8["8. Formatted Excel Reports<br/>(src/reporting/excel_exporter.py)"]
```

| Stage | What Happens | Main Modules | Output / Storage |
| :--- | :--- | :--- | :--- |
| **1. Foundation** | Loads paths, timeouts, and `.env` limits; defines strict Pydantic data types. | `src/config.py`, `src/models.py`, `src/utils/logger.py` | Runtime config & structured logs |
| **2. Data Cleaning** | Reads the 71.9 MB CSV as strings (`dtype=str`), flags Excel fee corruptions (`#N/A`), weird dates (`Jan-17`), missing levels, and same-mode duplicates—removing **0 rows**. | `src/ingestion/csv_loader.py`, `src/ingestion/cleaner.py` | `data/output/cleaned_courses.parquet`, `data_quality_report.json`, `anomalies_review.csv`, `transformation_log.csv` |
| **3. Queue & State** | Loads all **20,658 colleges** into SQLite with `pending` / `in_progress` / `completed` / `failed` states and persistent AI budget ledgers. | `src/audit/state_store.py` | `cache/audit.db` (12 SQLite tables) |
| **4. CollegeDunia** | Searches directory pages (never guesses URLs from IDs), verifies name + city/state match, scrapes courses, official website link, and 2025/2026 cutoffs. | `src/scrapers/college_url_resolver.py`, `src/scrapers/collegedunia.py`, `src/utils/browser.py`, `src/utils/retry.py` | `colleges`, `scraped_courses`, `scraped_cutoffs` tables + `cache/pages/` |
| **5. Official Site & PDF** | Confirms official domain belongs to the college, crawls prioritized academic/fee pages (`robots.txt` compliant), parses PDF text/tables, filters notices/curriculum codes. | `src/scrapers/official_site.py`, `src/scrapers/pdf_extractor.py` | `official_courses`, `official_fees`, `official_pdf_evidence` tables |
| **6. Hybrid AI** | Chunks cached HTML/PDFs, runs structured JSON Gemini extraction (`gemini-3.8-flash`) with verbatim grounding checks, and resolves borderline matches using RapidFuzz + batched LLM calls under strict global + per-run call caps. | `src/ai/llm_provider.py`, `src/ai/course_extractor.py`, `src/ai/course_matcher.py` | `ai_extracted_courses`, `course_match_results`, `ai_usage_logs`, `ai_budget_ledger`, `cache/llm/` |
| **7. Diff Engine** | Combines CSV, CollegeDunia, Official Site, and AI results into 8 audit classifications. Enforces strict addition & deletion eligibility gates. | `src/audit/diff_engine.py` | `AuditDiffBundle` in memory |
| **8. Excel Export** | Generates professionally formatted, frozen-header, auto-sized Excel workbooks using atomic temp-file writes. | `src/reporting/excel_exporter.py` | `Course_Additions*.xlsx` & `Course_Deletions*.xlsx` |

For detailed internal mechanics, database tables, and safety rules, read **[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)**.

---

## 3. Repository Map

```text
collegedunia_automation/
├── main.py                      # Main CLI entry point (queue inspection, scraping, AI, Excel export)
├── README.md                    # This handbook (overview, setup, quickstart, CLI reference)
├── docs/
│   ├── HOW_IT_WORKS.md          # Deep dive: 8-stage pipeline, SQLite schema, Excel sheets & safety rules
│   └── FILE_REFERENCE.md        # Complete per-file documentation of every module, test, and artifact
├── requirements.txt             # Pinned Python dependencies
├── .env.example                 # Template environment configuration (copy to .env)
├── .gitignore                   # Excludes .venv, .env secrets, cache/, outputs/, and logs/
├── src/
│   ├── __init__.py
│   ├── config.py                # Centralized Settings dataclass & path configuration
│   ├── models.py                # Shared Pydantic data schemas (CourseRecord, ExtractedCourse, etc.)
│   ├── ingestion/               # Stage 2 CSV reader & non-destructive cleaner
│   ├── scrapers/                # Stages 4 & 5 CollegeDunia, URL resolver, Official Site & PDF scrapers
│   ├── ai/                      # Stage 6 Gemini/Mock provider, budget tracker, extractor & matcher
│   ├── audit/                   # Stage 3 SQLite StateStore & Stage 7 Diff Engine
│   ├── reporting/               # Stage 7 & 8 multi-sheet Excel exporter
│   └── utils/                   # PoliteHttpFetcher (robots.txt + rate limits), retry backoff & logger
├── tests/                       # 75 offline automated pytest unit & integration tests
├── data/
│   ├── input/                   # Read-only input customise_course.csv
│   └── output/                  # Cleaned Parquet, JSON/CSV quality reports & generated Excel workbooks
├── cache/
│   ├── audit.db                 # SQLite queue, scraped evidence, AI results & cumulative API budget
│   ├── pages/<college_id>/      # Cached public HTML, PDFs, and .meta.json provenance files
│   ├── llm/                     # Content-hashed JSON LLM disk cache
│   └── stage8_live.lock         # Non-blocking OS process lock preventing concurrent live AI runs
└── logs/                        # Runtime log directory
```

For an exact breakdown of **every single file**, what it contains, and every class/function inside it, read **[docs/FILE_REFERENCE.md](docs/FILE_REFERENCE.md)**.

---

## 4. Setup & Installation (Windows PowerShell)

### Prerequisites
- Python **3.11+** (project currently runs inside `.venv` on Python 3.11.5)
- Optional (only for scanned image-only PDFs): local **Tesseract OCR** (`tesseract` binary + `pytesseract` / `Pillow`). If unavailable, scanned PDFs are safely flagged for `Manual_Review` rather than failing or guessing.
- Optional (only for live AI runs): a Google Gemini API key.

### Step-by-Step Setup

```powershell
# 1. Create and activate a virtual environment (if not already present)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install required Python libraries
pip install -r requirements.txt

# 3. Create your local .env from the template (never commit .env to Git!)
Copy-Item .env.example .env
# Then edit .env to set GEMINI_API_KEY if running live AI stages

# 4. Run the full offline test suite to verify everything works
.venv\Scripts\pytest.exe -v
```

### Environment Variables (`.env`)

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `gemini` | Active LLM adapter (`gemini` or `mock`). |
| `GEMINI_API_KEY` | `""` | Secret API key for live Gemini calls (only required for `--run-ai` without `--mock-ai`). |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Gemini model ID used for structured JSON extraction and batch matching. |
| `LLM_TEMPERATURE` | `0.0` | Sampling temperature (`0.0` keeps extraction deterministic). |
| `LLM_MAX_CALLS_PER_RUN` | `20` | Cumulative persistent SQLite global API budget (`scope="stage8_live"`). |
| `LLM_PER_RUN_CALL_LIMIT` | *(unset / None)* | Optional per-execution call cap (overridden by `--max-run-calls` CLI flag). |
| `LLM_TIMEOUT_SECONDS` | `45` | Request timeout for LLM calls. |
| `REQUEST_TIMEOUT_SECONDS` | `20` | HTTP timeout for website scraping. |
| `RATE_LIMIT_DELAY_SECONDS` | `1.5` | Minimum delay between consecutive requests to the same domain host. |
| `MAX_RETRIES` | `3` | Retry count for transient HTTP/network failures (`429`, `5xx`, timeouts). |
| `HEADLESS_BROWSER` | `true` | Browser setting reserved for future headless rendering stages. |

---

## 5. How to Run the Project (`main.py` CLI Cookbook)

> **Tip for beginners:** Always inspect the queue or run `--estimate-ai` or `--mock-ai` first! None of those touch your Gemini API quota.

### A. Inspect Queue Status (Safe, Read-Only on Cache)
```powershell
# Summary of all 20,658 colleges (shows 10 sample rows)
.venv\Scripts\python.exe main.py

# Inspect a specific college (e.g., AVVM Sri Pushpam College = ID 1)
.venv\Scripts\python.exe main.py --college-id 1

# Filter by status or state
.venv\Scripts\python.exe main.py --state in_progress --limit 20
```

### B. Run Stage 4 & 5 Scraping (Bounded & Polite)
```powershell
# Scrape CollegeDunia + Official Websites for specific IDs (respects 24h cache & robots.txt)
.venv\Scripts\python.exe main.py --college-ids 1,25356,10720,9127,1284 --scrape-collegedunia --scrape-official --max-official-pages 12
```
*(Safety guard: batch scraping refuses more than `50` colleges in a single command without `--limit <= 50` or explicit `--college-ids`.)*

### C. Estimate AI Usage Before Spending Any Calls (Zero API Cost)
```powershell
# Calculates chunk count + ambiguous matching batches (15 pairs/batch) cleanly offline
.venv\Scripts\python.exe main.py --college-ids 1,25356,10720 --estimate-ai
```

### D. Run Offline Simulation with Mock AI + Export Stage 8 Reports
```powershell
# Zero live API cost; exercises full Stage 6 -> Stage 8 workflow safely
.venv\Scripts\python.exe main.py --college-ids 1 --run-ai --mock-ai --stage8-reports --stage8-tag Stage8_MockTest
```

### E. Run Controlled Live Gemini Audit (Strictly Budget-Capped)
```powershell
# Enforces BOTH global SQLite budget (20) AND per-run HTTP limit (2 calls max)
.venv\Scripts\python.exe main.py --college-ids 1 --run-ai --resume --stage8-reports --stage8-tag Stage8B2_AVVM --max-run-calls 2
```

### F. Export Offline Diff Reports (Stage 7 & Stage 8)
```powershell
# Standard Stage 7 workbooks (Course_Additions.xlsx & Course_Deletions.xlsx)
.venv\Scripts\python.exe main.py --college-ids 1,25356,10720,9127,1284 --export-reports

# Custom-tagged Stage 8 workbooks (does not overwrite earlier reports)
.venv\Scripts\python.exe main.py --college-ids 1,25356,10720,9127,1284 --stage8-reports --stage8-tag CustomAudit
```

### Complete CLI Options Reference (`main.py`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--college-id` | `None` | Inspect or process a single `college_id`. |
| `--college-ids` | `None` | Comma-separated list of college IDs (e.g. `1,25356,13`). Cannot combine with `--college-id`. |
| `--limit` | `10` | Max sample/selected colleges to display or batch-process (must be `> 0`; scrape batch cap = `50`). |
| `--state` | `None` | Filter by `pending`, `in_progress`, `completed`, or `failed`. |
| `--resume` | `False` | Select `pending` and recoverable `in_progress` colleges, skipping completed ones. |
| `--retry-failed` | `False` | Select `failed` colleges (combinable with `--resume`). |
| `--scrape-collegedunia` | `False` | Run Stage 4 URL discovery, course scraping & 2025/2026 cutoff checks. |
| `--scrape-official` | `False` | Run Stage 5 official site verification, HTML/PDF crawl & course/fee extraction. |
| `--max-official-pages` | `12` | Max official HTML pages to crawl per college in Stage 5. |
| `--cache-ttl-hours` | `24` | Freshness window in hours for local HTML/PDF disk cache (`cache/pages/`). |
| `--estimate-ai` | `False` | Offline Stage 6 pre-flight token, batch, and budget estimate (no API calls). |
| `--run-ai` | `False` | Run Stage 6 AI extraction & matching with disk cache and cumulative SQLite budget ledger. |
| `--max-run-calls` | `None` | Strict per-execution live LLM call cap (validated `> 0`; enforced with global SQLite cap). |
| `--mock-ai` | `False` | Substitute deterministic `MockLLMProvider` for Gemini (`budget_scope="stage8_mock"`). |
| `--export-reports` | `False` | Generate `Course_Additions.xlsx` & `Course_Deletions.xlsx`. |
| `--stage8-reports` | `False` | Generate tagged Stage 8 workbooks including `AI_Usage_Report`. |
| `--stage8-tag` | `Stage8` | Filename suffix for Stage 8 Excel outputs (e.g. `Course_Additions_<TAG>.xlsx`). |
| `--db-path` | `cache/audit.db` | Override SQLite database path. |
| `--parquet-path` | `data/output/cleaned_courses.parquet` | Override cleaned Parquet snapshot path. |

---

## 6. Understanding the Excel Outputs

Two paired workbooks are created per export (e.g. `Course_Additions_Stage8A4.xlsx` and `Course_Deletions_Stage8A4.xlsx`):

- **`Course_Additions` sheet**: Strictly lists **only** courses verified on the **official college website (or official PDF)** that are missing from the CSV. Courses found **only** on CollegeDunia are **never** put here—they go to **`CD_Unverified_Candidates`** and **`Manual_Review`**.
- **`Course_Deletions` sheet**: Strictly lists a CSV course as `possible_deletion` only when the official site crawl achieved full coverage (`official_site_status == "crawl_ok"`, zero limit truncations, zero scanned/OCR PDFs, zero inaccessible department links) AND the course is missing from both the official site and CollegeDunia. Otherwise, uncertain absences route safely to `Manual_Review`.
- **`Manual_Review`**: Everything needing human verification (partial websites, missing study modes, unverified fees, Stage 2 CSV conflicts, specialization/degree-level mismatches, CollegeDunia-only candidates, unclassified fee-table rows).
- **`Evidence_Log`**: Audit trail of every URL, PDF page, snippet, cutoff destination validation status, and fetch timestamp.
- **`Fee_Entries`**: Structured tuition vs. auxiliary fees separated cleanly from courses (`actual_course`, `fee_subject_row`, `fee_cohort_or_category`, `fee_summary_or_total`, `refundable_or_other_charge`, `unclassified`).
- **`AI_Usage_Report`** *(Stage 8 workbooks)*: Token usage, cache hits, retries, failures, cost (`N/A (unverified pricing)` when unverified), and cumulative vs. current-run call counts.
- **`Summary`** & **`Data_Dictionary`**: Per-college classification totals and column/status definitions inside the Excel file itself.

---

## 7. Automated Testing

Run the offline test suite anytime (makes **zero** live network or Gemini API calls):

```powershell
# Recommended on a local environment with all dependencies installed
.venv\Scripts\pytest.exe -v
```

### What Runs on a Fresh GitHub Clone vs. With Shared Data
- **71 standalone unit & workflow tests** pass immediately after cloning the repository (they create synthetic CSV/HTML/PDF/SQLite fixtures inside pytest `tmp_path`).
- **4 real-dataset integration tests** (`tests/test_csv_loader.py::test_real_dataset_stage2_integration`, `tests/test_state_store.py::test_real_parquet_populates_20658_colleges_untouched`, `tests/test_diff_engine.py::test_real_two_colleges_stage7_export_preserves_sources`, and `tests/test_matcher.py::test_stage6_offline_integration_on_cached_avvm_and_iith`) automatically run when `data/input/customise_course.csv`, `data/output/cleaned_courses.parquet`, `cache/audit.db`, and `cache/pages/25356/` are present, or call `pytest.skip(...)` otherwise.
- Note: On machines that have `data/output/cleaned_courses.parquet` or `cache/audit.db`, keep `data/input/customise_course.csv` alongside them if running those `4` integration tests.

---

## 8. Current Development Status & Known Limitations

### Current Status
- **Completed Offline Architecture (Stages 1–8B.1):** Full ingestion, SQLite checkpointing, Stage 4/5 scrapers, Stage 8A.1–8A.4 course/fee precision cleanups, Stage 8B.1 dual global + per-run budget enforcement (`--max-run-calls`), Excel reporter, and **`75 / 75` passing offline tests** (`0` failed, `0` skipped).
- **Audited 5-College Benchmark Dataset:** Offline verification complete for AVVM Sri Pushpam College (`1`), IIT Hyderabad (`25356`), Maulana Azad Medical College (`10720`), Symbiosis Law School Pune (`9127`), and Fergusson College Pune (`1284`), exported in `Course_Additions_Stage8A4.xlsx` and `Course_Deletions_Stage8A4.xlsx`.
- **Live Gemini Validation (`Stage 8B.2`):** Cumulative budget ledger, pre-HTTP slot reservation, per-run `--max-run-calls 2` cutoff, and failure persistence are verified against live calls (`10/20` calls consumed in `cache/audit.db`, `10` remaining). However, `gemini-3.8-flash` returned HTTP `503 UNAVAILABLE` during AVVM live attempts, so live LLM extraction currently has **`0` successful `200 OK` cached responses**.

### Known Limitations
1. **Live LLM Confirmation Pending Endpoint Capacity:** All current multi-college Excel outputs rely on deterministic parsing and RapidFuzz rules rather than `200 OK` Gemini outputs. Also, USD cost estimates for `gemini-3.8-flash` deliberately display `N/A (unverified pricing)` until official token rates are verified.
2. **Static HTTP Crawler (No Headless JS Execution):** `PoliteHttpFetcher` uses `httpx` + `BeautifulSoup`. Websites that render their entire course catalog only after client-side JavaScript execution return partial HTML coverage and route safely to `Manual_Review`.
3. **Strict Non-Bypass Policy (`403` / CAPTCHA / `robots.txt`):** Colleges protected by Cloudflare Turnstile, reCAPTCHA, hCaptcha, `403 Forbidden`, or `robots.txt` disallows are recorded cleanly without attempting evasion.
4. **Scanned PDFs Require Optional Tesseract OCR:** Image-only PDFs without an embedded text layer require local `tesseract` + `pytesseract` / `Pillow`; when absent or `< 60%` OCR confidence, affected colleges are held out of automatic deletions.
5. **External Datasets Not Stored in Git:** `data/input/customise_course.csv` (`~71.9 MB`), `data/output/cleaned_courses.parquet`, `cache/audit.db`, `cache/pages/`, and `.xlsx` deliverables are excluded from Git via `.gitignore` and must be shared separately with collaborators.
