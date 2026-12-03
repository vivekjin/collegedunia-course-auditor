"""SQLite-backed checkpoint and work-queue store for the 20,658+ colleges."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal

if os.name == "nt":
    import msvcrt
else:
    import fcntl

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

CollegeStatus = Literal["pending", "in_progress", "completed", "failed"]
VALID_STATUSES: tuple[CollegeStatus, ...] = ("pending", "in_progress", "completed", "failed")


def _utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string for consistent SQLite storage."""
    return datetime.now(timezone.utc).isoformat()


class ConcurrentRunLockError(RuntimeError):
    """Raised when another live Stage 8 Gemini run already holds the exclusive process lock."""


class ExclusiveRunLock:
    """OS-enforced non-blocking process lock preventing concurrent live Stage 8 executions."""

    def __init__(self, lock_path: Path) -> None:
        self.lock_path = lock_path
        self._handle: Any | None = None

    def acquire(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.lock_path, "a+", encoding="utf-8")
        try:
            if os.name == "nt":
                fh.seek(0)
                if fh.tell() == 0:
                    fh.write(" ")
                    fh.flush()
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fh.seek(0)
            fh.truncate()
            fh.write(json.dumps({"pid": os.getpid(), "acquired_at_utc": _utc_now_iso()}))
            fh.flush()
            self._handle = fh
        except OSError as exc:
            fh.close()
            raise ConcurrentRunLockError(
                f"Another live Stage 8 Gemini execution already holds lock {self.lock_path}. "
                "Aborting to protect cumulative API budget and per-college usage attribution."
            ) from exc

    def release(self) -> None:
        fh = self._handle
        if fh is None:
            return
        self._handle = None
        try:
            if os.name == "nt":
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            fh.close()

    def __enter__(self) -> ExclusiveRunLock:
        self.acquire()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


@dataclass(frozen=True)
class CollegeQueueItem:
    """Single college work-queue record read from SQLite."""

    college_id: int
    college_name: str
    state_name: str
    city_name: str
    course_count: int
    status: CollegeStatus
    attempts: int
    error_message: str | None
    created_at: str
    started_at: str | None
    completed_at: str | None
    updated_at: str
    collegedunia_url: str | None = None
    official_website_url: str | None = None
    scrape_status: str | None = None
    scrape_error: str | None = None
    identity_score: float | None = None
    identity_notes: str | None = None
    last_scraped_at: str | None = None
    official_site_status: str | None = None
    official_site_error: str | None = None
    official_site_verified_url: str | None = None
    official_site_last_crawled_at: str | None = None
    official_coverage: dict[str, Any] | None = None


@dataclass(frozen=True)
class QueueSummary:
    """Aggregate counts across all college statuses in the work queue."""

    total: int
    pending: int
    in_progress: int
    completed: int
    failed: int


class StateStore:
    """Transactional SQLite store tracking college audit progress safely across runs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_schema()

    def _connect(self) -> sqlite3.Connection:
        """Open a SQLite connection configured for safety and atomic transactions."""
        conn = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Execute a block inside an explicit SQLite transaction with rollback on error."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def initialize_schema(self) -> None:
        """Create tables and indexes idempotently without touching existing data."""
        with self.transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS colleges (
                    college_id            INTEGER PRIMARY KEY,
                    college_name          TEXT NOT NULL,
                    state_name            TEXT NOT NULL,
                    city_name             TEXT NOT NULL,
                    course_count          INTEGER NOT NULL DEFAULT 0,
                    status                TEXT NOT NULL DEFAULT 'pending'
                                          CHECK (status IN ('pending', 'in_progress', 'completed', 'failed')),
                    attempts              INTEGER NOT NULL DEFAULT 0,
                    error_message         TEXT,
                    created_at            TEXT NOT NULL,
                    started_at            TEXT,
                    completed_at          TEXT,
                    updated_at            TEXT NOT NULL,
                    -- Extensibility columns reserved for Stages 4-7
                    collegedunia_url      TEXT,
                    official_website_url  TEXT,
                    scrape_status         TEXT,
                    scrape_error          TEXT,
                    identity_score        REAL,
                    identity_notes        TEXT,
                    last_scraped_at       TEXT,
                    official_site_status  TEXT,
                    official_site_error   TEXT,
                    official_site_verified_url TEXT,
                    official_site_last_crawled_at TEXT,
                    official_coverage_json TEXT,
                    cutoff_urls_json      TEXT,
                    audit_summary_json    TEXT
                );
                """
            )
            # Safely migrate existing Stage 3/4/5 databases without losing any rows
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(colleges);").fetchall()
            }
            for col_name, col_def in (
                ("scrape_error", "TEXT"),
                ("identity_score", "REAL"),
                ("identity_notes", "TEXT"),
                ("last_scraped_at", "TEXT"),
                ("official_site_status", "TEXT"),
                ("official_site_error", "TEXT"),
                ("official_site_verified_url", "TEXT"),
                ("official_site_last_crawled_at", "TEXT"),
                ("official_coverage_json", "TEXT"),
            ):
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE colleges ADD COLUMN {col_name} {col_def};")

            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_colleges_status_id
                ON colleges (status, college_id);
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scraped_courses (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    college_id    INTEGER NOT NULL,
                    course_name   TEXT NOT NULL,
                    course_url    TEXT,
                    study_mode    TEXT,
                    duration_text TEXT,
                    fee_text      TEXT,
                    source_url    TEXT NOT NULL,
                    retrieved_at  TEXT NOT NULL,
                    parent_category TEXT,
                    course_slug   TEXT,
                    page_context  TEXT,
                    FOREIGN KEY (college_id) REFERENCES colleges(college_id) ON DELETE CASCADE
                );
                """
            )
            existing_cd_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(scraped_courses);").fetchall()
            }
            for col_name, col_def in (
                ("parent_category", "TEXT"),
                ("course_slug", "TEXT"),
                ("page_context", "TEXT"),
            ):
                if col_name not in existing_cd_cols:
                    conn.execute(f"ALTER TABLE scraped_courses ADD COLUMN {col_name} {col_def};")
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_scraped_courses_college
                ON scraped_courses (college_id);
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scraped_cutoffs (
                    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
                    college_id         INTEGER NOT NULL,
                    academic_year      INTEGER,
                    link_text          TEXT NOT NULL,
                    cutoff_url         TEXT NOT NULL,
                    course_or_category TEXT,
                    cutoff_status      TEXT NOT NULL,
                    validation_status  TEXT NOT NULL DEFAULT 'not_checked',
                    http_status_code   INTEGER,
                    validation_reason  TEXT,
                    source_url         TEXT NOT NULL,
                    retrieved_at       TEXT NOT NULL,
                    FOREIGN KEY (college_id) REFERENCES colleges(college_id) ON DELETE CASCADE
                );
                """
            )
            self._ensure_table_columns(
                conn,
                "scraped_cutoffs",
                {
                    "validation_status": "TEXT NOT NULL DEFAULT 'not_checked'",
                    "http_status_code": "INTEGER",
                    "validation_reason": "TEXT",
                },
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_scraped_cutoffs_college
                ON scraped_cutoffs (college_id);
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS official_courses (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    college_id      INTEGER NOT NULL,
                    course_name     TEXT NOT NULL,
                    degree_name     TEXT,
                    specialization  TEXT,
                    degree_level    TEXT,
                    study_mode      TEXT,
                    duration_text   TEXT,
                    academic_year   TEXT,
                    admission_status TEXT,
                    department_name TEXT,
                    evidence_type   TEXT NOT NULL,
                    source_url      TEXT NOT NULL,
                    page_title      TEXT,
                    pdf_page_number INTEGER,
                    retrieved_at    TEXT NOT NULL,
                    normalized_course_name TEXT,
                    normalization_note TEXT,
                    needs_manual_review INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (college_id) REFERENCES colleges(college_id) ON DELETE CASCADE
                );
                """
            )
            existing_off_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(official_courses);").fetchall()
            }
            for col_name, col_def in (
                ("normalized_course_name", "TEXT"),
                ("normalization_note", "TEXT"),
                ("needs_manual_review", "INTEGER NOT NULL DEFAULT 0"),
            ):
                if col_name not in existing_off_cols:
                    conn.execute(f"ALTER TABLE official_courses ADD COLUMN {col_name} {col_def};")
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_official_courses_college
                ON official_courses (college_id);
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS official_fees (
                    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
                    college_id         INTEGER NOT NULL,
                    course_or_program  TEXT NOT NULL,
                    specialization     TEXT,
                    amount_text        TEXT NOT NULL,
                    amount_inr         REAL,
                    currency           TEXT,
                    academic_year      TEXT,
                    billing_period     TEXT NOT NULL,
                    fee_category       TEXT NOT NULL,
                    needs_manual_review INTEGER NOT NULL DEFAULT 0,
                    review_reason      TEXT,
                    evidence_type      TEXT NOT NULL,
                    source_url         TEXT NOT NULL,
                    page_title         TEXT,
                    pdf_page_number    INTEGER,
                    retrieved_at       TEXT NOT NULL,
                    entry_classification TEXT DEFAULT 'unclassified',
                    linked_degree      TEXT,
                    table_section_heading TEXT,
                    parent_program_heading TEXT,
                    FOREIGN KEY (college_id) REFERENCES colleges(college_id) ON DELETE CASCADE
                );
                """
            )
            existing_fee_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(official_fees);").fetchall()
            }
            for col_name, col_def in (
                ("entry_classification", "TEXT DEFAULT 'unclassified'"),
                ("linked_degree", "TEXT"),
                ("table_section_heading", "TEXT"),
                ("parent_program_heading", "TEXT"),
            ):
                if col_name not in existing_fee_cols:
                    conn.execute(f"ALTER TABLE official_fees ADD COLUMN {col_name} {col_def};")
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_official_fees_college
                ON official_fees (college_id);
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS official_pdf_evidence (
                    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
                    college_id              INTEGER NOT NULL,
                    pdf_url                 TEXT NOT NULL,
                    pdf_title               TEXT,
                    page_count              INTEGER NOT NULL DEFAULT 0,
                    extraction_status       TEXT NOT NULL,
                    is_scanned_ocr_required INTEGER NOT NULL DEFAULT 0,
                    error_message           TEXT,
                    retrieved_at            TEXT NOT NULL,
                    sample_text             TEXT,
                    FOREIGN KEY (college_id) REFERENCES colleges(college_id) ON DELETE CASCADE
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_official_pdf_college
                ON official_pdf_evidence (college_id);
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ai_extracted_courses (
                    id                     INTEGER PRIMARY KEY AUTOINCREMENT,
                    college_id             INTEGER NOT NULL,
                    course_name            TEXT NOT NULL,
                    normalized_course_name TEXT,
                    degree_name            TEXT,
                    specialization         TEXT,
                    degree_level           TEXT,
                    study_mode             TEXT,
                    duration_years         REAL,
                    academic_year          TEXT,
                    department             TEXT,
                    admission_availability TEXT,
                    year_wise_fees_json    TEXT,
                    evidence_snippet       TEXT NOT NULL,
                    confidence             TEXT NOT NULL,
                    extraction_status      TEXT NOT NULL DEFAULT 'grounded',
                    needs_manual_review    INTEGER NOT NULL DEFAULT 0,
                    review_reason          TEXT,
                    source_url             TEXT NOT NULL,
                    page_title             TEXT,
                    pdf_page_number        INTEGER,
                    model_name             TEXT,
                    prompt_version         TEXT,
                    input_tokens           INTEGER NOT NULL DEFAULT 0,
                    output_tokens          INTEGER NOT NULL DEFAULT 0,
                    estimated_cost_usd     REAL,
                    retrieved_at           TEXT NOT NULL,
                    FOREIGN KEY (college_id) REFERENCES colleges(college_id) ON DELETE CASCADE
                );
                """
            )
            self._ensure_table_columns(
                conn,
                "ai_extracted_courses",
                {
                    "normalized_course_name": "TEXT",
                    "extraction_status": "TEXT NOT NULL DEFAULT 'grounded'",
                    "model_name": "TEXT",
                    "prompt_version": "TEXT",
                    "input_tokens": "INTEGER NOT NULL DEFAULT 0",
                    "output_tokens": "INTEGER NOT NULL DEFAULT 0",
                    "estimated_cost_usd": "REAL",
                },
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_ai_extracted_courses_college
                ON ai_extracted_courses (college_id);
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS course_match_results (
                    id                       INTEGER PRIMARY KEY AUTOINCREMENT,
                    college_id               INTEGER NOT NULL,
                    classification           TEXT NOT NULL,
                    csv_course_id            INTEGER,
                    csv_course_name          TEXT,
                    normalized_course_name   TEXT,
                    collegedunia_course_name TEXT,
                    official_course_name     TEXT,
                    study_mode               TEXT,
                    similarity_score         REAL,
                    used_llm                 INTEGER NOT NULL DEFAULT 0,
                    match_status             TEXT NOT NULL DEFAULT 'completed',
                    reason                   TEXT NOT NULL,
                    evidence_snippet         TEXT,
                    evidence_urls_json       TEXT,
                    pdf_page_number          INTEGER,
                    model_name               TEXT,
                    prompt_version           TEXT,
                    input_tokens             INTEGER NOT NULL DEFAULT 0,
                    output_tokens            INTEGER NOT NULL DEFAULT 0,
                    estimated_cost_usd       REAL,
                    created_at               TEXT NOT NULL,
                    FOREIGN KEY (college_id) REFERENCES colleges(college_id) ON DELETE CASCADE
                );
                """
            )
            self._ensure_table_columns(
                conn,
                "course_match_results",
                {
                    "normalized_course_name": "TEXT",
                    "match_status": "TEXT NOT NULL DEFAULT 'completed'",
                    "evidence_snippet": "TEXT",
                    "pdf_page_number": "INTEGER",
                    "model_name": "TEXT",
                    "prompt_version": "TEXT",
                    "input_tokens": "INTEGER NOT NULL DEFAULT 0",
                    "output_tokens": "INTEGER NOT NULL DEFAULT 0",
                    "estimated_cost_usd": "REAL",
                },
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ai_usage_logs (
                    college_id         INTEGER PRIMARY KEY,
                    model_name         TEXT NOT NULL,
                    prompt_version     TEXT NOT NULL,
                    stage_status       TEXT NOT NULL,
                    api_calls          INTEGER NOT NULL DEFAULT 0,
                    cache_hits         INTEGER NOT NULL DEFAULT 0,
                    retries_count      INTEGER NOT NULL DEFAULT 0,
                    failed_calls       INTEGER NOT NULL DEFAULT 0,
                    input_tokens       INTEGER NOT NULL DEFAULT 0,
                    output_tokens      INTEGER NOT NULL DEFAULT 0,
                    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                    budget_remaining   INTEGER NOT NULL DEFAULT 0,
                    errors_json        TEXT,
                    updated_at         TEXT NOT NULL,
                    last_run_api_calls INTEGER NOT NULL DEFAULT 0,
                    last_run_cache_hits INTEGER NOT NULL DEFAULT 0,
                    last_run_retries_count INTEGER NOT NULL DEFAULT 0,
                    last_run_failed_calls INTEGER NOT NULL DEFAULT 0,
                    last_run_input_tokens INTEGER NOT NULL DEFAULT 0,
                    last_run_output_tokens INTEGER NOT NULL DEFAULT 0,
                    last_run_estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                    FOREIGN KEY (college_id) REFERENCES colleges(college_id) ON DELETE CASCADE
                );
                """
            )
            self._ensure_table_columns(
                conn,
                "ai_usage_logs",
                {
                    "last_run_api_calls": "INTEGER NOT NULL DEFAULT 0",
                    "last_run_cache_hits": "INTEGER NOT NULL DEFAULT 0",
                    "last_run_retries_count": "INTEGER NOT NULL DEFAULT 0",
                    "last_run_failed_calls": "INTEGER NOT NULL DEFAULT 0",
                    "last_run_input_tokens": "INTEGER NOT NULL DEFAULT 0",
                    "last_run_output_tokens": "INTEGER NOT NULL DEFAULT 0",
                    "last_run_estimated_cost_usd": "REAL NOT NULL DEFAULT 0.0",
                },
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_course_match_college
                ON course_match_results (college_id, classification);
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_events (
                    event_id      INTEGER PRIMARY KEY AUTOINCREMENT,
                    college_id    INTEGER NOT NULL,
                    event_type    TEXT NOT NULL,
                    details_json  TEXT,
                    created_at    TEXT NOT NULL,
                    FOREIGN KEY (college_id) REFERENCES colleges(college_id) ON DELETE CASCADE
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_audit_events_college
                ON audit_events (college_id, event_id);
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ai_budget_ledger (
                    scope              TEXT PRIMARY KEY,
                    max_calls          INTEGER NOT NULL,
                    live_calls         INTEGER NOT NULL DEFAULT 0,
                    cache_hits         INTEGER NOT NULL DEFAULT 0,
                    retries_count      INTEGER NOT NULL DEFAULT 0,
                    failed_calls       INTEGER NOT NULL DEFAULT 0,
                    input_tokens       INTEGER NOT NULL DEFAULT 0,
                    output_tokens      INTEGER NOT NULL DEFAULT 0,
                    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                    errors_json        TEXT NOT NULL DEFAULT '[]',
                    updated_at         TEXT NOT NULL
                );
                """
            )
            self._ensure_table_columns(
                conn,
                "colleges",
                {"audit_summary_json": "TEXT"},
            )

    @staticmethod
    def _ensure_table_columns(
        conn: sqlite3.Connection,
        table_name: str,
        columns: dict[str, str],
    ) -> None:
        """Add missing columns idempotently so older audit.db schemas upgrade safely."""
        existing = {
            str(r["name"])
            for r in conn.execute(f"PRAGMA table_info({table_name});").fetchall()
        }
        for col_name, col_def in columns.items():
            if col_name not in existing:
                conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def};")

    def populate_colleges(self, colleges_df: pd.DataFrame) -> dict[str, int]:
        """Insert unique colleges idempotently without resetting existing statuses.

        Expects columns: `college_id`, `college_name`, `state_name`, `city_name`, `course_count`.
        """
        required = {"college_id", "college_name", "state_name", "city_name", "course_count"}
        missing = required - set(colleges_df.columns)
        if missing:
            raise ValueError(f"Missing required college columns: {sorted(missing)}")

        now = _utc_now_iso()
        records = [
            (
                int(row.college_id),
                str(row.college_name),
                str(row.state_name),
                str(row.city_name),
                int(row.course_count),
                "pending",
                0,
                None,
                now,
                None,
                None,
                now,
            )
            for row in colleges_df[["college_id", "college_name", "state_name", "city_name", "course_count"]].itertuples(
                index=False
            )
        ]

        with self.transaction() as conn:
            before_total = int(conn.execute("SELECT COUNT(*) FROM colleges;").fetchone()[0])
            conn.executemany(
                """
                INSERT INTO colleges (
                    college_id, college_name, state_name, city_name, course_count,
                    status, attempts, error_message, created_at, started_at, completed_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(college_id) DO NOTHING;
                """,
                records,
            )
            after_total = int(conn.execute("SELECT COUNT(*) FROM colleges;").fetchone()[0])

        inserted = after_total - before_total
        skipped_existing = len(records) - inserted
        logger.info(
            "Queue sync complete: %d input colleges, %d newly inserted, %d already present (preserved).",
            len(records),
            inserted,
            skipped_existing,
        )
        return {
            "input_colleges": len(records),
            "inserted": inserted,
            "preserved_existing": skipped_existing,
            "total_in_db": after_total,
        }

    def populate_from_parquet(self, parquet_path: Path) -> dict[str, int]:
        """Read only the needed college columns from the cleaned Parquet file and sync queue."""
        if not parquet_path.exists():
            raise FileNotFoundError(
                f"Cleaned Parquet file not found at {parquet_path}. Run Stage 2 cleaning first."
            )

        logger.info("Reading college roster (read-only) from %s", parquet_path)
        df = pd.read_parquet(
            parquet_path,
            columns=["college_id", "college_name", "state_name", "city_name"],
        )

        # Group by college_id so each of the 20,658 colleges appears exactly once with its course count
        colleges_df = (
            df.groupby("college_id", sort=True, as_index=False)
            .agg(
                college_name=("college_name", "first"),
                state_name=("state_name", "first"),
                city_name=("city_name", "first"),
                course_count=("college_id", "size"),
            )
        )
        return self.populate_colleges(colleges_df)

    def _row_to_item(self, row: sqlite3.Row) -> CollegeQueueItem:
        return CollegeQueueItem(
            college_id=int(row["college_id"]),
            college_name=str(row["college_name"]),
            state_name=str(row["state_name"]),
            city_name=str(row["city_name"]),
            course_count=int(row["course_count"]),
            status=row["status"],
            attempts=int(row["attempts"]),
            error_message=row["error_message"],
            created_at=str(row["created_at"]),
            started_at=row["started_at"],
            completed_at=row["completed_at"],
            updated_at=str(row["updated_at"]),
            collegedunia_url=row["collegedunia_url"],
            official_website_url=row["official_website_url"],
            scrape_status=row["scrape_status"],
            scrape_error=row["scrape_error"],
            identity_score=row["identity_score"],
            identity_notes=row["identity_notes"],
            last_scraped_at=row["last_scraped_at"],
            official_site_status=row["official_site_status"],
            official_site_error=row["official_site_error"],
            official_site_verified_url=row["official_site_verified_url"],
            official_site_last_crawled_at=row["official_site_last_crawled_at"],
            official_coverage=json.loads(row["official_coverage_json"]) if row["official_coverage_json"] else None,
        )

    def get_college(self, college_id: int) -> CollegeQueueItem | None:
        """Fetch a single college record by ID, or None if not found."""
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM colleges WHERE college_id = ?;", (college_id,)).fetchone()
            return self._row_to_item(row) if row is not None else None
        finally:
            conn.close()

    def get_summary(self) -> QueueSummary:
        """Return aggregate status counts across all colleges in the database."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM colleges GROUP BY status;"
            ).fetchall()
            counts = {row["status"]: int(row["cnt"]) for row in rows}
            total = sum(counts.values())
            return QueueSummary(
                total=total,
                pending=counts.get("pending", 0),
                in_progress=counts.get("in_progress", 0),
                completed=counts.get("completed", 0),
                failed=counts.get("failed", 0),
            )
        finally:
            conn.close()

    def select_colleges(
        self,
        *,
        college_id: int | None = None,
        state: CollegeStatus | None = None,
        resume: bool = False,
        retry_failed: bool = False,
        limit: int | None = None,
    ) -> list[CollegeQueueItem]:
        """Query the queue using optional filters (`--college-id`, `--state`, `--resume`, `--retry-failed`, `--limit`)."""
        if state is not None and state not in VALID_STATUSES:
            raise ValueError(f"Invalid status {state!r}; expected one of {VALID_STATUSES}")
        if (resume or retry_failed) and state is not None:
            raise ValueError("Cannot combine --resume/--retry-failed with --state filter; choose one.")
        if limit is not None and limit <= 0:
            raise ValueError("--limit must be a positive integer.")

        clauses: list[str] = []
        params: list[Any] = []

        if college_id is not None:
            clauses.append("college_id = ?")
            params.append(college_id)

        if resume and retry_failed:
            clauses.append("status IN ('in_progress', 'pending', 'failed')")
        elif resume:
            # Resume targets interrupted in-progress work first, then pending work, skipping completed
            clauses.append("status IN ('in_progress', 'pending')")
        elif retry_failed:
            clauses.append("status = 'failed'")
        elif state is not None:
            clauses.append("status = ?")
            params.append(state)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order_sql = (
            "ORDER BY CASE status WHEN 'in_progress' THEN 0 WHEN 'pending' THEN 1 WHEN 'failed' THEN 2 ELSE 3 END, college_id ASC"
            if (resume or retry_failed)
            else "ORDER BY college_id ASC"
        )
        limit_sql = "LIMIT ?" if limit is not None else ""
        if limit is not None:
            params.append(limit)

        query = f"SELECT * FROM colleges {where_sql} {order_sql} {limit_sql};"
        conn = self._connect()
        try:
            rows = conn.execute(query, params).fetchall()
            return [self._row_to_item(r) for r in rows]
        finally:
            conn.close()

    def mark_in_progress(self, college_id: int) -> None:
        """Transition a college to `in_progress`, incrementing attempts and setting `started_at`."""
        now = _utc_now_iso()
        with self.transaction() as conn:
            cur = conn.execute(
                """
                UPDATE colleges
                SET status = 'in_progress',
                    attempts = attempts + 1,
                    started_at = COALESCE(started_at, ?),
                    completed_at = NULL,
                    error_message = NULL,
                    updated_at = ?
                WHERE college_id = ?;
                """,
                (now, now, college_id),
            )
            if cur.rowcount == 0:
                raise KeyError(f"college_id={college_id} not found in state store.")
            self._log_event(conn, college_id, "started", {"started_at": now}, now)

    def mark_completed(
        self,
        college_id: int,
        *,
        collegedunia_url: str | None = None,
        official_website_url: str | None = None,
        cutoff_urls: list[str] | None = None,
        audit_summary: dict[str, Any] | None = None,
    ) -> None:
        """Mark a college `completed` only after its processing has finished."""
        now = _utc_now_iso()
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT status, started_at FROM colleges WHERE college_id = ?;",
                (college_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"college_id={college_id} not found in state store.")
            if row["status"] != "in_progress":
                raise ValueError(
                    f"Cannot mark college_id={college_id} as completed from status {row['status']!r}; "
                    "must be 'in_progress'."
                )

            conn.execute(
                """
                UPDATE colleges
                SET status = 'completed',
                    completed_at = ?,
                    updated_at = ?,
                    error_message = NULL,
                    collegedunia_url = COALESCE(?, collegedunia_url),
                    official_website_url = COALESCE(?, official_website_url),
                    scrape_status = 'done',
                    cutoff_urls_json = COALESCE(?, cutoff_urls_json),
                    audit_summary_json = COALESCE(?, audit_summary_json)
                WHERE college_id = ?;
                """,
                (
                    now,
                    now,
                    collegedunia_url,
                    official_website_url,
                    json.dumps(cutoff_urls) if cutoff_urls is not None else None,
                    json.dumps(audit_summary) if audit_summary is not None else None,
                    college_id,
                ),
            )
            self._log_event(conn, college_id, "completed", {"completed_at": now}, now)

    def mark_failed(self, college_id: int, error_message: str) -> None:
        """Mark a college `failed` and record the failure reason without marking it completed."""
        if not error_message.strip():
            raise ValueError("error_message cannot be empty when marking a college failed.")
        now = _utc_now_iso()
        with self.transaction() as conn:
            cur = conn.execute(
                """
                UPDATE colleges
                SET status = 'failed',
                    error_message = ?,
                    completed_at = NULL,
                    scrape_status = 'failed',
                    updated_at = ?
                WHERE college_id = ?;
                """,
                (error_message.strip(), now, college_id),
            )
            if cur.rowcount == 0:
                raise KeyError(f"college_id={college_id} not found in state store.")
            self._log_event(conn, college_id, "failed", {"error_message": error_message.strip()}, now)

    def recover_interrupted(self, note: str = "Recovered after interrupted run") -> int:
        """Safely reset interrupted `in_progress` colleges back to `pending` inside a transaction."""
        now = _utc_now_iso()
        with self.transaction() as conn:
            interrupted = conn.execute(
                "SELECT college_id FROM colleges WHERE status = 'in_progress';"
            ).fetchall()
            if not interrupted:
                return 0

            conn.execute(
                """
                UPDATE colleges
                SET status = 'pending',
                    error_message = ?,
                    updated_at = ?
                WHERE status = 'in_progress';
                """,
                (note, now),
            )
            for row in interrupted:
                self._log_event(conn, int(row["college_id"]), "recovered_interrupted", {"note": note}, now)
            return len(interrupted)

    def save_resolution_result(
        self,
        *,
        college_id: int,
        resolution_status: str,
        resolved_url: str | None,
        identity_score: float | None,
        reason: str,
    ) -> None:
        """Persist Stage 4 URL resolution & identity verification without marking completed."""
        now = _utc_now_iso()
        scrape_status_map = {
            "verified": "resolved_verified",
            "needs_review": "identity_uncertain",
            "failed": "resolve_failed",
        }
        scrape_status = scrape_status_map.get(resolution_status, resolution_status)

        with self.transaction() as conn:
            row = conn.execute("SELECT status FROM colleges WHERE college_id = ?;", (college_id,)).fetchone()
            if row is None:
                raise KeyError(f"college_id={college_id} not found in state store.")

            # Never mark completed here; failed resolution marks overall status='failed' for retry
            new_audit_status = row["status"]
            new_error = None
            if resolution_status == "failed":
                new_audit_status = "failed"
                new_error = reason
            elif resolution_status == "needs_review" and row["status"] == "in_progress":
                new_audit_status = "pending"

            conn.execute(
                """
                UPDATE colleges
                SET collegedunia_url = COALESCE(?, collegedunia_url),
                    scrape_status = ?,
                    scrape_error = ?,
                    identity_score = ?,
                    identity_notes = ?,
                    status = ?,
                    error_message = ?,
                    updated_at = ?
                WHERE college_id = ?;
                """,
                (
                    resolved_url,
                    scrape_status,
                    reason if resolution_status != "verified" else None,
                    identity_score,
                    reason,
                    new_audit_status,
                    new_error,
                    now,
                    college_id,
                ),
            )
            self._log_event(
                conn,
                college_id,
                f"url_{scrape_status}",
                {"resolved_url": resolved_url, "identity_score": identity_score, "reason": reason},
                now,
            )

    def save_collegedunia_scrape(
        self,
        *,
        college_id: int,
        collegedunia_url: str,
        scrape_status: str,
        official_website_url: str | None,
        courses: list[dict[str, Any]],
        cutoffs: list[dict[str, Any]],
        cutoff_check_status: str,
        cutoff_check_reason: str,
        error_message: str | None = None,
    ) -> None:
        """Persist Stage 4 scraped courses & cutoffs atomically without marking audit completed."""
        now = _utc_now_iso()
        cutoff_urls = [c["cutoff_url"] for c in cutoffs if c.get("cutoff_url")]

        with self.transaction() as conn:
            row = conn.execute("SELECT status FROM colleges WHERE college_id = ?;", (college_id,)).fetchone()
            if row is None:
                raise KeyError(f"college_id={college_id} not found in state store.")

            new_audit_status = row["status"]
            if scrape_status in ("scrape_failed", "blocked_or_robots"):
                new_audit_status = "failed"
            elif row["status"] == "pending":
                # Move to in_progress because Stage 4 ran, while Stages 5-7 are still pending
                new_audit_status = "in_progress"

            conn.execute(
                """
                UPDATE colleges
                SET collegedunia_url = ?,
                    official_website_url = COALESCE(?, official_website_url),
                    scrape_status = ?,
                    scrape_error = ?,
                    last_scraped_at = ?,
                    cutoff_urls_json = ?,
                    status = ?,
                    error_message = ?,
                    updated_at = ?
                WHERE college_id = ?;
                """,
                (
                    collegedunia_url,
                    official_website_url,
                    scrape_status,
                    error_message,
                    now,
                    json.dumps(cutoff_urls),
                    new_audit_status,
                    error_message if new_audit_status == "failed" else None,
                    now,
                    college_id,
                ),
            )

            conn.execute("DELETE FROM scraped_courses WHERE college_id = ?;", (college_id,))
            if courses:
                conn.executemany(
                    """
                    INSERT INTO scraped_courses (
                        college_id, course_name, course_url, study_mode,
                        duration_text, fee_text, source_url, retrieved_at,
                        parent_category, course_slug, page_context
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    [
                        (
                            college_id,
                            c["course_name"],
                            c.get("course_url"),
                            c.get("study_mode"),
                            c.get("duration_text"),
                            c.get("fee_text"),
                            c["source_url"],
                            c["retrieved_at"],
                            c.get("parent_category"),
                            c.get("course_slug"),
                            c.get("page_context"),
                        )
                        for c in courses
                    ],
                )

            conn.execute("DELETE FROM scraped_cutoffs WHERE college_id = ?;", (college_id,))
            if cutoffs:
                conn.executemany(
                    """
                    INSERT INTO scraped_cutoffs (
                        college_id, academic_year, link_text, cutoff_url,
                        course_or_category, cutoff_status, validation_status,
                        http_status_code, validation_reason, source_url, retrieved_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    [
                        (
                            college_id,
                            c.get("academic_year"),
                            c["link_text"],
                            c["cutoff_url"],
                            c.get("course_or_category"),
                            cutoff_check_status,
                            str(c.get("validation_status") or "not_checked"),
                            c.get("http_status_code"),
                            c.get("validation_reason"),
                            c["source_url"],
                            c["retrieved_at"],
                        )
                        for c in cutoffs
                    ],
                )
            else:
                # Record explicit cutoff check outcome even when no links were found or page was inaccessible
                conn.execute(
                    """
                    INSERT INTO scraped_cutoffs (
                        college_id, academic_year, link_text, cutoff_url,
                        course_or_category, cutoff_status, validation_status,
                        http_status_code, validation_reason, source_url, retrieved_at
                    )
                    VALUES (?, NULL, ?, '', NULL, ?, 'not_checked', NULL, NULL, ?, ?);
                    """,
                    (
                        college_id,
                        cutoff_check_reason,
                        cutoff_check_status,
                        f"{collegedunia_url.rstrip('/')}/cutoff",
                        now,
                    ),
                )

            self._log_event(
                conn,
                college_id,
                f"collegedunia_{scrape_status}",
                {
                    "courses_found": len(courses),
                    "cutoffs_found": len(cutoffs),
                    "cutoff_check_status": cutoff_check_status,
                    "official_website_url": official_website_url,
                },
                now,
            )

    def get_scraped_courses(self, college_id: int) -> list[dict[str, Any]]:
        """Return persisted Stage 4 scraped courses for a college."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM scraped_courses WHERE college_id = ? ORDER BY id ASC;",
                (college_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_scraped_cutoffs(self, college_id: int) -> list[dict[str, Any]]:
        """Return persisted Stage 4 cutoff check rows for a college."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM scraped_cutoffs WHERE college_id = ? ORDER BY id ASC;",
                (college_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def save_official_site_crawl(
        self,
        *,
        college_id: int,
        official_site_status: str,
        verified_url: str | None,
        courses: list[dict[str, Any]],
        fees: list[dict[str, Any]],
        pdf_records: list[dict[str, Any]],
        manual_review_notes: list[str],
        coverage_metadata: dict[str, Any] | None = None,
        error_message: str | None = None,
    ) -> None:
        """Persist Stage 5 official website data separately from Stage 4 without marking completed."""
        now = _utc_now_iso()
        with self.transaction() as conn:
            row = conn.execute("SELECT status FROM colleges WHERE college_id = ?;", (college_id,)).fetchone()
            if row is None:
                raise KeyError(f"college_id={college_id} not found in state store.")

            # Keep unresolved/inaccessible colleges out of 'failed' and never mark 'completed' in Stage 5
            new_audit_status = row["status"]
            if row["status"] == "pending" and official_site_status in ("crawl_ok", "crawl_partial"):
                new_audit_status = "in_progress"

            combined_notes = "; ".join(manual_review_notes) if manual_review_notes else error_message
            conn.execute(
                """
                UPDATE colleges
                SET official_site_status = ?,
                    official_site_error = ?,
                    official_site_verified_url = COALESCE(?, official_site_verified_url),
                    official_site_last_crawled_at = ?,
                    official_coverage_json = COALESCE(?, official_coverage_json),
                    status = ?,
                    updated_at = ?
                WHERE college_id = ?;
                """,
                (
                    official_site_status,
                    combined_notes,
                    verified_url,
                    now,
                    json.dumps(coverage_metadata) if coverage_metadata is not None else None,
                    new_audit_status,
                    now,
                    college_id,
                ),
            )

            conn.execute("DELETE FROM official_courses WHERE college_id = ?;", (college_id,))
            if courses:
                conn.executemany(
                    """
                    INSERT INTO official_courses (
                        college_id, course_name, degree_name, specialization, degree_level,
                        study_mode, duration_text, academic_year, admission_status, department_name,
                        evidence_type, source_url, page_title, pdf_page_number, retrieved_at,
                        normalized_course_name, normalization_note, needs_manual_review
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    [
                        (
                            college_id,
                            c["course_name"],
                            c.get("degree_name"),
                            c.get("specialization"),
                            c.get("degree_level"),
                            c.get("study_mode"),
                            c.get("duration_text"),
                            c.get("academic_year"),
                            c.get("admission_status"),
                            c.get("department_name"),
                            c["evidence_type"],
                            c["source_url"],
                            c.get("page_title"),
                            c.get("pdf_page_number"),
                            c["retrieved_at"],
                            c.get("normalized_course_name"),
                            c.get("normalization_note"),
                            1 if c.get("needs_manual_review") else 0,
                        )
                        for c in courses
                    ],
                )

            conn.execute("DELETE FROM official_fees WHERE college_id = ?;", (college_id,))
            if fees:
                conn.executemany(
                    """
                    INSERT INTO official_fees (
                        college_id, course_or_program, specialization, amount_text, amount_inr,
                        currency, academic_year, billing_period, fee_category,
                        needs_manual_review, review_reason, evidence_type, source_url,
                        page_title, pdf_page_number, retrieved_at,
                        entry_classification, linked_degree,
                        table_section_heading, parent_program_heading
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    [
                        (
                            college_id,
                            f["course_or_program"],
                            f.get("specialization"),
                            f["amount_text"],
                            f.get("amount_inr"),
                            f.get("currency"),
                            f.get("academic_year"),
                            f["billing_period"],
                            f["fee_category"],
                            1 if f.get("needs_manual_review") else 0,
                            f.get("review_reason"),
                            f["evidence_type"],
                            f["source_url"],
                            f.get("page_title"),
                            f.get("pdf_page_number"),
                            f["retrieved_at"],
                            f.get("entry_classification") or "unclassified",
                            f.get("linked_degree"),
                            f.get("table_section_heading"),
                            f.get("parent_program_heading"),
                        )
                        for f in fees
                    ],
                )

            conn.execute("DELETE FROM official_pdf_evidence WHERE college_id = ?;", (college_id,))
            if pdf_records:
                conn.executemany(
                    """
                    INSERT INTO official_pdf_evidence (
                        college_id, pdf_url, pdf_title, page_count, extraction_status,
                        is_scanned_ocr_required, error_message, retrieved_at, sample_text
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    [
                        (
                            college_id,
                            p["pdf_url"],
                            p.get("pdf_title"),
                            int(p.get("page_count", 0)),
                            p["extraction_status"],
                            1 if p.get("is_scanned_ocr_required") else 0,
                            p.get("error_message"),
                            p["retrieved_at"],
                            p.get("sample_text", ""),
                        )
                        for p in pdf_records
                    ],
                )

            self._log_event(
                conn,
                college_id,
                f"official_{official_site_status}",
                {
                    "verified_url": verified_url,
                    "courses_found": len(courses),
                    "fees_found": len(fees),
                    "pdfs_processed": len(pdf_records),
                    "manual_review_notes": manual_review_notes,
                },
                now,
            )

    def get_official_courses(self, college_id: int) -> list[dict[str, Any]]:
        """Return persisted Stage 5 official-website courses for a college."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM official_courses WHERE college_id = ? ORDER BY id ASC;",
                (college_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_official_fees(self, college_id: int) -> list[dict[str, Any]]:
        """Return persisted Stage 5 official-website fees for a college."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM official_fees WHERE college_id = ? ORDER BY id ASC;",
                (college_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_official_pdfs(self, college_id: int) -> list[dict[str, Any]]:
        """Return persisted Stage 5 official PDF extraction summaries for a college."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM official_pdf_evidence WHERE college_id = ? ORDER BY id ASC;",
                (college_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def save_ai_stage6_results(
        self,
        *,
        college_id: int,
        extracted_courses: list[dict[str, Any]],
        match_results: list[dict[str, Any]],
        counts_by_classification: dict[str, int],
        warnings: list[str] | None = None,
        usage_summary: dict[str, Any] | None = None,
    ) -> None:
        """Persist Stage 6 AI-extracted courses, match results, and usage checkpoint cleanly."""
        now = _utc_now_iso()
        with self.transaction() as conn:
            row = conn.execute("SELECT status FROM colleges WHERE college_id = ?;", (college_id,)).fetchone()
            if row is None:
                raise KeyError(f"college_id={college_id} not found in state store.")

            conn.execute("DELETE FROM ai_extracted_courses WHERE college_id = ?;", (college_id,))
            if extracted_courses:
                conn.executemany(
                    """
                    INSERT INTO ai_extracted_courses (
                        college_id, course_name, normalized_course_name, degree_name,
                        specialization, degree_level, study_mode, duration_years,
                        academic_year, department, admission_availability,
                        year_wise_fees_json, evidence_snippet, confidence,
                        extraction_status, needs_manual_review, review_reason,
                        source_url, page_title, pdf_page_number, model_name,
                        prompt_version, input_tokens, output_tokens,
                        estimated_cost_usd, retrieved_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    [
                        (
                            college_id,
                            c["course_name"],
                            c.get("normalized_course_name"),
                            c.get("degree_name"),
                            c.get("specialization"),
                            c.get("degree_level"),
                            c.get("study_mode"),
                            c.get("duration_years"),
                            c.get("academic_year"),
                            c.get("department"),
                            c.get("admission_availability"),
                            json.dumps(c.get("year_wise_fees", [])),
                            c["evidence_snippet"],
                            c.get("confidence", "medium"),
                            c.get(
                                "extraction_status",
                                "needs_review" if c.get("needs_manual_review") else "grounded",
                            ),
                            1 if c.get("needs_manual_review") else 0,
                            c.get("review_reason"),
                            c["source_url"],
                            c.get("page_title"),
                            c.get("pdf_page_number"),
                            c.get("model_name"),
                            c.get("prompt_version"),
                            int(c.get("input_tokens") or 0),
                            int(c.get("output_tokens") or 0),
                            c.get("estimated_cost_usd"),
                            c["retrieved_at"],
                        )
                        for c in extracted_courses
                    ],
                )

            conn.execute("DELETE FROM course_match_results WHERE college_id = ?;", (college_id,))
            if match_results:
                conn.executemany(
                    """
                    INSERT INTO course_match_results (
                        college_id, classification, csv_course_id, csv_course_name,
                        normalized_course_name, collegedunia_course_name,
                        official_course_name, study_mode, similarity_score, used_llm,
                        match_status, reason, evidence_snippet, evidence_urls_json,
                        pdf_page_number, model_name, prompt_version,
                        input_tokens, output_tokens, estimated_cost_usd, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    [
                        (
                            college_id,
                            m["classification"],
                            m.get("csv_course_id"),
                            m.get("csv_course_name"),
                            m.get("normalized_course_name"),
                            m.get("collegedunia_course_name"),
                            m.get("official_course_name"),
                            m.get("study_mode"),
                            m.get("similarity_score"),
                            1 if m.get("used_llm") else 0,
                            m.get("match_status", "completed"),
                            m["reason"],
                            m.get("evidence_snippet"),
                            json.dumps(list(m.get("evidence_urls", []))),
                            m.get("pdf_page_number"),
                            m.get("model_name"),
                            m.get("prompt_version"),
                            int(m.get("input_tokens") or 0),
                            int(m.get("output_tokens") or 0),
                            m.get("estimated_cost_usd"),
                            now,
                        )
                        for m in match_results
                    ],
                )

            if usage_summary is not None:
                self._upsert_ai_usage_log(conn, college_id=college_id, usage_summary=usage_summary, updated_at=now)

            summary_payload = {
                "stage6_extracted_courses": len(extracted_courses),
                "match_counts": counts_by_classification,
                "warnings": warnings or [],
                "usage_summary": usage_summary,
            }
            conn.execute(
                """
                UPDATE colleges
                SET audit_summary_json = ?,
                    updated_at = ?
                WHERE college_id = ?;
                """,
                (json.dumps(summary_payload), now, college_id),
            )
            self._log_event(conn, college_id, "stage6_ai_matched", summary_payload, now)

    @staticmethod
    def _upsert_ai_usage_log(
        conn: sqlite3.Connection,
        *,
        college_id: int,
        usage_summary: dict[str, Any],
        updated_at: str,
    ) -> None:
        existing_row = conn.execute(
            "SELECT errors_json FROM ai_usage_logs WHERE college_id = ?;",
            (college_id,),
        ).fetchone()
        try:
            prior_errs = json.loads(str(existing_row["errors_json"])) if existing_row and existing_row["errors_json"] else []
        except (TypeError, json.JSONDecodeError):
            prior_errs = []
        new_errs = list(usage_summary.get("errors") or [])
        merged_errs = [*prior_errs, *new_errs][-100:]

        last_api = int(usage_summary.get("last_run_api_calls") if usage_summary.get("last_run_api_calls") is not None else (usage_summary.get("api_calls") or 0))
        last_cache = int(usage_summary.get("last_run_cache_hits") if usage_summary.get("last_run_cache_hits") is not None else (usage_summary.get("cache_hits") or 0))
        last_retries = int(usage_summary.get("last_run_retries_count") if usage_summary.get("last_run_retries_count") is not None else (usage_summary.get("retries_count") or 0))
        last_failed = int(usage_summary.get("last_run_failed_calls") if usage_summary.get("last_run_failed_calls") is not None else (usage_summary.get("failed_calls") or 0))
        last_in = int(usage_summary.get("last_run_input_tokens") if usage_summary.get("last_run_input_tokens") is not None else (usage_summary.get("input_tokens") or 0))
        last_out = int(usage_summary.get("last_run_output_tokens") if usage_summary.get("last_run_output_tokens") is not None else (usage_summary.get("output_tokens") or 0))
        raw_cost = usage_summary.get("last_run_estimated_cost_usd")
        last_cost = round(float(raw_cost if raw_cost is not None else (usage_summary.get("estimated_cost_usd") or 0.0)), 6)

        conn.execute(
            """
            INSERT INTO ai_usage_logs (
                college_id, model_name, prompt_version, stage_status,
                api_calls, cache_hits, retries_count, failed_calls,
                input_tokens, output_tokens, estimated_cost_usd,
                budget_remaining, errors_json, updated_at,
                last_run_api_calls, last_run_cache_hits, last_run_retries_count,
                last_run_failed_calls, last_run_input_tokens, last_run_output_tokens,
                last_run_estimated_cost_usd
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(college_id) DO UPDATE SET
                model_name         = excluded.model_name,
                prompt_version     = excluded.prompt_version,
                stage_status       = excluded.stage_status,
                api_calls          = ai_usage_logs.api_calls + excluded.last_run_api_calls,
                cache_hits         = ai_usage_logs.cache_hits + excluded.last_run_cache_hits,
                retries_count      = ai_usage_logs.retries_count + excluded.last_run_retries_count,
                failed_calls       = ai_usage_logs.failed_calls + excluded.last_run_failed_calls,
                input_tokens       = ai_usage_logs.input_tokens + excluded.last_run_input_tokens,
                output_tokens      = ai_usage_logs.output_tokens + excluded.last_run_output_tokens,
                estimated_cost_usd = ROUND(ai_usage_logs.estimated_cost_usd + excluded.last_run_estimated_cost_usd, 6),
                last_run_api_calls = excluded.last_run_api_calls,
                last_run_cache_hits = excluded.last_run_cache_hits,
                last_run_retries_count = excluded.last_run_retries_count,
                last_run_failed_calls = excluded.last_run_failed_calls,
                last_run_input_tokens = excluded.last_run_input_tokens,
                last_run_output_tokens = excluded.last_run_output_tokens,
                last_run_estimated_cost_usd = excluded.last_run_estimated_cost_usd,
                budget_remaining   = excluded.budget_remaining,
                errors_json        = excluded.errors_json,
                updated_at         = excluded.updated_at;
            """,
            (
                college_id,
                str(usage_summary.get("model_name") or ""),
                str(usage_summary.get("prompt_version") or ""),
                str(usage_summary.get("stage_status") or "completed"),
                last_api,
                last_cache,
                last_retries,
                last_failed,
                last_in,
                last_out,
                last_cost,
                int(usage_summary.get("budget_remaining") or 0),
                json.dumps(merged_errs),
                updated_at,
                last_api,
                last_cache,
                last_retries,
                last_failed,
                last_in,
                last_out,
                last_cost,
            ),
        )

    def save_ai_usage_log(self, *, college_id: int, usage_summary: dict[str, Any]) -> None:
        """Persist or update Stage 6 AI usage / resume checkpoint independently."""
        now = _utc_now_iso()
        with self.transaction() as conn:
            self._upsert_ai_usage_log(conn, college_id=college_id, usage_summary=usage_summary, updated_at=now)

    def get_ai_usage_logs(self, college_ids: list[int] | None = None) -> list[dict[str, Any]]:
        """Return persisted per-college Stage 6 AI usage logs ordered by college_id."""
        conn = self._connect()
        try:
            if college_ids:
                placeholders = ",".join("?" for _ in college_ids)
                rows = conn.execute(
                    f"""
                    SELECT * FROM ai_usage_logs
                    WHERE college_id IN ({placeholders})
                    ORDER BY college_id ASC;
                    """,
                    tuple(college_ids),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM ai_usage_logs ORDER BY college_id ASC;"
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def is_ai_college_completed(
        self,
        college_id: int,
        *,
        model_name: str,
        prompt_version: str,
    ) -> bool:
        """Return True when Stage 6 already completed cleanly for this model & prompt version."""
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT stage_status, model_name, prompt_version
                FROM ai_usage_logs
                WHERE college_id = ?;
                """,
                (college_id,),
            ).fetchone()
            if row is None:
                return False
            return (
                str(row["stage_status"]) == "completed"
                and str(row["model_name"]) == model_name
                and str(row["prompt_version"]) == prompt_version
            )
        finally:
            conn.close()

    def get_ai_extracted_courses(self, college_id: int) -> list[dict[str, Any]]:
        """Return persisted Stage 6 AI-extracted courses for a college."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM ai_extracted_courses WHERE college_id = ? ORDER BY id ASC;",
                (college_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_course_match_results(self, college_id: int) -> list[dict[str, Any]]:
        """Return persisted Stage 6 course matching results for a college."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM course_match_results WHERE college_id = ? ORDER BY id ASC;",
                (college_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_budget_ledger(self, scope: str = "stage8_live") -> dict[str, Any] | None:
        """Return persisted cumulative AI budget ledger row for `scope`, if initialized."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM ai_budget_ledger WHERE scope = ?;",
                (scope,),
            ).fetchone()
            return dict(row) if row is not None else None
        finally:
            conn.close()

    def get_or_init_budget_ledger(self, scope: str = "stage8_live", *, max_calls: int = 20) -> dict[str, Any]:
        """Initialize budget ledger idempotently without resetting live_calls or raising existing cap."""
        now = _utc_now_iso()
        capped = max(0, int(max_calls))
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO ai_budget_ledger (scope, max_calls, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(scope) DO NOTHING;
                """,
                (scope, capped, now),
            )
            row = conn.execute(
                "SELECT * FROM ai_budget_ledger WHERE scope = ?;",
                (scope,),
            ).fetchone()
            assert row is not None
            return dict(row)

    def reserve_budget_slot(
        self,
        scope: str = "stage8_live",
        *,
        max_calls: int = 20,
        is_retry: bool = False,
    ) -> tuple[bool, dict[str, Any]]:
        """Atomically reserve one live API call slot inside BEGIN IMMEDIATE before network I/O."""
        now = _utc_now_iso()
        requested_cap = max(0, int(max_calls))
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO ai_budget_ledger (scope, max_calls, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(scope) DO NOTHING;
                """,
                (scope, requested_cap, now),
            )
            row = conn.execute(
                "SELECT * FROM ai_budget_ledger WHERE scope = ?;",
                (scope,),
            ).fetchone()
            assert row is not None
            persisted_cap = int(row["max_calls"])
            effective_cap = min(persisted_cap, requested_cap) if requested_cap > 0 else persisted_cap
            live_calls = int(row["live_calls"])
            if live_calls >= effective_cap:
                return False, dict(row)

            conn.execute(
                """
                UPDATE ai_budget_ledger
                SET live_calls = live_calls + 1,
                    retries_count = retries_count + ?,
                    updated_at = ?
                WHERE scope = ?;
                """,
                (1 if is_retry else 0, now, scope),
            )
            updated = conn.execute(
                "SELECT * FROM ai_budget_ledger WHERE scope = ?;",
                (scope,),
            ).fetchone()
            assert updated is not None
            return True, dict(updated)

    def record_budget_outcome(
        self,
        scope: str = "stage8_live",
        *,
        from_cache: bool,
        input_tokens: int = 0,
        output_tokens: int = 0,
        estimated_cost_usd: float | None = None,
        failed: bool = False,
        error: str | None = None,
        max_calls: int = 20,
    ) -> dict[str, Any]:
        """Record cache hit or live API tokens/cost/errors atomically without resetting live_calls."""
        now = _utc_now_iso()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO ai_budget_ledger (scope, max_calls, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(scope) DO NOTHING;
                """,
                (scope, max(0, int(max_calls)), now),
            )
            if from_cache:
                conn.execute(
                    """
                    UPDATE ai_budget_ledger
                    SET cache_hits = cache_hits + 1,
                        updated_at = ?
                    WHERE scope = ?;
                    """,
                    (now, scope),
                )
            else:
                row = conn.execute(
                    "SELECT errors_json FROM ai_budget_ledger WHERE scope = ?;",
                    (scope,),
                ).fetchone()
                try:
                    errs = json.loads(str(row["errors_json"])) if row and row["errors_json"] else []
                except json.JSONDecodeError:
                    errs = []
                if error:
                    errs.append(error)
                    errs = errs[-100:]
                cost_delta = float(estimated_cost_usd or 0.0)
                conn.execute(
                    """
                    UPDATE ai_budget_ledger
                    SET failed_calls = failed_calls + ?,
                        input_tokens = input_tokens + ?,
                        output_tokens = output_tokens + ?,
                        estimated_cost_usd = ROUND(estimated_cost_usd + ?, 6),
                        errors_json = ?,
                        updated_at = ?
                    WHERE scope = ?;
                    """,
                    (
                        1 if failed else 0,
                        max(0, int(input_tokens)),
                        max(0, int(output_tokens)),
                        max(0.0, cost_delta),
                        json.dumps(errs),
                        now,
                        scope,
                    ),
                )
            updated = conn.execute(
                "SELECT * FROM ai_budget_ledger WHERE scope = ?;",
                (scope,),
            ).fetchone()
            assert updated is not None
            return dict(updated)

    def _log_event(
        self,
        conn: sqlite3.Connection,
        college_id: int,
        event_type: str,
        details: dict[str, Any],
        timestamp: str,
    ) -> None:
        conn.execute(
            """
            INSERT INTO audit_events (college_id, event_type, details_json, created_at)
            VALUES (?, ?, ?, ?);
            """,
            (college_id, event_type, json.dumps(details), timestamp),
        )
