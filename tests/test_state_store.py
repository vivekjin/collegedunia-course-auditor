"""Unit and integration tests for Stage 3 SQLite state store and CLI queue management."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

import main as cli_main
from src.audit.state_store import StateStore
from src.config import get_settings


def _synthetic_colleges_df(count: int = 5) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "college_id": list(range(1, count + 1)),
            "college_name": [f"College {i}" for i in range(1, count + 1)],
            "state_name": ["Tamil Nadu" if i % 2 else "Maharashtra" for i in range(1, count + 1)],
            "city_name": ["Chennai" if i % 2 else "Pune" for i in range(1, count + 1)],
            "course_count": [10 + i for i in range(1, count + 1)],
        }
    )


def test_db_initialization_and_20658_scale_without_duplicates(tmp_path: Path) -> None:
    """Initialize SQLite store and insert 20,658 colleges cleanly without duplicates."""
    db_path = tmp_path / "cache" / "audit.db"
    store = StateStore(db_path)

    assert db_path.exists()
    colleges_df = _synthetic_colleges_df(count=20658)

    first = store.populate_colleges(colleges_df)
    assert first["inserted"] == 20658
    assert first["total_in_db"] == 20658

    # Repeated initialization must remain idempotent with zero duplicates
    second = store.populate_colleges(colleges_df)
    assert second["inserted"] == 0
    assert second["preserved_existing"] == 20658
    assert second["total_in_db"] == 20658

    summary = store.get_summary()
    assert summary.total == 20658
    assert summary.pending == 20658
    assert summary.completed == 0


def test_status_updates_failed_handling_and_resume(tmp_path: Path) -> None:
    """Verify pending -> in_progress -> completed/failed transitions and --resume selection."""
    store = StateStore(tmp_path / "cache" / "audit.db")
    store.populate_colleges(_synthetic_colleges_df(count=5))

    # College 1 completes normally
    store.mark_in_progress(1)
    in_prog = store.get_college(1)
    assert in_prog is not None and in_prog.status == "in_progress" and in_prog.attempts == 1
    assert in_prog.started_at is not None and in_prog.completed_at is None

    store.mark_completed(
        1,
        collegedunia_url="https://collegedunia.com/college/1-sample",
        official_website_url="https://college1.edu.in",
        cutoff_urls=["https://collegedunia.com/college/1-sample/cutoff"],
        audit_summary={"additions": 2, "deletions": 1},
    )
    done = store.get_college(1)
    assert done is not None and done.status == "completed" and done.completed_at is not None
    assert done.collegedunia_url == "https://collegedunia.com/college/1-sample"

    # Cannot mark a pending college directly completed without finishing in_progress
    with pytest.raises(ValueError):
        store.mark_completed(2)

    # College 2 fails cleanly (completed_at stays None, error_message recorded)
    store.mark_in_progress(2)
    store.mark_failed(2, "HTTP 503 Service Unavailable on official site")
    failed = store.get_college(2)
    assert failed is not None
    assert failed.status == "failed"
    assert failed.completed_at is None
    assert "503" in (failed.error_message or "")

    # College 3 is interrupted mid-processing (`in_progress`), 4 & 5 remain `pending`
    store.mark_in_progress(3)

    summary = store.get_summary()
    assert (summary.total, summary.completed, summary.failed, summary.in_progress, summary.pending) == (5, 1, 1, 1, 2)

    # Resume selects interrupted (3) first, then pending (4, 5), skipping completed (1) and failed (2)
    resumable = store.select_colleges(resume=True)
    assert [c.college_id for c in resumable] == [3, 4, 5]


def test_repeated_init_preserves_completed_and_failed_records(tmp_path: Path) -> None:
    """Repeated Parquet/DataFrame population must never reset completed or failed work."""
    parquet_path = tmp_path / "data" / "output" / "cleaned_courses.parquet"
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "college_id": [10, 10, 20, 30],
            "college_name": ["Alpha", "Alpha", "Beta", "Gamma"],
            "state_name": ["TN", "TN", "KA", "MH"],
            "city_name": ["Chennai", "Chennai", "Bengaluru", "Pune"],
        }
    ).to_parquet(parquet_path, index=False)

    store = StateStore(tmp_path / "cache" / "audit.db")
    store.populate_from_parquet(parquet_path)

    store.mark_in_progress(10)
    store.mark_completed(10)
    store.mark_in_progress(20)
    store.mark_failed(20, "Timeout")

    # Re-populate from the same Parquet file
    resync = store.populate_from_parquet(parquet_path)
    assert resync["inserted"] == 0
    assert resync["preserved_existing"] == 3

    assert store.get_college(10).status == "completed"
    assert store.get_college(20).status == "failed"
    assert store.get_college(30).status == "pending"


def test_transaction_rollback_and_interruption_recovery(tmp_path: Path) -> None:
    """Verify failed transactions roll back atomically and interrupted work recovers safely."""
    store = StateStore(tmp_path / "cache" / "audit.db")
    store.populate_colleges(_synthetic_colleges_df(count=3))

    # Simulate an exception mid-transaction: insert/update must roll back completely
    with pytest.raises(RuntimeError):
        with store.transaction() as conn:
            conn.execute("UPDATE colleges SET status = 'completed' WHERE college_id = 1;")
            raise RuntimeError("Simulated crash mid-transaction")

    assert store.get_college(1).status == "pending"

    # Simulate interruption while college 2 was in_progress
    store.mark_in_progress(2)
    assert store.get_college(2).status == "in_progress"

    recovered_count = store.recover_interrupted()
    assert recovered_count == 1
    recovered = store.get_college(2)
    assert recovered is not None
    assert recovered.status == "pending"
    assert recovered.completed_at is None
    assert "interrupted" in (recovered.error_message or "").lower()


def test_cli_flags_and_reporting(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify main.py CLI flags (--college-id, --state, --limit, --resume) output expected summary."""
    db_path = tmp_path / "cache" / "audit.db"
    parquet_path = tmp_path / "data" / "output" / "cleaned_courses.parquet"
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "college_id": [1, 2, 3, 4],
            "college_name": ["C1", "C2", "C3", "C4"],
            "state_name": ["TN", "KA", "MH", "DL"],
            "city_name": ["Chennai", "Bengaluru", "Pune", "Delhi"],
        }
    ).to_parquet(parquet_path, index=False)

    store = StateStore(db_path)
    store.populate_from_parquet(parquet_path)
    store.mark_in_progress(1)
    store.mark_completed(1)
    store.mark_in_progress(2)
    store.mark_failed(2, "DNS lookup failed")

    # Test --resume with --limit 1
    exit_code = cli_main.main(
        ["--db-path", str(db_path), "--parquet-path", str(parquet_path), "--resume", "--limit", "1"]
    )
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Total colleges       : 4" in out
    assert "Completed colleges   : 1" in out
    assert "Failed colleges      : 1" in out
    assert "Pending colleges     : 2" in out
    assert "college_id=3" in out
    assert "college_id=1" not in out

    # Test --state failed
    exit_code = cli_main.main(
        ["--db-path", str(db_path), "--parquet-path", str(parquet_path), "--state", "failed"]
    )
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "college_id=2" in out
    assert "DNS lookup failed" in out

    # Test --college-id 1
    exit_code = cli_main.main(
        ["--db-path", str(db_path), "--parquet-path", str(parquet_path), "--college-id", "1"]
    )
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "college_id=1 | status=completed" in out


def test_real_parquet_populates_20658_colleges_untouched(tmp_path: Path) -> None:
    """Integration test: populate a temp DB from real cleaned Parquet without touching source files."""
    settings = get_settings()
    parquet_path = settings.output_dir / "cleaned_courses.parquet"
    if not parquet_path.exists():
        pytest.skip("Stage 2 cleaned_courses.parquet not present")

    parquet_hash_before = hashlib.sha256(parquet_path.read_bytes()).hexdigest()
    csv_hash_before = hashlib.sha256(settings.input_csv_path.read_bytes()).hexdigest()

    store = StateStore(tmp_path / "audit.db")
    res = store.populate_from_parquet(parquet_path)

    assert res["total_in_db"] == 20658
    assert store.get_summary().pending == 20658

    # Neither cleaned Parquet nor original CSV is modified
    assert hashlib.sha256(parquet_path.read_bytes()).hexdigest() == parquet_hash_before
    assert hashlib.sha256(settings.input_csv_path.read_bytes()).hexdigest() == csv_hash_before
