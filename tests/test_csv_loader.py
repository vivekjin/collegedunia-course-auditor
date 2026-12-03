"""Synthetic unit tests and real-dataset integration test for Stage 2 CSV ingestion & cleaning."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from src.config import get_settings
from src.ingestion.cleaner import clean_and_export, clean_dataframe
from src.ingestion.csv_loader import EXPECTED_RAW_COLUMNS, inspect_raw_dataframe, load_raw_csv


def _write_synthetic_csv(csv_path: Path, rows: list[list[str]]) -> None:
    """Create a synthetic CSV with the exact 18-column header (trailing blank header)."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    header = [col if col != "Unnamed: 17" else "" for col in EXPECTED_RAW_COLUMNS]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def _sample_row(**overrides: str) -> list[str]:
    base = {
        "college_id": "1",
        "college_name": "Sample College",
        "state_name": "Tamil Nadu",
        "city_name": "Chennai",
        "course_id": "100",
        "course_tag_id": "2",
        "course_tag_name": "B.Com",
        "course_name": "Bachelor of Commerce [B.Com]",
        "courses_could_be": "Full Time",
        "level": "Graduation",
        "duration_year": "3",
        "academic_year": "2026",
        "fees_accepting_type": "year",
        "Last Updated Total Fees": "30000",
        "Fees Updation": "1/100",
        "head_one": "",
        "head_two": "",
        "Unnamed: 17": "1/100",
    }
    base.update(overrides)
    return [base[col] for col in EXPECTED_RAW_COLUMNS]


def test_raw_inspection_and_non_destructive_cleaning(tmp_path: Path) -> None:
    """Verify raw inspection, academic_year anomalies, Excel fee corruption, and transparency log."""
    csv_path = tmp_path / "data" / "input" / "customise_course.csv"
    rows = [
        # Row 2: Excel Mon-YY corruption + extra whitespace
        _sample_row(
            course_id="3717",
            college_name="  AVVM  Sri Pushpam College  ",
            course_name="Bachelor of Commerce  [B.Com]",
            **{"Fees Updation": "Jan-17", "Unnamed: 17": "1/3717"},
        ),
        # Row 3: Excel DD-Mon corruption + #N/A fee + NULL fee type
        _sample_row(
            course_id="1",
            fees_accepting_type="NULL",
            **{"Last Updated Total Fees": "#N/A", "Fees Updation": "01-Jan", "Unnamed: 17": "1/1"},
        ),
        # Row 4: academic_year = 'website'
        _sample_row(
            college_id="2",
            course_id="201",
            academic_year="website",
            **{"Fees Updation": "2/201", "Unnamed: 17": "2/201"},
        ),
        # Row 5: academic_year = '0'
        _sample_row(
            college_id="2",
            course_id="202",
            academic_year="0",
            **{"Fees Updation": "2/202", "Unnamed: 17": "2/202"},
        ),
    ]
    _write_synthetic_csv(csv_path, rows)

    raw_df = load_raw_csv(csv_path)
    raw_report = inspect_raw_dataframe(raw_df, csv_path=csv_path)

    assert raw_report["total_rows"] == 4
    assert raw_report["total_columns"] == 18
    ay_col = next(c for c in raw_report["columns"] if c["column_name"] == "academic_year")
    assert ay_col["empty_count"] == 0
    fee_col = next(c for c in raw_report["columns"] if c["column_name"] == "Last Updated Total Fees")
    assert fee_col["placeholder_tokens"] == {"#N/A": 1}

    cleaned_df, tx_df, summary = clean_dataframe(raw_df)

    # All 4 rows preserved
    assert summary["original_row_count"] == 4
    assert summary["cleaned_row_count"] == 4
    assert summary["reconciles_total_rows"] is True

    # Whitespace cleaned
    assert cleaned_df.loc[0, "college_name"] == "AVVM Sri Pushpam College"
    assert cleaned_df.loc[0, "course_name"] == "Bachelor of Commerce [B.Com]"

    # Excel corruption flagged & raw values preserved
    assert "FEES_UPDATION_EXCEL_DATE_MON_YY" in cleaned_df.loc[0, "quality_flags"]
    assert cleaned_df.loc[0, "fees_updation_raw"] == "Jan-17"
    assert cleaned_df.loc[0, "college_course_key"] == "1/3717"
    assert "FEES_UPDATION_EXCEL_DATE_DD_MON" in cleaned_df.loc[1, "quality_flags"]
    assert cleaned_df.loc[1, "fees_updation_raw"] == "01-Jan"

    # #N/A and NULL converted to <NA> while raw values preserved
    assert pd.isna(cleaned_df.loc[1, "last_updated_total_fees"])
    assert cleaned_df.loc[1, "last_updated_total_fees_raw"] == "#N/A"
    assert pd.isna(cleaned_df.loc[1, "fees_accepting_type"])
    assert cleaned_df.loc[1, "fees_accepting_type_raw"] == "NULL"

    # academic_year anomalies preserved & flagged
    assert cleaned_df.loc[2, "academic_year_raw"] == "website"
    assert pd.isna(cleaned_df.loc[2, "academic_year"])
    assert "ACADEMIC_YEAR_WEBSITE" in cleaned_df.loc[2, "quality_flags"]

    assert cleaned_df.loc[3, "academic_year_raw"] == "0"
    assert pd.isna(cleaned_df.loc[3, "academic_year"])
    assert "ACADEMIC_YEAR_ZERO" in cleaned_df.loc[3, "quality_flags"]

    # Transformation log recorded schema rename, whitespace, NAs, and anomalies
    assert not tx_df.empty
    assert "whitespace_normalization" in set(tx_df["transformation_type"])
    assert "corruption_flagged_preserved" in set(tx_df["transformation_type"])
    assert "anomaly_flagged_and_preserved" in set(tx_df["transformation_type"])


def test_duplicate_classification_and_export_artifacts(tmp_path: Path) -> None:
    """Verify exact_duplicate, possible_duplicate, conflicting_record, and full file exports."""
    csv_path = tmp_path / "data" / "input" / "customise_course.csv"
    rows = [
        # Group A: exact_duplicate (all non-ID columns identical across course_ids 10 & 11)
        _sample_row(college_id="10", course_id="10", course_name="Ph.D. (Math)", **{"Fees Updation": "10/10", "Unnamed: 17": "10/10"}),
        _sample_row(college_id="10", course_id="11", course_name="Ph.D. (Math)", **{"Fees Updation": "10/11", "Unnamed: 17": "10/11"}),
        # Group B: possible_duplicate (core metadata matches; academic_year differs 2025 vs 2026)
        _sample_row(college_id="20", course_id="20", course_name="Ph.D. (Physics)", academic_year="2025", **{"Fees Updation": "20/20", "Unnamed: 17": "20/20"}),
        _sample_row(college_id="20", course_id="21", course_name="Ph.D. (Physics)", academic_year="2026", **{"Fees Updation": "20/21", "Unnamed: 17": "20/21"}),
        # Group C: conflicting_record (fees differ: 30000 vs 50000)
        _sample_row(college_id="30", course_id="30", course_name="M.Phil. (CS)", **{"Last Updated Total Fees": "30000", "Fees Updation": "30/30", "Unnamed: 17": "30/30"}),
        _sample_row(college_id="30", course_id="31", course_name="M.Phil. (CS)", **{"Last Updated Total Fees": "50000", "Fees Updation": "30/31", "Unnamed: 17": "30/31"}),
        # Group D: NOT a duplicate because one is Full Time and one is Part Time
        _sample_row(college_id="40", course_id="40", course_name="Ph.D. (Commerce)", courses_could_be="Full Time", **{"Fees Updation": "40/40", "Unnamed: 17": "40/40"}),
        _sample_row(college_id="40", course_id="41", course_name="Ph.D. (Commerce)", courses_could_be="Part Time", **{"Fees Updation": "40/41", "Unnamed: 17": "40/41"}),
    ]
    _write_synthetic_csv(csv_path, rows)

    settings = get_settings(project_root=tmp_path)
    result = clean_and_export(settings=settings)

    assert result.parquet_path.exists()
    assert result.quality_report_path.exists()
    assert result.anomalies_csv_path.exists()
    assert result.transformation_log_path.exists()

    parquet_df = pd.read_parquet(result.parquet_path)
    assert len(parquet_df) == 8

    assert list(parquet_df.loc[0:1, "duplicate_classification"]) == ["exact_duplicate", "exact_duplicate"]
    assert list(parquet_df.loc[2:3, "duplicate_classification"]) == ["possible_duplicate", "possible_duplicate"]
    assert list(parquet_df.loc[4:5, "duplicate_classification"]) == ["conflicting_record", "conflicting_record"]
    assert list(parquet_df.loc[6:7, "duplicate_classification"]) == ["unique", "unique"]

    report = json.loads(result.quality_report_path.read_text(encoding="utf-8"))
    dup_sum = report["cleaning_summary"]["duplicate_summary"]
    assert dup_sum["exact_duplicate_groups"] == 1
    assert dup_sum["possible_duplicate_groups"] == 1
    assert dup_sum["conflicting_record_groups"] == 1
    assert report["cleaning_summary"]["reconciles_total_rows"] is True


def test_real_dataset_stage2_integration() -> None:
    """Integration test against the real 72 MB dataset verifying reconciliation & non-modification."""
    settings = get_settings()
    if not settings.input_csv_path.exists():
        pytest.skip("Real dataset not present")

    before_stat = settings.input_csv_path.stat()
    before_hash = hashlib.sha256(settings.input_csv_path.read_bytes()).hexdigest()

    result = clean_and_export(settings=settings)

    after_stat = settings.input_csv_path.stat()
    after_hash = hashlib.sha256(settings.input_csv_path.read_bytes()).hexdigest()

    # Source file must remain completely untouched
    assert before_stat.st_size == after_stat.st_size
    assert before_hash == after_hash

    summary = result.quality_report["cleaning_summary"]
    raw_info = result.quality_report["raw_inspection"]

    assert raw_info["total_rows"] == 364080
    assert summary["original_row_count"] == 364080
    assert summary["cleaned_row_count"] == 364080
    assert summary["rows_removed_count"] == 0
    assert summary["reconciles_total_rows"] is True

    flags = summary["flag_counts"]
    assert flags.get("ACADEMIC_YEAR_WEBSITE") == 1
    assert flags.get("ACADEMIC_YEAR_ZERO") == 204
    assert flags.get("FEES_UPDATION_EXCEL_DATE_MON_YY", 0) + flags.get("FEES_UPDATION_EXCEL_DATE_DD_MON", 0) == 103

    dup_sum = summary["duplicate_summary"]
    # 395 raw same-mode groups + 1 additional group revealed after collapsing double spaces in course_name
    assert dup_sum["same_mode_duplicate_groups"] == 396
    assert dup_sum["same_mode_duplicate_rows"] == 792
