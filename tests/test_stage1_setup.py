"""Stage 1 smoke tests for configuration, Pydantic models, and logging."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.config import ensure_directories, get_settings
from src.models import CourseDiffRecord, CourseRecord, ExtractedCourse, YearWiseFee
from src.utils.logger import get_logger


def test_settings_and_directory_creation(tmp_path: Path) -> None:
    """Settings should resolve expected relative paths and create runtime folders."""
    settings = get_settings(project_root=tmp_path)
    ensure_directories(settings)

    assert settings.input_csv_path == tmp_path / "data" / "input" / "customise_course.csv"
    assert settings.output_dir.is_dir()
    assert settings.cache_dir.is_dir()
    assert settings.pages_cache_dir.is_dir()
    assert settings.log_dir.is_dir()
    assert settings.target_cutoff_years == (2025, 2026)


def test_course_record_strips_whitespace_and_validates() -> None:
    """CourseRecord should clean surrounding whitespace and reject invalid IDs."""
    record = CourseRecord(
        college_id=1,
        college_name="  AVVM Sri Pushpam College  ",
        state_name="Tamil Nadu",
        city_name="Thanjavur",
        course_id=3717,
        course_tag_id=2,
        course_tag_name="B.Com",
        course_name="  Bachelor of Commerce [B.Com]  ",
        study_mode="Full Time",
        duration_years=3,
        academic_year=2026,
        fees_accepting_type="semester",
        last_updated_total_fees=30000,
        college_course_key="1/3717",
    )
    assert record.college_name == "AVVM Sri Pushpam College"
    assert record.course_name == "Bachelor of Commerce [B.Com]"

    with pytest.raises(ValidationError):
        CourseRecord(
            college_id=0,
            college_name="Invalid",
            state_name="Tamil Nadu",
            city_name="Thanjavur",
            course_id=10,
            course_tag_id=1,
            course_tag_name="BA",
            course_name="BA",
            college_course_key="0/10",
        )


def test_extracted_course_and_diff_record() -> None:
    """ExtractedCourse and CourseDiffRecord should hold structured fees and evidence."""
    extracted = ExtractedCourse(
        college_id=1,
        course_name="Bachelor of Commerce [B.Com]",
        study_mode="Full Time",
        duration_years=3.0,
        year_wise_fees=[
            YearWiseFee(year_number=1, amount_inr=10000),
            YearWiseFee(year_number=2, amount_inr=10000),
            YearWiseFee(year_number=3, amount_inr=10000),
        ],
        total_fee_inr=30000,
        verified_on_official_site=True,
    )
    assert len(extracted.year_wise_fees) == 3

    diff = CourseDiffRecord(
        college_id=1,
        college_name="AVVM Sri Pushpam College",
        action="ADD",
        course_name="B.Sc Data Science",
        reason="Listed on CollegeDunia and verified on official website; missing from CSV.",
        evidence_urls=["https://example.edu/courses"],
    )
    assert diff.action == "ADD"


def test_logger_writes_without_duplicate_handlers(tmp_path: Path) -> None:
    """Calling get_logger twice with the same file should not duplicate log handlers."""
    log_path = tmp_path / "logs" / "test.log"
    logger = get_logger("test.stage1", log_file=log_path, level=logging.INFO)
    logger_again = get_logger("test.stage1", log_file=log_path, level=logging.INFO)

    assert logger is logger_again
    assert len(logger.handlers) == 2

    logger.info("Stage 1 logger check")
    for handler in logger.handlers:
        handler.flush()
    assert "Stage 1 logger check" in log_path.read_text(encoding="utf-8")
