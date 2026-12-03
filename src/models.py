"""Typed domain models shared across ingestion, scraping, AI extraction, and reporting."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

StudyMode = Literal["Full Time", "Part Time", "Both", "Unknown"]
AuditAction = Literal["ADD", "DELETE", "KEEP", "NEEDS_REVIEW"]
SourceType = Literal["csv", "collegedunia", "official_site", "official_pdf"]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class CourseRecord(BaseModel):
    """Normalized representation of a single row from `customise_course.csv`."""

    model_config = ConfigDict(str_strip_whitespace=True)

    college_id: int = Field(gt=0)
    college_name: str = Field(min_length=1)
    state_name: str = Field(min_length=1)
    city_name: str = Field(min_length=1)
    course_id: int = Field(gt=0)
    course_tag_id: int = Field(gt=0)
    course_tag_name: str = Field(min_length=1)
    course_name: str = Field(min_length=1)
    study_mode: StudyMode = "Unknown"
    level: str | None = None
    duration_years: int | None = Field(default=None, ge=0)
    academic_year: int | None = Field(default=None, ge=1900, le=2100)
    fees_accepting_type: str | None = None
    last_updated_total_fees: float | None = Field(default=None, ge=0)
    college_course_key: str = Field(min_length=1)
    quality_flags: list[str] = Field(default_factory=list)


class YearWiseFee(BaseModel):
    """Structured fee entry for a single academic year of a course."""

    year_number: int = Field(ge=1, le=10)
    amount_inr: float = Field(ge=0)
    notes: str | None = None


class EvidenceItem(BaseModel):
    """Verifiable source link and optional quoted snippet supporting a finding."""

    source_type: SourceType
    source_url: str = Field(min_length=1)
    evidence_snippet: str | None = None
    fetched_at: datetime = Field(default_factory=_utc_now)


class ExtractedCourse(BaseModel):
    """Course details scraped and parsed from CollegeDunia or an official college site."""

    model_config = ConfigDict(str_strip_whitespace=True)

    college_id: int = Field(gt=0)
    course_name: str = Field(min_length=1)
    study_mode: StudyMode = "Unknown"
    duration_years: float | None = Field(default=None, ge=0)
    year_wise_fees: list[YearWiseFee] = Field(default_factory=list)
    total_fee_inr: float | None = Field(default=None, ge=0)
    verified_on_official_site: bool = False
    evidence: list[EvidenceItem] = Field(default_factory=list)


class CutoffLink(BaseModel):
    """CollegeDunia cutoff page or sub-link discovered for target years (2025/2026)."""

    college_id: int = Field(gt=0)
    year: int = Field(ge=2020, le=2030)
    exam_name: str | None = None
    url: str = Field(min_length=1)
    title: str | None = None


class CourseDiffRecord(BaseModel):
    """Audit decision row exported to the Addition or Deletion Excel sheets."""

    model_config = ConfigDict(str_strip_whitespace=True)

    college_id: int = Field(gt=0)
    college_name: str = Field(min_length=1)
    action: AuditAction
    course_name: str = Field(min_length=1)
    course_id: int | None = Field(default=None, gt=0)
    study_mode: StudyMode = "Unknown"
    duration_years: float | None = Field(default=None, ge=0)
    year_wise_fees_summary: str | None = None
    reason: str = Field(min_length=1)
    collegedunia_url: str | None = None
    official_website_url: str | None = None
    cutoff_urls_2025_2026: list[str] = Field(default_factory=list)
    evidence_urls: list[str] = Field(default_factory=list)
