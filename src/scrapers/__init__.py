"""Stage 4 & 5 web scrapers and URL resolvers."""

from src.scrapers.college_url_resolver import CollegeResolutionResult, resolve_college_url
from src.scrapers.collegedunia import (
    CollegeDuniaScrapeResult,
    ScrapedCourseItem,
    ScrapedCutoffItem,
    scrape_collegedunia_college,
)
from src.scrapers.official_site import (
    EntryClassification,
    OfficialCourseRecord,
    OfficialFeeRecord,
    OfficialPdfRecord,
    OfficialSiteCrawlResult,
    OfficialVerificationResult,
    ProgrammeLabelAnalysis,
    analyze_programme_label,
    classify_fee_table_entry,
    crawl_official_website,
    normalize_academic_course_name,
    strip_administrative_qualifiers,
    verify_official_website,
)
from src.scrapers.pdf_extractor import PdfExtractionResult, PdfPageContent, extract_pdf_bytes

__all__ = [
    "CollegeDuniaScrapeResult",
    "CollegeResolutionResult",
    "EntryClassification",
    "OfficialCourseRecord",
    "OfficialFeeRecord",
    "OfficialPdfRecord",
    "OfficialSiteCrawlResult",
    "OfficialVerificationResult",
    "PdfExtractionResult",
    "PdfPageContent",
    "ProgrammeLabelAnalysis",
    "ScrapedCourseItem",
    "ScrapedCutoffItem",
    "analyze_programme_label",
    "classify_fee_table_entry",
    "crawl_official_website",
    "extract_pdf_bytes",
    "normalize_academic_course_name",
    "resolve_college_url",
    "scrape_collegedunia_college",
    "strip_administrative_qualifiers",
    "verify_official_website",
]
