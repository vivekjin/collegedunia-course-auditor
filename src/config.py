"""Centralized configuration and filesystem paths for the CollegeDunia Course Auditor."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Resolve project root dynamically from this file's location (<root>/src/config.py)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Immutable application settings loaded from defaults and environment variables."""

    project_root: Path
    input_csv_path: Path
    output_dir: Path
    cache_dir: Path
    pages_cache_dir: Path
    llm_cache_dir: Path
    audit_db_path: Path
    log_dir: Path

    target_cutoff_years: tuple[int, ...] = (2025, 2026)

    # Network & scraping defaults (used in Stages 4-5)
    request_timeout_seconds: int = 20
    rate_limit_delay_seconds: float = 1.5
    max_retries: int = 3
    headless_browser: bool = True

    # AI extraction defaults (used in Stage 6)
    llm_provider: str = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    llm_temperature: float = 0.0
    llm_max_calls_per_run: int = 20
    llm_per_run_call_limit: int | None = None
    llm_timeout_seconds: int = 45


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def get_settings(project_root: Path | None = None) -> Settings:
    """Load settings from `.env` (if present) and environment variables."""
    root = (project_root or PROJECT_ROOT).resolve()
    load_dotenv(root / ".env", override=False)

    data_dir = root / "data"
    cache_dir = root / "cache"

    return Settings(
        project_root=root,
        input_csv_path=data_dir / "input" / "customise_course.csv",
        output_dir=data_dir / "output",
        cache_dir=cache_dir,
        pages_cache_dir=cache_dir / "pages",
        llm_cache_dir=cache_dir / "llm",
        audit_db_path=cache_dir / "audit.db",
        log_dir=root / "logs",
        request_timeout_seconds=int(os.getenv("REQUEST_TIMEOUT_SECONDS", "20")),
        rate_limit_delay_seconds=float(os.getenv("RATE_LIMIT_DELAY_SECONDS", "1.5")),
        max_retries=int(os.getenv("MAX_RETRIES", "3")),
        headless_browser=_parse_bool(os.getenv("HEADLESS_BROWSER"), default=True),
        llm_provider=os.getenv("LLM_PROVIDER", "gemini").strip(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip(),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.0")),
        llm_max_calls_per_run=int(os.getenv("LLM_MAX_CALLS_PER_RUN", "20")),
        llm_per_run_call_limit=(
            int(os.getenv("LLM_PER_RUN_CALL_LIMIT"))
            if (os.getenv("LLM_PER_RUN_CALL_LIMIT") or "").strip()
            else None
        ),
        llm_timeout_seconds=int(os.getenv("LLM_TIMEOUT_SECONDS", "45")),
    )


def ensure_directories(settings: Settings) -> None:
    """Create runtime output, cache, and log directories if they do not exist."""
    for directory in (
        settings.input_csv_path.parent,
        settings.output_dir,
        settings.cache_dir,
        settings.pages_cache_dir,
        settings.llm_cache_dir,
        settings.log_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
