"""Read-only raw CSV loader and pre-cleaning dataset inspector."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Exact columns expected in data/input/customise_course.csv
EXPECTED_RAW_COLUMNS: tuple[str, ...] = (
    "college_id",
    "college_name",
    "state_name",
    "city_name",
    "course_id",
    "course_tag_id",
    "course_tag_name",
    "course_name",
    "courses_could_be",
    "level",
    "duration_year",
    "academic_year",
    "fees_accepting_type",
    "Last Updated Total Fees",
    "Fees Updation",
    "head_one",
    "head_two",
    "Unnamed: 17",
)

PLACEHOLDER_NA_TOKENS: tuple[str, ...] = ("#N/A", "NULL", "N/A", "NA", "NONE", "NAN")


def load_raw_csv(csv_path: Path) -> pd.DataFrame:
    """Load the raw CSV safely as strings without modifying or auto-dropping values.

    Reading with `dtype=str` and `keep_default_na=False` prevents Pandas from
    silently altering '#N/A', 'NULL', or corrupt date/string values before we
    have a chance to inspect and log them explicitly.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found at: {csv_path}")

    logger.info("Loading raw CSV (read-only) from %s", csv_path)
    df = pd.read_csv(
        csv_path,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
        engine="c",
        memory_map=True,
    )

    missing_cols = [col for col in EXPECTED_RAW_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"CSV is missing expected columns: {missing_cols}")

    logger.info("Loaded %d rows and %d columns from %s", len(df), len(df.columns), csv_path.name)
    return df


def _infer_value_profile(series: pd.Series) -> str:
    """Classify the observed raw values of a string column before casting."""
    non_empty = series[series.str.strip() != ""]
    if non_empty.empty:
        return "empty"

    stripped = non_empty.str.strip()
    is_int = stripped.str.fullmatch(r"-?\d+")
    if is_int.all():
        return "integer"

    is_num = stripped.str.fullmatch(r"-?\d+(\.\d+)?")
    if is_num.all():
        return "numeric"

    int_ratio = float(is_int.mean())
    if int_ratio >= 0.90:
        return f"mostly_integer ({int_ratio:.1%})"
    return "string"


def inspect_raw_dataframe(df: pd.DataFrame, csv_path: Path | None = None) -> dict[str, Any]:
    """Generate a pre-cleaning inspection report covering schema, types, and missingness."""
    total_rows = int(len(df))
    columns_report: list[dict[str, Any]] = []

    for idx, col in enumerate(df.columns):
        series = df[col]
        stripped = series.str.strip()
        empty_mask = stripped == ""
        empty_count = int(empty_mask.sum())

        upper_vals = stripped.str.upper()
        placeholder_breakdown: dict[str, int] = {}
        placeholder_total = 0
        for token in PLACEHOLDER_NA_TOKENS:
            cnt = int((upper_vals == token).sum())
            if cnt > 0:
                placeholder_breakdown[token] = cnt
                placeholder_total += cnt

        missing_or_placeholder = empty_count + placeholder_total
        unique_count = int(series.nunique(dropna=False))

        # Capture up to 3 distinct non-empty sample values for quick visual verification
        non_empty_samples = stripped[~empty_mask].drop_duplicates().head(3).tolist()

        display_name = "Unnamed: 17 (raw header: '')" if col == "Unnamed: 17" else col
        columns_report.append(
            {
                "index": idx,
                "column_name": col,
                "display_name": display_name,
                "pandas_raw_dtype": str(series.dtype),
                "observed_value_profile": _infer_value_profile(series),
                "empty_count": empty_count,
                "placeholder_tokens": placeholder_breakdown,
                "total_missing_or_placeholder": missing_or_placeholder,
                "missing_pct": round((missing_or_placeholder / total_rows * 100) if total_rows else 0.0, 4),
                "unique_count": unique_count,
                "sample_values": non_empty_samples,
            }
        )

    memory_mb = round(float(df.memory_usage(deep=False).sum()) / (1024 * 1024), 2)
    report: dict[str, Any] = {
        "source_file": str(csv_path) if csv_path else None,
        "file_size_bytes": csv_path.stat().st_size if csv_path and csv_path.exists() else None,
        "total_rows": total_rows,
        "total_columns": int(len(df.columns)),
        "raw_dataframe_shallow_memory_mb": memory_mb,
        "columns": columns_report,
    }
    return report
