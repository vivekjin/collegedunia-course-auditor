"""Non-destructive CSV cleaner, anomaly classifier, and Stage 2 report generator."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import Settings, ensure_directories, get_settings
from src.ingestion.csv_loader import PLACEHOLDER_NA_TOKENS, inspect_raw_dataframe, load_raw_csv
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Text columns normalized for surrounding and repeated internal whitespace
TEXT_COLUMNS_TO_TRIM: tuple[str, ...] = (
    "college_name",
    "state_name",
    "city_name",
    "course_tag_name",
    "course_name",
    "courses_could_be",
    "level",
    "fees_accepting_type",
    "head_one",
    "head_two",
)

# Columns compared when deciding whether same-mode duplicate rows are identical or conflicting
FULL_CONTENT_COMPARE_COLS: tuple[str, ...] = (
    "college_name",
    "state_name",
    "city_name",
    "course_tag_id",
    "course_tag_name",
    "level",
    "duration_year",
    "academic_year_raw",
    "fees_accepting_type",
    "last_updated_total_fees_raw",
    "head_one",
    "head_two",
)

CORE_SUBSTANTIVE_COMPARE_COLS: tuple[str, ...] = (
    "course_tag_id",
    "level",
    "duration_year",
    "fees_accepting_type",
    "last_updated_total_fees_raw",
)

_MULTI_SPACE_RE = re.compile(r"\s{2,}")


@dataclass(frozen=True)
class CleaningResult:
    """Paths and summary metrics produced by Stage 2 cleaning."""

    parquet_path: Path
    quality_report_path: Path
    anomalies_csv_path: Path
    transformation_log_path: Path
    quality_report: dict[str, Any]


def _append_flag(flag_series: pd.Series, mask: pd.Series, flag_name: str) -> pd.Series:
    """Append a flag token to a semicolon-delimited string Series where mask is True."""
    if not bool(mask.any()):
        return flag_series
    updated = flag_series.copy()
    empty_target = mask & (updated == "")
    non_empty_target = mask & (updated != "")
    updated.loc[empty_target] = flag_name
    updated.loc[non_empty_target] = updated.loc[non_empty_target] + ";" + flag_name
    return updated


def _record_transformations(
    logs: list[pd.DataFrame],
    row_numbers: pd.Series,
    keys: pd.Series,
    mask: pd.Series,
    column_name: str,
    original_vals: pd.Series,
    cleaned_vals: pd.Series,
    transformation_type: str,
    reason: str,
) -> None:
    """Collect cell-level transformation entries vectorized without slow row loops."""
    if not bool(mask.any()):
        return
    entry = pd.DataFrame(
        {
            "row_number": row_numbers.loc[mask].values,
            "college_course_key": keys.loc[mask].values,
            "column_name": column_name,
            "original_value": original_vals.loc[mask].astype(str).values,
            "cleaned_value": cleaned_vals.loc[mask].astype(str).values,
            "transformation_type": transformation_type,
            "reason": reason,
        }
    )
    logs.append(entry)


def _classify_same_mode_duplicates(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series, dict[str, int]]:
    """Classify duplicate rows on (college_id, course_name, courses_could_be) without deleting any.

    Returns:
        - duplicate_classification: 'unique' | 'exact_duplicate' | 'possible_duplicate' | 'conflicting_record'
        - duplicate_group_id: group identifier string or ''
        - duplicate_diff_details: human-readable list of conflicting/differing columns or ''
        - summary_counts: group and row counts per category
    """
    n = len(df)
    classification = pd.Series("unique", index=df.index, dtype="object")
    group_ids = pd.Series("", index=df.index, dtype="object")
    diff_details = pd.Series("", index=df.index, dtype="object")

    exact_full_row_mask = df.duplicated(keep=False)
    if bool(exact_full_row_mask.any()):
        classification.loc[exact_full_row_mask] = "exact_duplicate"
        diff_details.loc[exact_full_row_mask] = "Exact full-row duplicate across all columns"

    subset_cols = ["college_id", "course_name", "courses_could_be"]
    dup_mask = df.duplicated(subset=subset_cols, keep=False)

    summary = {
        "exact_full_row_duplicate_rows": int(exact_full_row_mask.sum()),
        "same_mode_duplicate_groups": 0,
        "same_mode_duplicate_rows": int(dup_mask.sum()),
        "exact_duplicate_groups": 0,
        "exact_duplicate_rows": 0,
        "possible_duplicate_groups": 0,
        "possible_duplicate_rows": 0,
        "conflicting_record_groups": 0,
        "conflicting_record_rows": 0,
    }

    if not bool(dup_mask.any()):
        return classification, group_ids, diff_details, summary

    dup_subset = df.loc[dup_mask, list(FULL_CONTENT_COMPARE_COLS) + subset_cols]
    grouped = dup_subset.groupby(subset_cols, sort=False)
    summary["same_mode_duplicate_groups"] = int(grouped.ngroups)

    # Vectorized per-group distinct value counts are much faster than Python loops over rows
    full_nunique = grouped[list(FULL_CONTENT_COMPARE_COLS)].nunique(dropna=False)
    core_nunique = grouped[list(CORE_SUBSTANTIVE_COMPARE_COLS)].nunique(dropna=False)

    group_labels: dict[tuple[Any, ...], str] = {}
    group_notes: dict[tuple[Any, ...], str] = {}

    for key in full_nunique.index:
        full_row = full_nunique.loc[key]
        core_row = core_nunique.loc[key]
        differing_full = [col for col in FULL_CONTENT_COMPARE_COLS if int(full_row[col]) > 1]
        differing_core = [col for col in CORE_SUBSTANTIVE_COMPARE_COLS if int(core_row[col]) > 1]

        if not differing_full:
            group_labels[key] = "exact_duplicate"
            group_notes[key] = "All non-ID course attributes are identical; differs only by course_id"
            summary["exact_duplicate_groups"] += 1
        elif not differing_core:
            group_labels[key] = "possible_duplicate"
            group_notes[key] = (
                "Core course/fee attributes match; secondary columns differ: " + ", ".join(differing_full)
            )
            summary["possible_duplicate_groups"] += 1
        else:
            group_labels[key] = "conflicting_record"
            group_notes[key] = "Substantive attributes conflict across course_ids: " + ", ".join(differing_core)
            summary["conflicting_record_groups"] += 1

    # Map group-level decisions back to rows efficiently via MultiIndex alignment
    dup_keys = pd.MultiIndex.from_frame(df.loc[dup_mask, subset_cols])
    mapped_labels = dup_keys.map(group_labels)
    mapped_notes = dup_keys.map(group_notes)
    mapped_group_ids = (
        df.loc[dup_mask, "college_id"].astype(str)
        + "|"
        + df.loc[dup_mask, "course_name"].astype(str)
        + "|"
        + df.loc[dup_mask, "courses_could_be"].astype(str)
    )

    # Preserve exact full-row duplicates if any existed, otherwise apply group label
    non_full_exact = dup_mask & ~exact_full_row_mask
    classification.loc[non_full_exact] = mapped_labels[non_full_exact.loc[dup_mask].values]
    diff_details.loc[non_full_exact] = mapped_notes[non_full_exact.loc[dup_mask].values]
    group_ids.loc[dup_mask] = mapped_group_ids

    summary["exact_duplicate_rows"] = int((classification == "exact_duplicate").sum())
    summary["possible_duplicate_rows"] = int((classification == "possible_duplicate").sum())
    summary["conflicting_record_rows"] = int((classification == "conflicting_record").sum())
    return classification, group_ids, diff_details, summary


def clean_dataframe(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Clean and flag a raw CSV DataFrame while preserving every original row and value."""
    original_row_count = int(len(raw_df))
    df = raw_df.copy()

    # 1-based CSV file line number (header is line 1, first data row is line 2)
    row_numbers = pd.Series(range(2, original_row_count + 2), index=df.index, dtype="int64")
    transformation_logs: list[pd.DataFrame] = []

    # 1. Rename unnamed composite key column
    df = df.rename(columns={"Unnamed: 17": "college_course_key"})
    keys = df["college_course_key"].str.strip()
    if original_row_count > 0:
        transformation_logs.append(
            pd.DataFrame(
                [
                    {
                        "row_number": 1,
                        "college_course_key": "HEADER",
                        "column_name": "Unnamed: 17",
                        "original_value": "",
                        "cleaned_value": "college_course_key",
                        "transformation_type": "schema_rename",
                        "reason": "Renamed trailing unnamed header column holding '<college_id>/<course_id>' key.",
                    }
                ]
            )
        )

    # Preserve raw copies of columns that get parsed or inspected for anomalies
    df["academic_year_raw"] = df["academic_year"]
    df["fees_updation_raw"] = df["Fees Updation"]
    df["last_updated_total_fees_raw"] = df["Last Updated Total Fees"]
    df["fees_accepting_type_raw"] = df["fees_accepting_type"]

    # 2. Trim and collapse internal whitespace across text columns
    for col in TEXT_COLUMNS_TO_TRIM:
        original_col = df[col]
        cleaned_col = original_col.str.strip().str.replace(_MULTI_SPACE_RE, " ", regex=True)
        changed_mask = original_col != cleaned_col
        _record_transformations(
            transformation_logs,
            row_numbers,
            keys,
            changed_mask,
            col,
            original_col,
            cleaned_col,
            "whitespace_normalization",
            "Trimmed leading/trailing whitespace and collapsed repeated internal spaces.",
        )
        df[col] = cleaned_col

    quality_flags = pd.Series("", index=df.index, dtype="object")

    # 3. Handle missing/placeholder values in courses_could_be, level, fees_accepting_type
    missing_mode_mask = df["courses_could_be"] == ""
    quality_flags = _append_flag(quality_flags, missing_mode_mask, "STUDY_MODE_MISSING")
    _record_transformations(
        transformation_logs,
        row_numbers,
        keys,
        missing_mode_mask,
        "courses_could_be",
        df["courses_could_be"],
        pd.Series("Unknown", index=df.index),
        "default_unknown",
        "Blank courses_could_be standardized to 'Unknown' for safe downstream modeling.",
    )
    df.loc[missing_mode_mask, "courses_could_be"] = "Unknown"

    missing_level_mask = df["level"] == ""
    quality_flags = _append_flag(quality_flags, missing_level_mask, "LEVEL_MISSING")
    df["level"] = df["level"].replace({"": pd.NA})

    literal_null_fee_type = df["fees_accepting_type"].str.upper() == "NULL"
    blank_fee_type = df["fees_accepting_type"] == ""
    quality_flags = _append_flag(quality_flags, literal_null_fee_type, "FEES_TYPE_LITERAL_NULL")
    quality_flags = _append_flag(quality_flags, blank_fee_type, "FEES_TYPE_MISSING")
    _record_transformations(
        transformation_logs,
        row_numbers,
        keys,
        literal_null_fee_type,
        "fees_accepting_type",
        df["fees_accepting_type_raw"],
        pd.Series("<NA>", index=df.index),
        "placeholder_to_na",
        "Converted literal 'NULL' string to missing (<NA>); raw value preserved in fees_accepting_type_raw.",
    )
    df.loc[literal_null_fee_type | blank_fee_type, "fees_accepting_type"] = pd.NA

    # 4. Academic year investigation & non-destructive parsing
    ay_stripped = df["academic_year_raw"].str.strip()
    ay_website_mask = ay_stripped.str.lower() == "website"
    ay_zero_mask = ay_stripped == "0"
    ay_range_mask = ay_stripped.str.contains("-", regex=False) & (ay_stripped != "")
    ay_blank_mask = ay_stripped == ""
    ay_valid_4digit = ay_stripped.str.fullmatch(r"(19|20|21)\d{2}")
    ay_other_invalid = ~(ay_website_mask | ay_zero_mask | ay_range_mask | ay_blank_mask | ay_valid_4digit)

    quality_flags = _append_flag(quality_flags, ay_website_mask, "ACADEMIC_YEAR_WEBSITE")
    quality_flags = _append_flag(quality_flags, ay_zero_mask, "ACADEMIC_YEAR_ZERO")
    quality_flags = _append_flag(quality_flags, ay_range_mask, "ACADEMIC_YEAR_RANGE_STRING")
    quality_flags = _append_flag(quality_flags, ay_blank_mask, "ACADEMIC_YEAR_MISSING")
    quality_flags = _append_flag(quality_flags, ay_other_invalid, "ACADEMIC_YEAR_NON_STANDARD")

    parsed_ay = pd.to_numeric(ay_stripped.where(ay_valid_4digit, pd.NA), errors="coerce").astype("Int16")
    ay_outlier_mask = (ay_valid_4digit & ((parsed_ay < 2025) | (parsed_ay > 2027))).fillna(False)
    quality_flags = _append_flag(quality_flags, ay_outlier_mask, "ACADEMIC_YEAR_OUTSIDE_2025_2027")

    _record_transformations(
        transformation_logs,
        row_numbers,
        keys,
        ay_website_mask,
        "academic_year",
        df["academic_year_raw"],
        pd.Series("<NA>", index=df.index),
        "anomaly_flagged_and_preserved",
        "Non-numeric 'website' value in academic_year; set typed academic_year to <NA> and preserved raw value.",
    )
    _record_transformations(
        transformation_logs,
        row_numbers,
        keys,
        ay_zero_mask,
        "academic_year",
        df["academic_year_raw"],
        pd.Series("<NA>", index=df.index),
        "anomaly_flagged_and_preserved",
        "Zero '0' in academic_year flagged as missing/invalid year; raw '0' preserved in academic_year_raw.",
    )
    _record_transformations(
        transformation_logs,
        row_numbers,
        keys,
        ay_range_mask,
        "academic_year",
        df["academic_year_raw"],
        pd.Series("<NA>", index=df.index),
        "anomaly_flagged_and_preserved",
        "Range string (e.g. '2023 - 2024') cannot cast to single integer year; raw value preserved.",
    )
    df["academic_year"] = parsed_ay

    # 5. Fees Updation Excel date-corruption detection (non-destructive)
    fu_stripped = df["fees_updation_raw"].str.strip()
    fu_mon_yy_mask = fu_stripped.str.fullmatch(r"[A-Za-z]{3}-\d{1,2}")
    fu_dd_mon_mask = fu_stripped.str.fullmatch(r"\d{1,2}-[A-Za-z]{3}")
    fu_valid_id_pair = fu_stripped.str.fullmatch(r"\d+/\d+")
    fu_other_mask = ~(fu_mon_yy_mask | fu_dd_mon_mask | fu_valid_id_pair)

    quality_flags = _append_flag(quality_flags, fu_mon_yy_mask, "FEES_UPDATION_EXCEL_DATE_MON_YY")
    quality_flags = _append_flag(quality_flags, fu_dd_mon_mask, "FEES_UPDATION_EXCEL_DATE_DD_MON")
    quality_flags = _append_flag(quality_flags, fu_other_mask, "FEES_UPDATION_UNEXPECTED_FORMAT")

    _record_transformations(
        transformation_logs,
        row_numbers,
        keys,
        fu_mon_yy_mask,
        "Fees Updation",
        df["fees_updation_raw"],
        df["fees_updation_raw"],
        "corruption_flagged_preserved",
        "Excel auto-formatted '<college_id>/<course_id>' (e.g. '1/3717') as Mon-YY ('Jan-17'); original preserved and uncorrupted key exists in college_course_key.",
    )
    _record_transformations(
        transformation_logs,
        row_numbers,
        keys,
        fu_dd_mon_mask,
        "Fees Updation",
        df["fees_updation_raw"],
        df["fees_updation_raw"],
        "corruption_flagged_preserved",
        "Excel auto-formatted '<college_id>/<course_id>' (e.g. '1/1') as DD-Mon ('01-Jan'); original preserved and uncorrupted key exists in college_course_key.",
    )

    # 6. Numeric fee parsing & zero/NA flagging
    fee_stripped = df["last_updated_total_fees_raw"].str.strip()
    fee_na_mask = fee_stripped.str.upper().isin(PLACEHOLDER_NA_TOKENS) | (fee_stripped == "")
    quality_flags = _append_flag(quality_flags, fee_na_mask, "FEES_EXCEL_NA")
    _record_transformations(
        transformation_logs,
        row_numbers,
        keys,
        fee_na_mask,
        "Last Updated Total Fees",
        df["last_updated_total_fees_raw"],
        pd.Series("<NA>", index=df.index),
        "placeholder_to_na",
        "Converted Excel '#N/A' or blank fee string to <NA> for numeric column; raw value preserved.",
    )

    df["last_updated_total_fees"] = pd.to_numeric(
        fee_stripped.where(~fee_na_mask, pd.NA), errors="coerce"
    ).astype("Float64")
    fee_bad_num_mask = (~fee_na_mask) & df["last_updated_total_fees"].isna()
    quality_flags = _append_flag(quality_flags, fee_bad_num_mask, "FEES_NON_NUMERIC")
    fee_zero_mask = (df["last_updated_total_fees"].fillna(-1) == 0).fillna(False)
    quality_flags = _append_flag(quality_flags, fee_zero_mask, "FEES_ZERO")

    # Rename 'Last Updated Total Fees' and 'Fees Updation' to clean snake_case while keeping raw copies
    df = df.rename(
        columns={
            "Last Updated Total Fees": "last_updated_total_fees_legacy_col",
            "Fees Updation": "fees_updation",
        }
    ).drop(columns=["last_updated_total_fees_legacy_col"])

    # 7. Numeric ID & duration casting (compact dtypes for ~72 MB memory efficiency)
    df["college_id"] = pd.to_numeric(df["college_id"].str.strip(), errors="raise").astype("int32")
    df["course_id"] = pd.to_numeric(df["course_id"].str.strip(), errors="raise").astype("int32")
    df["course_tag_id"] = pd.to_numeric(df["course_tag_id"].str.strip(), errors="raise").astype("int16")
    df["duration_year"] = pd.to_numeric(df["duration_year"].str.strip(), errors="raise").astype("int16")

    duration_zero_mask = df["duration_year"] == 0
    quality_flags = _append_flag(quality_flags, duration_zero_mask, "DURATION_ZERO")

    # Convert blank head_one / head_two to <NA>
    df["head_one"] = df["head_one"].replace({"": pd.NA})
    df["head_two"] = df["head_two"].replace({"": pd.NA})

    # 8. Classify same-mode duplicates without deleting any rows
    dup_class, dup_group_id, dup_diff, dup_summary = _classify_same_mode_duplicates(df)

    df["row_number"] = row_numbers
    df["quality_flags"] = quality_flags
    df["is_flagged"] = quality_flags != ""
    df["duplicate_classification"] = dup_class
    df["duplicate_group_id"] = dup_group_id
    df["duplicate_diff_details"] = dup_diff
    df["needs_manual_review"] = df["is_flagged"] | (df["duplicate_classification"] != "unique")

    # Apply categorical dtypes to low-cardinality columns to reduce Parquet & RAM footprint
    for cat_col in ("state_name", "courses_could_be", "level", "fees_accepting_type", "duplicate_classification"):
        df[cat_col] = df[cat_col].astype("category")

    # Assemble full transformation log DataFrame
    if transformation_logs:
        transformations_df = pd.concat(transformation_logs, ignore_index=True)
    else:
        transformations_df = pd.DataFrame(
            columns=[
                "row_number",
                "college_course_key",
                "column_name",
                "original_value",
                "cleaned_value",
                "transformation_type",
                "reason",
            ]
        )

    # Reconcile counts
    cleaned_row_count = int(len(df))
    flagged_row_count = int(df["is_flagged"].sum())
    manual_review_row_count = int(df["needs_manual_review"].sum())
    clean_unflagged_unique_count = int((~df["needs_manual_review"]).sum())

    flag_counts: dict[str, int] = {}
    non_empty_flags = df.loc[df["is_flagged"], "quality_flags"].str.split(";").explode()
    if not non_empty_flags.empty:
        flag_counts = {str(k): int(v) for k, v in non_empty_flags.value_counts().items()}

    transformation_type_counts = (
        {str(k): int(v) for k, v in transformations_df["transformation_type"].value_counts().items()}
        if not transformations_df.empty
        else {}
    )

    cleaning_summary: dict[str, Any] = {
        "original_row_count": original_row_count,
        "cleaned_row_count": cleaned_row_count,
        "rows_removed_count": original_row_count - cleaned_row_count,
        "flagged_row_count": flagged_row_count,
        "manual_review_row_count": manual_review_row_count,
        "clean_unflagged_unique_row_count": clean_unflagged_unique_count,
        "reconciles_total_rows": (
            original_row_count == cleaned_row_count
            and (manual_review_row_count + clean_unflagged_unique_count) == cleaned_row_count
        ),
        "flag_counts": flag_counts,
        "duplicate_summary": dup_summary,
        "transformation_total_records": int(len(transformations_df)),
        "transformation_type_counts": transformation_type_counts,
        "cleaned_dataframe_memory_mb": round(float(df.memory_usage(deep=False).sum()) / (1024 * 1024), 2),
    }

    return df, transformations_df, cleaning_summary


def clean_and_export(settings: Settings | None = None) -> CleaningResult:
    """Run the full Stage 2 pipeline: raw inspect -> clean -> export Parquet, JSON & CSV reports."""
    cfg = settings or get_settings()
    ensure_directories(cfg)

    raw_df = load_raw_csv(cfg.input_csv_path)
    raw_inspection = inspect_raw_dataframe(raw_df, csv_path=cfg.input_csv_path)

    cleaned_df, transformations_df, cleaning_summary = clean_dataframe(raw_df)

    parquet_path = cfg.output_dir / "cleaned_courses.parquet"
    quality_report_path = cfg.output_dir / "data_quality_report.json"
    anomalies_csv_path = cfg.output_dir / "anomalies_review.csv"
    transformation_log_path = cfg.output_dir / "transformation_log.csv"

    logger.info("Writing cleaned Parquet snapshot to %s", parquet_path)
    cleaned_df.to_parquet(parquet_path, index=False, compression="snappy")

    review_cols = [
        "row_number",
        "college_course_key",
        "college_id",
        "college_name",
        "state_name",
        "city_name",
        "course_id",
        "course_name",
        "courses_could_be",
        "duration_year",
        "academic_year_raw",
        "academic_year",
        "fees_accepting_type_raw",
        "last_updated_total_fees_raw",
        "fees_updation_raw",
        "quality_flags",
        "duplicate_classification",
        "duplicate_group_id",
        "duplicate_diff_details",
    ]
    anomalies_df = cleaned_df.loc[cleaned_df["needs_manual_review"], review_cols]
    logger.info("Writing %d rows needing review to %s", len(anomalies_df), anomalies_csv_path)
    anomalies_df.to_csv(anomalies_csv_path, index=False, encoding="utf-8-sig")

    logger.info("Writing %d transformation records to %s", len(transformations_df), transformation_log_path)
    transformations_df.to_csv(transformation_log_path, index=False, encoding="utf-8-sig")

    full_report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_inspection": raw_inspection,
        "cleaning_summary": cleaning_summary,
        "output_files": {
            "cleaned_parquet": str(parquet_path),
            "anomalies_review_csv": str(anomalies_csv_path),
            "transformation_log_csv": str(transformation_log_path),
        },
    }
    quality_report_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    logger.info("Stage 2 complete. Reconciliation status: %s", cleaning_summary["reconciles_total_rows"])

    return CleaningResult(
        parquet_path=parquet_path,
        quality_report_path=quality_report_path,
        anomalies_csv_path=anomalies_csv_path,
        transformation_log_path=transformation_log_path,
        quality_report=full_report,
    )


if __name__ == "__main__":
    clean_and_export()
