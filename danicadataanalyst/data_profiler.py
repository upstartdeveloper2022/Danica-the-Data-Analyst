from __future__ import annotations

import re
from typing import Any

import pandas as pd

from diagnostics_engine import format_column_label, is_boolean_column, is_identifier_column

_DURATION_STR_PATTERN = re.compile(r"^\s*\d{1,3}:\d{2}(?::\d{2}(?:\.\d+)?)?\s*$")
_DURATION_NAME_HINTS = {
    "duration",
    "length",
    "elapsed",
    "time_played",
    "ms_played",
    "min",
    "mins",
    "minute",
    "minutes",
    "sec",
    "secs",
    "second",
    "seconds",
}


def _looks_like_duration_column(col_name: str, non_null: pd.Series) -> bool:
    """Detect elapsed duration strings like '3:56' (M:SS) or '2:05:55' (H:MM:SS)."""
    sample = non_null.head(100)
    if sample.empty:
        return False

    matches = sample.apply(lambda v: bool(_DURATION_STR_PATTERN.match(str(v))))
    match_ratio = float(matches.sum()) / len(sample)
    if match_ratio < 0.70:
        return False

    normalized = col_name.lower().replace("-", "_").replace(" ", "_")
    tokens = set(normalized.split("_"))
    if tokens & _DURATION_NAME_HINTS or normalized.endswith("_h") or normalized.endswith("_min"):
        return True

    # Even without name hints, colon-separated values with small first components
    # (e.g., 0-23 hours or 0-99 minutes) are durations unless they include a date/AM-PM.
    has_date_or_ampm = sample.str.contains(
        r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|\d{4}|am|pm|[-/])",
        case=False,
        regex=True,
    ).any()
    return not has_date_or_ampm


def _looks_like_date_series(col_name: str, series: pd.Series) -> tuple[bool, pd.Series | None]:
    """Return (True, parsed_series) if a non-numeric series is predominantly valid dates."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True, pd.to_datetime(series, errors="coerce")

    if pd.api.types.is_numeric_dtype(series):
        if not re.search(r"(?:date|time|timestamp|(?:^|_)dt(?:_|$))", col_name, re.I):
            return False, None
        values = pd.to_numeric(series, errors="coerce")
        non_null = values.dropna()
        if non_null.empty:
            return False, None
        magnitude = float(non_null.abs().median())
        if magnitude >= 1e14:
            unit = "us"
        elif magnitude >= 1e11:
            unit = "ms"
        elif magnitude >= 1e8:
            unit = "s"
        else:
            return False, None
        parsed = pd.to_datetime(values, unit=unit, errors="coerce", utc=True)
        if parsed.notna().sum() / len(non_null) >= 0.80:
            return True, parsed.dt.tz_localize(None)
        return False, None

    non_null = series.dropna().astype(str).str.strip()
    if non_null.empty:
        return False, None

    if _looks_like_duration_column(col_name, non_null):
        return False, None

    sample = non_null.head(200)
    parsed_sample = pd.to_datetime(sample, errors="coerce")
    if (parsed_sample.notna().sum() / len(sample)) >= 0.80:
        parsed_full = pd.to_datetime(series, errors="coerce")
        if (parsed_full.notna().sum() / len(non_null)) >= 0.80:
            return True, parsed_full

    return False, None


def parse_datetime_series(col_name: str, series: pd.Series) -> pd.Series:
    """Parse date-like data, including Unix epoch values, into timezone-naive datetimes."""
    is_date, parsed = _looks_like_date_series(col_name, series)
    if not is_date or parsed is None:
        raise ValueError(f"Column '{col_name}' does not contain recognizable date values.")
    if pd.api.types.is_datetime64_any_dtype(parsed):
        return parsed
    return pd.to_datetime(parsed, errors="coerce")


def synthesize_calendar_date(
    df: pd.DataFrame,
    datetime_columns: list[str] | None = None,
) -> str | None:
    """Add a Date column from standalone calendar parts when no date is available."""
    if datetime_columns:
        return None
    if any(pd.api.types.is_datetime64_any_dtype(df[col]) for col in df.columns):
        return None

    column_names = {str(col).strip().casefold(): col for col in df.columns}
    if "year" not in column_names or "month" not in column_names:
        return None

    date_parts = {
        "year": pd.to_numeric(df[column_names["year"]], errors="coerce"),
        "month": pd.to_numeric(df[column_names["month"]], errors="coerce"),
    }
    if "day" in column_names:
        date_parts["day"] = pd.to_numeric(df[column_names["day"]], errors="coerce")
    else:
        date_parts["day"] = 1

    dates = pd.to_datetime(pd.DataFrame(date_parts), errors="coerce")
    if dates.notna().sum() == 0:
        return None

    date_col = "Date" if "date" not in column_names else "Derived Date"
    df[date_col] = dates
    return date_col


def profile_dataset(df: pd.DataFrame) -> dict[str, Any]:
    row_count, col_count = df.shape
    duplicate_rows = int(df.duplicated().sum())

    numeric_columns: list[str] = []
    boolean_columns: list[str] = []
    identifier_columns: list[str] = []
    categorical_columns: list[str] = []
    datetime_columns: list[str] = []
    columns_info: list[dict[str, Any]] = []
    numeric_summary: dict[str, dict[str, float]] = {}
    readiness_notes: list[str] = []
    skew_notes: list[tuple[float, str]] = []

    for col in df.columns:
        col_name = str(col)
        series = df[col]
        missing_count = int(series.isna().sum())

        is_dt, parsed_dt = _looks_like_date_series(col_name, series)
        if is_dt and parsed_dt is not None:
            datetime_columns.append(col_name)
            columns_info.append(
                {
                    "column": col_name,
                    "type": "datetime",
                    "dtype": str(parsed_dt.dtype),
                    "missing_count": missing_count,
                }
            )
            continue

        if is_identifier_column(series, col_name):
            identifier_columns.append(col_name)
            col_type = "identifier"
        elif is_boolean_column(series):
            boolean_columns.append(col_name)
            col_type = "boolean"
        elif pd.api.types.is_numeric_dtype(series):
            numeric_columns.append(col_name)
            num_s = pd.to_numeric(series, errors="coerce").dropna()
            col_type = "numeric"
            if not num_s.empty:
                mean_val = float(num_s.mean())
                median_val = float(num_s.median())
                numeric_summary[col_name] = {
                    "min": round(float(num_s.min()), 4),
                    "median": round(median_val, 4),
                    "mean": round(mean_val, 4),
                    "max": round(float(num_s.max()), 4),
                }
                if median_val != 0 and abs(mean_val - median_val) / abs(median_val) > 0.25:
                    skew_notes.append(
                        (
                            abs(mean_val - median_val),
                            f"'{col_name}' shows a notable gap between mean "
                            f"({mean_val:.2f}) and median ({median_val:.2f}) - "
                            "check for outliers or skew.",
                        )
                    )
        else:
            col_type = "categorical"
            categorical_columns.append(col_name)

        columns_info.append(
            {
                "column": col_name,
                "type": col_type,
                "dtype": str(series.dtype),
                "missing_count": missing_count,
            }
        )

    skew_notes.sort(key=lambda item: item[0], reverse=True)
    readiness_notes.extend(note for _, note in skew_notes[:5])
    additional_skew_count = len(skew_notes) - 5
    if additional_skew_count > 0:
        readiness_notes.append(
            f"...and {additional_skew_count} additional numeric columns show notable "
            "mean-vs.-median differences."
        )

    if not datetime_columns:
        readiness_notes.append(
            "No date/time column detected: time-series trends and forecasting will not be available unless a date column is added."
        )

    missing_columns = [
        (str(col), int(df[col].isna().sum()))
        for col in df.columns
        if len(df) and float(df[col].isna().mean()) >= 0.05
    ]
    for col_name, missing_count in missing_columns:
        missing_pct = missing_count / row_count * 100.0
        readiness_notes.append(
            f"Missing data in {format_column_label(col_name)}: "
            f"{missing_count:,} rows ({missing_pct:.1f}%)."
        )

    return {
        "row_count": int(row_count),
        "col_count": int(col_count),
        "duplicate_rows": duplicate_rows,
        "numeric_columns": numeric_columns,
        "boolean_columns": boolean_columns,
        "identifier_columns": identifier_columns,
        "categorical_columns": categorical_columns,
        "datetime_columns": datetime_columns,
        "columns": columns_info,
        "numeric_summary": numeric_summary,
        "readiness_notes": readiness_notes,
    }
