from __future__ import annotations

import re
from typing import Any

import pandas as pd

from diagnostics_engine import format_metric_value


_NON_SUMMABLE_TOKENS = {
    "age", "rate", "pct", "percent", "percentage", "ratio", "score",
    "index", "id", "year",
}
_AGGREGATION_TOKENS = {
    "average", "avg", "mean", "median", "total", "sum", "count",
    "highest", "lowest", "maximum", "minimum", "max", "min",
}
_TEMPORAL_BUCKETS = {"month", "year", "quarter", "week", "date"}
_TEMPORAL_IGNORED_TOKENS = {
    "what", "was", "were", "the", "of", "amount",
    "highest", "lowest", "most", "least", "top", "total", "average",
    "mean", "sum", "count", "by", "for", "in", "on", "during",
}
_QUESTION_STOPWORDS = {
    "a", "an", "the", "what", "which", "who", "is", "are", "of", "for", "in", "on",
    "by", "to", "and", "or", "me", "show", "give", "find", "tell",
    "please", "dataset", "data", "column", "metric", "value", "values",
    "group", "groups", "with", "has", "have", "does", "do", "there",
    "any", "all", "across", "each", "per", "from",
}


def _normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9_]+", " ", text.lower()).strip()


def _is_non_summable_numeric_column(column: str) -> bool:
    """Identify numeric attributes that should not be totaled."""
    normalized = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", column).lower()
    tokens = set(re.findall(r"[a-z0-9]+", normalized))
    return bool(tokens & _NON_SUMMABLE_TOKENS) or normalized.endswith("_id")


def _match_column(question: str, columns: list[str]) -> str | None:
    """Match a column by exact name, underscore-stripped name, or word overlap."""
    q_norm = _normalize_text(question)
    q_compact = q_norm.replace(" ", "")
    q_tokens = set(q_norm.split())

    # 1. Exact or space-normalized match
    for col in columns:
        c_norm = col.lower().replace("_", " ").strip()
        c_compact = col.lower().replace("_", "")
        if c_norm and (c_norm in q_norm or c_compact in q_compact):
            return col

    # 2. Token overlap match
    best_col: str | None = None
    best_score = 0
    for col in columns:
        c_tokens = {tok for tok in col.lower().split("_") if len(tok) > 1}
        if not c_tokens:
            continue
        overlap = len(q_tokens & c_tokens)
        if overlap > best_score:
            best_score = overlap
            best_col = col

    return best_col if best_score > 0 else None


def _column_tokens(columns: list[str]) -> set[str]:
    tokens: set[str] = set()
    for column in columns:
        tokens.update(_normalize_text(column).split())
    return tokens


def _matched_category_value(
    question: str,
    df: pd.DataFrame,
    categorical_cols: list[str],
) -> tuple[str, Any] | None:
    q_norm = f" {_normalize_text(question)} "
    for col in categorical_cols:
        values = df[col].dropna().unique()
        if len(values) > 50:
            continue
        string_values = [str(value) for value in values]
        normalized_values = {_normalize_text(value): value for value in string_values}
        col_tokens = set(re.findall(r"[a-z0-9]+", col.lower()))
        if col_tokens & {"gender", "sex"}:
            synonym_targets = {
                "male": ("m", "male"),
                "man": ("m", "man"),
                "men": ("m", "men"),
                "female": ("f", "female"),
                "woman": ("f", "woman"),
                "women": ("f", "women"),
            }
            for synonym, targets in synonym_targets.items():
                if f" {synonym} " in q_norm:
                    for target in targets:
                        if target in normalized_values:
                            return col, normalized_values[target]

        for normalized, value in normalized_values.items():
            if not normalized:
                continue
            if f" {normalized} " in q_norm:
                return col, value
            if len(normalized) >= 3 and re.search(
                rf"\b{re.escape(normalized)}\b", q_norm
            ):
                return col, value
    return None


def _unknown_requested_column(
    question: str,
    columns: list[str],
    categorical_cols: list[str],
    matched_value: tuple[str, Any] | None,
) -> str | None:
    normalized = _normalize_text(question)
    if not set(normalized.split()) & (_AGGREGATION_TOKENS | {"outlier", "outliers", "forecast"}):
        return None
    ignored = _QUESTION_STOPWORDS | _AGGREGATION_TOKENS
    ignored |= {"outlier", "outliers", "anomaly", "anomalies", "iqr", "spike", "spikes"}
    ignored |= {"forecast", "forecasts", "project", "projected", "projection", "next", "outlook", "predict"}
    ignored |= _column_tokens(columns)
    if matched_value:
        ignored |= set(_normalize_text(str(matched_value[1])).split())
        if set(re.findall(r"[a-z0-9]+", matched_value[0].lower())) & {"gender", "sex"}:
            ignored |= {
                "male", "man", "men", "female", "woman", "women",
                "m", "f",
            }
    remaining = [token for token in normalized.split() if token not in ignored]
    return " ".join(remaining) if remaining else None


def _temporal_grouping_answer(
    question: str,
    df: pd.DataFrame,
    profile: dict[str, Any],
) -> dict[str, Any] | None:
    """Answer an extreme metric question grouped by a derived date period."""
    tokens = set(_normalize_text(question).split())
    buckets = tokens & _TEMPORAL_BUCKETS
    extremes = tokens & {"highest", "lowest", "most", "least", "top"}
    aggregation_words = tokens & {"total", "average", "mean", "sum", "count"}
    if not buckets or not (extremes or aggregation_words):
        return None

    bucket = next(
        (name for name in ("month", "quarter", "week", "year", "date") if name in buckets)
    )
    date_candidates = [
        str(col)
        for col in profile.get("datetime_columns", [])
        if col in df.columns
    ]
    named_date_candidates = [
        str(col)
        for col in df.columns
        if re.search(r"(?:date|dt|day|time)", str(col), re.I)
        and str(col) not in date_candidates
    ]
    date_candidates.extend(named_date_candidates)
    date_col = None
    parsed_dates = None
    for candidate in date_candidates:
        parsed = pd.to_datetime(df[candidate], errors="coerce")
        if parsed.notna().any():
            date_col, parsed_dates = candidate, parsed
            break
    if date_col is None or parsed_dates is None:
        return None

    numeric_cols = [
        str(col)
        for col in profile.get("numeric_columns", [])
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col])
    ]
    if not numeric_cols:
        numeric_cols = [
            str(col)
            for col in df.select_dtypes(include="number").columns
            if str(col) not in date_candidates
        ]
    metric_tokens = [
        token for token in tokens
        if token not in _TEMPORAL_IGNORED_TOKENS
        and token not in _TEMPORAL_BUCKETS
        and token not in _QUESTION_STOPWORDS
        and token not in {"maximum", "minimum", "max", "min"}
    ]
    aliases = {"claims": "claim", "reimbursements": "reimbursement"}
    metric_tokens = [aliases.get(token, token) for token in metric_tokens]

    scored_metrics: list[tuple[int, float, str]] = []
    for column in numeric_cols:
        spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", column)
        spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", spaced)
        column_tokens = set(_normalize_text(spaced).split())
        column_tokens = {aliases.get(token, token) for token in column_tokens}
        overlap = len(set(metric_tokens) & column_tokens)
        if overlap:
            scored_metrics.append(
                (overlap, overlap / max(len(column_tokens), 1), column)
            )
    if not scored_metrics:
        return None
    metric = max(scored_metrics)[2]

    non_summable = _is_non_summable_numeric_column(metric)
    use_mean = non_summable or bool(tokens & {"average", "mean"})
    use_count = "count" in tokens
    agg = "count" if use_count else "mean" if use_mean else "sum"
    values = pd.to_numeric(df[metric], errors="coerce")
    working = pd.DataFrame({"_date": parsed_dates, "_value": values}).dropna(
        subset=["_date"]
    )
    if agg != "count":
        working = working.dropna(subset=["_value"])
    if working.empty:
        return None

    frequency = {"month": "M", "quarter": "Q", "year": "Y", "week": "W", "date": "D"}[bucket]
    working["_period"] = working["_date"].dt.to_period(frequency)
    grouped = working.groupby("_period")["_value"].agg(agg).reset_index(name=agg)
    if grouped.empty:
        return None

    ascending = bool(tokens & {"lowest", "least"})
    if "top" in tokens or "highest" in tokens or "most" in tokens:
        ascending = False
    grouped = grouped.sort_values(agg, ascending=ascending)
    selected = grouped.iloc[0]
    extreme_label = "Lowest" if ascending else "Highest"
    agg_label = {"sum": "total", "mean": "average", "count": "count"}[agg]
    value = (
        f"{int(selected[agg]):,}"
        if agg == "count"
        else format_metric_value(metric, selected[agg], df[metric])
    )
    return {
        "answer": (
            f"{extreme_label} {agg_label} {metric} by {bucket} "
            f"(based on {date_col}): {selected['_period']} ({value})."
        ),
        "table": grouped.reset_index(drop=True).head(10),
        "matched_intent": "temporal_grouping",
    }


def build_suggested_questions(
    df: pd.DataFrame,
    profile: dict[str, Any],
    kpi_result: dict[str, Any],
) -> list[str]:
    """Generate dynamic example prompts tailored to the active dataset's columns."""
    suggestions: list[str] = []
    metrics = [k["metric"] for k in kpi_result.get("kpis", [])]
    categoricals = [
        c["column"] for c in profile.get("columns", []) if c.get("type") == "categorical"
    ]

    if metrics:
        summable_metrics = [
            metric for metric in metrics
            if not _is_non_summable_numeric_column(str(metric))
        ]
        m0 = (summable_metrics or metrics)[0]
        if summable_metrics:
            suggestions.append(f"What is the total and average of {m0}?")
        else:
            suggestions.append(f"What are the average and median of {m0}?")
        suggestions.append(f"What is the forecast and recent change for {m0}?")
        suggestions.append(f"Are there any outliers in {m0}?")
        if categoricals:
            rank_measure = "total" if summable_metrics else "average"
            suggestions.append(
                f"Which {categoricals[0]} has the highest {rank_measure} {m0}?"
            )

    suggestions.append("Any data quality or duplicate row issues?")
    return suggestions[:5]


def answer_deterministic_question(
    question: str,
    df: pd.DataFrame,
    profile: dict[str, Any],
    kpi_result: dict[str, Any],
    diagnostics: dict[str, Any] | None = None,
    forecast_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Answer a user question deterministically using pandas and existing engine outputs."""
    q_clean = (question or "").strip()
    if not q_clean:
        return {
            "answer": "Enter a question about your dataset or pick one of the suggested prompts below.",
            "table": None,
            "matched_intent": "empty",
        }

    q_lower = _normalize_text(q_clean)
    tokens = set(q_lower.split())

    numeric_cols = [str(c) for c in profile.get("numeric_columns", []) if c in df.columns]
    kpi_metrics = [k["metric"] for k in kpi_result.get("kpis", [])]
    candidate_metrics = kpi_metrics + [c for c in numeric_cols if c not in kpi_metrics]
    categorical_cols = [
        c["column"] for c in profile.get("columns", []) if c.get("type") == "categorical"
    ]
    all_cols = [str(c) for c in df.columns]

    explicit_metric = _match_column(q_clean, candidate_metrics)
    matched_metric = explicit_metric or (kpi_metrics[0] if kpi_metrics else None)
    matched_cat = _match_column(q_clean, categorical_cols) or (
        categorical_cols[0] if categorical_cols else None
    )
    matched_any_col = _match_column(q_clean, all_cols)
    category_value = _matched_category_value(q_clean, df, categorical_cols)
    temporal_answer = _temporal_grouping_answer(q_clean, df, profile)
    if temporal_answer:
        return temporal_answer
    unknown_column = _unknown_requested_column(
        q_clean, all_cols, categorical_cols, category_value
    )
    if unknown_column:
        return {
            "answer": (
                f"Column '{unknown_column}' wasn't found. Available columns: "
                + ", ".join(all_cols)
                + "."
            ),
            "table": None,
            "matched_intent": "column_not_found",
        }

    # Intent 1: Data quality, duplicates, missingness, row/column counts
    if tokens & {"quality", "missing", "null", " nulls", "duplicate", "duplicates", "rows", "columns", "shape", "caveat", "caveats"}:
        notes = profile.get("readiness_notes", [])
        summary = (
            f"Dataset has {profile.get('row_count', len(df)):,} rows, "
            f"{profile.get('col_count', len(df.columns))} columns, and "
            f"{profile.get('duplicate_rows', 0)} duplicate rows."
        )
        if notes:
            summary += " Readiness notes: " + " | ".join(notes[:3])
        return {"answer": summary, "table": None, "matched_intent": "data_quality"}

    # Intent 2: Outliers
    if tokens & {"outlier", "outliers", "anomaly", "anomalies", "iqr", "spike", "spikes"}:
        if diagnostics is not None and not diagnostics.get("outliers", pd.DataFrame()).empty:
            all_outliers = diagnostics["outliers"]
            out_df = all_outliers.head(10)
            metric = diagnostics.get("metric") or matched_metric
            lower_bound = upper_bound = None
            distinct_values: list[Any] = []
            row_references: list[str] = []
            if metric in df.columns:
                metric_values = pd.to_numeric(df[metric], errors="coerce")
                clean_values = metric_values.dropna()
                q1, q3 = clean_values.quantile([0.25, 0.75])
                iqr = q3 - q1
                lower_bound = float(q1 - 1.5 * iqr)
                upper_bound = float(q3 + 1.5 * iqr)
                if metric in all_outliers.columns:
                    distinct_values = sorted(
                        pd.to_numeric(all_outliers[metric], errors="coerce")
                        .dropna()
                        .unique()
                        .tolist()
                    )[:10]
                id_col = next(
                    (
                        str(col) for col in df.columns
                    if str(col).lower().endswith(("id", "uuid", "guid"))
                    ),
                    None,
                )
                outlier_mask = (metric_values < lower_bound) | (metric_values > upper_bound)
                source_rows = df.loc[outlier_mask]
                if id_col:
                    row_references = [
                        f"{id_col}={value}"
                        for value in source_rows[id_col].head(10).tolist()
                    ]
                else:
                    row_references = [
                        str(index) for index in source_rows.index[:10].tolist()
                    ]
            range_text = (
                f" Valid 1.5x IQR range: {lower_bound:,.2f} to {upper_bound:,.2f}."
                if lower_bound is not None and upper_bound is not None
                else ""
            )
            value_text = (
                f" Outlier values: {', '.join(f'{value:g}' for value in distinct_values)}."
                if distinct_values else ""
            )
            reference_text = (
                f" Row/ID references: {', '.join(row_references)}."
                if row_references else ""
            )
            return {
                "answer": (
                    f"Found {len(all_outliers)} outlier row(s) using the 1.5x IQR rule."
                    f"{range_text}{value_text}{reference_text}"
                ),
                "table": out_df,
                "matched_intent": "outliers",
            }
        return {
            "answer": "No IQR outlier rows were flagged for the active metric.",
            "table": None,
            "matched_intent": "outliers",
        }

    # Intent 3: Forecast & short-term outlook
    if tokens & {"forecast", "forecasts", "project", "projected", "projection", "next", "outlook", "predict"}:
        if forecast_result and forecast_result.get("available"):
            metric_label = forecast_result["metric"].replace("_", " ").title()
            ans = (
                f"{metric_label} latest actual is "
                f"{format_metric_value(forecast_result['metric'], forecast_result['last_actual'])}, "
                f"projected to "
                f"{format_metric_value(forecast_result['metric'], forecast_result['next_forecast'])} next period "
                f"({forecast_result['method']})."
            )
            return {
                "answer": ans,
                "table": forecast_result.get("forecast_df"),
                "matched_intent": "forecast",
            }
        reason = (
            forecast_result.get("reason")
            if forecast_result
            else "Forecast is unavailable for this dataset."
        )
        return {"answer": reason, "table": None, "matched_intent": "forecast"}

    # Intent 4: Top / bottom segment breakdown or driver comparison
    if (tokens & {"top", "highest", "lowest", "bottom", "most", "least", "best", "worst", "segment", "segments", "driver", "drivers", "compare"}) and matched_metric and matched_cat:
        series = pd.to_numeric(df[matched_metric], errors="coerce")
        non_summable = _is_non_summable_numeric_column(matched_metric)
        aggregation = "mean" if non_summable else "sum"
        grouped = (
            df.assign(_metric_val=series)
            .groupby(matched_cat, dropna=False)["_metric_val"]
            .agg(["mean", "median", "count"] if non_summable else ["sum", "mean", "count"])
            .dropna(subset=[aggregation])
        )
        if not grouped.empty:
            ascending = bool(tokens & {"lowest", "bottom", "least", "worst"})
            grouped = grouped.sort_values(aggregation, ascending=ascending).reset_index()
            if not non_summable:
                total_val = grouped["sum"].sum()
                grouped["share_pct"] = (
                    (grouped["sum"] / total_val * 100).round(1) if total_val else 0.0
                )
            leader = grouped.iloc[0]
            rank_word = "lowest" if ascending else "highest"
            if non_summable:
                ans = (
                    f"By {matched_cat}, {leader[matched_cat]} has the {rank_word} "
                    f"average {matched_metric} at "
                    f"{format_metric_value(matched_metric, leader['mean'], df[matched_metric])} "
                    f"(median {format_metric_value(matched_metric, leader['median'], df[matched_metric])}; "
                    f"n={int(leader['count']):,})."
                )
            else:
                ans = (
                    f"By {matched_cat}, {leader[matched_cat]} has the {rank_word} total {matched_metric} "
                    f"at {format_metric_value(matched_metric, leader['sum'], df[matched_metric])} "
                    f"({leader['share_pct']:.1f}% share; avg "
                    f"{format_metric_value(matched_metric, leader['mean'], df[matched_metric])})."
                )
            return {
                "answer": ans,
                "table": grouped.head(10),
                "matched_intent": "segment_ranking",
            }

    # Intent 5: grouped or filtered aggregation before a global metric summary
    aggregation_words = tokens & _AGGREGATION_TOKENS
    if matched_metric and aggregation_words:
        series = pd.to_numeric(df[matched_metric], errors="coerce")
        clean = series.dropna()
        if not clean.empty:
            non_summable = _is_non_summable_numeric_column(matched_metric)
            wants_mean = bool(tokens & {"average", "avg", "mean", "median"})
            wants_count = "count" in tokens
            use_mean = non_summable or wants_mean

            if category_value:
                category_col, category_value_raw = category_value
                filtered = df.loc[
                    df[category_col].astype(str).str.casefold()
                    == str(category_value_raw).casefold()
                ]
                filtered_values = pd.to_numeric(
                    filtered[matched_metric], errors="coerce"
                ).dropna()
                if not filtered_values.empty:
                    if wants_count:
                        result_text = f"{len(filtered_values):,} records"
                    elif use_mean:
                        result_text = format_metric_value(
                            matched_metric, filtered_values.mean(), df[matched_metric]
                        )
                        if "median" in tokens or non_summable:
                            result_text += (
                                f" (median {format_metric_value(matched_metric, filtered_values.median(), df[matched_metric])})"
                            )
                    else:
                        result_text = format_metric_value(
                            matched_metric, filtered_values.sum(), df[matched_metric]
                        )
                    return {
                        "answer": (
                            f"{'Average' if use_mean else 'Count' if wants_count else 'Total'} "
                            f"{matched_metric} for {category_col} = {category_value_raw}: "
                            f"{result_text} (n={len(filtered_values):,})."
                        ),
                        "table": filtered.head(10),
                        "matched_intent": "filtered_aggregation",
                    }

            grouping_col = _match_column(q_clean, categorical_cols)
            if grouping_col and grouping_col != matched_metric:
                working = df.assign(_metric_val=series)
                if wants_count:
                    grouped = working.groupby(grouping_col, dropna=False)[
                        "_metric_val"
                    ].count().reset_index(name="count")
                else:
                    grouped = working.groupby(grouping_col, dropna=False)[
                        "_metric_val"
                    ].agg(
                        ["mean", "median", "count"]
                        if use_mean else ["sum", "count"]
                    ).reset_index()
                if not grouped.empty:
                    return {
                        "answer": (
                            f"{'Count' if wants_count else 'Average' if use_mean else 'Total'} {matched_metric} "
                            f"by {grouping_col}: breakdown across {len(grouped)} groups."
                        ),
                        "table": grouped,
                        "matched_intent": "grouped_aggregation",
                    }

            if non_summable:
                return {
                    "answer": (
                        f"{matched_metric}: mean "
                        f"{format_metric_value(matched_metric, clean.mean(), df[matched_metric])}, "
                        f"median {format_metric_value(matched_metric, clean.median(), df[matched_metric])} "
                        f"(n={len(clean):,}); "
                        "a total is not meaningful for this metric."
                    ),
                    "table": None,
                    "matched_intent": "metric_summary",
                }

    # Intent 6: Metric summary (total/sum, average/mean, min/max, delta)
    if matched_metric:
        if (
            matched_metric in df.columns
            and _is_non_summable_numeric_column(matched_metric)
        ):
            clean = pd.to_numeric(df[matched_metric], errors="coerce").dropna()
            if not clean.empty:
                return {
                    "answer": (
                        f"{matched_metric}: mean "
                        f"{format_metric_value(matched_metric, clean.mean(), df[matched_metric])}, "
                        f"median {format_metric_value(matched_metric, clean.median(), df[matched_metric])} "
                        f"(n={len(clean):,}); "
                        "a total is not meaningful for this metric."
                    ),
                    "table": None,
                    "matched_intent": "metric_summary",
                }
        for kpi in kpi_result.get("kpis", []):
            if kpi["metric"] == matched_metric:
                delta_str = ""
                if kpi.get("delta") and kpi["delta"].get("pct_change") is not None:
                    delta_str = f" ({kpi['delta']['pct_change']:+.2f}% vs. prior period)"
                ans = (
                    f"{kpi['label']} ({kpi['metric']}): primary {kpi['aggregation']} is "
                    f"{format_metric_value(kpi['metric'], kpi['primary_value'], df[kpi['metric']])}"
                    f"{delta_str} | mean: "
                    f"{format_metric_value(kpi['metric'], kpi['mean'], df[kpi['metric']])}, "
                    f"median: {format_metric_value(kpi['metric'], kpi['median'], df[kpi['metric']])}, "
                    f"range: {format_metric_value(kpi['metric'], kpi['min'], df[kpi['metric']])} "
                    f"to {format_metric_value(kpi['metric'], kpi['max'], df[kpi['metric']])}."
                )
                return {"answer": ans, "table": None, "matched_intent": "metric_summary"}

    # Fallback: helpful guidance grounded in current columns
    col_preview = ", ".join(all_cols[:8])
    return {
        "answer": (
            f"I couldn't match a specific metric rule for that question. "
            f"Available columns include: {col_preview}. "
            f"Try asking about totals, averages, top segments, forecasts, outliers, or data quality."
        ),
        "table": None,
        "matched_intent": "fallback",
    }
