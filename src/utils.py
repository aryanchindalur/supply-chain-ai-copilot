from __future__ import annotations

from typing import Any

import pandas as pd


def format_metric(value: Any, suffix: str = "") -> str:
    """
    Format metric values consistently for UI display.

    Examples:
        12 -> "12"
        2.456 -> "2.46"
        None -> "N/A"
        pd.NA -> "N/A"
    """
    if value is None or pd.isna(value):
        return "N/A"

    if isinstance(value, float):
        return f"{value:.2f}{suffix}"

    return f"{value}{suffix}"


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """
    Convert a DataFrame to UTF-8 CSV bytes for Streamlit download buttons.
    """
    return df.to_csv(index=False).encode("utf-8")


def ensure_dataframe_copy(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a defensive copy of a DataFrame.
    Useful when we want to avoid mutating shared state.
    """
    return df.copy()


def dataframe_preview_records(df: pd.DataFrame, limit: int = 10) -> list[dict]:
    """
    Convert the first few rows of a DataFrame into JSON-serializable records.
    Useful for AI result previews and debugging.
    """
    if df.empty:
        return []

    preview_df = df.head(limit).copy()

    for col in preview_df.columns:
        if pd.api.types.is_datetime64_any_dtype(preview_df[col]):
            preview_df[col] = preview_df[col].astype(str)

    return preview_df.to_dict(orient="records")


def normalize_text_value(value: Any) -> str:
    """
    Normalize text for case-insensitive comparisons.
    """
    if value is None or pd.isna(value):
        return ""

    return str(value).strip().lower()