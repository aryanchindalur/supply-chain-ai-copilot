from __future__ import annotations

import io
import re
from typing import BinaryIO

import pandas as pd

from src.config import COLUMN_ALIASES, REQUIRED_COLUMNS


def normalize_column_name(column_name: str) -> str:
    """
    Normalize raw column names into a clean comparable format.
    Example:
        'Order Date' -> 'order_date'
        ' order-date ' -> 'order_date'
        'OrderDate' -> 'orderdate'  (handled later by alias mapping)
    """
    cleaned = column_name.strip().lower()
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned


def build_alias_lookup() -> dict[str, str]:
    """
    Build a reverse lookup:
        alias -> canonical column
    Example:
        'order_date' -> 'order_date'
        'order date' -> 'order_date'
        'purchase_date' -> 'order_date'
    """
    alias_lookup: dict[str, str] = {}

    for canonical_name, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            normalized_alias = normalize_column_name(alias)
            alias_lookup[normalized_alias] = canonical_name

    return alias_lookup


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rename DataFrame columns into canonical internal names using COLUMN_ALIASES.
    Any columns that do not match known aliases are still normalized and retained.
    """
    alias_lookup = build_alias_lookup()
    renamed_columns: dict[str, str] = {}

    for original_col in df.columns:
        normalized_col = normalize_column_name(original_col)
        canonical_col = alias_lookup.get(normalized_col, normalized_col)
        renamed_columns[original_col] = canonical_col

    df = df.rename(columns=renamed_columns)
    return df


def validate_required_columns(df: pd.DataFrame) -> None:
    """
    Raise a ValueError if required columns are missing after standardization.
    """
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]

    if missing_columns:
        raise ValueError(
            "Missing required columns after normalization: "
            f"{missing_columns}. "
            "Please ensure your CSV includes equivalent fields such as "
            "Order Date, Ship Date, Warehouse, and Product."
        )


def parse_date_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse known date columns safely. Invalid dates become NaT instead of crashing.
    """
    date_columns = ["order_date", "ship_date", "delivery_date"]

    for col in date_columns:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    return df


def clean_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strip whitespace from text/object columns.
    This avoids issues like 'Warehouse A ' and 'Warehouse A' being treated differently.
    """
    object_columns = df.select_dtypes(include=["object"]).columns

    for col in object_columns:
        df[col] = df[col].astype(str).str.strip()

    return df


def drop_fully_empty_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows where every value is empty/null.
    """
    return df.dropna(how="all").copy()


def load_csv(file_obj: str | BinaryIO | io.BytesIO) -> pd.DataFrame:
    """
    Load a CSV file into a cleaned DataFrame.

    Parameters
    ----------
    file_obj:
        Can be:
        - a file path string
        - a binary file object
        - Streamlit uploaded file object

    Returns
    -------
    pd.DataFrame
        Cleaned and standardized DataFrame ready for metric computation.
    """
    df = pd.read_csv(file_obj)

    df = drop_fully_empty_rows(df)
    df = standardize_columns(df)
    validate_required_columns(df)
    df = parse_date_columns(df)
    df = clean_text_columns(df)

    return df


def get_data_quality_report(df: pd.DataFrame) -> dict:
    """
    Return a simple quality report that we can display in the UI later.
    Useful for transparency and debugging.
    """
    report = {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "missing_order_date": int(df["order_date"].isna().sum()) if "order_date" in df.columns else None,
        "missing_ship_date": int(df["ship_date"].isna().sum()) if "ship_date" in df.columns else None,
        "missing_warehouse": int(df["warehouse"].isna().sum()) if "warehouse" in df.columns else None,
        "missing_product": int(df["product"].isna().sum()) if "product" in df.columns else None,
    }

    return report