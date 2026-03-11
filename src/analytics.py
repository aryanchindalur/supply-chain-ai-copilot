from __future__ import annotations

from typing import Any, Dict, Optional

import duckdb
import pandas as pd


def _safe_copy(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a defensive copy so analytics functions do not accidentally mutate
    the original dataframe used by the app.
    """
    return df.copy()


def _validate_metric_column(df: pd.DataFrame, column_name: str) -> None:
    """
    Ensure a required derived metric exists before running analytics.
    """
    if column_name not in df.columns:
        raise ValueError(
            f"Required metric column '{column_name}' not found. "
            "Make sure you ran enrich_order_data(df) before analytics."
        )


def _get_queryable_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a copy of the dataframe that is ready for DuckDB SQL queries.
    """
    return _safe_copy(df)


def get_overall_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Return high-level summary metrics for the full dataset.
    """
    _validate_metric_column(df, "shipping_delay_days")

    working_df = _safe_copy(df)

    total_orders = int(len(working_df))
    delayed_orders = int((working_df["shipping_delay_days"] > 0).sum())
    delayed_over_3_days = int((working_df["shipping_delay_days"] > 3).sum())

    average_delay = (
        float(working_df["shipping_delay_days"].dropna().mean())
        if working_df["shipping_delay_days"].notna().any()
        else 0.0
    )

    max_delay = (
        float(working_df["shipping_delay_days"].dropna().max())
        if working_df["shipping_delay_days"].notna().any()
        else 0.0
    )

    min_delay = (
        float(working_df["shipping_delay_days"].dropna().min())
        if working_df["shipping_delay_days"].notna().any()
        else 0.0
    )

    unique_warehouses = (
        int(working_df["warehouse"].nunique()) if "warehouse" in working_df.columns else 0
    )
    unique_products = (
        int(working_df["product"].nunique()) if "product" in working_df.columns else 0
    )

    delayed_percentage = (delayed_orders / total_orders * 100) if total_orders > 0 else 0.0

    return {
        "total_orders": total_orders,
        "delayed_orders": delayed_orders,
        "delayed_over_3_days": delayed_over_3_days,
        "average_delay_days": round(average_delay, 2),
        "max_delay_days": round(max_delay, 2),
        "min_delay_days": round(min_delay, 2),
        "unique_warehouses": unique_warehouses,
        "unique_products": unique_products,
        "delayed_percentage": round(delayed_percentage, 2),
    }


def average_delay_per_warehouse(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return average shipping delay for each warehouse.
    Sorted from highest average delay to lowest.
    """
    _validate_metric_column(df, "shipping_delay_days")

    working_df = _get_queryable_df(df)

    query = """
        SELECT
            warehouse,
            COUNT(*) AS total_orders,
            ROUND(AVG(shipping_delay_days), 2) AS average_delay_days,
            ROUND(MAX(shipping_delay_days), 2) AS max_delay_days,
            ROUND(MIN(shipping_delay_days), 2) AS min_delay_days
        FROM working_df
        WHERE warehouse IS NOT NULL
          AND shipping_delay_days IS NOT NULL
        GROUP BY warehouse
        ORDER BY average_delay_days DESC, total_orders DESC
    """

    return duckdb.query(query).to_df()


def warehouse_with_highest_average_delay(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Return the warehouse with the highest average shipping delay.
    """
    warehouse_df = average_delay_per_warehouse(df)

    if warehouse_df.empty:
        return {
            "warehouse": None,
            "average_delay_days": None,
            "total_orders": 0,
            "message": "No warehouse delay data available."
        }

    top_row = warehouse_df.iloc[0]

    return {
        "warehouse": top_row["warehouse"],
        "average_delay_days": float(top_row["average_delay_days"]),
        "total_orders": int(top_row["total_orders"]),
        "max_delay_days": float(top_row["max_delay_days"]),
        "min_delay_days": float(top_row["min_delay_days"]),
        "message": f"{top_row['warehouse']} has the highest average shipping delay."
    }


def fastest_products(df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """
    Return the fastest shipping products based on average shipping delay.
    Lower average delay means faster shipping.
    """
    _validate_metric_column(df, "shipping_delay_days")

    working_df = _get_queryable_df(df)

    query = f"""
        SELECT
            product,
            COUNT(*) AS total_orders,
            ROUND(AVG(shipping_delay_days), 2) AS average_delay_days,
            ROUND(MIN(shipping_delay_days), 2) AS best_case_delay_days,
            ROUND(MAX(shipping_delay_days), 2) AS worst_case_delay_days
        FROM working_df
        WHERE product IS NOT NULL
          AND shipping_delay_days IS NOT NULL
        GROUP BY product
        HAVING COUNT(*) > 0
        ORDER BY average_delay_days ASC, total_orders DESC
        LIMIT {int(top_n)}
    """

    return duckdb.query(query).to_df()


def fastest_product(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Return the single fastest product by average delay.
    """
    product_df = fastest_products(df, top_n=1)

    if product_df.empty:
        return {
            "product": None,
            "average_delay_days": None,
            "total_orders": 0,
            "message": "No product delay data available."
        }

    top_row = product_df.iloc[0]

    return {
        "product": top_row["product"],
        "average_delay_days": float(top_row["average_delay_days"]),
        "total_orders": int(top_row["total_orders"]),
        "best_case_delay_days": float(top_row["best_case_delay_days"]),
        "worst_case_delay_days": float(top_row["worst_case_delay_days"]),
        "message": f"{top_row['product']} is the fastest shipping product on average."
    }


def slowest_products(df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """
    Return the slowest products based on highest average delay.
    """
    _validate_metric_column(df, "shipping_delay_days")

    working_df = _get_queryable_df(df)

    query = f"""
        SELECT
            product,
            COUNT(*) AS total_orders,
            ROUND(AVG(shipping_delay_days), 2) AS average_delay_days,
            ROUND(MIN(shipping_delay_days), 2) AS best_case_delay_days,
            ROUND(MAX(shipping_delay_days), 2) AS worst_case_delay_days
        FROM working_df
        WHERE product IS NOT NULL
          AND shipping_delay_days IS NOT NULL
        GROUP BY product
        HAVING COUNT(*) > 0
        ORDER BY average_delay_days DESC, total_orders DESC
        LIMIT {int(top_n)}
    """

    return duckdb.query(query).to_df()


def orders_delayed_more_than(df: pd.DataFrame, days: int = 3) -> pd.DataFrame:
    """
    Return all orders delayed more than the provided threshold.
    """
    _validate_metric_column(df, "shipping_delay_days")

    working_df = _safe_copy(df)

    filtered_df = working_df[working_df["shipping_delay_days"] > days].copy()

    preferred_columns = [
        "order_id",
        "product",
        "warehouse",
        "order_date",
        "ship_date",
        "shipping_delay_days",
        "processing_time_days",
        "status",
        "carrier",
        "destination",
    ]

    available_columns = [col for col in preferred_columns if col in filtered_df.columns]

    if available_columns:
        filtered_df = filtered_df[available_columns]

    filtered_df = filtered_df.sort_values(
        by="shipping_delay_days",
        ascending=False,
        na_position="last"
    )

    filtered_df = filtered_df.reset_index(drop=True)
    return filtered_df


def top_delayed_orders(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """
    Return the top N most delayed orders.
    """
    _validate_metric_column(df, "shipping_delay_days")

    working_df = _safe_copy(df)

    preferred_columns = [
        "order_id",
        "product",
        "warehouse",
        "order_date",
        "ship_date",
        "shipping_delay_days",
        "processing_time_days",
        "status",
        "carrier",
        "destination",
    ]

    available_columns = [col for col in preferred_columns if col in working_df.columns]

    if available_columns:
        working_df = working_df[available_columns]

    working_df = working_df.sort_values(
        by="shipping_delay_days",
        ascending=False,
        na_position="last"
    )

    return working_df.head(top_n).reset_index(drop=True)


def warehouse_delay_breakdown(df: pd.DataFrame, warehouse_name: str) -> pd.DataFrame:
    """
    Return all rows for a specific warehouse, sorted by delay descending.
    Useful for drill-down analysis.
    """
    _validate_metric_column(df, "shipping_delay_days")

    working_df = _safe_copy(df)

    filtered_df = working_df[
        working_df["warehouse"].astype(str).str.lower() == warehouse_name.strip().lower()
    ].copy()

    if filtered_df.empty:
        return filtered_df

    filtered_df = filtered_df.sort_values(
        by="shipping_delay_days",
        ascending=False,
        na_position="last"
    ).reset_index(drop=True)

    return filtered_df


def product_delay_breakdown(df: pd.DataFrame, product_name: str) -> pd.DataFrame:
    """
    Return all rows for a specific product, sorted by delay descending.
    """
    _validate_metric_column(df, "shipping_delay_days")

    working_df = _safe_copy(df)

    filtered_df = working_df[
        working_df["product"].astype(str).str.lower() == product_name.strip().lower()
    ].copy()

    if filtered_df.empty:
        return filtered_df

    filtered_df = filtered_df.sort_values(
        by="shipping_delay_days",
        ascending=False,
        na_position="last"
    ).reset_index(drop=True)

    return filtered_df


def delay_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return count of orders per delay bucket.
    Great for charts.
    """
    if "delay_bucket" not in df.columns:
        raise ValueError(
            "Required metric column 'delay_bucket' not found. "
            "Make sure you ran enrich_order_data(df) before analytics."
        )

    working_df = _get_queryable_df(df)

    query = """
        SELECT
            delay_bucket,
            COUNT(*) AS total_orders
        FROM working_df
        WHERE delay_bucket IS NOT NULL
        GROUP BY delay_bucket
        ORDER BY total_orders DESC
    """

    return duckdb.query(query).to_df()


def processing_time_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Return summary stats for processing time.
    """
    _validate_metric_column(df, "processing_time_days")

    working_df = _safe_copy(df)
    series = working_df["processing_time_days"].dropna()

    if series.empty:
        return {
            "average_processing_time_days": None,
            "median_processing_time_days": None,
            "max_processing_time_days": None,
            "min_processing_time_days": None,
            "message": "No processing time data available."
        }

    return {
        "average_processing_time_days": round(float(series.mean()), 2),
        "median_processing_time_days": round(float(series.median()), 2),
        "max_processing_time_days": round(float(series.max()), 2),
        "min_processing_time_days": round(float(series.min()), 2),
        "message": "Processing time summary computed successfully."
    }


def delayed_order_percentage(df: pd.DataFrame, days: int = 0) -> Dict[str, Any]:
    """
    Return percentage of orders delayed more than the provided threshold.
    """
    _validate_metric_column(df, "shipping_delay_days")

    working_df = _safe_copy(df)

    total_orders = len(working_df)
    delayed_count = int((working_df["shipping_delay_days"] > days).sum())

    percentage = (delayed_count / total_orders * 100) if total_orders > 0 else 0.0

    return {
        "threshold_days": days,
        "delayed_orders": delayed_count,
        "total_orders": int(total_orders),
        "percentage": round(percentage, 2),
        "message": f"{round(percentage, 2)}% of orders were delayed more than {days} days."
    }


def analytics_catalog() -> Dict[str, Dict[str, Any]]:
    """
    Metadata registry for available analytics functions.
    Useful later for AI tool routing and UI help text.
    """
    return {
        "get_overall_summary": {
            "description": "Get overall summary statistics for the dataset.",
            "returns": "dict"
        },
        "average_delay_per_warehouse": {
            "description": "Get average shipping delay for each warehouse.",
            "returns": "dataframe"
        },
        "warehouse_with_highest_average_delay": {
            "description": "Find the warehouse with the highest average shipping delay.",
            "returns": "dict"
        },
        "fastest_products": {
            "description": "Find the fastest shipping products by average delay.",
            "returns": "dataframe",
            "parameters": {"top_n": "int"}
        },
        "fastest_product": {
            "description": "Find the single fastest shipping product.",
            "returns": "dict"
        },
        "slowest_products": {
            "description": "Find the slowest shipping products by average delay.",
            "returns": "dataframe",
            "parameters": {"top_n": "int"}
        },
        "orders_delayed_more_than": {
            "description": "Return all orders delayed more than a given number of days.",
            "returns": "dataframe",
            "parameters": {"days": "int"}
        },
        "top_delayed_orders": {
            "description": "Return the top N most delayed orders.",
            "returns": "dataframe",
            "parameters": {"top_n": "int"}
        },
        "warehouse_delay_breakdown": {
            "description": "Drill down into delay details for a specific warehouse.",
            "returns": "dataframe",
            "parameters": {"warehouse_name": "str"}
        },
        "product_delay_breakdown": {
            "description": "Drill down into delay details for a specific product.",
            "returns": "dataframe",
            "parameters": {"product_name": "str"}
        },
        "delay_distribution": {
            "description": "Return the count of orders by delay bucket.",
            "returns": "dataframe"
        },
        "processing_time_summary": {
            "description": "Return summary statistics for processing time.",
            "returns": "dict"
        },
        "delayed_order_percentage": {
            "description": "Return the percentage of orders delayed more than a threshold.",
            "returns": "dict",
            "parameters": {"days": "int"}
        },
    }