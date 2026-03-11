import pandas as pd

from src.analytics import (
    average_delay_per_warehouse,
    delayed_order_percentage,
    fastest_product,
    get_overall_summary,
    orders_delayed_more_than,
    processing_time_summary,
    top_delayed_orders,
    warehouse_with_highest_average_delay,
)
from src.metrics import enrich_order_data


def build_sample_df() -> pd.DataFrame:
    data = {
        "order_id": ["O1", "O2", "O3", "O4", "O5"],
        "order_date": pd.to_datetime(
            ["2026-03-01", "2026-03-01", "2026-03-02", "2026-03-03", "2026-03-04"]
        ),
        "ship_date": pd.to_datetime(
            ["2026-03-03", "2026-03-06", "2026-03-03", "2026-03-07", "2026-03-04"]
        ),
        "warehouse": ["WH-A", "WH-A", "WH-B", "WH-B", "WH-C"],
        "product": ["Laptop", "Laptop", "Mouse", "Keyboard", "Mouse"],
        "status": ["Shipped", "Shipped", "Shipped", "Shipped", "Shipped"],
    }
    df = pd.DataFrame(data)
    return enrich_order_data(df)


def test_get_overall_summary():
    df = build_sample_df()
    summary = get_overall_summary(df)

    assert summary["total_orders"] == 5
    assert summary["delayed_orders"] == 4
    assert summary["delayed_over_3_days"] == 2
    assert summary["unique_warehouses"] == 3
    assert summary["unique_products"] == 3
    assert summary["max_delay_days"] == 5.0
    assert summary["min_delay_days"] == 0.0
    assert summary["average_delay_days"] == 2.4


def test_average_delay_per_warehouse():
    df = build_sample_df()
    warehouse_df = average_delay_per_warehouse(df)

    assert not warehouse_df.empty
    assert list(warehouse_df.columns) == [
        "warehouse",
        "total_orders",
        "average_delay_days",
        "max_delay_days",
        "min_delay_days",
    ]

    top_warehouse = warehouse_df.iloc[0]
    assert top_warehouse["warehouse"] == "WH-A"
    assert top_warehouse["average_delay_days"] == 3.5


def test_warehouse_with_highest_average_delay():
    df = build_sample_df()
    result = warehouse_with_highest_average_delay(df)

    assert result["warehouse"] == "WH-A"
    assert result["average_delay_days"] == 3.5
    assert result["total_orders"] == 2


def test_fastest_product():
    df = build_sample_df()
    result = fastest_product(df)

    assert result["product"] == "Mouse"
    assert result["average_delay_days"] == 0.5
    assert result["total_orders"] == 2


def test_orders_delayed_more_than():
    df = build_sample_df()
    result = orders_delayed_more_than(df, days=3)

    assert len(result) == 2
    assert result.iloc[0]["order_id"] == "O2"
    assert result.iloc[1]["order_id"] == "O4"
    assert all(result["shipping_delay_days"] > 3)


def test_top_delayed_orders():
    df = build_sample_df()
    result = top_delayed_orders(df, top_n=3)

    assert len(result) == 3
    assert result.iloc[0]["order_id"] == "O2"
    assert result.iloc[1]["order_id"] == "O4"
    assert result.iloc[2]["order_id"] == "O1"


def test_processing_time_summary():
    df = build_sample_df()
    result = processing_time_summary(df)

    assert result["average_processing_time_days"] == 2.4
    assert result["median_processing_time_days"] == 2.0
    assert result["max_processing_time_days"] == 5.0
    assert result["min_processing_time_days"] == 0.0


def test_delayed_order_percentage_default_threshold():
    df = build_sample_df()
    result = delayed_order_percentage(df)

    assert result["threshold_days"] == 0
    assert result["delayed_orders"] == 4
    assert result["total_orders"] == 5
    assert result["percentage"] == 80.0


def test_delayed_order_percentage_custom_threshold():
    df = build_sample_df()
    result = delayed_order_percentage(df, days=3)

    assert result["threshold_days"] == 3
    assert result["delayed_orders"] == 2
    assert result["total_orders"] == 5
    assert result["percentage"] == 40.0