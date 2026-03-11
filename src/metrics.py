from __future__ import annotations

import pandas as pd


def add_processing_time(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add processing_time_days = ship_date - order_date

    In many supply chain datasets, this can be interpreted as
    the time taken to process and ship an order.
    """
    if "order_date" in df.columns and "ship_date" in df.columns:
        df["processing_time_days"] = (df["ship_date"] - df["order_date"]).dt.days
    else:
        df["processing_time_days"] = pd.NA

    return df


def add_shipping_delay(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add shipping_delay_days = ship_date - order_date

    The assignment explicitly asks for shipping delay using this logic.
    """
    if "order_date" in df.columns and "ship_date" in df.columns:
        df["shipping_delay_days"] = (df["ship_date"] - df["order_date"]).dt.days
    else:
        df["shipping_delay_days"] = pd.NA

    return df


def add_transit_time(df: pd.DataFrame) -> pd.DataFrame:
    """
    Optional metric:
    transit_time_days = delivery_date - ship_date

    Only computed if delivery_date exists in the dataset.
    """
    if "ship_date" in df.columns and "delivery_date" in df.columns:
        df["transit_time_days"] = (df["delivery_date"] - df["ship_date"]).dt.days
    else:
        df["transit_time_days"] = pd.NA

    return df


def add_total_fulfillment_time(df: pd.DataFrame) -> pd.DataFrame:
    """
    Optional metric:
    total_fulfillment_days = delivery_date - order_date

    Helps if the dataset has delivery_date.
    """
    if "order_date" in df.columns and "delivery_date" in df.columns:
        df["total_fulfillment_days"] = (df["delivery_date"] - df["order_date"]).dt.days
    else:
        df["total_fulfillment_days"] = pd.NA

    return df


def add_delay_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add boolean flags that make downstream analytics easier.
    """
    if "shipping_delay_days" in df.columns:
        df["is_delayed"] = df["shipping_delay_days"] > 0
        df["is_delayed_over_3_days"] = df["shipping_delay_days"] > 3
    else:
        df["is_delayed"] = pd.NA
        df["is_delayed_over_3_days"] = pd.NA

    return df


def add_delay_bucket(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bucket delays into categories for easier dashboarding.
    """

    if "shipping_delay_days" not in df.columns:
        df["delay_bucket"] = pd.NA
        return df

    def bucket_delay(x):
        if pd.isna(x):
            return "Unknown"
        if x < 0:
            return "Negative Delay"
        if x == 0:
            return "Same Day"
        if 1 <= x <= 2:
            return "1-2 Days"
        if 3 <= x <= 5:
            return "3-5 Days"
        return "6+ Days"

    df["delay_bucket"] = df["shipping_delay_days"].apply(bucket_delay)
    return df


def add_record_status_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add quality flags to identify suspicious records.
    """
    if "processing_time_days" in df.columns:
        df["has_negative_processing_time"] = df["processing_time_days"] < 0
    else:
        df["has_negative_processing_time"] = pd.NA

    if "shipping_delay_days" in df.columns:
        df["has_missing_delay"] = df["shipping_delay_days"].isna()
    else:
        df["has_missing_delay"] = pd.NA

    return df


def enrich_order_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Master feature-engineering pipeline.
    Call this once after loading the CSV.
    """
    df = df.copy()

    df = add_processing_time(df)
    df = add_shipping_delay(df)
    df = add_transit_time(df)
    df = add_total_fulfillment_time(df)
    df = add_delay_flags(df)
    df = add_delay_bucket(df)
    df = add_record_status_flags(df)

    return df