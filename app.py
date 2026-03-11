from __future__ import annotations

import io

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ai_copilot import answer_supply_chain_question

from src.analytics import (
    average_delay_per_warehouse,
    delay_distribution,
    fastest_products,
    get_overall_summary,
    orders_delayed_more_than,
    processing_time_summary,
    slowest_products,
    top_delayed_orders,
    warehouse_with_highest_average_delay,
)
from src.config import get_config
from src.data_loader import get_data_quality_report, load_csv
from src.metrics import enrich_order_data


# -----------------------------------------------------------
# Page configuration
# -----------------------------------------------------------
config = get_config()

st.set_page_config(
    page_title=config.app_name,
    page_icon="📦",
    layout="wide",
)

st.title("📦 Supply Chain AI Copilot")
st.caption("Analyze supply chain shipment data, detect delays, and answer operational questions.")


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_and_prepare_data(file_bytes: bytes) -> pd.DataFrame:
    """
    Cached pipeline to load raw CSV bytes into an enriched dataframe.
    Streamlit caches this so repeated reruns are fast.
    """
    file_buffer = io.BytesIO(file_bytes)
    df = load_csv(file_buffer)
    df = enrich_order_data(df)
    return df


def safe_metric(value, suffix: str = "") -> str:
    """
    Format metric values consistently for display.
    """
    if value is None or pd.isna(value):
        return "N/A"
    if isinstance(value, float):
        return f"{value:.2f}{suffix}"
    return f"{value}{suffix}"


def dataframe_download_button(df: pd.DataFrame, label: str, file_name: str) -> None:
    """
    Reusable CSV download button for result tables.
    """
    csv_data = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=label,
        data=csv_data,
        file_name=file_name,
        mime="text/csv",
    )


# -----------------------------------------------------------
# Sidebar
# -----------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    st.markdown(
        """
        Upload a shipment CSV to begin analysis.

        **Expected minimum fields**
        - Order Date
        - Ship Date
        - Warehouse
        - Product
        """
    )

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"],
        help="Upload order shipment data in CSV format.",
    )

    st.divider()

    st.subheader("Example questions")
    st.markdown(
        """
        - Which warehouse has the highest shipping delay?
        - Which product ships fastest?
        - What is the average delay per warehouse?
        - Which orders were delayed more than 3 days?
        """
    )


# -----------------------------------------------------------
# Empty state
# -----------------------------------------------------------
if uploaded_file is None:
    st.info("Upload a CSV file from the left sidebar to start analyzing supply chain data.")
    st.stop()


# -----------------------------------------------------------
# Data loading
# -----------------------------------------------------------
try:
    file_bytes = uploaded_file.getvalue()
    df = load_and_prepare_data(file_bytes)
    quality_report = get_data_quality_report(df)
except Exception as exc:
    st.error(f"Failed to load and process the CSV: {exc}")
    st.stop()


# -----------------------------------------------------------
# Top-level tabs
# -----------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Overview", "Warehouse & Product Insights", "Delayed Orders", "Data Preview", "AI Copilot"]
)


# -----------------------------------------------------------
# TAB 1: OVERVIEW
# -----------------------------------------------------------
with tab1:
    st.subheader("Operational Overview")

    summary = get_overall_summary(df)
    processing_summary = processing_time_summary(df)

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Total Orders", safe_metric(summary["total_orders"]))
    col2.metric("Delayed Orders", safe_metric(summary["delayed_orders"]))
    col3.metric("Delayed %", safe_metric(summary["delayed_percentage"], "%"))
    col4.metric("Avg Delay", safe_metric(summary["average_delay_days"], " days"))
    col5.metric(
        "Avg Processing Time",
        safe_metric(processing_summary["average_processing_time_days"], " days"),
    )

    st.divider()

    highlight_col1, highlight_col2 = st.columns(2)

    with highlight_col1:
        st.markdown("### Worst Performing Warehouse")
        worst_warehouse = warehouse_with_highest_average_delay(df)

        if worst_warehouse["warehouse"] is None:
            st.warning("No warehouse data available.")
        else:
            st.success(
                f"**{worst_warehouse['warehouse']}** has the highest average delay "
                f"at **{worst_warehouse['average_delay_days']} days** "
                f"across **{worst_warehouse['total_orders']} orders**."
            )

    with highlight_col2:
        st.markdown("### Fastest Shipping Product")
        fastest_product_df = fastest_products(df, top_n=1)

        if fastest_product_df.empty:
            st.warning("No product data available.")
        else:
            top_product = fastest_product_df.iloc[0]
            st.success(
                f"**{top_product['product']}** ships fastest on average "
                f"with **{top_product['average_delay_days']} days** delay "
                f"across **{top_product['total_orders']} orders**."
            )

    st.divider()

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("### Average Delay by Warehouse")
        warehouse_df = average_delay_per_warehouse(df)

        if warehouse_df.empty:
            st.info("No warehouse chart data available.")
        else:
            fig = px.bar(
                warehouse_df,
                x="warehouse",
                y="average_delay_days",
                hover_data=["total_orders", "max_delay_days", "min_delay_days"],
                title="Average Shipping Delay per Warehouse",
            )
            st.plotly_chart(fig, use_container_width=True)

    with chart_col2:
        st.markdown("### Delay Distribution")
        distribution_df = delay_distribution(df)

        if distribution_df.empty:
            st.info("No delay distribution data available.")
        else:
            fig = px.pie(
                distribution_df,
                names="delay_bucket",
                values="total_orders",
                title="Order Delay Bucket Distribution",
            )
            st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.markdown("### Operational Summary")
    st.write(
        f"""
        This dataset contains **{summary['total_orders']} orders** across
        **{summary['unique_warehouses']} warehouses** and
        **{summary['unique_products']} products**.
        The average shipping delay is **{summary['average_delay_days']} days**,
        and **{summary['delayed_percentage']}%** of orders experienced delay.
        """
    )


# -----------------------------------------------------------
# TAB 2: WAREHOUSE & PRODUCT INSIGHTS
# -----------------------------------------------------------
with tab2:
    st.subheader("Warehouse and Product Insights")

    section_col1, section_col2 = st.columns(2)

    with section_col1:
        st.markdown("### Average Delay per Warehouse")
        warehouse_df = average_delay_per_warehouse(df)

        if warehouse_df.empty:
            st.info("No warehouse analytics available.")
        else:
            st.dataframe(warehouse_df, use_container_width=True)
            dataframe_download_button(
                warehouse_df,
                label="Download warehouse analytics CSV",
                file_name="warehouse_delay_analysis.csv",
            )

    with section_col2:
        st.markdown("### Fastest Products")
        fast_df = fastest_products(df, top_n=10)

        if fast_df.empty:
            st.info("No fastest-product analytics available.")
        else:
            st.dataframe(fast_df, use_container_width=True)
            dataframe_download_button(
                fast_df,
                label="Download fastest products CSV",
                file_name="fastest_products.csv",
            )

    st.divider()

    section_col3, section_col4 = st.columns(2)

    with section_col3:
        st.markdown("### Slowest Products")
        slow_df = slowest_products(df, top_n=10)

        if slow_df.empty:
            st.info("No slowest-product analytics available.")
        else:
            st.dataframe(slow_df, use_container_width=True)
            dataframe_download_button(
                slow_df,
                label="Download slowest products CSV",
                file_name="slowest_products.csv",
            )

    with section_col4:
        st.markdown("### Product Speed Comparison")
        comparison_df = pd.concat(
            [
                fastest_products(df, top_n=5).assign(category="Fastest"),
                slowest_products(df, top_n=5).assign(category="Slowest"),
            ],
            ignore_index=True,
        )

        if comparison_df.empty:
            st.info("No product comparison data available.")
        else:
            fig = px.bar(
                comparison_df,
                x="product",
                y="average_delay_days",
                color="category",
                barmode="group",
                title="Fastest vs Slowest Products",
                hover_data=["total_orders"],
            )
            st.plotly_chart(fig, use_container_width=True)


# -----------------------------------------------------------
# TAB 3: DELAYED ORDERS
# -----------------------------------------------------------
with tab3:
    st.subheader("Delayed Order Analysis")

    threshold = st.slider(
        "Select delay threshold (days)",
        min_value=0,
        max_value=30,
        value=3,
        step=1,
        help="Show orders delayed more than this number of days.",
    )

    delayed_df = orders_delayed_more_than(df, days=threshold)

    threshold_col1, threshold_col2 = st.columns([2, 1])

    with threshold_col1:
        st.markdown(f"### Orders Delayed More Than {threshold} Days")
        if delayed_df.empty:
            st.success(f"No orders found with delay greater than {threshold} days.")
        else:
            st.dataframe(delayed_df, use_container_width=True)

    with threshold_col2:
        st.markdown("### Snapshot")
        st.metric("Orders Found", len(delayed_df))

        if not delayed_df.empty and "shipping_delay_days" in delayed_df.columns:
            st.metric(
                "Max Delay in Filter",
                safe_metric(delayed_df["shipping_delay_days"].max(), " days"),
            )
            st.metric(
                "Avg Delay in Filter",
                safe_metric(delayed_df["shipping_delay_days"].mean(), " days"),
            )

    if not delayed_df.empty:
        dataframe_download_button(
            delayed_df,
            label="Download delayed orders CSV",
            file_name=f"orders_delayed_more_than_{threshold}_days.csv",
        )

    st.divider()

    st.markdown("### Top Most Delayed Orders")
    top_delays_df = top_delayed_orders(df, top_n=10)

    if top_delays_df.empty:
        st.info("No top delayed orders available.")
    else:
        st.dataframe(top_delays_df, use_container_width=True)
        dataframe_download_button(
            top_delays_df,
            label="Download top delayed orders CSV",
            file_name="top_delayed_orders.csv",
        )


# -----------------------------------------------------------
# TAB 4: DATA PREVIEW
# -----------------------------------------------------------
with tab4:
    st.subheader("Dataset Preview and Data Quality")

    preview_col1, preview_col2 = st.columns([2, 1])

    with preview_col1:
        st.markdown("### Enriched Dataset Preview")
        st.dataframe(df.head(50), use_container_width=True)

    with preview_col2:
        st.markdown("### Data Quality Report")
        st.json(quality_report)

    st.divider()

    st.markdown("### Column List")
    st.write(list(df.columns))

    dataframe_download_button(
        df,
        label="Download enriched dataset CSV",
        file_name="enriched_supply_chain_data.csv",
    )

# -----------------------------------------------------------
# TAB 5: AI COPILOT
# -----------------------------------------------------------
with tab5:
    st.subheader("Ask the Supply Chain AI Copilot")

    user_question = st.text_input(
        "Ask a natural-language question about the dataset",
        placeholder="e.g. Which warehouse has the highest shipping delay?",
    )

    ask_button = st.button("Ask Copilot")

    if ask_button and user_question.strip():
        try:
            with st.spinner("Analyzing your question..."):
                ai_response = answer_supply_chain_question(df, user_question)

            if not ai_response["success"]:
                st.warning(ai_response["explanation"])
            else:
                st.markdown("### Explanation")
                st.write(ai_response["explanation"])

                st.markdown("### Tool Used")
                st.code(
                    f"Tool: {ai_response['tool_name']}\nArguments: {ai_response['tool_args']}",
                    language="text",
                )

                st.markdown("### Result")
                result = ai_response["result"]

                if isinstance(result, pd.DataFrame):
                    st.dataframe(result, use_container_width=True)
                    dataframe_download_button(
                        result,
                        label="Download AI result CSV",
                        file_name="ai_copilot_result.csv",
                    )
                elif isinstance(result, dict):
                    st.json(result)
                else:
                    st.write(result)

        except Exception as exc:
            st.error(f"AI copilot failed: {exc}")

    elif ask_button:
        st.warning("Please enter a question before clicking Ask Copilot.")

    st.divider()

    st.markdown("### Suggested Questions")
    st.markdown(
        """
        - Which warehouse has the highest shipping delay?
        - What is the average delay per warehouse?
        - Which product ships fastest?
        - Which orders were delayed more than 3 days?
        - Show the top 10 delayed orders.
        - What percentage of orders were delayed more than 2 days?
        - Give me an overall summary.
        """
    )
