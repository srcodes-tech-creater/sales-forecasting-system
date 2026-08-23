import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ---------------------------------------------------------
# Add project root to Python path
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))


# ---------------------------------------------------------
# Import project modules
# ---------------------------------------------------------

from src.data_loader import load_sales_data
from src.preprocessing import (
    clean_sales_data,
    create_daily_sales,
    create_monthly_sales,
)
from src.analytics import (
    calculate_kpis,
    sales_by_category,
    sales_by_region,
    sales_by_product,
    sales_by_sales_rep,
    sales_by_customer_type,
    sales_by_channel,
)
from src.forecasting import (
    train_exponential_smoothing,
    create_forecast_comparison,
)
from src.evaluation import (
    evaluate_forecast_model,
)


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------

st.markdown(
    """
    <style>

    .main-title {
        font-size: 38px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 17px;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 25px;
        font-weight: 650;
        margin-top: 30px;
        margin-bottom: 15px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Title
# ---------------------------------------------------------

st.markdown(
    '<div class="main-title">📊 Sales Forecasting Dashboard</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    "Analyze historical sales, discover business trends, "
    "and forecast future sales using data science."
    "</div>",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Load dataset
# ---------------------------------------------------------

try:

    raw_data = load_sales_data()

except Exception as error:

    st.error(str(error))

    st.stop()


# ---------------------------------------------------------
# Clean data
# ---------------------------------------------------------

try:

    data = clean_sales_data(raw_data)

except Exception as error:

    st.error(
        f"Error while processing the dataset: {error}"
    )

    st.stop()


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

st.sidebar.title("⚙️ Dashboard Controls")

st.sidebar.markdown(
    "### Filters"
)

# Date range
minimum_date = data["Sale_Date"].min().date()
maximum_date = data["Sale_Date"].max().date()

selected_dates = st.sidebar.date_input(
    "Sale Date Range",
    value=(minimum_date, maximum_date),
    min_value=minimum_date,
    max_value=maximum_date,
)

# Product category
categories = sorted(
    data["Product_Category"]
    .dropna()
    .unique()
)

selected_categories = st.sidebar.multiselect(
    "Product Category",
    options=categories,
    default=categories,
)

# Region
regions = sorted(
    data["Region"]
    .dropna()
    .unique()
)

selected_regions = st.sidebar.multiselect(
    "Region",
    options=regions,
    default=regions,
)

# Sales channel
channels = sorted(
    data["Sales_Channel"]
    .dropna()
    .unique()
)

selected_channels = st.sidebar.multiselect(
    "Sales Channel",
    options=channels,
    default=channels,
)


# ---------------------------------------------------------
# Apply filters
# ---------------------------------------------------------

filtered_data = data.copy()

if len(selected_dates) == 2:

    start_date = pd.to_datetime(
        selected_dates[0]
    )

    end_date = pd.to_datetime(
        selected_dates[1]
    )

    filtered_data = filtered_data[
        (
            filtered_data["Sale_Date"]
            >= start_date
        )
        &
        (
            filtered_data["Sale_Date"]
            <= end_date
        )
    ]


if selected_categories:

    filtered_data = filtered_data[
        filtered_data["Product_Category"]
        .isin(selected_categories)
    ]


if selected_regions:

    filtered_data = filtered_data[
        filtered_data["Region"]
        .isin(selected_regions)
    ]


if selected_channels:

    filtered_data = filtered_data[
        filtered_data["Sales_Channel"]
        .isin(selected_channels)
    ]


# ---------------------------------------------------------
# Check filtered data
# ---------------------------------------------------------

if filtered_data.empty:

    st.warning(
        "No records match the selected filters."
    )

    st.stop()


# ---------------------------------------------------------
# Calculate KPIs
# ---------------------------------------------------------

kpis = calculate_kpis(
    filtered_data
)


# ---------------------------------------------------------
# KPI cards
# ---------------------------------------------------------

st.markdown(
    '<div class="section-title">📌 Business Overview</div>',
    unsafe_allow_html=True,
)

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Total Sales",
        f"₹{kpis['total_sales']:,.2f}",
    )

with col2:

    st.metric(
        "Units Sold",
        f"{kpis['total_quantity']:,.0f}",
    )

with col3:

    st.metric(
        "Total Profit",
        f"₹{kpis['total_profit']:,.2f}",
    )

with col4:

    st.metric(
        "Profit Margin",
        f"{kpis['profit_margin']:.2f}%",
    )


col5, col6 = st.columns(2)

with col5:

    st.metric(
        "Total Orders",
        f"{kpis['total_orders']:,}",
    )

with col6:

    st.metric(
        "Average Order Value",
        f"₹{kpis['average_order_value']:,.2f}",
    )


# ---------------------------------------------------------
# Sales Trend
# ---------------------------------------------------------

st.markdown(
    '<div class="section-title">📈 Sales Trend</div>',
    unsafe_allow_html=True,
)

daily_sales = create_daily_sales(
    filtered_data
)

fig_daily = px.line(
    daily_sales,
    x="Sale_Date",
    y="Sales_Amount",
    title="Daily Sales",
    markers=True,
)

fig_daily.update_layout(
    xaxis_title="Date",
    yaxis_title="Sales Amount",
    hovermode="x unified",
)

st.plotly_chart(
    fig_daily,
    use_container_width=True,
)


# ---------------------------------------------------------
# Monthly sales
# ---------------------------------------------------------

monthly_sales = create_monthly_sales(
    filtered_data
)

fig_monthly = px.bar(
    monthly_sales,
    x="Sale_Date",
    y="Sales_Amount",
    title="Monthly Sales",
)

fig_monthly.update_layout(
    xaxis_title="Month",
    yaxis_title="Sales Amount",
)

st.plotly_chart(
    fig_monthly,
    use_container_width=True,
)


# ---------------------------------------------------------
# Category + Region
# ---------------------------------------------------------

st.markdown(
    '<div class="section-title">🏷️ Category & Region Analysis</div>',
    unsafe_allow_html=True,
)

col1, col2 = st.columns(2)

category_data = sales_by_category(
    filtered_data
)

region_data = sales_by_region(
    filtered_data
)


with col1:

    fig_category = px.bar(
        category_data,
        x="Sales",
        y="Product_Category",
        orientation="h",
        title="Sales by Product Category",
    )

    fig_category.update_layout(
        yaxis={
            "categoryorder": "total ascending"
        }
    )

    st.plotly_chart(
        fig_category,
        use_container_width=True,
    )


with col2:

    fig_region = px.bar(
        region_data,
        x="Region",
        y="Sales",
        title="Sales by Region",
    )

    st.plotly_chart(
        fig_region,
        use_container_width=True,
    )


# ---------------------------------------------------------
# Product Performance
# ---------------------------------------------------------

st.markdown(
    '<div class="section-title">🏆 Product Performance</div>',
    unsafe_allow_html=True,
)

product_data = sales_by_product(
    filtered_data
)

top_products = product_data.head(
    10
)

fig_products = px.bar(
    top_products,
    x="Sales",
    y="Product_ID",
    orientation="h",
    title="Top 10 Products by Sales",
)

fig_products.update_layout(
    yaxis={
        "categoryorder": "total ascending"
    }
)

st.plotly_chart(
    fig_products,
    use_container_width=True,
)


# ---------------------------------------------------------
# Sales Rep Performance
# ---------------------------------------------------------

st.markdown(
    '<div class="section-title">👤 Sales Representative Performance</div>',
    unsafe_allow_html=True,
)

rep_data = sales_by_sales_rep(
    filtered_data
)

top_reps = rep_data.head(
    10
)

fig_reps = px.bar(
    top_reps,
    x="Sales",
    y="Sales_Rep",
    orientation="h",
    title="Top Sales Representatives",
)

fig_reps.update_layout(
    yaxis={
        "categoryorder": "total ascending"
    }
)

st.plotly_chart(
    fig_reps,
    use_container_width=True,
)


# ---------------------------------------------------------
# Customer Type + Channel
# ---------------------------------------------------------

col1, col2 = st.columns(2)

customer_data = sales_by_customer_type(
    filtered_data
)

channel_data = sales_by_channel(
    filtered_data
)

with col1:

    fig_customer = px.pie(
        customer_data,
        names="Customer_Type",
        values="Sales",
        title="Sales by Customer Type",
    )

    st.plotly_chart(
        fig_customer,
        use_container_width=True,
    )


with col2:

    fig_channel = px.pie(
        channel_data,
        names="Sales_Channel",
        values="Sales",
        title="Sales by Sales Channel",
    )

    st.plotly_chart(
        fig_channel,
        use_container_width=True,
    )


# ---------------------------------------------------------
# Forecasting
# ---------------------------------------------------------

st.markdown(
    '<div class="section-title">🔮 Sales Forecast</div>',
    unsafe_allow_html=True,
)

forecast_days = st.selectbox(
    "Select Forecast Period",
    options=[7, 14, 30, 60, 90],
    index=2,
    format_func=lambda x: f"Next {x} Days",
)


if st.button(
    "🚀 Generate Forecast",
    use_container_width=True,
):

    with st.spinner(
        "Training forecasting model..."
    ):

        try:

            forecast_df, model = (
                train_exponential_smoothing(
                    filtered_data,
                    forecast_days=forecast_days,
                )
            )

            st.success(
                "Forecast generated successfully."
            )

            # -------------------------------------------------
            # Forecast metrics
            # -------------------------------------------------

            total_forecast = (
                forecast_df["Forecast"].sum()
            )

            average_forecast = (
                forecast_df["Forecast"].mean()
            )

            c1, c2 = st.columns(2)

            with c1:

                st.metric(
                    f"Forecasted Sales - {forecast_days} Days",
                    f"₹{total_forecast:,.2f}",
                )

            with c2:

                st.metric(
                    "Average Daily Forecast",
                    f"₹{average_forecast:,.2f}",
                )

            # -------------------------------------------------
            # Historical + forecast graph
            # -------------------------------------------------

            comparison = (
                create_forecast_comparison(
                    filtered_data,
                    forecast_df,
                )
            )

            fig_forecast = go.Figure()

            historical = comparison[
                comparison["Actual"].notna()
            ]

            future = comparison[
                comparison["Forecast"].notna()
            ]

            fig_forecast.add_trace(
                go.Scatter(
                    x=historical["Sale_Date"],
                    y=historical["Actual"],
                    mode="lines",
                    name="Historical Sales",
                )
            )

            fig_forecast.add_trace(
                go.Scatter(
                    x=future["Sale_Date"],
                    y=future["Forecast"],
                    mode="lines+markers",
                    name="Forecast",
                    line=dict(
                        dash="dash"
                    ),
                )
            )

            fig_forecast.update_layout(
                title="Historical Sales vs Forecast",
                xaxis_title="Date",
                yaxis_title="Sales Amount",
                hovermode="x unified",
            )

            st.plotly_chart(
                fig_forecast,
                use_container_width=True,
            )

            # -------------------------------------------------
            # Forecast table
            # -------------------------------------------------

            st.subheader(
                "Forecast Details"
            )

            display_forecast = forecast_df.copy()

            display_forecast[
                "Forecast"
            ] = display_forecast[
                "Forecast"
            ].round(2)

            st.dataframe(
                display_forecast,
                use_container_width=True,
            )

        except Exception as error:

            st.error(
                f"Forecasting error: {error}"
            )


# ---------------------------------------------------------
# Model Evaluation
# ---------------------------------------------------------

st.markdown(
    '<div class="section-title">🤖 Model Performance</div>',
    unsafe_allow_html=True,
)

if st.button(
    "📊 Evaluate Forecasting Model",
    use_container_width=True,
):

    with st.spinner(
        "Evaluating model..."
    ):

        try:

            metrics = evaluate_forecast_model(
                filtered_data
            )

            if metrics is None:

                st.warning(
                    "At least 30 days of sales data "
                    "are required for model evaluation."
                )

            else:

                col1, col2, col3 = st.columns(3)

                with col1:

                    st.metric(
                        "MAE",
                        f"{metrics['MAE']:,.2f}",
                    )

                with col2:

                    st.metric(
                        "RMSE",
                        f"{metrics['RMSE']:,.2f}",
                    )

                with col3:

                    if pd.isna(
                        metrics["MAPE"]
                    ):

                        mape_text = "N/A"

                    else:

                        mape_text = (
                            f"{metrics['MAPE']:.2f}%"
                        )

                    st.metric(
                        "MAPE",
                        mape_text,
                    )

        except Exception as error:

            st.error(
                f"Model evaluation failed: {error}"
            )


# ---------------------------------------------------------
# Raw Data
# ---------------------------------------------------------

with st.expander(
    "🔍 View Processed Sales Data"
):

    st.dataframe(
        filtered_data,
        use_container_width=True,
    )


# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------

st.markdown(
    "---"
)

st.caption(
    "Sales Forecasting Dashboard | "
    "Built with Python, Pandas, Plotly, "
    "Statsmodels and Streamlit"
)