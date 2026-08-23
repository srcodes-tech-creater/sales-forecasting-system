import numpy as np
import pandas as pd

from statsmodels.tsa.holtwinters import ExponentialSmoothing


def prepare_forecasting_data(data: pd.DataFrame) -> pd.DataFrame:
    """
    Convert transaction-level sales data into a daily
    time-series dataset.
    """

    daily = (
        data.groupby("Sale_Date")["Sales_Amount"]
        .sum()
        .reset_index()
    )

    daily["Sale_Date"] = pd.to_datetime(
        daily["Sale_Date"],
        errors="coerce"
    )

    daily = daily.dropna(
        subset=["Sale_Date"]
    )

    daily = daily.sort_values(
        "Sale_Date"
    )

    daily = daily.set_index(
        "Sale_Date"
    )

    # Make the time series continuous by day
    daily = daily.asfreq("D")

    # Days without transactions are treated as zero sales
    daily["Sales_Amount"] = (
        daily["Sales_Amount"]
        .fillna(0)
    )

    return daily


def train_exponential_smoothing(
    data: pd.DataFrame,
    forecast_days: int = 30
):
    """
    Train an Exponential Smoothing model
    and forecast future sales.

    Parameters
    ----------
    data : pd.DataFrame
        Cleaned sales data.

    forecast_days : int
        Number of future days to forecast.

    Returns
    -------
    forecast_df : pd.DataFrame
        Future forecast values.

    fitted_model :
        Trained forecasting model.
    """

    if forecast_days <= 0:
        raise ValueError(
            "forecast_days must be greater than zero."
        )

    daily = prepare_forecasting_data(
        data
    )

    if len(daily) < 14:
        raise ValueError(
            "At least 14 days of sales history "
            "are required for forecasting."
        )

    sales_series = daily[
        "Sales_Amount"
    ].astype(float)

    # ---------------------------------------------------------
    # Choose model based on available history
    # ---------------------------------------------------------

    if len(sales_series) >= 28:

        model = ExponentialSmoothing(
            sales_series,
            trend="add",
            seasonal="add",
            seasonal_periods=7,
            initialization_method="estimated",
        )

    else:

        model = ExponentialSmoothing(
            sales_series,
            trend="add",
            initialization_method="estimated",
        )

    # ---------------------------------------------------------
    # Train model
    # ---------------------------------------------------------

    fitted_model = model.fit(
        optimized=True
    )

    # ---------------------------------------------------------
    # Generate forecast
    # ---------------------------------------------------------

    forecast = fitted_model.forecast(
        forecast_days
    )

    # Prevent negative sales predictions
    forecast = np.maximum(
        np.asarray(forecast),
        0
    )

    forecast_dates = pd.date_range(
        start=daily.index[-1] + pd.Timedelta(days=1),
        periods=forecast_days,
        freq="D",
    )

    forecast_df = pd.DataFrame(
        {
            "Sale_Date": forecast_dates,
            "Forecast": forecast,
        }
    )

    return forecast_df, fitted_model


def create_forecast_comparison(
    data: pd.DataFrame,
    forecast_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Combine historical sales and future forecast
    into one dataframe for visualization.
    """

    historical = (
        prepare_forecasting_data(data)
        .reset_index()
    )

    historical = historical.rename(
        columns={
            "Sales_Amount": "Actual"
        }
    )

    historical = historical[
        [
            "Sale_Date",
            "Actual"
        ]
    ]

    historical["Forecast"] = np.nan

    future = forecast_df.copy()

    future["Actual"] = np.nan

    future = future[
        [
            "Sale_Date",
            "Actual",
            "Forecast"
        ]
    ]

    comparison = pd.concat(
        [
            historical,
            future
        ],
        ignore_index=True
    )

    return comparison