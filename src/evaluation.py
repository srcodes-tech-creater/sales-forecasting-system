import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
)




def calculate_mape(actual, predicted) -> float:
    """
    Calculate Mean Absolute Percentage Error.

    Zero actual values are ignored because
    percentage error cannot be calculated for zero.
    """

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mask = actual != 0

    if not np.any(mask):
        return np.nan

    mape = (
        np.mean(
            np.abs(
                (actual[mask] - predicted[mask])
                / actual[mask]
            )
        )
        * 100
    )

    return float(mape)


def calculate_metrics(actual, predicted) -> dict:
    """
    Calculate MAE, RMSE and MAPE.
    """

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )

    mape = calculate_mape(
        actual,
        predicted
    )

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "MAPE": mape,
    }


def prepare_daily_series(data: pd.DataFrame) -> pd.Series:
    """
    Convert transaction-level sales data
    into a continuous daily sales time series.
    """

    daily = (
        data.groupby("Sale_Date")["Sales_Amount"]
        .sum()
        .sort_index()
    )

    daily.index = pd.to_datetime(
        daily.index,
        errors="coerce"
    )

    daily = daily.dropna()

    daily = daily.asfreq("D")

    daily = daily.fillna(0)

    return daily


def evaluate_forecast_model(
    data: pd.DataFrame,
    train_ratio: float = 0.8
):
    """
    Evaluate the Exponential Smoothing forecasting model.

    Uses a chronological train/test split.
    Time-series data must NOT be randomly shuffled.
    """

    if not 0 < train_ratio < 1:
        raise ValueError(
            "train_ratio must be between 0 and 1."
        )

    daily = prepare_daily_series(data)

    # Need enough data for meaningful evaluation
    if len(daily) < 30:
        return None

    # ---------------------------------------------------------
    # Chronological train/test split
    # ---------------------------------------------------------

    split_index = int(
        len(daily) * train_ratio
    )

    train = daily.iloc[:split_index]

    test = daily.iloc[split_index:]

    if len(train) < 14:
        return None

    if len(test) == 0:
        return None

    # ---------------------------------------------------------
    # Create forecasting model
    # ---------------------------------------------------------

    if len(train) >= 28:

        model = ExponentialSmoothing(
            train,
            trend="add",
            seasonal="add",
            seasonal_periods=7,
            initialization_method="estimated",
        )

    else:

        model = ExponentialSmoothing(
            train,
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
    # Forecast test period
    # ---------------------------------------------------------

    predictions = fitted_model.forecast(
        len(test)
    )

    # Prevent negative predictions
    predictions = np.maximum(
        np.asarray(predictions),
        0
    )

    # ---------------------------------------------------------
    # Calculate evaluation metrics
    # ---------------------------------------------------------

    metrics = calculate_metrics(
        test.values,
        predictions
    )

    return metrics