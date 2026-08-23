import pandas as pd
import numpy as np


def load_sales_data(file_path: str) -> pd.DataFrame:
    """
    Load the sales dataset.
    """

    return pd.read_csv(file_path)


def clean_sales_data(data: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and preprocess the sales dataset.
    """

    # Create a copy of the original data
    df = data.copy()

    # --------------------------------------------------
    # Clean column names
    # --------------------------------------------------

    df.columns = (
        df.columns
        .str.strip()
        .str.replace(" ", "_", regex=False)
    )

    # --------------------------------------------------
    # Convert Sale_Date
    # --------------------------------------------------

    if "Sale_Date" in df.columns:

        df["Sale_Date"] = pd.to_datetime(
            df["Sale_Date"],
            errors="coerce"
        )

        # Remove invalid dates
        df = df.dropna(
            subset=["Sale_Date"]
        )

    # --------------------------------------------------
    # Convert numeric columns
    # --------------------------------------------------

    numeric_columns = [
        "Sales_Amount",
        "Quantity_Sold",
        "Unit_Cost",
        "Unit_Price",
        "Discount"
    ]

    for column in numeric_columns:

        if column in df.columns:

            # Remove commas and currency symbols if present
            df[column] = (
                df[column]
                .astype(str)
                .str.replace(",", "", regex=False)
                .str.replace("$", "", regex=False)
                .str.replace("₹", "", regex=False)
            )

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

            df[column] = df[column].fillna(0)

    # --------------------------------------------------
    # Remove duplicate rows
    # --------------------------------------------------

    df = df.drop_duplicates()

    # --------------------------------------------------
    # Fill missing categorical values
    # --------------------------------------------------

    categorical_columns = [
        "Product_ID",
        "Sales_Rep",
        "Region",
        "Product_Category",
        "Customer_Type",
        "Payment_Method",
        "Sales_Channel",
        "Region_and_Sales_Rep"
    ]

    for column in categorical_columns:

        if column in df.columns:

            df[column] = df[column].fillna(
                "Unknown"
            )

    # --------------------------------------------------
    # Create date features
    # --------------------------------------------------

    if "Sale_Date" in df.columns:

        df["Year"] = df["Sale_Date"].dt.year

        df["Month"] = df["Sale_Date"].dt.month

        df["Month_Name"] = (
            df["Sale_Date"]
            .dt.month_name()
        )

        df["Quarter"] = (
            "Q"
            + df["Sale_Date"]
            .dt.quarter
            .astype(str)
        )

        df["Day"] = df["Sale_Date"].dt.day

        df["Day_of_Week"] = (
            df["Sale_Date"]
            .dt.day_name()
        )

    # --------------------------------------------------
    # Add Profit column
    # --------------------------------------------------

    df = add_profit_column(df)

    # --------------------------------------------------
    # Sort data by date
    # --------------------------------------------------

    if "Sale_Date" in df.columns:

        df = df.sort_values(
            "Sale_Date"
        )

    # Reset index

    df = df.reset_index(
        drop=True
    )

    return df


def add_profit_column(data: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate Profit and Profit Margin.

    Profit = (Unit Price - Unit Cost) × Quantity Sold
    """

    df = data.copy()

    required_columns = [
        "Unit_Price",
        "Unit_Cost",
        "Quantity_Sold"
    ]

    if all(
        column in df.columns
        for column in required_columns
    ):

        df["Profit"] = (
            (
                df["Unit_Price"]
                - df["Unit_Cost"]
            )
            * df["Quantity_Sold"]
        )

    else:

        # Create the column even if data is missing
        df["Profit"] = 0.0

    # --------------------------------------------------
    # Profit Margin
    # --------------------------------------------------

    if (
        "Sales_Amount" in df.columns
        and "Profit" in df.columns
    ):

        df["Profit_Margin"] = np.where(
            df["Sales_Amount"] != 0,

            (
                df["Profit"]
                / df["Sales_Amount"]
            )
            * 100,

            0
        )

    else:

        df["Profit_Margin"] = 0.0

    return df


def create_daily_sales(data: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate transaction-level data
    into daily total sales.
    """

    df = data.copy()

    if "Sale_Date" not in df.columns:

        raise ValueError(
            "Sale_Date column is missing."
        )

    if "Sales_Amount" not in df.columns:

        raise ValueError(
            "Sales_Amount column is missing."
        )

    # Ensure datetime format
    df["Sale_Date"] = pd.to_datetime(
        df["Sale_Date"],
        errors="coerce"
    )

    # Remove invalid dates
    df = df.dropna(
        subset=["Sale_Date"]
    )

    # Convert sales to numeric
    df["Sales_Amount"] = pd.to_numeric(
        df["Sales_Amount"],
        errors="coerce"
    ).fillna(0)

    # Group sales by date
    daily_sales = (
        df.groupby("Sale_Date")["Sales_Amount"]
        .sum()
        .reset_index()
    )

    # Sort by date
    daily_sales = daily_sales.sort_values(
        "Sale_Date"
    )

    # Fill missing dates with zero sales
    daily_sales = daily_sales.set_index(
        "Sale_Date"
    )

    daily_sales = daily_sales.asfreq(
        "D",
        fill_value=0
    )

    daily_sales = daily_sales.reset_index()

    return daily_sales


def create_monthly_sales(data: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate transaction-level data
    into monthly total sales.
    """

    df = data.copy()

    if "Sale_Date" not in df.columns:

        raise ValueError(
            "Sale_Date column is missing."
        )

    if "Sales_Amount" not in df.columns:

        raise ValueError(
            "Sales_Amount column is missing."
        )

    # Convert date
    df["Sale_Date"] = pd.to_datetime(
        df["Sale_Date"],
        errors="coerce"
    )

    # Remove invalid dates
    df = df.dropna(
        subset=["Sale_Date"]
    )

    # Convert sales
    df["Sales_Amount"] = pd.to_numeric(
        df["Sales_Amount"],
        errors="coerce"
    ).fillna(0)

    # Create month column
    df["Month_Start"] = (
        df["Sale_Date"]
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    # Group sales by month
    monthly_sales = (
        df.groupby("Month_Start")["Sales_Amount"]
        .sum()
        .reset_index()
    )

    # Rename for consistency
    monthly_sales = monthly_sales.rename(
        columns={
            "Month_Start": "Sale_Date"
        }
    )

    monthly_sales = monthly_sales.sort_values(
        "Sale_Date"
    )

    monthly_sales = monthly_sales.reset_index(
        drop=True
    )

    return monthly_sales


def get_dataset_summary(
    data: pd.DataFrame
) -> dict:
    """
    Return a summary of the dataset.
    """

    df = data.copy()

    summary = {
        "Total Rows": len(df),
        "Total Columns": len(df.columns),
        "Missing Values": int(
            df.isnull().sum().sum()
        ),
        "Duplicate Rows": int(
            df.duplicated().sum()
        )
    }

    return summary