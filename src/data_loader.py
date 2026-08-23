from pathlib import Path
import pandas as pd


# Required columns from the user's dataset
REQUIRED_COLUMNS = [
    "Product_ID",
    "Sale_Date",
    "Sales_Rep",
    "Region",
    "Sales_Amount",
    "Quantity_Sold",
    "Product_Category",
    "Unit_Cost",
    "Unit_Price",
    "Customer_Type",
    "Discount",
    "Payment_Method",
    "Sales_Channel",
    "Region_and_Sales_Rep",
]


def get_project_root():
    """
    Returns the root directory of the project.
    """
    return Path(__file__).resolve().parent.parent


def get_data_path():
    """
    Returns the expected sales dataset path.
    """
    return get_project_root() / "data" / "sales_data.csv"


def load_sales_data(file_path=None):
    """
    Load sales data from CSV.

    Parameters
    ----------
    file_path : str or Path, optional
        Path to the CSV file.

    Returns
    -------
    pandas.DataFrame
    """

    if file_path is None:
        file_path = get_data_path()

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Sales dataset was not found at:\n{file_path}\n\n"
            "Please place your CSV file inside the data folder "
            "and name it sales_data.csv."
        )

    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        raise ValueError(f"Unable to read the CSV file: {e}")

    # Remove accidental spaces from column names
    df.columns = df.columns.str.strip()

    # Validate columns
    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "The following required columns are missing:\n"
            + "\n".join(f"- {column}" for column in missing_columns)
        )

    return df


def get_dataset_summary(df):
    """
    Generate basic dataset summary information.
    """

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "date_min": df["Sale_Date"].min(),
        "date_max": df["Sale_Date"].max(),
    }