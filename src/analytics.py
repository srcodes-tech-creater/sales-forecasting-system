import pandas as pd


def calculate_kpis(data):
    """
    Calculate dashboard KPIs.
    """

    total_sales = data["Sales_Amount"].sum()
    total_quantity = data["Quantity_Sold"].sum()
    total_profit = data["Profit"].sum()
    total_orders = len(data)

    average_order_value = (
        total_sales / total_orders
        if total_orders > 0
        else 0
    )

    profit_margin = (
        (total_profit / total_sales) * 100
        if total_sales != 0
        else 0
    )

    return {
        "total_sales": total_sales,
        "total_quantity": total_quantity,
        "total_profit": total_profit,
        "total_orders": total_orders,
        "average_order_value": average_order_value,
        "profit_margin": profit_margin,
    }


def sales_by_category(data):
    """
    Sales performance by product category.
    """

    result = (
        data.groupby("Product_Category")
        .agg(
            Sales=("Sales_Amount", "sum"),
            Quantity=("Quantity_Sold", "sum"),
            Profit=("Profit", "sum"),
        )
        .reset_index()
        .sort_values("Sales", ascending=False)
    )

    return result


def sales_by_region(data):
    """
    Sales performance by region.
    """

    result = (
        data.groupby("Region")
        .agg(
            Sales=("Sales_Amount", "sum"),
            Quantity=("Quantity_Sold", "sum"),
            Profit=("Profit", "sum"),
        )
        .reset_index()
        .sort_values("Sales", ascending=False)
    )

    return result


def sales_by_product(data):
    """
    Sales performance by product.
    """

    result = (
        data.groupby("Product_ID")
        .agg(
            Sales=("Sales_Amount", "sum"),
            Quantity=("Quantity_Sold", "sum"),
            Profit=("Profit", "sum"),
        )
        .reset_index()
        .sort_values("Sales", ascending=False)
    )

    return result


def sales_by_sales_rep(data):
    """
    Sales performance by sales representative.
    """

    result = (
        data.groupby("Sales_Rep")
        .agg(
            Sales=("Sales_Amount", "sum"),
            Quantity=("Quantity_Sold", "sum"),
            Profit=("Profit", "sum"),
        )
        .reset_index()
        .sort_values("Sales", ascending=False)
    )

    return result


def sales_by_customer_type(data):
    """
    Sales by customer type.
    """

    result = (
        data.groupby("Customer_Type")
        .agg(
            Sales=("Sales_Amount", "sum"),
            Quantity=("Quantity_Sold", "sum"),
            Profit=("Profit", "sum"),
        )
        .reset_index()
        .sort_values("Sales", ascending=False)
    )

    return result


def sales_by_channel(data):
    """
    Sales by sales channel.
    """

    result = (
        data.groupby("Sales_Channel")
        .agg(
            Sales=("Sales_Amount", "sum"),
            Quantity=("Quantity_Sold", "sum"),
            Profit=("Profit", "sum"),
        )
        .reset_index()
        .sort_values("Sales", ascending=False)
    )

    return result


def monthly_growth(monthly_data):
    """
    Calculate month-over-month sales growth.
    """

    result = monthly_data.copy()

    result["Sales_Growth"] = (
        result["Sales_Amount"]
        .pct_change()
        .fillna(0)
        * 100
    )

    return result


def get_top_products(data, n=10):
    """
    Return top N products by sales.
    """

    return (
        data.groupby("Product_ID")["Sales_Amount"]
        .sum()
        .sort_values(ascending=False)
        .head(n)
        .reset_index()
    )


def get_top_sales_reps(data, n=10):
    """
    Return top N sales representatives.
    """

    return (
        data.groupby("Sales_Rep")["Sales_Amount"]
        .sum()
        .sort_values(ascending=False)
        .head(n)
        .reset_index()
    )