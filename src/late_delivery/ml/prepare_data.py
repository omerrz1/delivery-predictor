"""Build the order-level Olist dataset for training and historical replay."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


DATA_DIR = Path(__file__).resolve().parents[3] / "data"
TIMESTAMPS = [
    "order_purchase_timestamp",
    "order_estimated_delivery_date",
    "order_delivered_customer_date",
]


def load_data(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    orders = pd.read_csv(
        raw_dir / "olist_orders_dataset.csv",
        usecols=["order_id", "order_status", *TIMESTAMPS],
        dtype={"order_id": "string", "order_status": "string"},
    )
    items = pd.read_csv(
        raw_dir / "olist_order_items_dataset.csv",
        usecols=["order_id", "order_item_id", "price", "freight_value"],
        dtype={
            "order_id": "string",
            "order_item_id": "Int64",
            "price": "float64",
            "freight_value": "float64",
        },
    )
    for column in TIMESTAMPS:
        orders[column] = pd.to_datetime(orders[column], format="%Y-%m-%d %H:%M:%S")
    return orders, items


def validate_data(orders: pd.DataFrame, items: pd.DataFrame) -> None:
    if orders.empty or items.empty:
        raise ValueError("Both orders and order items must contain records.")
    if orders["order_id"].isna().any() or orders["order_id"].duplicated().any():
        raise ValueError("Orders must have unique, non-null order IDs.")

    item_key = ["order_id", "order_item_id"]
    if items[item_key].isna().any().any() or items.duplicated(item_key).any():
        raise ValueError("Each item must have a unique order ID and item number pair.")
    if not items["order_id"].isin(orders["order_id"]).all():
        raise ValueError("Some order items reference unknown orders.")

    amounts = items[["price", "freight_value"]]
    valid_amounts = (amounts >= 0) & (amounts < float("inf"))
    if not valid_amounts.all(axis=None):
        raise ValueError("Prices and freight must be present, finite and non-negative.")


def aggregate_order_items(items: pd.DataFrame) -> pd.DataFrame:
    return items.groupby("order_id", as_index=False).agg(
        basket_value=("price", "sum"),
        freight=("freight_value", "sum"),
        item_count=("order_item_id", "size"),
    )


def prepare_orders(orders: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    validate_data(orders, items)
    baskets = aggregate_order_items(items)
    result = orders.merge(baskets, on="order_id", how="left", validate="one_to_one")
    result["item_count"] = result["item_count"].astype("Int64")

    # The delivery promise covers the entire calendar day.
    purchase = result["order_purchase_timestamp"].dt.normalize()
    promised = result["order_estimated_delivery_date"].dt.normalize()
    delivered = result["order_delivered_customer_date"].dt.normalize()
    known = (
        (result["order_status"] == "delivered")
        & (promised >= purchase)
        & (delivered >= purchase)
    )
    result["late"] = (delivered > promised).astype("Int8").where(known)

    if result.loc[known, "item_count"].isna().any():
        raise ValueError("Some labeled orders have no matching items.")
    return result


def main() -> None:
    orders, items = load_data(DATA_DIR / "raw")
    prepared = prepare_orders(orders, items)
    output = DATA_DIR / "processed" / "orders.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)

    # Publish only after the complete file has been written.
    with TemporaryDirectory(dir=output.parent) as staging:
        temporary = Path(staging) / output.name
        prepared.to_parquet(temporary, engine="pyarrow", index=False)
        temporary.replace(output)

    labeled = prepared["late"].count()
    print(f"Saved {len(prepared):,} orders to {output}")
    print(f"Labeled: {labeled:,} | Unknown: {len(prepared) - labeled:,}")


if __name__ == "__main__":
    main()
