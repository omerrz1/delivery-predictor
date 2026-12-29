"""Checkout features shared by training, historical replay and online scoring."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


BASKET_COLUMNS = ["basket_value", "freight", "item_count"]
NUMERIC_FEATURES = [*BASKET_COLUMNS, "promise_days"]
CALENDAR_FEATURES = ["purchase_month", "purchase_day_of_week", "purchase_hour"]


def build_features(orders: pd.DataFrame) -> pd.DataFrame:
    """Return one feature row per complete checkout, using local calendar dates."""
    purchase = pd.to_datetime(orders["order_purchase_timestamp"])
    promised = pd.to_datetime(orders["order_estimated_delivery_date"])
    if purchase.isna().any() or promised.isna().any():
        raise ValueError("Purchase and promised delivery dates are required.")

    # Count calendar boundaries even when the purchase is just before midnight.
    purchase_day = purchase.dt.tz_localize(None).dt.normalize()
    promise_day = promised.dt.tz_localize(None).dt.normalize()
    promise_days = (promise_day - purchase_day).dt.days
    if (promise_days < 0).any():
        raise ValueError("Promised delivery cannot precede the purchase date.")

    features = orders[BASKET_COLUMNS].astype("float64")
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Basket value, freight and item count must be present and finite.")
    if (features[["basket_value", "freight"]] < 0).any(axis=None):
        raise ValueError("Basket value and freight must be non-negative.")
    count = features["item_count"]
    if ((count < 1) | (count % 1 != 0)).any():
        raise ValueError("Item count must be a positive integer.")

    features["item_count"] = count.astype("int64")
    features["promise_days"] = promise_days
    features["purchase_month"] = purchase.dt.month
    features["purchase_day_of_week"] = purchase.dt.day_of_week
    features["purchase_hour"] = purchase.dt.hour
    return features


def feature_pipeline(model: str) -> Pipeline:
    """Build an unfitted transformer to include in the model's training pipeline."""
    steps = [("checkout", FunctionTransformer(build_features))]
    if model == "logistic_regression":
        preprocessing = ColumnTransformer([
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("calendar", OneHotEncoder(handle_unknown="ignore"), CALENDAR_FEATURES),
        ])
        steps.append(("preprocessing", preprocessing))
    elif model != "xgboost":
        raise ValueError(f"Unsupported model: {model}")
    return Pipeline(steps)
