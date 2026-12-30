"""Replay the daily review queue using checkout risk scores."""

import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score


CAPACITY = 20


def evaluate(orders: pd.DataFrame, scores) -> tuple[dict, pd.DataFrame]:
    queue = orders[["order_id", "late"]].copy()
    queue["review_day"] = orders["order_purchase_timestamp"].dt.normalize() + pd.Timedelta(days=1)
    queue["risk"] = scores
    queue = queue.sort_values(["review_day", "risk", "order_id"], ascending=[True, False, True])

    # Unknown outcomes still consume review slots. Only inspect labels after ranking.
    selected = queue.groupby("review_day").head(CAPACITY)
    daily = selected.groupby("review_day").agg(
        reviewed=("order_id", "size"),
        known=("late", "count"),
        caught=("late", "sum"),
    )
    daily["available_late"] = queue.groupby("review_day")["late"].sum()
    daily["unknown"] = daily["reviewed"] - daily["known"]

    observed = queue.dropna(subset=["late"])
    target = observed["late"].astype(int)
    if target.nunique() != 2:
        raise ValueError("Validation requires both on-time and late deliveries.")
    caught = int(daily["caught"].sum())
    precision, recall, _ = precision_recall_curve(target, observed["risk"])
    metrics = {
        "late_caught": caught,
        "daily_late_caught": float(daily["caught"].mean()),
        "precision_at_20": caught / int(daily["reviewed"].sum()),
        "recall_at_20": caught / int(target.sum()),
        "unknown_reviewed": int(daily["unknown"].sum()),
        "pr_auc": auc(recall, precision),
        "roc_auc": roc_auc_score(target, observed["risk"]),
    }
    return metrics, daily
