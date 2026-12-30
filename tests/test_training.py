import pandas as pd
import pytest

from late_delivery.ml.evaluate import evaluate
from late_delivery.ml.train import split_orders


def test_split_respects_label_availability_and_review_time():
    orders = pd.DataFrame({
        "order_purchase_timestamp": pd.to_datetime([
            "2018-01-01", "2018-01-02", "2018-03-01", "2018-05-01",
            "2018-05-24", "2018-05-25", "2018-06-30", "2018-07-01",
        ]),
        "order_delivered_customer_date": pd.to_datetime([
            "2018-01-05", "2018-02-01", "2018-05-24", "2018-05-05",
            "2018-05-24", None, "2018-07-12", "2018-07-04",
        ]),
        "late": [0, 1, 1, 0, 0, None, 0, 0],
    })
    train, validation = split_orders(orders)
    assert train.index.tolist() == [0, 1]
    assert validation.index.tolist() == [5, 6]


def test_ranking_keeps_unknowns_and_resets_capacity_each_day():
    orders = pd.DataFrame({
        "order_id": range(22),
        "order_purchase_timestamp": pd.to_datetime(["2018-06-01"] * 21 + ["2018-06-02"]),
        "late": pd.array([None] + [0] * 19 + [1, 1], dtype="Int8"),
    })
    metrics, daily = evaluate(orders, [0.5] * 22)
    assert daily["reviewed"].tolist() == [20, 1]
    assert daily["caught"].tolist() == [0, 1]
    assert metrics["unknown_reviewed"] == 1
    assert metrics["precision_at_20"] == pytest.approx(1 / 21)
    assert metrics["recall_at_20"] == 0.5
