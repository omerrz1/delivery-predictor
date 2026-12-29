import numpy as np
import pandas as pd
import pytest

from late_delivery.ml.features import build_features, feature_pipeline


@pytest.fixture
def checkout():
    return pd.DataFrame({
        "basket_value": [100.0, 50.0],
        "freight": [0.0, 12.0],
        "item_count": [2, 1],
        "order_purchase_timestamp": ["2024-12-31 23:55:00", "2025-01-01 08:00:00"],
        "order_estimated_delivery_date": ["2025-01-01", "2025-01-01"],
    }, index=[12, 34])


def test_calendar_days_and_checkout_only_inputs(checkout):
    historical = checkout.assign(late=[1, 0], order_status="delivered")
    features = build_features(historical)
    pd.testing.assert_frame_equal(features, build_features(checkout))
    assert features.index.equals(checkout.index)
    assert features.loc[12].to_dict() == {
        "basket_value": 100,
        "freight": 0,
        "item_count": 2,
        "promise_days": 1,
        "purchase_month": 12,
        "purchase_day_of_week": 1,
        "purchase_hour": 23,
    }
    assert features.loc[34, "promise_days"] == 0


@pytest.mark.parametrize("model", ["logistic_regression", "xgboost"])
def test_single_order_matches_batch_with_unseen_calendar_values(checkout, model):
    pipeline = feature_pipeline(model)
    pipeline.fit(checkout.iloc[:1])
    batch = pipeline.transform(checkout)
    single = pipeline.transform(checkout.iloc[1:])
    np.testing.assert_allclose(np.asarray(batch)[1:], np.asarray(single))


@pytest.mark.parametrize("column,value", [
    ("item_count", 1.5),
    ("freight", None),
    ("basket_value", -1),
    ("order_estimated_delivery_date", "2024-12-30"),
])
def test_invalid_checkout_is_rejected(checkout, column, value):
    with pytest.raises(ValueError):
        build_features(checkout.assign(**{column: value}))
