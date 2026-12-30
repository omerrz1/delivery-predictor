"""Train and compare delivery risk models on a chronological validation cohort."""

import argparse
import hashlib
import json
import subprocess
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .evaluate import CAPACITY, evaluate
from .features import BASKET_COLUMNS, CALENDAR_FEATURES, NUMERIC_FEATURES, feature_pipeline
from .prepare_data import DATA_DIR


ROOT = DATA_DIR.parent
DATASET = DATA_DIR / "processed" / "orders.parquet"
VALIDATION_START = pd.Timestamp("2018-05-24")
TEST_START = pd.Timestamp("2018-07-01")
MATURITY_DAYS = 42
CHECKOUT = [*BASKET_COLUMNS, "order_purchase_timestamp", "order_estimated_delivery_date"]


def split_orders(orders: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    purchase = orders["order_purchase_timestamp"]
    delivered = orders["order_delivered_customer_date"]
    # Allow slower deliveries to resolve before observing training labels.
    train_end = VALIDATION_START - pd.Timedelta(days=MATURITY_DAYS)
    train = orders.loc[
        (purchase < train_end) & (delivered < VALIDATION_START) & orders["late"].notna()
    ]

    review_day = purchase.dt.normalize() + pd.Timedelta(days=1)
    eligible = delivered.isna() | (delivered >= review_day)
    validation = orders.loc[
        (purchase >= VALIDATION_START) & (purchase < TEST_START) & eligible
    ]
    if train["late"].nunique() != 2 or validation.empty:
        raise ValueError("Check split dates and training label coverage.")
    return train, validation


def train_model(name, classifier, train, validation, output):
    pipeline = Pipeline([
        ("features", feature_pipeline(name)),
        ("classifier", classifier),
    ])
    started = perf_counter()
    pipeline.fit(train[CHECKOUT], train["late"].astype(int))
    duration = perf_counter() - started

    complete = validation[CHECKOUT].notna().all(axis=1)
    candidates = validation.loc[complete]
    scores = pipeline.predict_proba(candidates[CHECKOUT])[:, 1]
    metrics, daily = evaluate(candidates, scores)
    metrics["unscored_orders"] = int((~complete).sum())
    metrics["fit_seconds"] = duration

    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output / "pipeline.joblib")
    daily.to_csv(output / "daily.csv")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def run_experiment(models, tracking=True):
    orders = pd.read_parquet(DATASET)
    train, validation = split_orders(orders)
    print(f"Training: {len(train):,} orders | Validation: {len(validation):,} eligible orders")
    if tracking:
        import mlflow

        mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
        mlflow.set_experiment("delivery-risk")

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    settings = {
        "dataset_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(),
        "git_commit": commit or "unavailable",
        "validation_start": VALIDATION_START.date().isoformat(),
        "test_start": TEST_START.date().isoformat(),
        "maturity_days": MATURITY_DAYS,
        "capacity": CAPACITY,
        "features": NUMERIC_FEATURES + CALENDAR_FEATURES,
        "training_rows": len(train),
        "validation_rows": len(validation),
    }
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    for name, classifier in models.items():
        packages = ["scikit-learn", "numpy", "pandas", "joblib", "pyarrow"]
        if name == "xgboost":
            packages.append("xgboost")
        if tracking:
            packages.append("mlflow")
        params = {**settings, **{pkg: version(pkg) for pkg in packages}}
        params.update({key: str(value) for key, value in classifier.get_params().items()})
        with TemporaryDirectory(dir=artifacts) as temporary:
            output = Path(temporary) / name
            metrics = train_model(name, classifier, train, validation, output)
            (output / "params.json").write_text(json.dumps(params, indent=2) + "\n")
            if tracking:
                with mlflow.start_run(run_name=name):
                    mlflow.log_params(params)
                    mlflow.log_metrics(metrics)
                    mlflow.log_artifacts(str(output))
            destination = artifacts / name
            destination.mkdir(exist_ok=True)
            for file in output.iterdir():
                file.replace(destination / file.name)
        print(name, metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-baseline", action="store_true",
                        help="Run logistic regression with local artifacts only.")
    args = parser.parse_args()
    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
    }
    if not args.local_baseline:
        from xgboost import XGBClassifier

        models["xgboost"] = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            random_state=42,
            n_jobs=2,
            eval_metric="logloss",
        )
    run_experiment(models, tracking=not args.local_baseline)


if __name__ == "__main__":
    main()
