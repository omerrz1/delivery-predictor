# Delivery Predictor

**Late delivery prediction for retail operations**

A retailer can investigate 20 orders each morning. Which ones should the team check first?

Delivery Predictor will score orders at checkout and rank them by the risk of missing their promised delivery date. The project will test whether XGBoost can catch more late deliveries than logistic regression with the same 20 daily review slots.

> **Status** · Project scaffold. The first milestone is to explore the Olist data and confirm which fields are available at checkout.

## How we'll measure success

An order counts as late when its actual delivery **date** falls after its promised date. A delivery at 6 pm on the promised day counts as on time.

We'll train on earlier orders and replay a later week, one morning at a time. Both models will rank the same eligible orders each day. We'll take each model's top 20, then use the recorded delivery outcomes to count how many flagged orders arrived late.

| Measure | Question |
| --- | --- |
| Late deliveries caught per day | How many of today's review slots went to orders that arrived late? |
| Precision@20 | What fraction of the selected orders arrived late? |
| Weekly gain | How many additional late deliveries did XGBoost identify over the week? |

The proposed daily shortlist covers orders placed since the previous morning's cutoff that are still awaiting delivery. If fewer than 20 qualify, we'll review all of them. Orders with unknown outcomes will be reported separately.

## From checkout to morning review

```mermaid
flowchart LR
    A[Checkout] --> B[Risk API]
    B -->|Success| C[(Scores and model versions)]
    B -->|Timeout or error| D[Pending jobs]
    D -->|Worker retries| B
    C --> E[Morning top 20]
```

Checkout can finish even if scoring times out. A worker will retry pending requests from PostgreSQL. Each order will appear at most once in the morning shortlist.

## Data and experiments

The [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) provides the order history for training and replay.

1. Explore the orders and order items tables. Check missing dates, order statuses, and how often deliveries arrive late.
2. Sum freight costs and count items per order before joining on `order_id`. Verify that each order appears once.
3. Build features from checkout information only. Reserve actual delivery dates for labeling and evaluation.
4. Log both models in MLflow with the data version, time splits, settings, and daily results so another engineer can repeat the comparison.

## Repository map

| Path | Purpose |
| --- | --- |
| `notebooks/` | Exploratory analysis and data quality findings |
| `data/raw/`, `data/processed/` | Original CSVs and prepared order-level data |
| `src/late_delivery/ml/` | Data preparation, features, training, evaluation, and prediction |
| `src/late_delivery/app/` | FastAPI, PostgreSQL, scoring retries, and the review dashboard |
| `demo/` | Mock checkout and historical replay |
| `tests/`, `.github/workflows/` | Automated checks and release workflows |
| `deploy/`, `docs/` | AWS ECS configuration, project brief, and rollback instructions |

## Final demo

Replay a week of orders and compare the two shortlists day by day. Use the MLflow runs to explain which model to ship. Then simulate a scoring timeout, verify that the worker recovers the order, and roll back a model release on AWS ECS.
