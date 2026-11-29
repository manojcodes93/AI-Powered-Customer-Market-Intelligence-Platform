from collections.abc import Sequence
from datetime import timedelta

import pandas as pd

from src.domains.ecommerce.adapter import (
    OBSERVATION_DAYS,
    PREDICTION_DAYS,
)
from src.domains.ecommerce.cleaning import (
    VALID_PURCHASE_COLUMN,
    add_valid_purchase_flag,
)
from src.features.builders import (
    aggregate_by,
    calendar_features,
    ensure_datetime_columns,
    filter_time_window,
    group_recency_days,
    lag_features,
)

SEGMENTATION_FEATURE_COLUMNS = (
    "recency_days",
    "frequency_orders",
    "monetary_value",
    "average_order_value",
)
CHURN_FEATURE_COLUMNS = SEGMENTATION_FEATURE_COLUMNS + ("tenure_days",)


def _valid_orders(orders: pd.DataFrame) -> pd.DataFrame:
    if VALID_PURCHASE_COLUMN not in orders.columns:
        orders = add_valid_purchase_flag(orders)
    return orders.loc[orders[VALID_PURCHASE_COLUMN].astype(bool)].copy()


def _with_prices(
    orders: pd.DataFrame,
    items: pd.DataFrame | None,
    *,
    order_key: str,
    price_column: str,
) -> pd.DataFrame:
    if price_column in orders.columns:
        return orders
    if items is None or "order_id" not in items.columns or price_column not in items.columns:
        raise ValueError(f"Missing price source column: {price_column}")

    prices = items[["order_id", price_column]]
    return orders.merge(prices, left_on=order_key, right_on="order_id", how="inner")


def build_segmentation_features(
    orders: pd.DataFrame,
    items: pd.DataFrame | None = None,
    *,
    customer_key: str = "customer_unique_id",
    order_key: str = "order_id",
    timestamp_column: str = "order_purchase_timestamp",
    price_column: str = "price",
    cutoff: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build leakage-safe RFM features from valid orders."""
    frame = ensure_datetime_columns(_valid_orders(orders), (timestamp_column,))
    if customer_key not in frame.columns:
        raise ValueError(f"Missing customer key: {customer_key}")
    if order_key not in frame.columns:
        raise ValueError(f"Missing order key: {order_key}")

    frame = _with_prices(frame, items, order_key=order_key, price_column=price_column)
    if cutoff is None:
        cutoff = pd.Timestamp(frame[timestamp_column].max())
    if pd.isna(cutoff):
        return pd.DataFrame(
            columns=[customer_key, "recency_days", "frequency_orders", "monetary_value", "average_order_value"]
        )

    aggregated = aggregate_by(
        frame,
        group_columns=(customer_key,),
        aggregations={
            order_key: ("nunique",),
            price_column: ("sum",),
        },
    )
    recency = group_recency_days(
        frame,
        group_column=customer_key,
        timestamp_column=timestamp_column,
        cutoff=cutoff,
    )
    result = aggregated.merge(recency, on=customer_key, how="left")
    result = result.rename(
        columns={
            f"{order_key}_nunique": "frequency_orders",
            f"{price_column}_sum": "monetary_value",
        }
    )
    frequency = pd.to_numeric(result["frequency_orders"], errors="coerce").replace(0, pd.NA)
    result["average_order_value"] = pd.to_numeric(
        result["monetary_value"], errors="coerce"
    ) / frequency
    return result


def build_churn_dataset(
    orders: pd.DataFrame,
    customers: pd.DataFrame,
    *,
    items: pd.DataFrame | None = None,
    observation_days: int = OBSERVATION_DAYS,
    prediction_days: int = PREDICTION_DAYS,
    snapshot_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build churn labels and features using the two approved 180-day windows."""
    if observation_days != OBSERVATION_DAYS or prediction_days != PREDICTION_DAYS:
        raise ValueError("Approved churn windows are fixed at 180 days.")

    timestamp_column = "order_purchase_timestamp"
    frame = ensure_datetime_columns(orders, (timestamp_column,))
    required_mapping = {"customer_id", "customer_unique_id"}
    if not required_mapping.issubset(customers.columns):
        raise ValueError("Customers table must contain customer_id and customer_unique_id.")

    mapping = customers[["customer_id", "customer_unique_id"]].drop_duplicates("customer_id")
    frame = frame.merge(mapping, on="customer_id", how="left")
    frame = frame.dropna(subset=["customer_unique_id"]).reset_index(drop=True)
    frame = _valid_orders(frame)

    dataset_end = pd.Timestamp(frame[timestamp_column].max())
    if pd.isna(dataset_end):
        return pd.DataFrame(columns=["customer_unique_id", "churn_label"])

    if snapshot_date is None:
        snapshot = dataset_end - timedelta(days=prediction_days)
    else:
        snapshot = pd.Timestamp(snapshot_date)
    prediction_end = snapshot + timedelta(days=prediction_days)
    if prediction_end > dataset_end:
        raise ValueError("Prediction window is not fully observable in the supplied data.")

    observation_start = snapshot - timedelta(days=observation_days)
    observation = filter_time_window(
        frame,
        column=timestamp_column,
        start=observation_start,
        end=snapshot,
    )
    prediction = filter_time_window(
        frame,
        column=timestamp_column,
        start=snapshot,
        end=prediction_end,
    )

    if observation.empty:
        return pd.DataFrame(columns=["customer_unique_id", "churn_label"])

    features = build_segmentation_features(
        observation,
        items=items,
        customer_key="customer_unique_id",
        cutoff=snapshot,
    )
    tenure = aggregate_by(
        observation,
        group_columns=("customer_unique_id",),
        aggregations={timestamp_column: ("min",)},
    )
    tenure["tenure_days"] = (snapshot - tenure[f"{timestamp_column}_min"]).dt.total_seconds() / 86400
    features = features.merge(
        tenure[["customer_unique_id", "tenure_days"]],
        on="customer_unique_id",
        how="left",
    )

    returning = set(prediction["customer_unique_id"].dropna())
    features["churn_label"] = (~features["customer_unique_id"].isin(returning)).astype(int)
    features["observation_start"] = observation_start
    features["snapshot_date"] = snapshot
    features["prediction_window_end"] = prediction_end
    return features.reset_index(drop=True)


def build_churn_panel(
    orders: pd.DataFrame,
    customers: pd.DataFrame,
    *,
    items: pd.DataFrame | None = None,
    snapshot_dates: Sequence[pd.Timestamp] | None = None,
    n_snapshots: int = 3,
    spacing_days: int = PREDICTION_DAYS,
) -> pd.DataFrame:
    """Build several churn snapshots for time-based validation."""
    timestamp_column = "order_purchase_timestamp"
    prepared = ensure_datetime_columns(orders, (timestamp_column,))
    mapping = customers[["customer_id", "customer_unique_id"]].drop_duplicates("customer_id")
    prepared = prepared.merge(mapping, on="customer_id", how="left")
    prepared = _valid_orders(prepared.dropna(subset=["customer_unique_id"]))

    dataset_end = pd.Timestamp(prepared[timestamp_column].max())
    dataset_start = pd.Timestamp(prepared[timestamp_column].min())
    if pd.isna(dataset_end) or pd.isna(dataset_start):
        return pd.DataFrame(columns=["customer_unique_id", "churn_label"])

    if snapshot_dates is None:
        latest_snapshot = dataset_end - timedelta(days=PREDICTION_DAYS)
        candidates = [
            latest_snapshot - timedelta(days=spacing_days * offset)
            for offset in range(n_snapshots)
        ]
        candidates = [
            snapshot
            for snapshot in candidates
            if snapshot >= dataset_start + timedelta(days=OBSERVATION_DAYS)
        ]
        snapshots = sorted(candidates)
    else:
        snapshots = sorted(pd.Timestamp(snapshot) for snapshot in snapshot_dates)
        if snapshots and (
            snapshots[0] < dataset_start + timedelta(days=OBSERVATION_DAYS)
            or snapshots[-1] > dataset_end - timedelta(days=PREDICTION_DAYS)
        ):
            raise ValueError("Explicit snapshot windows are not fully observable.")

    frames = []
    for snapshot in snapshots:
        dataset = build_churn_dataset(
            orders,
            customers,
            items=items,
            snapshot_date=snapshot,
        )
        if not dataset.empty:
            frames.append(dataset)

    if not frames:
        return pd.DataFrame(columns=["customer_unique_id", "churn_label"])
    return pd.concat(frames, ignore_index=True)


def build_daily_revenue(
    orders: pd.DataFrame,
    items: pd.DataFrame,
    *,
    frequency: str = "D",
    timestamp_column: str = "order_purchase_timestamp",
    order_key: str = "order_id",
    price_column: str = "price",
) -> pd.DataFrame:
    """Aggregate valid order item prices into a complete revenue time series."""
    frame = ensure_datetime_columns(_valid_orders(orders), (timestamp_column,))
    prices = items[[order_key, price_column]]
    merged = frame[[order_key, timestamp_column]].merge(prices, on=order_key, how="inner")
    if merged.empty:
        return pd.DataFrame(columns=["date", "revenue"])

    series = merged.groupby(pd.Grouper(key=timestamp_column, freq=frequency))[price_column].sum()
    full_index = pd.date_range(series.index.min(), series.index.max(), freq=frequency)
    series = series.reindex(full_index, fill_value=0.0)
    return series.rename("revenue").rename_axis("date").reset_index()


def build_forecast_features(
    revenue_frame: pd.DataFrame,
    *,
    date_column: str = "date",
    target_column: str = "revenue",
    lags: tuple[int, ...] = (1, 7),
    rolling_windows: tuple[int, ...] = (7,),
) -> pd.DataFrame:
    """Create past-only forecasting features from a revenue series."""
    target = revenue_frame[target_column].reset_index(drop=True)
    past = lag_features(target, lags=lags, rolling_windows=rolling_windows).drop(columns="value")
    calendar = calendar_features(revenue_frame[date_column], column=date_column).drop(
        columns=date_column
    )
    result = pd.concat(
        [revenue_frame[[date_column, target_column]].reset_index(drop=True), past, calendar],
        axis=1,
    )
    lag_columns = [column for column in result.columns if column.startswith("lag_")]
    return result.dropna(subset=lag_columns).reset_index(drop=True)
