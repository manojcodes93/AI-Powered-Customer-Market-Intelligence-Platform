from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.core.artifacts import ARTIFACT_ROOT, save_dataframe, save_json


@dataclass
class SegmentationResult:
    """Labels, metrics, and cluster profile for one segmentation run."""

    labels: pd.DataFrame
    metrics: dict[str, object]
    cluster_summary: pd.DataFrame


def fit_segmentation(
    features: pd.DataFrame,
    *,
    feature_columns: Sequence[str],
    customer_column: str | None = None,
    n_clusters: int = 3,
    random_state: int = 42,
) -> SegmentationResult:
    """Fit standardized KMeans on the supplied numeric feature columns."""
    if n_clusters < 2:
        raise ValueError("n_clusters must be at least 2.")
    if n_clusters > len(features):
        raise ValueError("n_clusters cannot exceed the number of rows.")
    missing = [column for column in feature_columns if column not in features.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {', '.join(missing)}")

    values = features[list(feature_columns)].apply(pd.to_numeric, errors="coerce")
    values = values.fillna(values.median(numeric_only=True)).fillna(0)

    scaled = StandardScaler().fit_transform(values)
    labels = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10).fit_predict(scaled)

    result_labels = (
        features[[customer_column]].copy() if customer_column else pd.DataFrame(index=features.index)
    )
    result_labels["cluster"] = labels

    summary = result_labels.assign(**{column: values[column] for column in feature_columns})
    cluster_summary = (
        summary.groupby("cluster", dropna=False)
        .agg(customer_count=("cluster", "size"), **{column: (column, "mean") for column in feature_columns})
        .reset_index()
    )

    metrics: dict[str, object] = {
        "algorithm": "KMeans",
        "n_clusters": n_clusters,
        "cluster_sizes": {
            str(int(cluster)): int(count)
            for cluster, count in cluster_summary[["cluster", "customer_count"]].itertuples(index=False)
        },
        "silhouette": (
            float(silhouette_score(scaled, labels))
            if 1 < n_clusters < len(features)
            else None
        ),
    }
    return SegmentationResult(
        labels=result_labels.reset_index(drop=True),
        metrics=metrics,
        cluster_summary=cluster_summary.reset_index(drop=True),
    )


def save_segmentation_artifacts(
    result: SegmentationResult,
    *,
    name: str = "segmentation",
    root: Path = ARTIFACT_ROOT,
) -> dict[str, str]:
    """Write segmentation metrics, labels, and cluster summary locally."""
    return {
        "metrics": str(
            save_json(result.metrics, "metrics.json", subdirectory=name, root=root)
        ),
        "labels": str(
            save_dataframe(result.labels, "labels.csv", subdirectory=name, root=root)
        ),
        "cluster_summary": str(
            save_dataframe(
                result.cluster_summary, "cluster_summary.csv", subdirectory=name, root=root
            )
        ),
    }
