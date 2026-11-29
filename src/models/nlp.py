from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.core.artifacts import ARTIFACT_ROOT, save_dataframe, save_json
from src.models.evaluation import classification_metrics


@dataclass
class SentimentResult:
    """Trained sentiment model, metrics, and held-out predictions."""

    model: Pipeline
    metrics: dict[str, object]
    predictions: pd.DataFrame


def prepare_review_frame(
    reviews: pd.DataFrame,
    *,
    text_column: str = "review_comment_message",
    score_column: str = "review_score",
    positive_threshold: int = 4,
) -> pd.DataFrame:
    """Prepare text and binary sentiment labels from review scores."""
    if text_column not in reviews.columns or score_column not in reviews.columns:
        raise ValueError("Reviews must contain text and score columns.")

    frame = reviews.copy()
    text = frame[text_column].astype("string").str.strip()
    scores = pd.to_numeric(frame[score_column], errors="coerce")
    usable = text.notna() & (text != "") & scores.notna()

    result = frame.loc[usable].copy()
    result[text_column] = text.loc[usable]
    result[score_column] = scores.loc[usable]
    result["sentiment"] = (result[score_column] >= positive_threshold).astype(int)
    return result.reset_index(drop=True)


def train_sentiment_model(
    reviews: pd.DataFrame,
    *,
    text_column: str = "review_comment_message",
    score_column: str = "review_score",
    positive_threshold: int = 4,
    test_size: float = 0.2,
    random_state: int = 42,
) -> SentimentResult:
    """Train TF-IDF plus logistic regression for positive-review classification."""
    frame = prepare_review_frame(
        reviews,
        text_column=text_column,
        score_column=score_column,
        positive_threshold=positive_threshold,
    )
    normalized_text = (
        frame[text_column]
        .astype("string")
        .str.casefold()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    duplicate_rows_removed = int(normalized_text.duplicated().sum())
    frame = frame.loc[~normalized_text.duplicated()].copy()
    if len(frame) < 10:
        raise ValueError("At least 10 usable reviews are required.")
    if frame["sentiment"].nunique() < 2:
        raise ValueError("Both sentiment classes are required.")

    train, test = train_test_split(
        frame,
        test_size=test_size,
        random_state=random_state,
        stratify=frame["sentiment"],
    )
    model = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    strip_accents="unicode",
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=1,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )
    model.fit(train[text_column], train["sentiment"])

    predictions = model.predict(test[text_column])
    probabilities = model.predict_proba(test[text_column])[:, 1]
    metrics: dict[str, object] = classification_metrics(
        test["sentiment"],
        predictions,
        probabilities,
    )
    metrics.update(
        {
            "algorithm": "TF-IDF + LogisticRegression",
            "task_label": "rating-derived positive-review classification",
            "split_strategy": "stratified random after normalized-text deduplication",
            "preprocessing": "strip_accents, lowercase, unigrams and bigrams",
            "positive_threshold": positive_threshold,
            "duplicate_rows_removed": duplicate_rows_removed,
            "train_rows": len(train),
            "test_rows": len(test),
            "train_positive_rate": float(train["sentiment"].mean()),
            "test_positive_rate": metrics["positive_rate"],
            "transformers_used": False,
        }
    )

    prediction_frame = test[[text_column, score_column, "sentiment"]].copy()
    prediction_frame["prediction"] = predictions
    prediction_frame["positive_probability"] = probabilities
    return SentimentResult(
        model=model,
        metrics=metrics,
        predictions=prediction_frame.reset_index(drop=True),
    )


def save_sentiment_artifacts(
    result: SentimentResult,
    *,
    name: str = "review_sentiment",
    root: Path = ARTIFACT_ROOT,
) -> dict[str, str]:
    """Write sentiment metrics and held-out predictions locally."""
    return {
        "metrics": str(save_json(result.metrics, "metrics.json", subdirectory=name, root=root)),
        "predictions": str(
            save_dataframe(result.predictions, "predictions.csv", subdirectory=name, root=root)
        ),
    }
