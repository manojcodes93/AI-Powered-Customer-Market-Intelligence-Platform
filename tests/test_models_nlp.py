import pandas as pd
import pytest

from src.models.nlp import (
    prepare_review_frame,
    save_sentiment_artifacts,
    train_sentiment_model,
)


def review_frame():
    positive = [
        "Produto excelente e entrega rapida",
        "Muito bom, recomendo a compra",
        "Chegou antes do prazo e muito bom",
        "Otima qualidade e atendimento",
        "Estou muito satisfeito",
        "Produto perfeito para o uso",
    ]
    negative = [
        "Produto ruim e entrega atrasada",
        "Muito insatisfeito com a compra",
        "Chegou quebrado e atrasado",
        "Pessima qualidade de atendimento",
        "Não recomendo este produto",
        "Valor muito alto pelo produto",
    ]
    return pd.DataFrame(
        {
            "review_comment_message": positive + negative,
            "review_score": [5, 5, 4, 5, 4, 5, 1, 2, 1, 2, 1, 2],
        }
    )


def test_prepare_review_frame_creates_binary_labels():
    reviews = review_frame()
    reviews.loc[len(reviews)] = {"review_comment_message": "   ", "review_score": 5}

    result = prepare_review_frame(reviews)

    assert len(result) == 12
    assert result["sentiment"].tolist() == [1] * 6 + [0] * 6


def test_prepare_review_frame_drops_invalid_scores():
    reviews = review_frame()
    reviews["review_score"] = reviews["review_score"].astype(object)
    reviews.loc[0, "review_score"] = "not-a-score"

    result = prepare_review_frame(reviews)

    assert len(result) == 11


def test_train_sentiment_model_returns_metrics_and_predictions():
    result = train_sentiment_model(review_frame())

    assert result.metrics["algorithm"] == "TF-IDF + LogisticRegression"
    assert result.metrics["transformers_used"] is False
    assert result.metrics["train_rows"] + result.metrics["test_rows"] == 12
    assert "F1" in result.metrics
    assert len(result.predictions) == result.metrics["test_rows"]


def test_train_sentiment_model_removes_duplicate_review_text():
    reviews = review_frame()
    duplicate = reviews.iloc[[0]].copy()
    reviews = pd.concat([reviews, duplicate], ignore_index=True)

    result = train_sentiment_model(reviews)

    assert result.metrics["duplicate_rows_removed"] == 1
    assert result.metrics["train_rows"] + result.metrics["test_rows"] == 12
    assert result.metrics["task_label"] == "rating-derived positive-review classification"


def test_train_sentiment_model_requires_both_classes():
    reviews = review_frame()
    reviews["review_score"] = 5

    with pytest.raises(ValueError, match="Both sentiment classes"):
        train_sentiment_model(reviews)


def test_save_sentiment_artifacts(tmp_path):
    result = train_sentiment_model(review_frame())

    paths = save_sentiment_artifacts(result, name="test_sentiment", root=tmp_path)

    assert (tmp_path / "test_sentiment" / "metrics.json").exists()
    assert (tmp_path / "test_sentiment" / "predictions.csv").exists()
    assert len(paths) == 2
