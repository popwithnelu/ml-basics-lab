import pytest

from app.data import FEATURES, make_dataset
from app.models import (
    compare_models,
    cross_validate_model,
    feature_importance,
    predict_one,
    train_classifier,
)


def test_dataset_is_deterministic_and_complete():
    first = make_dataset()
    second = make_dataset()
    assert first.equals(second)
    assert list(first.columns) == FEATURES + ["churned"]
    assert len(first) == 240
    assert set(first["churned"]) == {0, 1}


def test_dataset_rejects_tiny_input():
    with pytest.raises(ValueError, match="at least 20"):
        make_dataset(10)


def test_train_classifier_reports_held_out_metrics():
    _, metrics = train_classifier(make_dataset(), "random_forest")
    assert metrics["train_rows"] == 180
    assert metrics["test_rows"] == 60
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert 0 <= metrics[key] <= 1
    assert metrics["roc_auc"] > 0.7


def test_compare_models_ranks_all_models_by_f1():
    results = compare_models(make_dataset())
    assert {row["model"] for row in results} == {
        "logistic_regression",
        "random_forest",
        "gradient_boosting",
    }
    assert [row["f1"] for row in results] == sorted(
        (row["f1"] for row in results), reverse=True
    )


def test_unknown_model_and_missing_columns_are_rejected():
    df = make_dataset()
    with pytest.raises(ValueError, match="unknown model"):
        train_classifier(df, "magic")
    with pytest.raises(ValueError, match="missing columns"):
        train_classifier(df.drop(columns=["usage_score"]))


def test_feature_importance_is_normalised():
    model, _ = train_classifier(make_dataset(), "random_forest")
    weights = feature_importance(model)
    assert set(weights) == set(FEATURES)
    assert sum(weights.values()) == pytest.approx(1.0, abs=0.001)


def test_linear_model_also_exposes_feature_weights():
    model, _ = train_classifier(make_dataset(), "logistic_regression")
    assert set(feature_importance(model)) == set(FEATURES)


def test_predict_one_and_missing_feature_validation():
    model, _ = train_classifier(make_dataset(), "random_forest")
    result = predict_one(
        model,
        {
            "tenure_months": 3,
            "monthly_spend": 160,
            "support_tickets": 5,
            "usage_score": 15,
        },
    )
    assert set(result) == {"churned", "churn_probability"}
    assert 0 <= result["churn_probability"] <= 1
    with pytest.raises(ValueError, match="missing features"):
        predict_one(model, {"tenure_months": 3})


def test_cross_validate_model_reports_mean_and_std_per_metric():
    result = cross_validate_model(make_dataset(), "logistic_regression", n_splits=5)
    assert result["model"] == "logistic_regression"
    assert result["n_splits"] == 5
    for metric in ("accuracy", "f1", "roc_auc"):
        assert 0 <= result[metric]["mean"] <= 1
        assert result[metric]["std"] >= 0
    assert result["roc_auc"]["mean"] > 0.7
    with pytest.raises(ValueError, match="n_splits"):
        cross_validate_model(make_dataset(), "random_forest", n_splits=1)
