"""Train, compare, and inspect small scikit-learn classifiers."""

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, TARGET

MODEL_NAMES = ("logistic_regression", "random_forest", "gradient_boosting")


def _estimator(name: str, random_state: int):
    if name == "logistic_regression":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000)),
            ]
        )
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=150, random_state=random_state)
    if name == "gradient_boosting":
        return HistGradientBoostingClassifier(random_state=random_state)
    raise ValueError(f"unknown model: {name}")


def _validate(df: pd.DataFrame) -> None:
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    if df[TARGET].nunique() != 2:
        raise ValueError("target must contain both classes")


def train_classifier(df: pd.DataFrame, name: str = "random_forest", random_state: int = 42):
    """Train one classifier on a stratified split and return it with metrics."""
    _validate(df)
    x_train, x_test, y_train, y_test = train_test_split(
        df[FEATURES],
        df[TARGET],
        test_size=0.25,
        random_state=random_state,
        stratify=df[TARGET],
    )
    model = _estimator(name, random_state)
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]
    metrics = {
        "model": name,
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "accuracy": round(float(accuracy_score(y_test, predicted)), 4),
        "precision": round(float(precision_score(y_test, predicted, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predicted, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, predicted, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
    }
    return model, metrics


def cross_validate_model(
    df: pd.DataFrame,
    name: str = "random_forest",
    n_splits: int = 5,
    random_state: int = 42,
) -> dict:
    """Estimate performance with stratified k-fold cross-validation.

    A single train/test split can be lucky or unlucky. Cross-validation
    trains a fresh model on each fold and scores it on the held-out part,
    so the mean and standard deviation across folds show both the typical
    score and how much it varies. Stratification keeps the churn rate
    similar in every fold.
    """
    _validate(df)
    smallest_class = int(df[TARGET].value_counts().min())
    if n_splits < 2 or n_splits > smallest_class:
        raise ValueError(
            f"n_splits must be between 2 and {smallest_class} (smallest class size)"
        )
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores: dict[str, list[float]] = {"accuracy": [], "f1": [], "roc_auc": []}
    for train_idx, test_idx in folds.split(df[FEATURES], df[TARGET]):
        model = _estimator(name, random_state)
        model.fit(df[FEATURES].iloc[train_idx], df[TARGET].iloc[train_idx])
        y_test = df[TARGET].iloc[test_idx]
        predicted = model.predict(df[FEATURES].iloc[test_idx])
        probabilities = model.predict_proba(df[FEATURES].iloc[test_idx])[:, 1]
        scores["accuracy"].append(float(accuracy_score(y_test, predicted)))
        scores["f1"].append(float(f1_score(y_test, predicted, zero_division=0)))
        scores["roc_auc"].append(float(roc_auc_score(y_test, probabilities)))

    def summarise(values: list[float]) -> dict:
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        return {"mean": round(mean, 4), "std": round(variance**0.5, 4)}

    return {
        "model": name,
        "n_splits": n_splits,
        **{metric: summarise(values) for metric, values in scores.items()},
    }


def compare_models(df: pd.DataFrame, random_state: int = 42) -> list[dict]:
    """Train every supported model and rank the results by F1 score."""
    results = [train_classifier(df, name, random_state)[1] for name in MODEL_NAMES]
    return sorted(results, key=lambda row: row["f1"], reverse=True)


def feature_importance(model) -> dict[str, float]:
    """Return normalised feature weights for tree or linear models."""
    estimator = model.named_steps["model"] if isinstance(model, Pipeline) else model
    if hasattr(estimator, "feature_importances_"):
        weights = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        weights = abs(estimator.coef_[0])
    else:
        raise ValueError("this model does not expose feature weights")
    total = float(weights.sum())
    if total == 0:
        raise ValueError("feature weights sum to zero")
    return {
        feature: round(float(weight / total), 4)
        for feature, weight in sorted(zip(FEATURES, weights), key=lambda item: item[1], reverse=True)
    }


def predict_one(model, customer: dict) -> dict:
    """Predict churn for one customer given every feature by name."""
    missing = [c for c in FEATURES if c not in customer]
    if missing:
        raise ValueError(f"missing features: {', '.join(missing)}")
    row = pd.DataFrame([[customer[c] for c in FEATURES]], columns=FEATURES)
    probability = float(model.predict_proba(row)[0, 1])
    return {"churned": bool(probability >= 0.5), "churn_probability": round(probability, 4)}
