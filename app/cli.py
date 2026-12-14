"""Print a model comparison and one example prediction as JSON."""

import json

from .data import make_dataset
from .models import compare_models, feature_importance, predict_one, train_classifier


def main() -> None:
    df = make_dataset()
    model, _ = train_classifier(df, "random_forest")
    print(
        json.dumps(
            {
                "rows": len(df),
                "churn_rate": round(float(df["churned"].mean()), 4),
                "models": compare_models(df),
                "random_forest_feature_importance": feature_importance(model),
                "example_prediction": predict_one(
                    model,
                    {
                        "tenure_months": 3,
                        "monthly_spend": 160,
                        "support_tickets": 5,
                        "usage_score": 15,
                    },
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
