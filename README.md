# ML Basics Lab

A small, reproducible classical machine-learning lab built around one
clear question: can a model predict customer churn from a table of
features?

The dataset is synthetic and generated with a fixed seed, so the project
runs offline, contains no real customer data, and produces the same
results on every run. Short tenure, frequent support tickets, low usage,
and higher spend make churn more likely, with enough noise that the task
is learnable without being trivial.

## Features

- **Synthetic data** (`app/data.py`) — 240 customers by default, with
  tenure, monthly spend, support tickets, usage score, and a churn label
- **Three classifiers** (`app/models.py`):
  - logistic regression in a pipeline with standard scaling
  - random forest
  - histogram-based gradient boosting
- **Honest evaluation** — a stratified 75/25 train/test split, with
  accuracy, precision, recall, F1, and ROC AUC measured only on held-out
  rows
- **Model comparison** — trains all three models and ranks them by F1
- **Feature importance** — normalised tree importances or linear-model
  coefficient weights
- **Single prediction** — validates the named features and returns both
  the label and churn probability

## Tech stack

Python, pandas, NumPy, scikit-learn, pytest.

## Run

```bash
pip install -r requirements.txt
python -m app.cli
```

The CLI prints the dataset size and churn rate, the ranked model
comparison, random-forest feature importance, and an example prediction
as JSON.

Use it as a library:

```python
from app.data import make_dataset
from app.models import compare_models, predict_one, train_classifier

df = make_dataset()
print(compare_models(df))

model, metrics = train_classifier(df, "random_forest")
print(metrics)
print(predict_one(model, {
    "tenure_months": 3,
    "monthly_spend": 160,
    "support_tickets": 5,
    "usage_score": 15,
}))
# {'churned': True, 'churn_probability': 0.8267}
```

## Tests

```bash
python -m pytest
```

## Project structure

```text
app/ (data, models, cli) · tests/test_ml.py
```

MIT License — see LICENSE.
