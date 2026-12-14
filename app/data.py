"""Deterministic synthetic data for the ML basics lab."""

import numpy as np
import pandas as pd

FEATURES = ["tenure_months", "monthly_spend", "support_tickets", "usage_score"]
TARGET = "churned"


def make_dataset(n: int = 240, random_state: int = 42) -> pd.DataFrame:
    """Return a synthetic customer table with a learnable churn signal.

    Customers with short tenure, many support tickets, low usage, and
    higher spend are more likely to churn. The data is generated, not
    collected from real people, and a fixed seed makes runs reproducible.
    """
    if n < 20:
        raise ValueError("n must be at least 20")
    rng = np.random.default_rng(random_state)
    tenure = rng.integers(1, 49, size=n)
    spend = np.round(rng.uniform(20, 200, size=n), 2)
    tickets = rng.poisson(2.0, size=n)
    usage = np.round(rng.uniform(0, 100, size=n), 1)

    score = (
        -0.07 * tenure
        + 0.012 * spend
        + 0.65 * tickets
        - 0.045 * usage
        + rng.normal(0, 0.7, size=n)
    )
    probability = 1 / (1 + np.exp(-score))
    churned = (rng.random(n) < probability).astype(int)

    return pd.DataFrame(
        {
            "tenure_months": tenure,
            "monthly_spend": spend,
            "support_tickets": tickets,
            "usage_score": usage,
            TARGET: churned,
        }
    )
