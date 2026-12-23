
from pathlib import Path

import pandas as pd
import numpy as np
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

model = joblib.load(
    MODEL_DIR / "best_model.pkl"
)

feature_names = joblib.load(
    MODEL_DIR / "feature_names.pkl"
)

optimal_threshold = float(
    joblib.load(
        MODEL_DIR / "optimal_threshold.pkl"
    )
)

BILL_COLS = [
    f"bill_amt{i}" for i in range(1, 7)
]

PAYMENT_COLS = [
    f"pay_amt{i}" for i in range(1, 7)
]

DELAY_COLS = [
    f"pay_{i}" for i in range(1, 7)
]

REQUIRED_COLUMNS = (
    ["credit_limit"]
    + DELAY_COLS
    + BILL_COLS
    + PAYMENT_COLS
)


def prepare_features(customer_data):

    df = pd.DataFrame(customer_data).copy()

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df = df[REQUIRED_COLUMNS].apply(
        pd.to_numeric,
        errors="raise"
    )

    if not np.isfinite(df.to_numpy()).all():
        raise ValueError(
            "Inputs must contain valid finite numbers."
        )

    if (df["credit_limit"] <= 0).any():
        raise ValueError(
            "Credit limit must be greater than zero."
        )

    if (df[PAYMENT_COLS] < 0).any().any():
        raise ValueError(
            "Payment amounts cannot be negative."
        )

    delays = df[DELAY_COLS]

    if (
        (delays < -2).any().any()
        or (delays > 8).any().any()
        or (delays % 1 != 0).any().any()
    ):
        raise ValueError(
            "Repayment status must be an integer "
            "between -2 and 8."
        )

    # Feature engineering

    df["avg_bill_amount"] = (
        df[BILL_COLS].mean(axis=1)
    )

    df["avg_payment_amount"] = (
        df[PAYMENT_COLS].mean(axis=1)
    )

    df["credit_utilization"] = (
        df["bill_amt1"] / df["credit_limit"]
    )

    df["avg_credit_utilization"] = (
        df["avg_bill_amount"] / df["credit_limit"]
    )

    df["delay_frequency"] = (
        df[DELAY_COLS] > 0
    ).sum(axis=1)

    df["max_delay"] = (
        df[DELAY_COLS]
        .clip(lower=0)
        .max(axis=1)
    )

    df["avg_delay"] = (
        df[DELAY_COLS]
        .clip(lower=0)
        .mean(axis=1)
    )

    df["total_bill_amount"] = (
        df[BILL_COLS].sum(axis=1)
    )

    df["total_payment_amount"] = (
        df[PAYMENT_COLS].sum(axis=1)
    )

    df["repayment_ratio"] = (
        df["total_payment_amount"]
        / df["total_bill_amount"].where(
            df["total_bill_amount"] > 0
        )
    )

    df["bill_amount_trend"] = (
        df["bill_amt1"] - df["bill_amt6"]
    )

    df["payment_amount_trend"] = (
        df["pay_amt1"] - df["pay_amt6"]
    )

    df["severe_delay"] = (
        df["max_delay"] >= 2
    ).astype(int)

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    return df[feature_names]


def predict_customer(
    customer_data,
    threshold=0.50
):

    threshold = float(threshold)

    if not 0 < threshold < 1:
        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    features = prepare_features(customer_data)

    probabilities = model.predict_proba(
        features
    )[:, 1]

    results = pd.DataFrame({
        "Default_Score": probabilities,
        "Default_Score_Percentage": (
            probabilities * 100
        ).round(2),
        "Decision_Threshold": threshold,
        "Prediction": (
            probabilities >= threshold
        ).astype(int),
        "Risk_Status": np.where(
            probabilities >= threshold,
            "Flagged for Review",
            "Not Flagged"
        )
    })

    return results, features


# Test prediction engine

if __name__ == "__main__":

    sample_customer = {
        "credit_limit": 50000,

        "pay_1": 2,
        "pay_2": 2,
        "pay_3": 1,
        "pay_4": 0,
        "pay_5": 0,
        "pay_6": 0,

        "bill_amt1": 45000,
        "bill_amt2": 42000,
        "bill_amt3": 40000,
        "bill_amt4": 38000,
        "bill_amt5": 35000,
        "bill_amt6": 30000,

        "pay_amt1": 1000,
        "pay_amt2": 1500,
        "pay_amt3": 2000,
        "pay_amt4": 2500,
        "pay_amt5": 3000,
        "pay_amt6": 3500
    }

    results, features = predict_customer(
        [sample_customer],
        threshold=optimal_threshold
    )

    print("Prediction engine loaded successfully!")

    print("\nGenerated Features:", features.shape[1])

    print("\nCUSTOMER RISK PREDICTION")

    print(results.to_string(index=False))

    # Verify feature engineering consistency

    raw = pd.read_csv(
        BASE_DIR / "data" / "cleaned_credit_data.csv"
    )

    engineered = pd.read_csv(
        BASE_DIR / "data" / "engineered_credit_data.csv"
    )

    recreated = prepare_features(raw)

    np.testing.assert_allclose(
        recreated.to_numpy(),
        engineered[feature_names].to_numpy(),
        rtol=1e-7,
        atol=1e-8
    )

    print("\nFeature consistency test passed!")
    print("Prediction engine test completed!")
