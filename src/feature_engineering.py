
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "cleaned_credit_data.csv"
OUTPUT_PATH = BASE_DIR / "data" / "engineered_credit_data.csv"

df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape)

bill_cols = [f"bill_amt{i}" for i in range(1, 7)]
payment_cols = [f"pay_amt{i}" for i in range(1, 7)]
delay_cols = [f"pay_{i}" for i in range(1, 7)]

# 1. Average monthly bill
df["avg_bill_amount"] = df[bill_cols].mean(axis=1)

# 2. Average monthly payment
df["avg_payment_amount"] = df[payment_cols].mean(axis=1)

# 3. Latest credit utilization
df["credit_utilization"] = (
    df["bill_amt1"] / df["credit_limit"].replace(0, np.nan)
)

# 4. Average credit utilization
df["avg_credit_utilization"] = (
    df["avg_bill_amount"] / df["credit_limit"].replace(0, np.nan)
)

# 5. Payment delay frequency
df["delay_frequency"] = (df[delay_cols] > 0).sum(axis=1)

# 6. Maximum repayment delay
df["max_delay"] = df[delay_cols].clip(lower=0).max(axis=1)

# 7. Average repayment delay
df["avg_delay"] = df[delay_cols].clip(lower=0).mean(axis=1)

# 8. Total billed amount
df["total_bill_amount"] = df[bill_cols].sum(axis=1)

# 9. Total payment amount
df["total_payment_amount"] = df[payment_cols].sum(axis=1)

# 10. Aggregate payment-to-bill ratio
df["repayment_ratio"] = (
    df["total_payment_amount"] /
    df["total_bill_amount"].where(df["total_bill_amount"] > 0)
)

# 11. Bill amount trend
df["bill_amount_trend"] = df["bill_amt1"] - df["bill_amt6"]

# 12. Payment amount trend
df["payment_amount_trend"] = df["pay_amt1"] - df["pay_amt6"]

# 13. Severe repayment delay indicator
df["severe_delay"] = (df["max_delay"] >= 2).astype(int)

# Handle undefined ratios
df = df.replace([np.inf, -np.inf], np.nan)
df = df.fillna(0)

# Remove customer ID from model dataset
df = df.drop(columns=["id"])

# Validate dataset
assert df["default"].isin([0, 1]).all()
assert df.isnull().sum().sum() == 0

# Save engineered dataset
df.to_csv(OUTPUT_PATH, index=False)

print("\nFeature engineering completed successfully!")
print("Final dataset shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())
print("Total features:", df.shape[1] - 1)
print("Dataset saved to:", OUTPUT_PATH)

print("\nEngineered features preview:")
print(df[[
    "credit_utilization",
    "delay_frequency",
    "max_delay",
    "repayment_ratio",
    "severe_delay"
]].head())
