
from pathlib import Path
import pandas as pd

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "credit_card_default.xls"
OUTPUT_PATH = BASE_DIR / "data" / "cleaned_credit_data.csv"

# Load original dataset
df = pd.read_excel(
    DATA_PATH,
    header=1,
    engine="calamine"
)

print("Original dataset shape:", df.shape)

# Remove exact duplicate records
df = df.drop_duplicates()

# Standardize column names
df.columns = df.columns.str.strip().str.lower()
df.columns = df.columns.str.replace(" ", "_")

# Rename important columns
df = df.rename(columns={
    "limit_bal": "credit_limit",
    "sex": "gender",
    "marriage": "marital_status",
    "pay_0": "pay_1",
    "default_payment_next_month": "default"
})

# Inspect education categories
print("\nEducation before cleaning:")
print(df["education"].value_counts())

# Group undocumented education categories into Other
df["education"] = df["education"].replace({
    0: 4,
    5: 4,
    6: 4
})

# Group undocumented marital status into Other
df["marital_status"] = df["marital_status"].replace({
    0: 3
})

# Validate target variable
assert df["default"].isin([0, 1]).all()

# Check customer ID uniqueness
assert df["id"].is_unique

# Check missing values
print("\nTotal missing values:")
print(df.isnull().sum().sum())

# Display cleaned education categories
print("\nEducation after cleaning:")
print(df["education"].value_counts())

# Display target distribution
print("\nDefault distribution:")
print(df["default"].value_counts())

# Calculate historical default rate
default_rate = df["default"].mean() * 100

print(f"\nDefault rate: {default_rate:.2f}%")

# Save cleaned dataset
df.to_csv(OUTPUT_PATH, index=False)

print("\nCleaned dataset shape:", df.shape)
print("Data preprocessing completed successfully!")
print("Cleaned dataset saved at:", OUTPUT_PATH)
