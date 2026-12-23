
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "cleaned_credit_data.csv"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

# Load cleaned dataset
df = pd.read_csv(DATA_PATH)

# Chart styling
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 150

print("Starting Exploratory Data Analysis...")

# Function to save charts
def save_chart(filename):
    plt.tight_layout()
    plt.savefig(REPORT_DIR / filename, bbox_inches="tight")
    plt.close()


# 1. Default distribution
plt.figure(figsize=(7, 7))

counts = df["default"].value_counts().reindex([0, 1])

plt.pie(
    counts,
    labels=["Non-Default", "Default"],
    autopct="%1.2f%%",
    colors=["#16a34a", "#dc2626"],
    startangle=90,
    wedgeprops={"width": 0.45}
)

plt.title("Customer Default Distribution")
save_chart("01_default_distribution.png")


# 2. Customer age distribution
plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="age",
    bins=30,
    kde=True,
    color="#2563eb"
)

plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")

save_chart("02_age_distribution.png")


# 3. Credit limit vs default
plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df,
    x="default",
    y="credit_limit",
    color="#60a5fa"
)

plt.title("Credit Limit vs Default Status")
plt.xticks([0, 1], ["Non-Default", "Default"])
plt.xlabel("Customer Status")
plt.ylabel("Credit Limit (NT$)")

save_chart("03_credit_limit_analysis.png")


# 4. Correlation heatmap
plt.figure(figsize=(18, 14))

correlation = df.drop(
    columns=["id", "gender", "education", "marital_status"]
).corr()

sns.heatmap(
    correlation,
    cmap="coolwarm",
    center=0,
    annot=True,
    fmt=".2f",
    annot_kws={"size": 7}
)

plt.title("Financial Feature Correlation Heatmap")

save_chart("04_correlation_heatmap.png")


# 5. Repayment status vs default rate
payment_risk = (
    df.groupby("pay_1")["default"].mean() * 100
)

plt.figure(figsize=(11, 6))

payment_risk.plot(
    kind="bar",
    color="#dc2626"
)

plt.title("Latest Repayment Status vs Default Rate")
plt.xlabel("Repayment Status Code")
plt.ylabel("Default Rate (%)")
plt.xticks(rotation=0)

save_chart("05_repayment_risk.png")


# 6. Age group risk analysis
df["age_group"] = pd.cut(
    df["age"],
    bins=[0, 25, 35, 45, 55, 65, float("inf")],
    labels=[
        "25 and below",
        "26-35",
        "36-45",
        "46-55",
        "56-65",
        "66+"
    ]
)

age_risk = (
    df.groupby(
        "age_group",
        observed=True
    )["default"].mean() * 100
)

plt.figure(figsize=(10, 6))

age_risk.plot(
    kind="bar",
    color="#7c3aed"
)

plt.title("Default Rate by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Default Rate (%)")
plt.xticks(rotation=0)

save_chart("06_age_group_risk.png")


# 7. Generate business insights
print("\n========== BUSINESS INSIGHTS ==========")

print(f"Total Customers: {len(df):,}")

print(
    f"Defaulted Customers: "
    f"{df['default'].sum():,}"
)

print(
    f"Default Rate: "
    f"{df['default'].mean() * 100:.2f}%"
)

print(
    f"Average Credit Limit: "
    f"NT${df['credit_limit'].mean():,.2f}"
)

print(
    f"Average Customer Age: "
    f"{df['age'].mean():.2f}"
)

print("\nDefault Rate by Age Group (%):")
print(age_risk.round(2))

print("\nDefault Rate by Repayment Status (%):")
print(payment_risk.round(2))

print("\nTop 10 Absolute Correlations with Default:")

target_corr = correlation["default"].drop("default")

top_corr = target_corr.abs().nlargest(10).index

print(target_corr.loc[top_corr].round(4))

# Export analytical reports
age_risk.rename("default_rate_pct").to_csv(
    REPORT_DIR / "age_risk_analysis.csv"
)

payment_risk.rename("default_rate_pct").to_csv(
    REPORT_DIR / "repayment_risk_analysis.csv"
)

correlation.to_csv(
    REPORT_DIR / "correlation_matrix.csv"
)

print("\nEDA completed successfully!")
print("All charts and reports saved in:", REPORT_DIR)
