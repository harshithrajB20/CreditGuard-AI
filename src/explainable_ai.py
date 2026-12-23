
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

# Load trained XGBoost model
model = joblib.load(
    MODEL_DIR / "best_model.pkl"
)

# Load feature names
feature_names = joblib.load(
    MODEL_DIR / "feature_names.pkl"
)

# Load optimized threshold
threshold = joblib.load(
    MODEL_DIR / "optimal_threshold.pkl"
)

# Load test dataset
X_test = pd.read_csv(
    REPORT_DIR / "X_test.csv"
)

X_test = X_test[feature_names]

print("Model loaded successfully!")
print("Optimal threshold:", threshold)
print("Test dataset shape:", X_test.shape)

# Select sample for SHAP analysis
X_sample = X_test.sample(
    n=min(1000, len(X_test)),
    random_state=42
)

print("\nGenerating SHAP explanations...")

# Create SHAP explainer
explainer = shap.TreeExplainer(model)

# Calculate SHAP values
shap_values = explainer(X_sample)

print("SHAP values calculated successfully!")

# 1. Global SHAP feature importance
shap.plots.bar(
    shap_values,
    max_display=15,
    show=False
)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "13_shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# 2. SHAP beeswarm plot
shap.plots.beeswarm(
    shap_values,
    max_display=15,
    show=False
)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "14_shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# 3. Calculate global feature importance
importance = pd.DataFrame({
    "Feature": feature_names,
    "Mean_Absolute_SHAP": np.abs(
        shap_values.values
    ).mean(axis=0)
})

importance = importance.sort_values(
    "Mean_Absolute_SHAP",
    ascending=False
)

importance.to_csv(
    REPORT_DIR / "shap_feature_importance.csv",
    index=False
)

print("\nTOP 10 SHAP FEATURES")

print(
    importance.head(10).to_string(index=False)
)

# 4. Identify an example high-score customer
probabilities = model.predict_proba(
    X_sample
)[:, 1]

customer_index = int(
    np.argmax(probabilities)
)

customer = X_sample.iloc[[customer_index]]

customer_probability = float(
    probabilities[customer_index]
)

# 5. Individual customer explanation
customer_shap = explainer(customer)

shap.plots.waterfall(
    customer_shap[0],
    max_display=12,
    show=False
)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "15_customer_risk_explanation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# 6. Extract individual risk contributions
customer_explanation = pd.DataFrame({
    "Feature": feature_names,
    "Feature_Value": customer.iloc[0].values,
    "SHAP_Value": customer_shap.values[0]
})

customer_explanation["Absolute_Impact"] = (
    customer_explanation["SHAP_Value"].abs()
)

customer_explanation = (
    customer_explanation.sort_values(
        "Absolute_Impact",
        ascending=False
    )
)

customer_explanation.to_csv(
    REPORT_DIR / "customer_risk_explanation.csv",
    index=False
)

# 7. Display individual prediction
risk_status = (
    "Flagged for Review"
    if customer_probability >= threshold
    else "Not Flagged"
)

print("\nINDIVIDUAL CUSTOMER RISK ANALYSIS")

print(
    f"Model Default Score: "
    f"{customer_probability:.2%}"
)

print("Risk Status:", risk_status)

print("\nTOP 10 CONTRIBUTING FEATURES")

print(
    customer_explanation.head(10)
    .to_string(index=False)
)

print("\nExplainable AI completed successfully!")

print(
    "All SHAP reports saved to:",
    REPORT_DIR
)
