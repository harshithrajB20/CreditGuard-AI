
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_predict
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

DATA_PATH = BASE_DIR / "data" / "engineered_credit_data.csv"

# Load dataset and trained model
df = pd.read_csv(DATA_PATH)

model = joblib.load(MODEL_DIR / "best_model.pkl")

feature_names = joblib.load(
    MODEL_DIR / "feature_names.pkl"
)

X = df[feature_names]
y = df["default"]

# Reproduce original train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Generate out-of-fold validation predictions
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("Generating validation predictions...")

validation_prob = cross_val_predict(
    clone(model),
    X_train,
    y_train,
    cv=cv,
    method="predict_proba"
)[:, 1]

# Compare classification thresholds
results = []

print("\nOptimizing decision threshold...")

for threshold in np.arange(0.10, 0.91, 0.01):

    predictions = (
        validation_prob >= threshold
    ).astype(int)

    results.append({
        "Threshold": round(float(threshold), 2),
        "Accuracy": accuracy_score(
            y_train, predictions
        ),
        "Precision": precision_score(
            y_train, predictions,
            zero_division=0
        ),
        "Recall": recall_score(
            y_train, predictions,
            zero_division=0
        ),
        "F1": f1_score(
            y_train, predictions,
            zero_division=0
        ),
        "F2": fbeta_score(
            y_train, predictions,
            beta=2,
            zero_division=0
        )
    })

results_df = pd.DataFrame(results)

# F2 prioritizes recall over precision
best_row = results_df.loc[
    results_df["F2"].idxmax()
]

best_threshold = float(best_row["Threshold"])

print("\nBEST VALIDATION THRESHOLD")
print(best_row.to_string())

# Evaluate using the original test dataset
test_prob = model.predict_proba(X_test)[:, 1]

original_pred = (
    test_prob >= 0.50
).astype(int)

optimized_pred = (
    test_prob >= best_threshold
).astype(int)

def evaluate(predictions):
    return {
        "Accuracy": accuracy_score(
            y_test, predictions
        ),
        "Precision": precision_score(
            y_test, predictions,
            zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions,
            zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions,
            zero_division=0
        ),
        "F2 Score": fbeta_score(
            y_test, predictions,
            beta=2,
            zero_division=0
        ),
        "ROC-AUC": roc_auc_score(
            y_test, test_prob
        )
    }

comparison = pd.DataFrame({
    "Original Model": evaluate(original_pred),
    "Optimized Model": evaluate(optimized_pred)
})

print("\nBEFORE VS AFTER OPTIMIZATION")
print(comparison.round(4))

print("\nOPTIMIZED CONFUSION MATRIX")

cm = confusion_matrix(y_test, optimized_pred)
print(cm)

tn, fp, fn, tp = cm.ravel()

print("\nTrue Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

# Save optimized threshold
joblib.dump(
    best_threshold,
    MODEL_DIR / "optimal_threshold.pkl"
)

# Save optimization reports
results_df.to_csv(
    REPORT_DIR / "threshold_analysis.csv",
    index=False
)

comparison.to_csv(
    REPORT_DIR / "optimization_comparison.csv"
)

# Generate threshold analysis chart
plt.figure(figsize=(10, 6))

plt.plot(
    results_df["Threshold"],
    results_df["Precision"],
    label="Precision"
)

plt.plot(
    results_df["Threshold"],
    results_df["Recall"],
    label="Recall"
)

plt.plot(
    results_df["Threshold"],
    results_df["F2"],
    label="F2 Score",
    linewidth=2
)

plt.axvline(
    best_threshold,
    linestyle="--",
    color="black",
    label=f"Optimal Threshold: {best_threshold:.2f}"
)

plt.xlabel("Classification Threshold")
plt.ylabel("Score")
plt.title("Credit Default Threshold Optimization")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "12_threshold_optimization.png",
    dpi=300
)

plt.close()

print("\nThreshold optimization completed successfully!")
print("Optimal threshold saved:", best_threshold)
