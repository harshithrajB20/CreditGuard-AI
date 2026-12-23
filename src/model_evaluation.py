
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# Load trained model and test dataset
model = joblib.load(MODEL_DIR / "best_model.pkl")

X_test = pd.read_csv(REPORT_DIR / "X_test.csv")
y_test = pd.read_csv(REPORT_DIR / "y_test.csv").iloc[:, 0]

comparison = pd.read_csv(
    REPORT_DIR / "model_comparison.csv"
)

# Generate predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# 1. Model comparison chart
plt.figure(figsize=(10, 6))

sns.barplot(
    data=comparison,
    x="CV_ROC_AUC",
    y="Model",
    hue="Model",
    palette="viridis",
    legend=False
)

plt.title("Machine Learning Model Comparison")
plt.xlabel("Cross-Validation ROC-AUC")
plt.ylabel("Machine Learning Model")
plt.xlim(0, 1)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "07_model_comparison.png",
    dpi=300
)
plt.close()

# 2. Confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Default", "Default"],
    yticklabels=["No Default", "Default"]
)

plt.title("Credit Default - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "08_confusion_matrix.png",
    dpi=300
)
plt.close()

# 3. ROC curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
auc_score = roc_auc_score(y_test, y_prob)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    linewidth=2,
    label=f"Model AUC = {auc_score:.4f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Receiver Operating Characteristic Curve")
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "09_roc_curve.png",
    dpi=300
)
plt.close()

# 4. Precision-recall curve
precision, recall, thresholds = precision_recall_curve(
    y_test,
    y_prob
)

ap_score = average_precision_score(y_test, y_prob)

plt.figure(figsize=(8, 6))

plt.plot(
    recall,
    precision,
    linewidth=2,
    label=f"Average Precision = {ap_score:.4f}"
)

plt.axhline(
    y=y_test.mean(),
    linestyle="--",
    color="gray",
    label="Baseline"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend()
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "10_precision_recall_curve.png",
    dpi=300
)
plt.close()

# 5. Feature importance
if hasattr(model, "feature_importances_"):

    importance = pd.DataFrame({
        "Feature": X_test.columns,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        "Importance",
        ascending=False
    )

    importance.to_csv(
        REPORT_DIR / "feature_importance.csv",
        index=False
    )

    plt.figure(figsize=(10, 8))

    sns.barplot(
        data=importance.head(15),
        x="Importance",
        y="Feature",
        hue="Feature",
        palette="mako",
        legend=False
    )

    plt.title("Top 15 Important Credit Risk Features")
    plt.xlabel("Feature Importance")
    plt.ylabel("Feature")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "11_feature_importance.png",
        dpi=300
    )
    plt.close()

    print("\nTOP 10 IMPORTANT FEATURES")
    print(importance.head(10).to_string(index=False))

# 6. Classification report
report = classification_report(
    y_test,
    y_pred,
    target_names=["No Default", "Default"],
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print(report)

with open(
    REPORT_DIR / "classification_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)

print("\nCONFUSION MATRIX")
print(cm)

tn, fp, fn, tp = cm.ravel()

print("\nTrue Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

print("\nModel evaluation completed successfully!")
print("All evaluation reports saved to:", REPORT_DIR)
