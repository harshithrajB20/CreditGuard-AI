
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from xgboost import XGBClassifier

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "engineered_credit_data.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)

# Separate input features and target
# Exclude demographic variables from initial models
X = df.drop(columns=[
    "default",
    "gender",
    "age",
    "education",
    "marital_status"
])

y = df["default"]

print("Model input features:", X.shape[1])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Define machine learning models
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=6,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
}

# Compare models using training data only
results = []

for name, model in models.items():

    print(f"\nEvaluating {name}...")

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="roc_auc"
    )

    results.append({
        "Model": name,
        "CV_ROC_AUC": scores.mean(),
        "CV_STD": scores.std()
    })

    print(f"Cross-validation ROC-AUC: {scores.mean():.4f}")

# Rank models
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="CV_ROC_AUC",
    ascending=False
)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

# Select best model
best_model_name = results_df.iloc[0]["Model"]
best_model = models[best_model_name]

print("\nBest Model:", best_model_name)

# Train selected model
best_model.fit(X_train, y_train)

# Evaluate on untouched test data
y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

metrics = {
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(
        y_test, y_pred, zero_division=0
    ),
    "Recall": recall_score(
        y_test, y_pred, zero_division=0
    ),
    "F1 Score": f1_score(
        y_test, y_pred, zero_division=0
    ),
    "ROC-AUC": roc_auc_score(y_test, y_prob),
    "Average Precision": average_precision_score(
        y_test, y_prob
    )
}

print("\nFINAL TEST PERFORMANCE")

for metric, value in metrics.items():
    print(f"{metric}: {value:.4f}")

# Save model
joblib.dump(
    best_model,
    MODEL_DIR / "best_model.pkl"
)

# Save feature names
joblib.dump(
    X.columns.tolist(),
    MODEL_DIR / "feature_names.pkl"
)

# Save test data for later evaluation
X_test.to_csv(
    REPORT_DIR / "X_test.csv",
    index=False
)

y_test.to_csv(
    REPORT_DIR / "y_test.csv",
    index=False
)

# Save performance reports
results_df.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

pd.DataFrame([metrics]).to_csv(
    REPORT_DIR / "test_metrics.csv",
    index=False
)

print("\nModel training completed successfully!")
print("Best model saved:", MODEL_DIR / "best_model.pkl")
