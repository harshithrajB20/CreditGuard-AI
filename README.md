
# CreditGuard AI

[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit-red)](https://creditguard-ai-analytics.streamlit.app/)

## Live Application

https://creditguard-ai-analytics.streamlit.app/

### Explainable Banking Customer Risk Analytics

An end-to-end machine learning and financial analytics
application designed to identify credit card customers
at risk of next-month payment default.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![XGBoost](https://img.shields.io/badge/ML-XGBoost-orange)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red)
![MySQL](https://img.shields.io/badge/Database-MySQL-blue)
![SHAP](https://img.shields.io/badge/Explainable_AI-SHAP-purple)
![Tests](https://img.shields.io/badge/Tests-15%20Passed-green)

## Project Overview

CreditGuard AI combines machine learning, financial
analytics, SQL, explainable AI and interactive
visualization to support customer risk screening.

The application analyzes historical credit card
repayment behavior and identifies customers who
may require further manual review.

## Key Achievements

- Analyzed 30,000 historical customer records.
- Engineered 13 additional financial features.
- Trained models using 32 financial features.
- Evaluated four machine learning algorithms.
- Achieved a test ROC-AUC of 0.7796.
- Improved default detection recall from 36.17%
  to 86.36% through threshold optimization.
- Reduced missed defaulters from 847 to 181.
- Developed an eight-page interactive dashboard.
- Implemented individual SHAP risk explanations.
- Successfully passed 15 automated tests.

## Business Problem

Financial institutions need to identify customers
at risk of payment default while balancing missed
defaults against unnecessary customer reviews.

CreditGuard AI demonstrates how predictive analytics
can support early risk identification, portfolio
monitoring and explainable decision support.

## Dataset

### Dataset License and Attribution

The Default of Credit Card Clients dataset was
created by I-Cheng Yeh and obtained from the
UCI Machine Learning Repository.

- License: Creative Commons Attribution 4.0 International (CC BY 4.0)
- Source: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- DOI: https://doi.org/10.24432/C55S3H
- License URL: https://creativecommons.org/licenses/by/4.0/

The original dataset has been modified through data
cleaning, column standardization, categorical
corrections and financial feature engineering.

CreditGuard AI is an independent educational project
and is not endorsed by the original dataset creator.


## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Database | MySQL |
| Database Connectivity | SQLAlchemy, PyMySQL |
| Visualization | Plotly, Matplotlib, Seaborn |
| Dashboard | Streamlit |
| Automated Testing | Pytest |
| Model Serialization | Joblib |
| Version Control | Git, GitHub |

## System Architecture

```mermaid
flowchart TD
    A[UCI Credit Card Dataset] --> B[Data Preprocessing]
    B --> C[Exploratory Data Analysis]
    B --> D[MySQL Database]
    D --> E[SQL Business Analytics]
    B --> F[Feature Engineering]
    F --> G[Model Training]
    G --> H[Cross Validation]
    H --> I[XGBoost Model]
    I --> J[Threshold Optimization]
    I --> K[SHAP Explainability]
    J --> L[Prediction Engine]
    K --> L
    L --> M[Streamlit Dashboard]
    M --> N[Manual Prediction]
    M --> O[Bulk CSV Prediction]
    M --> P[Risk Reports]
```

## Exploratory Data Analysis

The analysis explores customer repayment behavior,
credit utilization, credit limits, age groups
and historical default patterns.

### Customer Default Distribution

![Default Distribution](reports/01_default_distribution.png)

### Correlation Analysis

![Correlation Heatmap](reports/04_correlation_heatmap.png)

### Repayment Risk Analysis

![Repayment Risk](reports/05_repayment_risk.png)

## Feature Engineering

The following 13 financial features were created:

- Average bill amount
- Average payment amount
- Credit utilization
- Average credit utilization
- Delay frequency
- Maximum repayment delay
- Average repayment delay
- Total bill amount
- Total payment amount
- Repayment ratio
- Bill amount trend
- Payment amount trend
- Severe repayment delay

Customer identifiers and demographic variables
were excluded from model training.

## Machine Learning Models

Four classification algorithms were evaluated using
five-fold stratified cross-validation.

| Model | Mean CV ROC-AUC |
|---|---:|
| XGBoost | 0.7853 |
| Random Forest | 0.7812 |
| Decision Tree | 0.7642 |
| Logistic Regression | 0.7640 |

XGBoost was selected based on cross-validation
ROC-AUC performance.

![Model Comparison](reports/07_model_comparison.png)

## Model Performance

The dataset was divided into an 80% training
set and a 20% test set using stratified sampling.

| Metric | Standard | Recall-Focused |
|---|---:|---:|
| Threshold | 0.50 | 0.12 |
| Accuracy | 81.82% | 55.30% |
| Precision | 66.30% | 31.42% |
| Recall | 36.17% | 86.36% |
| F1 Score | 0.4681 | 0.4608 |
| F2 Score | 0.3979 | 0.6399 |
| ROC-AUC | 0.7796 | 0.7796 |

The optimized threshold prioritizes recall to
identify more potentially defaulting customers.

### Business Impact on the Test Dataset

| Outcome | Standard | Optimized |
|---|---:|---:|
| True Positives | 480 | 1,146 |
| False Negatives | 847 | 181 |
| False Positives | 244 | 2,501 |
| True Negatives | 4,429 | 2,172 |

The recall-focused threshold identified 666
additional actual defaulters and reduced missed
defaulters by approximately 78.63%.

This improvement comes at the cost of additional
false positives and increased manual review workload.

These are historical test-set results, not measured
financial savings or production business outcomes.

### ROC Curve

![ROC Curve](reports/09_roc_curve.png)

### Threshold Optimization

![Threshold Optimization](reports/12_threshold_optimization.png)

## Explainable AI

SHAP is used to explain global model behavior
and individual customer risk predictions.

Important risk indicators include:

- Recent repayment status
- Maximum repayment delay
- Delay frequency
- Credit utilization
- Average repayment delay
- Credit limit

![SHAP Feature Importance](reports/13_shap_feature_importance.png)

![SHAP Summary](reports/14_shap_summary.png)

### Individual Customer Explanation

![Customer Explanation](reports/15_customer_risk_explanation.png)

## Interactive Dashboard

The Streamlit application includes eight pages:

1. Executive Overview
2. Customer Analytics
3. Risk Prediction
4. New Customer Prediction
5. Bulk Risk Prediction
6. Model Performance
7. Explainable AI
8. About Project

### Dashboard Features

- Interactive financial KPI cards
- Customer portfolio analysis
- Existing customer risk assessment
- Manual financial input forms
- Bulk CSV prediction
- Adjustable classification thresholds
- Individual SHAP explanations
- Downloadable prediction reports
- Professional banking-inspired interface

## SQL and Database Analytics

MySQL is used to demonstrate structured financial
data storage and business analytics.

SQL queries include:

- Portfolio-level default analysis
- Repayment behavior analysis
- Credit limit segmentation
- Customer risk segmentation
- Credit utilization analysis
- Customer ranking using window functions

SQL scripts are available in:

`src/banking_analytics.sql`

## Project Structure

```text
CreditGuard-AI/
├── .streamlit/
│   └── config.toml
├── dashboard/
│   └── advanced_prediction.py
├── data/
├── models/
├── reports/
├── src/
│   ├── data_loader.py
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── database.py
│   ├── banking_analytics.sql
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   ├── model_optimization.py
│   ├── explainable_ai.py
│   └── prediction_engine.py
├── tests/
│   └── test_prediction_engine.py
├── .env.example
├── .gitignore
├── app.py
├── requirements.txt
└── README.md
```

## Installation and Setup

Python 3.11 is recommended.

Download or clone the repository and open
the project directory in your terminal.

### Create a Virtual Environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Prepare Dataset

Download the original dataset from the UCI
Machine Learning Repository if it is not included.

Save it as:

`data/credit_card_default.xls`

### Reproduce the Machine Learning Pipeline

```bash
python src/data_loader.py
python src/data_preprocessing.py
python src/eda.py
python src/feature_engineering.py
python src/model_training.py
python src/model_evaluation.py
python src/model_optimization.py
python src/explainable_ai.py
```

### Optional MySQL Integration

Create a MySQL database named `creditguard_db`.

Copy `.env.example` to `.env` and configure
your local database credentials.

```bash
python src/database.py
```

Never commit actual database credentials.

### Launch Dashboard

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Automated Testing

Run the automated prediction engine tests:

```bash
python -m pytest tests/ -v -p no:cacheprovider
```

Local testing results:

- Total tests: 15
- Passed: 15
- Failed: 0

Tests cover feature engineering consistency,
prediction scores, threshold behavior,
invalid input handling and bulk prediction.

## Responsible AI and Limitations

- The model uses historical Taiwanese credit card data.
- Generalization to other countries and modern banking
  portfolios has not been established.
- Model scores are not calibrated probabilities.
- Excluding demographic variables does not guarantee
  fairness or eliminate proxy discrimination.
- Recall optimization increases false positives.
- SHAP explanations describe model behavior,
  not causal relationships.
- The application is an educational decision-support
  prototype, not a production lending system.
- Independent validation, fairness assessment and
  regulatory review are required before real-world use.

## Future Enhancements

- Probability calibration
- Fairness and subgroup performance evaluation
- Model monitoring and drift detection
- REST API integration
- Automated CI/CD pipelines
- Cloud deployment

## Author

**Buyyakar Harshith Raj**

B.Tech Computer Science and Engineering
Artificial Intelligence and Machine Learning | 2026

Interests: Machine Learning, Data Analytics,
Artificial Intelligence and Backend Development.

---

If you find this project useful, consider
giving the repository a star.
