
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import shap
from dashboard.advanced_prediction import (
    manual_prediction_page,
    bulk_prediction_page
)
# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CreditGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

# ==========================================
# CUSTOM STYLING
# ==========================================


st.markdown("""
<style>

/* Main dashboard */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1600px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #111E33;
    border-right: 1px solid #263852;
}

/* KPI cards */
[data-testid="stMetric"] {
    background: linear-gradient(
        145deg, #172840, #101D30
    );
    border: 1px solid #293C57;
    border-radius: 14px;
    padding: 20px;
    box-shadow: 0 4px 14px rgba(0,0,0,0.15);
}

/* KPI labels */
[data-testid="stMetricLabel"] {
    color: #94A3B8;
    font-weight: 500;
}

/* KPI values */
[data-testid="stMetricValue"] {
    color: #F1F5F9;
    font-weight: 700;
}

/* Headings */
h1 {
    color: #F1F5F9 !important;
    font-weight: 700 !important;
    letter-spacing: -0.8px;
}

h2, h3 {
    color: #E2E8F0 !important;
    font-weight: 600 !important;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button {
    border-radius: 8px;
    font-weight: 600;
    border: 1px solid #334E70;
    transition: all 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    border-color: #38BDF8;
    color: #38BDF8;
}

/* Data tables */
[data-testid="stDataFrame"] {
    border: 1px solid #293C57;
    border-radius: 10px;
    overflow: hidden;
}

/* Forms */
[data-testid="stForm"] {
    background-color: #111E33;
    border: 1px solid #293C57;
    border-radius: 14px;
    padding: 20px;
}

/* Charts */
[data-testid="stPlotlyChart"] {
    border: 1px solid #293C57;
    border-radius: 12px;
    padding: 8px;
}

/* Horizontal dividers */
hr {
    border-color: #293C57 !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD DATA AND MODELS
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv(
        DATA_DIR / "cleaned_credit_data.csv"
    )

@st.cache_data
def load_engineered_data():
    return pd.read_csv(
        DATA_DIR / "engineered_credit_data.csv"
    )

@st.cache_resource
def load_model():
    return joblib.load(
        MODEL_DIR / "best_model.pkl"
    )

@st.cache_resource
def load_explainer():
    return shap.TreeExplainer(load_model())

df = load_data()
engineered_df = load_engineered_data()
model = load_model()

feature_names = joblib.load(
    MODEL_DIR / "feature_names.pkl"
)

optimal_threshold = joblib.load(
    MODEL_DIR / "optimal_threshold.pkl"
)

comparison = pd.read_csv(
    REPORT_DIR / "model_comparison.csv"
)

metrics = pd.read_csv(
    REPORT_DIR / "test_metrics.csv"
)

# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🛡️ CreditGuard AI")

st.sidebar.caption(
    "Intelligent Banking Risk Analytics"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Executive Overview",
        "Customer Analytics",
        "Risk Prediction",
        "New Customer Prediction",
        "Bulk Risk Prediction",
        "Model Performance",
        "Explainable AI",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.success("XGBoost Model Loaded")

st.sidebar.write(
    f"Dataset: {len(df):,} customers"
)

st.sidebar.write(
    f"Model Features: {len(feature_names)}"
)

st.sidebar.write(
    f"Model ROC-AUC: "
    f"{metrics['ROC-AUC'].iloc[0]:.4f}"
)

st.sidebar.write(
    f"Optimized Threshold: "
    f"{optimal_threshold:.2f}"
)

st.sidebar.caption(
    "Developed by Buyyakar Harshith Raj"
)

# ==========================================
# EXECUTIVE OVERVIEW
# ==========================================

if page == "Executive Overview":

    st.title("Executive Banking Overview")

    st.caption(
        "Credit card portfolio and default risk analytics"
    )

    total = len(df)
    defaults = int(df["default"].sum())
    non_defaults = total - defaults
    default_rate = df["default"].mean() * 100

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", f"{total:,}")
    c2.metric("Defaulted Customers", f"{defaults:,}")
    c3.metric("Default Rate", f"{default_rate:.2f}%")
    c4.metric(
        "Average Credit Limit",
        f"NT${df['credit_limit'].mean():,.0f}"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        distribution = pd.DataFrame({
            "Status": ["No Default", "Default"],
            "Customers": [non_defaults, defaults]
        })

        fig = px.pie(
            distribution,
            names="Status",
            values="Customers",
            hole=0.55,
            title="Customer Default Distribution",
            color="Status",
            color_discrete_map={
                "No Default": "#2563eb",
                "Default": "#ef4444"
            }
        )

        st.plotly_chart(
            fig, use_container_width=True
        )

    with right:

        fig = px.histogram(
            df,
            x="credit_limit",
            nbins=40,
            title="Credit Limit Distribution",
            labels={
                "credit_limit": "Credit Limit (NT$)"
            }
        )

        st.plotly_chart(
            fig, use_container_width=True
        )

    repayment = (
        df.groupby("pay_1")["default"]
        .agg(["count", "mean"])
        .reset_index()
    )

    repayment["Default Rate"] = (
        repayment["mean"] * 100
    )

    fig = px.bar(
        repayment,
        x="pay_1",
        y="Default Rate",
        color="Default Rate",
        hover_data=["count"],
        title="Default Rate by Latest Repayment Status",
        color_continuous_scale="Reds",
        labels={
            "pay_1": "Repayment Status",
            "Default Rate": "Default Rate (%)"
        }
    )

    st.plotly_chart(
        fig, use_container_width=True
    )

# ==========================================
# CUSTOMER ANALYTICS
# ==========================================

elif page == "Customer Analytics":

    st.title("Customer Portfolio Analytics")

    minimum = int(df["credit_limit"].min())
    maximum = int(df["credit_limit"].max())

    selected_range = st.slider(
        "Credit Limit Range (NT$)",
        minimum,
        maximum,
        (minimum, maximum)
    )

    filtered = df[
        df["credit_limit"].between(
            selected_range[0],
            selected_range[1]
        )
    ].copy()

    if filtered.empty:
        st.warning("No customers match this range.")
        st.stop()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Selected Customers",
        f"{len(filtered):,}"
    )

    c2.metric(
        "Default Rate",
        f"{filtered['default'].mean():.2%}"
    )

    c3.metric(
        "Average Credit Limit",
        f"NT${filtered['credit_limit'].mean():,.0f}"
    )

    filtered["Credit Segment"] = pd.cut(
        filtered["credit_limit"],
        bins=[0, 50000, 200000, 500000, np.inf],
        labels=["Low", "Medium", "High", "Premium"],
        right=False
    )

    segment = (
        filtered.groupby(
            "Credit Segment",
            observed=True
        )["default"]
        .agg(["count", "mean"])
        .reset_index()
    )

    segment["Default Rate"] = segment["mean"] * 100

    fig = px.bar(
        segment,
        x="Credit Segment",
        y="Default Rate",
        color="Credit Segment",
        hover_data=["count"],
        title="Credit Segment Risk Analysis"
    )

    st.plotly_chart(
        fig, use_container_width=True
    )

    st.subheader("Customer Records")

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Filtered Customer Data",
        data=filtered.to_csv(index=False),
        file_name="customer_analytics.csv",
        mime="text/csv"
    )

# ==========================================
# CUSTOMER RISK PREDICTION
# ==========================================

elif page == "Risk Prediction":

    st.title("AI Customer Risk Prediction")

    st.caption(
        "Evaluate historical customer records "
        "using the trained XGBoost model."
    )

    customer_id = st.selectbox(
        "Select Customer ID",
        df["id"].tolist()
    )

    position = int(
        np.flatnonzero(
            df["id"].to_numpy() == customer_id
        )[0]
    )

    customer = engineered_df.iloc[
        [position]
    ][feature_names]

    raw_customer = df.iloc[position]

    mode = st.radio(
        "Classification Mode",
        [
            "Standard Classification",
            "Recall-Focused Screening",
            "Custom Threshold"
        ]
    )

    if mode == "Standard Classification":
        threshold = 0.50

    elif mode == "Recall-Focused Screening":
        threshold = float(optimal_threshold)

    else:
        threshold = st.slider(
            "Decision Threshold",
            0.01,
            0.99,
            0.50,
            0.01
        )

    probability = float(
        model.predict_proba(customer)[0, 1]
    )

    flagged = probability >= threshold

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Credit Limit",
        f"NT${raw_customer['credit_limit']:,.0f}"
    )

    c2.metric(
        "Latest Bill",
        f"NT${raw_customer['bill_amt1']:,.0f}"
    )

    c3.metric(
        "Delayed Months",
        int(customer["delay_frequency"].iloc[0])
    )

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,
        number={"suffix": "%"},
        title={"text": "Model Default Score"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#2563eb"},
            "steps": [
                {
                    "range": [0, threshold * 100],
                    "color": "#dcfce7"
                },
                {
                    "range": [threshold * 100, 100],
                    "color": "#fee2e2"
                }
            ],
            "threshold": {
                "line": {
                    "color": "red",
                    "width": 4
                },
                "value": threshold * 100
            }
        }
    ))

    st.plotly_chart(
        fig, use_container_width=True
    )

    if flagged:
        st.warning("Customer flagged for manual review.")
    else:
        st.success("Customer not flagged at this threshold.")

    st.write(f"Decision threshold: {threshold:.2f}")

    st.subheader("Individual AI Explanation")

    explainer = load_explainer()

    explanation = explainer(customer)

    contributions = pd.DataFrame({
        "Feature": feature_names,
        "SHAP Value": explanation.values[0]
    })

    contributions["Absolute Impact"] = (
        contributions["SHAP Value"].abs()
    )

    contributions = contributions.sort_values(
        "Absolute Impact",
        ascending=False
    ).head(10)

    contributions["Impact"] = np.where(
        contributions["SHAP Value"] > 0,
        "Increases Score",
        "Decreases Score"
    )

    fig = px.bar(
        contributions,
        x="SHAP Value",
        y="Feature",
        color="Impact",
        orientation="h",
        color_discrete_map={
            "Increases Score": "#ef4444",
            "Decreases Score": "#2563eb"
        },
        title="Top Factors Influencing Prediction"
    )

    fig.update_yaxes(autorange="reversed")

    st.plotly_chart(
        fig, use_container_width=True
    )

    st.info(
        "SHAP values explain contributions in log-odds. "
        "Scores are not calibrated probabilities. "
        "Historical records may include training samples. "
        "This is an educational screening prototype, "
        "not an automated lending decision system."
    )

# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "New Customer Prediction":

    manual_prediction_page()


elif page == "Bulk Risk Prediction":

    bulk_prediction_page()
elif page == "Model Performance":

    st.title("Machine Learning Performance")

    st.caption(
        "Evaluation of four classification algorithms"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Accuracy",
        f"{metrics['Accuracy'].iloc[0]:.2%}"
    )

    c2.metric(
        "Precision",
        f"{metrics['Precision'].iloc[0]:.2%}"
    )

    c3.metric(
        "Recall",
        f"{metrics['Recall'].iloc[0]:.2%}"
    )

    c4.metric(
        "ROC-AUC",
        f"{metrics['ROC-AUC'].iloc[0]:.4f}"
    )

    fig = px.bar(
        comparison,
        x="Model",
        y="CV_ROC_AUC",
        color="Model",
        title="Cross-Validation Model Comparison"
    )

    fig.update_yaxes(range=[0, 1])

    st.plotly_chart(
        fig, use_container_width=True
    )

    st.dataframe(
        comparison,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Threshold Optimization")

    optimization = pd.read_csv(
        REPORT_DIR / "optimization_comparison.csv",
        index_col=0
    )

    st.dataframe(
        optimization.style.format("{:.4f}"),
        use_container_width=True
    )

    st.warning(
        "Recall-focused screening improves detection "
        "but increases false positives and reduces precision."
    )

    left, right = st.columns(2)

    with left:
        st.image(
            str(REPORT_DIR / "08_confusion_matrix.png"),
            caption="Standard Confusion Matrix"
        )

        st.image(
            str(REPORT_DIR / "10_precision_recall_curve.png"),
            caption="Precision-Recall Curve"
        )

    with right:
        st.image(
            str(REPORT_DIR / "09_roc_curve.png"),
            caption="ROC Curve"
        )

        st.image(
            str(REPORT_DIR / "12_threshold_optimization.png"),
            caption="Threshold Optimization"
        )

# ==========================================
# EXPLAINABLE AI
# ==========================================

elif page == "Explainable AI":

    st.title("Explainable Artificial Intelligence")

    st.write(
        "Understand the financial factors influencing "
        "the XGBoost credit default predictions."
    )

    importance = pd.read_csv(
        REPORT_DIR / "shap_feature_importance.csv"
    )

    fig = px.bar(
        importance.head(15),
        x="Mean_Absolute_SHAP",
        y="Feature",
        orientation="h",
        color="Mean_Absolute_SHAP",
        title="Global SHAP Feature Importance"
    )

    fig.update_yaxes(autorange="reversed")

    st.plotly_chart(
        fig, use_container_width=True
    )

    st.subheader("Global Model Explanation")

    st.image(
        str(REPORT_DIR / "14_shap_summary.png")
    )

    st.subheader("Example Customer Explanation")

    st.image(
        str(REPORT_DIR / "15_customer_risk_explanation.png")
    )

    st.caption(
        "SHAP explains model behaviour, not causation."
    )

# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.title("About CreditGuard AI")

    st.markdown("""
    ### AI-Powered Banking Customer Risk Analytics

    CreditGuard AI is an end-to-end machine learning
    and banking analytics portfolio project.

    ### Project Capabilities

    - Customer data cleaning and preprocessing
    - Exploratory data analysis
    - MySQL database integration
    - Advanced SQL business analytics
    - Financial feature engineering
    - Machine learning model comparison
    - Credit default prediction
    - Decision threshold optimization
    - Explainable AI using SHAP
    - Interactive banking dashboard

    ### Technology Stack

    Python, Pandas, NumPy, MySQL, SQLAlchemy,
    Scikit-learn, XGBoost, SHAP, Plotly, Streamlit

    ### Dataset

    UCI Default of Credit Card Clients Dataset.
    Historical Taiwanese credit card customer records.

    ### Developer

    **Buyyakar Harshith Raj**

    B.Tech Computer Science and Engineering — AI/ML

    ### Disclaimer

    This project is an educational prototype.
    It is not intended for real-world credit approval,
    rejection or automated financial decisions.
    """)
