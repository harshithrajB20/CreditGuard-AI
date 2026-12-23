
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import shap

from src.prediction_engine import (
    predict_customer,
    model,
    feature_names,
    optimal_threshold,
    REQUIRED_COLUMNS
)


@st.cache_resource
def get_explainer():
    return shap.TreeExplainer(model)


# ==========================================
# THRESHOLD SELECTION
# ==========================================

def select_threshold(key):

    mode = st.radio(
        "Classification Mode",
        [
            "Standard Classification",
            "Recall-Focused Screening",
            "Custom Threshold"
        ],
        key=f"{key}_mode"
    )

    if mode == "Standard Classification":
        return 0.50

    if mode == "Recall-Focused Screening":
        return optimal_threshold

    return st.slider(
        "Decision Threshold",
        min_value=0.01,
        max_value=0.99,
        value=0.50,
        step=0.01,
        key=f"{key}_threshold"
    )


# ==========================================
# MANUAL CUSTOMER PREDICTION
# ==========================================

def manual_prediction_page():

    st.title("New Customer Risk Assessment")

    st.caption(
        "Enter six months of financial history "
        "to generate an AI-powered risk assessment."
    )

    threshold = select_threshold("manual")

    with st.form("new_customer_form"):

        st.subheader("Credit Information")

        credit_limit = st.number_input(
            "Credit Limit (NT$)",
            min_value=1,
            value=50000,
            step=1000
        )

        st.subheader("Six-Month Financial History")

        st.caption(
            "Month 1 is the most recent month. "
            "Month 6 is the oldest."
        )

        st.info(
            "Repayment status: positive values indicate "
            "months of delay. Non-positive codes follow "
            "the original dataset encoding."
        )

        customer = {
            "credit_limit": credit_limit
        }

        for i in range(1, 7):

            st.markdown(f"**Month {i}**")

            c1, c2, c3 = st.columns(3)

            customer[f"pay_{i}"] = c1.number_input(
                "Repayment Status",
                min_value=-2,
                max_value=8,
                value=0,
                step=1,
                key=f"delay_{i}"
            )

            customer[f"bill_amt{i}"] = c2.number_input(
                "Bill Amount (NT$)",
                value=10000,
                step=500,
                key=f"bill_{i}"
            )

            customer[f"pay_amt{i}"] = c3.number_input(
                "Payment Amount (NT$)",
                min_value=0,
                value=5000,
                step=500,
                key=f"payment_{i}"
            )

        submitted = st.form_submit_button(
            "Generate Risk Assessment",
            type="primary"
        )

    if submitted:

        try:

            results, features = predict_customer(
                [customer],
                threshold=threshold
            )

            st.session_state["manual_result"] = {
                "results": results,
                "features": features,
                "customer": customer.copy()
            }

        except Exception as error:

            st.session_state.pop(
                "manual_result", None
            )

            st.error(str(error))

    if "manual_result" not in st.session_state:
        return

    saved = st.session_state["manual_result"]

    results = saved["results"]
    features = saved["features"]

    score = float(
        results["Default_Score"].iloc[0]
    )

    used_threshold = float(
        results["Decision_Threshold"].iloc[0]
    )

    flagged = bool(
        results["Prediction"].iloc[0]
    )

    st.divider()
    st.subheader("Risk Assessment Results")

    st.caption(
        "Results reflect the last submitted assessment."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Default Score",
        f"{score:.2%}"
    )

    c2.metric(
        "Decision Threshold",
        f"{used_threshold:.2f}"
    )

    c3.metric(
        "Delayed Months",
        int(features["delay_frequency"].iloc[0])
    )

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score * 100,
        number={"suffix": "%"},
        title={"text": "Customer Default Score"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#2563eb"},
            "steps": [
                {
                    "range": [
                        0, used_threshold * 100
                    ],
                    "color": "#dcfce7"
                },
                {
                    "range": [
                        used_threshold * 100, 100
                    ],
                    "color": "#fee2e2"
                }
            ],
            "threshold": {
                "line": {
                    "color": "#ef4444",
                    "width": 4
                },
                "value": used_threshold * 100
            }
        }
    ))

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    if flagged:
        st.warning(
            "Customer flagged for manual review."
        )
    else:
        st.success(
            "Customer not flagged at this threshold."
        )

    # Individual SHAP explanation

    st.subheader("AI Risk Explanation")

    explanation = get_explainer()(features)

    contributions = pd.DataFrame({
        "Feature": feature_names,
        "Feature_Value": features.iloc[0].values,
        "SHAP_Value": explanation.values[0]
    })

    contributions["Absolute_Impact"] = (
        contributions["SHAP_Value"].abs()
    )

    contributions = contributions.sort_values(
        "Absolute_Impact",
        ascending=False
    )

    contributions["Impact"] = np.where(
        contributions["SHAP_Value"] >= 0,
        "Increases Score",
        "Decreases Score"
    )

    fig = px.bar(
        contributions.head(10),
        x="SHAP_Value",
        y="Feature",
        color="Impact",
        orientation="h",
        color_discrete_map={
            "Increases Score": "#ef4444",
            "Decreases Score": "#2563eb"
        },
        title="Top Factors Influencing Risk"
    )

    fig.update_yaxes(autorange="reversed")

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        contributions.head(10),
        hide_index=True,
        use_container_width=True
    )

    # Downloadable assessment

    report = pd.concat(
        [
            pd.DataFrame([saved["customer"]]),
            results.reset_index(drop=True)
        ],
        axis=1
    )

    st.download_button(
        "Download Customer Risk Report",
        data=report.to_csv(index=False),
        file_name="customer_risk_report.csv",
        mime="text/csv"
    )

    st.download_button(
        "Download SHAP Explanation",
        data=contributions.to_csv(index=False),
        file_name="customer_shap_explanation.csv",
        mime="text/csv"
    )

    st.info(
        "Model scores are not calibrated probabilities. "
        "SHAP values explain model contributions in "
        "log-odds. This educational prototype must not "
        "be used for automated lending decisions."
    )


# ==========================================
# BULK CUSTOMER PREDICTION
# ==========================================

def bulk_prediction_page():

    st.title("Bulk Customer Risk Prediction")

    st.caption(
        "Upload customer financial records "
        "and generate batch risk assessments."
    )

    threshold = select_threshold("bulk")

    # Downloadable sample template

    sample = {
        "credit_limit": 50000
    }

    for i in range(1, 7):

        sample[f"pay_{i}"] = 0
        sample[f"bill_amt{i}"] = 10000
        sample[f"pay_amt{i}"] = 5000

    template = pd.DataFrame(
        [sample]
    )[REQUIRED_COLUMNS]

    st.download_button(
        "Download Sample CSV Template",
        data=template.to_csv(index=False),
        file_name="customer_prediction_template.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload Customer CSV File",
        type=["csv"]
    )

    if uploaded_file is None:

        st.info(
            "Download the sample template, add customer "
            "records and upload the completed CSV file."
        )

        return

    try:

        data = pd.read_csv(uploaded_file)

        if data.empty:
            st.warning("The uploaded CSV is empty.")
            return

        if len(data) > 100000:
            st.error(
                "Please upload no more than "
                "100,000 records per batch."
            )
            return

        st.subheader("Uploaded Data Preview")

        st.dataframe(
            data.head(10),
            use_container_width=True,
            hide_index=True
        )

        st.write(
            f"Total uploaded records: {len(data):,}"
        )

        missing = [
            col for col in REQUIRED_COLUMNS
            if col not in data.columns
        ]

        if missing:

            st.error(
                f"Missing required columns: {missing}"
            )

            return

        if st.button(
            "Generate Bulk Predictions",
            type="primary"
        ):

            with st.spinner(
                "Analyzing customer records..."
            ):

                results, _ = predict_customer(
                    data,
                    threshold=threshold
                )

                output = pd.concat(
                    [
                        data.reset_index(drop=True),
                        results.reset_index(drop=True)
                    ],
                    axis=1
                )

            total = len(results)

            flagged = int(
                results["Prediction"].sum()
            )

            not_flagged = total - flagged

            st.subheader("Portfolio Screening Results")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Total Customers",
                f"{total:,}"
            )

            c2.metric(
                "Flagged Customers",
                f"{flagged:,}"
            )

            c3.metric(
                "Not Flagged",
                f"{not_flagged:,}"
            )

            c4.metric(
                "Flagged Rate",
                f"{flagged / total:.2%}"
            )

            distribution = pd.DataFrame({
                "Risk Status": [
                    "Flagged for Review",
                    "Not Flagged"
                ],
                "Customers": [
                    flagged,
                    not_flagged
                ]
            })

            fig = px.pie(
                distribution,
                names="Risk Status",
                values="Customers",
                hole=0.55,
                color="Risk Status",
                color_discrete_map={
                    "Flagged for Review": "#ef4444",
                    "Not Flagged": "#2563eb"
                },
                title="Portfolio Risk Distribution"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            fig = px.histogram(
                results,
                x="Default_Score_Percentage",
                nbins=30,
                title="Customer Default Score Distribution"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.subheader("Prediction Results")

            output = output.sort_values(
                "Default_Score",
                ascending=False
            )

            st.dataframe(
                output,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download All Predictions",
                data=output.to_csv(index=False),
                file_name="bulk_risk_predictions.csv",
                mime="text/csv",
                on_click="ignore"
            )

            st.download_button(
                "Download Flagged Customers",
                data=output[
                    output["Prediction"] == 1
                ].to_csv(index=False),
                file_name="flagged_customers.csv",
                mime="text/csv",
                on_click="ignore"
            )

            st.success(
                "Bulk risk prediction completed."
            )

            st.caption(
                "Flagged rate is a screening result, "
                "not an observed default rate."
            )

    except Exception as error:

        st.error(
            f"Unable to process CSV: {error}"
        )
