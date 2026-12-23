
from pathlib import Path

import pytest
import pandas as pd
import numpy as np

from src.prediction_engine import (
    prepare_features,
    predict_customer,
    feature_names,
    optimal_threshold
)

BASE_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture
def sample_customer():

    return {
        "credit_limit": 50000,

        "pay_1": 2,
        "pay_2": 2,
        "pay_3": 1,
        "pay_4": 0,
        "pay_5": 0,
        "pay_6": 0,

        "bill_amt1": 45000,
        "bill_amt2": 42000,
        "bill_amt3": 40000,
        "bill_amt4": 38000,
        "bill_amt5": 35000,
        "bill_amt6": 30000,

        "pay_amt1": 1000,
        "pay_amt2": 1500,
        "pay_amt3": 2000,
        "pay_amt4": 2500,
        "pay_amt5": 3000,
        "pay_amt6": 3500
    }


# Test 1: Correct feature count

def test_feature_count(sample_customer):

    features = prepare_features(
        [sample_customer]
    )

    assert features.shape == (1, 32)


# Test 2: Correct feature order

def test_feature_order(sample_customer):

    features = prepare_features(
        [sample_customer]
    )

    assert list(features.columns) == list(
        feature_names
    )


# Test 3: No missing values

def test_no_missing_values(sample_customer):

    features = prepare_features(
        [sample_customer]
    )

    assert features.isnull().sum().sum() == 0

    assert np.isfinite(
        features.to_numpy()
    ).all()


# Test 4: Valid prediction score

def test_prediction_range(sample_customer):

    results, _ = predict_customer(
        [sample_customer]
    )

    score = results["Default_Score"].iloc[0]

    assert 0 <= score <= 1


# Test 5: Known customer prediction

def test_known_prediction(sample_customer):

    results, _ = predict_customer(
        [sample_customer],
        threshold=optimal_threshold
    )

    score = results["Default_Score"].iloc[0]

    assert score == pytest.approx(
        0.640712,
        abs=0.0001
    )


# Test 6: Threshold classification

def test_threshold_classification(
    sample_customer
):

    results, _ = predict_customer(
        [sample_customer],
        threshold=0.12
    )

    assert results["Prediction"].iloc[0] == 1

    assert (
        results["Risk_Status"].iloc[0]
        == "Flagged for Review"
    )


# Test 7: Threshold does not change score

def test_threshold_score_consistency(
    sample_customer
):

    standard, _ = predict_customer(
        [sample_customer],
        threshold=0.50
    )

    optimized, _ = predict_customer(
        [sample_customer],
        threshold=0.12
    )

    assert (
        standard["Default_Score"].iloc[0]
        == optimized["Default_Score"].iloc[0]
    )


# Test 8: Missing required input

def test_missing_column(sample_customer):

    sample_customer.pop("credit_limit")

    with pytest.raises(ValueError):

        prepare_features([sample_customer])


# Test 9: Invalid credit limit

def test_invalid_credit_limit(
    sample_customer
):

    sample_customer["credit_limit"] = 0

    with pytest.raises(ValueError):

        prepare_features([sample_customer])


# Test 10: Negative payment amount

def test_negative_payment(sample_customer):

    sample_customer["pay_amt1"] = -500

    with pytest.raises(ValueError):

        prepare_features([sample_customer])


# Test 11: Invalid repayment status

def test_invalid_repayment_status(
    sample_customer
):

    sample_customer["pay_1"] = 10

    with pytest.raises(ValueError):

        prepare_features([sample_customer])


# Test 12: Invalid threshold

def test_invalid_threshold(sample_customer):

    with pytest.raises(ValueError):

        predict_customer(
            [sample_customer],
            threshold=1.5
        )


# Test 13: Missing numeric value

def test_invalid_numeric_value(
    sample_customer
):

    sample_customer["bill_amt1"] = np.nan

    with pytest.raises(ValueError):

        prepare_features([sample_customer])


# Test 14: Bulk customer prediction

def test_bulk_prediction(sample_customer):

    customers = [
        sample_customer.copy()
        for _ in range(10)
    ]

    results, features = predict_customer(
        customers
    )

    assert len(results) == 10

    assert features.shape == (10, 32)

    assert results["Default_Score"].between(
        0, 1
    ).all()


# Test 15: Training feature consistency

def test_training_feature_consistency():

    raw = pd.read_csv(
        BASE_DIR / "data" /
        "cleaned_credit_data.csv"
    )

    engineered = pd.read_csv(
        BASE_DIR / "data" /
        "engineered_credit_data.csv"
    )

    recreated = prepare_features(raw)

    np.testing.assert_allclose(
        recreated.to_numpy(),
        engineered[feature_names].to_numpy(),
        rtol=1e-7,
        atol=1e-8
    )
