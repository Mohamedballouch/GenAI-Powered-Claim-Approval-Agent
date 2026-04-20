"""Tests for data preprocessing."""

import pandas as pd
import pytest

from src.data.preprocess import (
    add_date_features,
    clean_text,
    drop_weak_columns,
    parse_dates,
    preprocess,
)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Minimal claim-like DataFrame for unit tests."""
    return pd.DataFrame(
        {
            "policyStartDate": ["01/01/2023", "15/06/2023"],
            "policyEndDate": ["01/01/2024", "15/06/2024"],
            "purchaseDate": ["01/11/2022", "01/01/2023"],
            "excessFee": [50.0, 100.0],
            "rrp": [500.0, 1000.0],
            "balanceRRP": [450.0, 900.0],
            "issueDesc": ["  screen cracked  ", None],
            "status": ["Completed", "Declined"],
            "deviceCost": [0, 0],
            "make": ["WUAWEI", "WUAWEI"],
            "relationship": ["self", "self"],
            "smashed": [None, None],
            "frontOrBackCamera": [None, None],
            "other": [None, None],
            "coverage": ["ADLD", "ADLD/THEFT"],
            "productCode": ["P01", "P02"],
            "policyStatus": ["Active", "Active"],
            "deviceType": ["Phone", "Tablet"],
            "channel": ["Online Portal", "Email"],
            "claimType": ["Accidental Damage", "Theft"],
            "country": ["NL", "SE"],
            "oldBalanceRRP": [0.0, 0.0],
            "turnOnOff": [1.0, 0.0],
            "touchScreen": [1.0, None],
            "frontCamera": [1.0, 0.0],
            "backCamera": [1.0, 0.0],
            "audio": [1.0, 1.0],
            "mic": [1.0, 1.0],
            "buttons": [1.0, 1.0],
            "connection": [1.0, 1.0],
            "charging": [1.0, 0.0],
        }
    )


def test_parse_dates(sample_df):
    df = parse_dates(sample_df.copy())
    assert pd.api.types.is_datetime64_any_dtype(df["policyStartDate"])
    assert pd.api.types.is_datetime64_any_dtype(df["policyEndDate"])


def test_add_date_features(sample_df):
    df = parse_dates(sample_df.copy())
    df = add_date_features(df)
    assert "policy_duration_days" in df.columns
    assert "days_purchase_to_policy" in df.columns
    assert df["policy_duration_days"].iloc[0] == 365


def test_drop_weak_columns(sample_df):
    df = drop_weak_columns(sample_df.copy())
    for col in ["deviceCost", "make", "relationship", "smashed", "frontOrBackCamera", "other"]:
        assert col not in df.columns


def test_clean_text():
    s = pd.Series(["  hello world  ", None, "ok"])
    result = clean_text(s)
    assert result.iloc[0] == "hello world"
    assert result.iloc[1] == ""


def test_preprocess_full(sample_df):
    df = preprocess(sample_df)
    # Weak columns should be gone
    assert "deviceCost" not in df.columns
    # Raw dates should be gone
    assert "policyStartDate" not in df.columns
    # Derived date features should be present
    assert "policy_duration_days" in df.columns
    # Text should be cleaned
    assert df["issueDesc"].iloc[0] == "screen cracked"
