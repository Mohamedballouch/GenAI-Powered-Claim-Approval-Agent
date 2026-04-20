"""Data loading and preprocessing for the claim dataset."""

import numpy as np
import pandas as pd
from pathlib import Path


# Columns identified in EDA as near-constant or excessively missing
DROP_COLUMNS = [
    "deviceCost",        # all zeros
    "make",              # single value (WUAWEI)
    "relationship",      # single value (self)
    "smashed",           # near-constant + 65% missing
    "frontOrBackCamera", # near-constant + 65% missing
    "other",             # 78% missing
]


def load_data(path: str | Path) -> pd.DataFrame:
    """Load the claim dataset from an Excel file."""
    return pd.read_excel(path)


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Parse mixed-format date columns tolerantly."""
    date_cols = ["policyStartDate", "policyEndDate", "purchaseDate"]
    for col in date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", dayfirst=True)
    return df


def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive duration features from parsed dates."""
    if "policyEndDate" in df.columns and "policyStartDate" in df.columns:
        df["policy_duration_days"] = (
            df["policyEndDate"] - df["policyStartDate"]
        ).dt.days
    if "policyStartDate" in df.columns and "purchaseDate" in df.columns:
        df["days_purchase_to_policy"] = (
            df["policyStartDate"] - df["purchaseDate"]
        ).dt.days
    return df


def drop_weak_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove known low-signal columns."""
    return df.drop(
        columns=[c for c in DROP_COLUMNS if c in df.columns], errors="ignore"
    )


def clean_text(series: pd.Series) -> pd.Series:
    """Basic text cleanup for the issueDesc narrative."""
    return series.fillna("").str.strip()


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full preprocessing pipeline and return a clean DataFrame."""
    df = parse_dates(df.copy())
    df = add_date_features(df)
    df = drop_weak_columns(df)
    df["issueDesc"] = clean_text(df["issueDesc"])

    # Drop raw date columns after feature extraction
    df = df.drop(
        columns=["policyStartDate", "policyEndDate", "purchaseDate"],
        errors="ignore",
    )
    return df
