"""Leak-free scikit-learn feature engineering & preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES

ENGINEERED_FEATURES = [
    "loan_to_income_ratio",
    "monthly_payment_est",
    "payment_to_income_ratio",
    "delinquency_rate_per_year",
    "high_utilization_flag",
    "inquiries_per_account",
    "income_missing_flag",
]

ALL_NUMERIC_FEATURES = NUMERIC_FEATURES + ENGINEERED_FEATURES


def compute_monthly_payment(loan_amount: np.ndarray, annual_rate_pct: np.ndarray, term_months: np.ndarray) -> np.ndarray:
    """Standard amortizing monthly loan payment formula."""
    r = np.maximum(annual_rate_pct, 0.01) / 100.0 / 12.0
    n = np.maximum(term_months, 1.0)
    factor = np.power(1.0 + r, n)
    return loan_amount * (r * factor) / np.maximum(factor - 1.0, 1e-9)


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Row-wise domain feature engineering (zero cross-row leakage)."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "CreditFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

        income_missing = df["annual_income_usd"].isna().astype(float)
        safe_income = df["annual_income_usd"].to_numpy(dtype=float)
        loan_amt = df["loan_amount_usd"].to_numpy(dtype=float)
        rate = df["interest_rate_pct"].to_numpy(dtype=float)
        term = df["loan_term_months"].to_numpy(dtype=float)
        hist_yrs = df["credit_history_years"].to_numpy(dtype=float)
        delinq = df["delinquencies_2yr"].to_numpy(dtype=float)
        util = df["credit_utilization_pct"].to_numpy(dtype=float)
        inq = df["inquiries_6mo"].to_numpy(dtype=float)
        accts = np.maximum(df["num_open_accounts"].to_numpy(dtype=float), 1.0)

        monthly_pmt = compute_monthly_payment(loan_amt, rate, term)
        with np.errstate(divide="ignore", invalid="ignore"):
            lti = np.where(safe_income > 0, loan_amt / safe_income, np.nan)
            pti = np.where(safe_income > 0, monthly_pmt / (safe_income / 12.0), np.nan)
            delinq_rate = np.where(hist_yrs > 0, delinq / np.maximum(hist_yrs, 0.5), np.nan)

        df["loan_to_income_ratio"] = lti
        df["monthly_payment_est"] = monthly_pmt
        df["payment_to_income_ratio"] = pti
        df["delinquency_rate_per_year"] = delinq_rate
        df["high_utilization_flag"] = (util >= 75.0).astype(float)
        df["inquiries_per_account"] = inq / accts
        df["income_missing_flag"] = income_missing.to_numpy(dtype=float)
        return df


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, ALL_NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
