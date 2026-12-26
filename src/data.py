"""Deterministic synthetic credit application dataset generator & stratified splitter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_PATH = DATA_DIR / "credit_applications.csv"

SEED = 42
N_SAMPLES = 20000

LGD_BY_COLLATERAL: dict[str, float] = {
    "Cash Collateral": 0.20,
    "Secured Property": 0.35,
    "Secured Vehicle": 0.45,
    "Unsecured": 0.75,
}

NUMERIC_FEATURES = [
    "applicant_age",
    "annual_income_usd",
    "employment_years",
    "loan_amount_usd",
    "loan_term_months",
    "interest_rate_pct",
    "debt_to_income_ratio",
    "credit_utilization_pct",
    "credit_history_years",
    "num_open_accounts",
    "delinquencies_2yr",
    "inquiries_6mo",
]

CATEGORICAL_FEATURES = [
    "loan_purpose",
    "collateral_type",
    "region",
]

RAW_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "default_within_12m"


def generate_dataset(n_samples: int = N_SAMPLES, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    applicant_age = np.clip(rng.normal(37, 10.5, size=n_samples), 21, 70).round().astype(int)
    annual_income_usd = np.clip(rng.lognormal(mean=10.05, sigma=0.62, size=n_samples), 6000, 180000).round(2)
    employment_years = np.clip(
        rng.gamma(shape=2.2, scale=2.6, size=n_samples), 0.0, np.maximum(0.5, applicant_age - 18)
    ).round(1)
    credit_history_years = np.clip(
        rng.gamma(shape=2.4, scale=2.9, size=n_samples), 0.2, np.maximum(0.5, applicant_age - 18)
    ).round(1)

    loan_purpose = rng.choice(
        ["SME Working Capital", "Business Expansion", "Equipment", "Education", "Medical", "Personal"],
        size=n_samples,
        p=[0.24, 0.16, 0.14, 0.12, 0.10, 0.24],
    )
    collateral_type = rng.choice(
        ["Secured Property", "Secured Vehicle", "Cash Collateral", "Unsecured"],
        size=n_samples,
        p=[0.26, 0.20, 0.12, 0.42],
    )
    region = rng.choice(
        ["Lagos", "Abuja", "Ibadan", "Port Harcourt", "Kano", "Diaspora"],
        size=n_samples,
        p=[0.36, 0.18, 0.14, 0.12, 0.10, 0.10],
    )

    # Loan amount loosely scaled to income and purpose
    purpose_mult = pd.Series(loan_purpose).map(
        {
            "SME Working Capital": 0.48,
            "Business Expansion": 0.62,
            "Equipment": 0.52,
            "Education": 0.28,
            "Medical": 0.22,
            "Personal": 0.30,
        }
    ).to_numpy()
    loan_amount_usd = np.clip(
        annual_income_usd * purpose_mult * rng.lognormal(0.0, 0.42, size=n_samples),
        1000,
        120000,
    ).round(2)
    loan_term_months = rng.choice([12, 18, 24, 36, 48, 60], size=n_samples, p=[0.18, 0.12, 0.26, 0.24, 0.12, 0.08])

    debt_to_income_ratio = np.clip(rng.beta(2.3, 4.4, size=n_samples) * 0.95, 0.03, 0.92).round(3)
    credit_utilization_pct = np.clip(rng.beta(2.1, 2.7, size=n_samples) * 100.0, 1.0, 99.5).round(1)
    num_open_accounts = np.clip(rng.poisson(5.2, size=n_samples) + 1, 1, 22).astype(int)
    delinquencies_2yr = rng.choice([0, 1, 2, 3, 4, 5], size=n_samples, p=[0.71, 0.16, 0.075, 0.032, 0.015, 0.008])
    inquiries_6mo = np.clip(rng.poisson(1.4, size=n_samples), 0, 10).astype(int)

    # Risk-priced interest rate (still correlated, non-leaky underwriting pricing)
    collateral_rate_adj = pd.Series(collateral_type).map(
        {
            "Cash Collateral": -3.2,
            "Secured Property": -1.5,
            "Secured Vehicle": 0.0,
            "Unsecured": 3.4,
        }
    ).to_numpy()
    interest_rate_pct = np.clip(
        11.5
        + collateral_rate_adj
        + 6.5 * debt_to_income_ratio
        + 0.035 * credit_utilization_pct
        + 1.15 * delinquencies_2yr
        + rng.normal(0.0, 1.8, size=n_samples),
        6.5,
        34.0,
    ).round(2)

    # Nonlinear ground-truth log-odds of default within 12 months
    monthly_rate = (interest_rate_pct / 100.0) / 12.0
    monthly_pmt = loan_amount_usd * (
        monthly_rate * (1 + monthly_rate) ** loan_term_months
    ) / ((1 + monthly_rate) ** loan_term_months - 1)
    pti = monthly_pmt / (annual_income_usd / 12.0)

    collateral_logit = pd.Series(collateral_type).map(
        {
            "Cash Collateral": -1.05,
            "Secured Property": -0.55,
            "Secured Vehicle": -0.10,
            "Unsecured": 0.72,
        }
    ).to_numpy()
    purpose_logit = pd.Series(loan_purpose).map(
        {
            "Equipment": -0.25,
            "Education": -0.20,
            "SME Working Capital": 0.05,
            "Business Expansion": 0.18,
            "Medical": 0.22,
            "Personal": 0.30,
        }
    ).to_numpy()

    logit = (
        -5.05
        + 3.15 * debt_to_income_ratio
        + 0.022 * credit_utilization_pct
        + 0.68 * delinquencies_2yr
        + 0.22 * inquiries_6mo
        - 0.095 * credit_history_years
        - 0.045 * employment_years
        + 2.35 * np.clip(pti, 0.0, 1.5)
        + collateral_logit
        + purpose_logit
        # Nonlinear interaction: high utilization + prior delinquency + high DTI
        + 1.35 * ((credit_utilization_pct > 75) & (delinquencies_2yr >= 1)).astype(float)
        + 0.85 * ((debt_to_income_ratio > 0.45) & (collateral_type == "Unsecured")).astype(float)
        + 0.55 * (credit_history_years < 2.0).astype(float)
        + rng.normal(0.0, 0.35, size=n_samples)
    )
    probs = 1.0 / (1.0 + np.exp(-np.clip(logit, -15, 15)))
    target = (rng.random(n_samples) < probs).astype(int)

    df = pd.DataFrame(
        {
            "application_id": [f"LN{i:06d}" for i in range(1, n_samples + 1)],
            "applicant_age": applicant_age,
            "annual_income_usd": annual_income_usd,
            "employment_years": employment_years,
            "loan_amount_usd": loan_amount_usd,
            "loan_term_months": loan_term_months,
            "interest_rate_pct": interest_rate_pct,
            "debt_to_income_ratio": debt_to_income_ratio,
            "credit_utilization_pct": credit_utilization_pct,
            "credit_history_years": credit_history_years,
            "num_open_accounts": num_open_accounts,
            "delinquencies_2yr": delinquencies_2yr,
            "inquiries_6mo": inquiries_6mo,
            "loan_purpose": loan_purpose,
            "collateral_type": collateral_type,
            "region": region,
            TARGET_COL: target,
        }
    )

    # Inject realistic ~3-4% missingness on income, employment, and credit history
    for col, rate in [
        ("annual_income_usd", 0.032),
        ("employment_years", 0.038),
        ("credit_history_years", 0.029),
    ]:
        mask = rng.random(n_samples) < rate
        df.loc[mask, col] = np.nan

    return df


def ensure_data_file() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        df = generate_dataset()
        df.to_csv(DATA_PATH, index=False)
        return df
    return pd.read_csv(DATA_PATH)


def load_splits(
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Return stratified 70% Train / 15% Validation (calibration+threshold) / 15% Test."""
    df = ensure_data_file()
    X = df[RAW_FEATURES].copy()
    y = df[TARGET_COL].astype(int).copy()

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_dataset()
    df.to_csv(DATA_PATH, index=False)
    print(
        f"Saved {DATA_PATH.name} | rows={len(df):,} | "
        f"default_rate={100.0 * df[TARGET_COL].mean():.2f}% | "
        f"missing_cells={int(df.isna().sum().sum()):,}"
    )


if __name__ == "__main__":
    main()
