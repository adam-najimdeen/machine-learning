"""Automated tests for Credit Risk PD & Expected Loss ML pipeline and FastAPI service."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.api import app
from src.data import RAW_FEATURES
from src.features import CreditFeatureEngineer

ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = ROOT / "reports" / "metrics.json"
FIG_DIR = ROOT / "reports" / "figures"
BUNDLE_PATH = ROOT / "models" / "credit_risk_bundle.joblib"


def test_feature_engineer_handles_missing_values() -> None:
    sample = pd.DataFrame(
        [
            {
                "applicant_age": 35,
                "annual_income_usd": np.nan,
                "employment_years": np.nan,
                "loan_amount_usd": 12000.0,
                "loan_term_months": 24,
                "interest_rate_pct": 16.0,
                "debt_to_income_ratio": 0.28,
                "credit_utilization_pct": 82.0,
                "credit_history_years": np.nan,
                "num_open_accounts": 4,
                "delinquencies_2yr": 1,
                "inquiries_6mo": 2,
                "loan_purpose": "SME Working Capital",
                "collateral_type": "Unsecured",
                "region": "Lagos",
            }
        ]
    )[RAW_FEATURES]
    out = CreditFeatureEngineer().fit_transform(sample)
    assert out.loc[0, "income_missing_flag"] == 1.0
    assert out.loc[0, "high_utilization_flag"] == 1.0
    assert out.loc[0, "monthly_payment_est"] > 0


def test_holdout_metrics_and_monotonic_tiers() -> None:
    assert BUNDLE_PATH.exists(), "credit_risk_bundle.joblib missing"
    assert METRICS_PATH.exists(), "metrics.json missing"
    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    champ = m["champion_model"]
    hm = m["holdout_test_metrics"][f"{champ}_calibrated"]

    assert hm["roc_auc"] >= 0.78, f"ROC-AUC too low: {hm['roc_auc']}"
    assert hm["pr_auc"] >= 0.40, f"PR-AUC too low: {hm['pr_auc']}"
    assert hm["brier_score"] <= 0.14, f"Brier too high: {hm['brier_score']}"

    pc = m["profit_comparison_holdout"]
    assert pc["optimal_cutoff_profit_usd"] >= pc["naive_050_profit_usd"], "Optimal threshold did not beat naive 0.50"

    tiers = {t["tier"]: t["observed_default_rate_pct"] for t in m["risk_tiers_holdout"]}
    assert tiers["LOW_RISK_APPROVE"] < tiers["MEDIUM_RISK_REVIEW"] < tiers["HIGH_RISK_DECLINE"], f"Non-monotonic tiers: {tiers}"


def test_charts_generated() -> None:
    for fname in [
        "01_model_cv_comparison.png",
        "02_roc_and_pr_curves.png",
        "03_calibration_reliability.png",
        "04_profit_threshold_optimization.png",
        "05_feature_importance_and_risk_tiers.png",
    ]:
        p = FIG_DIR / fname
        assert p.exists() and p.stat().st_size > 15000, f"Missing or tiny chart: {fname}"


def test_fastapi_endpoints() -> None:
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    prime = {
        "applicant_age": 42,
        "annual_income_usd": 75000.0,
        "employment_years": 10.0,
        "loan_amount_usd": 15000.0,
        "loan_term_months": 36,
        "interest_rate_pct": 11.5,
        "debt_to_income_ratio": 0.16,
        "credit_utilization_pct": 20.0,
        "credit_history_years": 12.0,
        "num_open_accounts": 6,
        "delinquencies_2yr": 0,
        "inquiries_6mo": 0,
        "loan_purpose": "Equipment",
        "collateral_type": "Secured Property",
        "region": "Lagos",
    }
    r1 = client.post("/predict", json=prime)
    assert r1.status_code == 200
    assert r1.json()["recommended_decision"] == "APPROVE"
    assert r1.json()["risk_tier"] == "LOW_RISK_APPROVE"

    risky = {
        "applicant_age": 25,
        "annual_income_usd": 12000.0,
        "employment_years": 0.5,
        "loan_amount_usd": 10000.0,
        "loan_term_months": 18,
        "interest_rate_pct": 29.0,
        "debt_to_income_ratio": 0.65,
        "credit_utilization_pct": 94.0,
        "credit_history_years": 0.8,
        "num_open_accounts": 3,
        "delinquencies_2yr": 3,
        "inquiries_6mo": 6,
        "loan_purpose": "Personal",
        "collateral_type": "Unsecured",
        "region": "Ibadan",
    }
    r2 = client.post("/predict", json=risky)
    assert r2.status_code == 200
    assert r2.json()["recommended_decision"] == "DECLINE"
    assert r2.json()["risk_tier"] == "HIGH_RISK_DECLINE"

    bad = dict(prime)
    bad["annual_income_usd"] = -500.0
    r3 = client.post("/predict", json=bad)
    assert r3.status_code == 422
