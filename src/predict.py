"""Actuarial inference engine & CLI demo for Credit Risk PD & Expected Loss."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import compute_monthly_payment

ROOT = Path(__file__).resolve().parent.parent
BUNDLE_PATH = ROOT / "models" / "credit_risk_bundle.joblib"


def load_bundle(path: Path = BUNDLE_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Model bundle not found at {path}. Run `python -m src.train` first.")
    return joblib.load(path)


def extract_risk_drivers(payload: dict) -> list[str]:
    drivers: list[str] = []
    if payload.get("delinquencies_2yr", 0) >= 2:
        drivers.append(f"Multiple recent delinquencies ({payload['delinquencies_2yr']} in 2 yrs)")
    elif payload.get("delinquencies_2yr", 0) == 1:
        drivers.append("1 delinquency recorded in the past 2 years")

    if payload.get("debt_to_income_ratio", 0) >= 0.45:
        drivers.append(f"High debt-to-income ratio ({payload['debt_to_income_ratio']:.0%})")
    if payload.get("credit_utilization_pct", 0) >= 75:
        drivers.append(f"Elevated credit utilization ({payload['credit_utilization_pct']:.1f}%)")
    if payload.get("collateral_type") == "Unsecured":
        drivers.append("Unsecured facility (75% LGD assumption)")
    if payload.get("inquiries_6mo", 0) >= 3:
        drivers.append(f"High recent credit inquiries ({payload['inquiries_6mo']} in 6 mo)")

    hist = payload.get("credit_history_years")
    if hist is not None and hist < 2.0:
        drivers.append(f"Thin credit history ({hist:.1f} years)")

    inc = payload.get("annual_income_usd")
    if inc is None:
        drivers.append("Missing verified annual income (median-imputed)")
    elif inc > 0:
        pmt = float(
            compute_monthly_payment(
                np.array([payload["loan_amount_usd"]], dtype=float),
                np.array([payload["interest_rate_pct"]], dtype=float),
                np.array([payload["loan_term_months"]], dtype=float),
            )[0]
        )
        pti = pmt / (inc / 12.0)
        if pti >= 0.30:
            drivers.append(f"High payment-to-income burden ({pti:.0%})")

    return drivers if drivers else ["Strong credit profile with low observed risk flags"]


def score_application(payload: dict, bundle: dict | None = None) -> dict:
    b = bundle if bundle is not None else load_bundle()
    row = pd.DataFrame([{col: payload.get(col, np.nan) for col in b["raw_features"]}])

    pd_prob = float(b["model"].predict_proba(row)[0, 1])
    ead = float(payload["loan_amount_usd"])
    lgd = float(b["lgd_by_collateral"][payload["collateral_type"]])
    expected_loss = pd_prob * lgd * ead

    rate = float(payload["interest_rate_pct"]) / 100.0
    term_yrs = float(payload["loan_term_months"]) / 12.0
    performing_profit = ead * rate * term_yrs * float(b["net_interest_margin_factor"])
    expected_net_profit = (1.0 - pd_prob) * performing_profit - expected_loss

    app_t = float(b["approve_threshold"])
    rev_t = float(b["review_upper_threshold"])
    if pd_prob < app_t:
        tier, decision = "LOW_RISK_APPROVE", "APPROVE"
    elif pd_prob < rev_t:
        tier, decision = "MEDIUM_RISK_REVIEW", "MANUAL_REVIEW"
    else:
        tier, decision = "HIGH_RISK_DECLINE", "DECLINE"

    return {
        "default_probability": round(pd_prob, 4),
        "risk_tier": tier,
        "recommended_decision": decision,
        "lgd_rate": lgd,
        "exposure_at_default_usd": round(ead, 2),
        "expected_loss_usd": round(expected_loss, 2),
        "expected_net_profit_usd": round(expected_net_profit, 2),
        "top_risk_drivers": extract_risk_drivers(payload),
    }


def main() -> None:
    bundle = load_bundle()
    samples = [
        (
            "Prime Secured SME",
            {
                "applicant_age": 41,
                "annual_income_usd": 68000.0,
                "employment_years": 9.0,
                "loan_amount_usd": 18000.0,
                "loan_term_months": 36,
                "interest_rate_pct": 12.5,
                "debt_to_income_ratio": 0.19,
                "credit_utilization_pct": 24.0,
                "credit_history_years": 11.5,
                "num_open_accounts": 6,
                "delinquencies_2yr": 0,
                "inquiries_6mo": 0,
                "loan_purpose": "Equipment",
                "collateral_type": "Secured Property",
                "region": "Lagos",
            },
        ),
        (
            "Borderline Manual Review",
            {
                "applicant_age": 33,
                "annual_income_usd": 29000.0,
                "employment_years": 3.5,
                "loan_amount_usd": 10000.0,
                "loan_term_months": 24,
                "interest_rate_pct": 18.0,
                "debt_to_income_ratio": 0.36,
                "credit_utilization_pct": 62.0,
                "credit_history_years": 3.5,
                "num_open_accounts": 4,
                "delinquencies_2yr": 0,
                "inquiries_6mo": 2,
                "loan_purpose": "SME Working Capital",
                "collateral_type": "Secured Vehicle",
                "region": "Abuja",
            },
        ),
        (
            "High-Risk Unsecured",
            {
                "applicant_age": 26,
                "annual_income_usd": 14000.0,
                "employment_years": 1.0,
                "loan_amount_usd": 9500.0,
                "loan_term_months": 18,
                "interest_rate_pct": 28.5,
                "debt_to_income_ratio": 0.61,
                "credit_utilization_pct": 91.0,
                "credit_history_years": 1.1,
                "num_open_accounts": 3,
                "delinquencies_2yr": 2,
                "inquiries_6mo": 5,
                "loan_purpose": "Personal",
                "collateral_type": "Unsecured",
                "region": "Ibadan",
            },
        ),
    ]

    print(f"\n=== CREDIT RISK SCORING DEMO ({bundle['model_name']}) ===")
    for label, payload in samples:
        res = score_application(payload, bundle)
        print(
            f"\n[{label}] -> {res['recommended_decision']} ({res['risk_tier']})\n"
            f"  PD: {res['default_probability']*100:.2f}% | LGD: {res['lgd_rate']*100:.0f}% | "
            f"EAD: ${res['exposure_at_default_usd']:,.2f} | EL: ${res['expected_loss_usd']:,.2f} | "
            f"Exp. Net Profit: ${res['expected_net_profit_usd']:,.2f}\n"
            f"  Drivers: {'; '.join(res['top_risk_drivers'])}"
        )


if __name__ == "__main__":
    main()
