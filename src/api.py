"""Production-style FastAPI scoring service for Credit Risk PD & Expected Loss."""

from __future__ import annotations

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.predict import load_bundle, score_application

app = FastAPI(
    title="Credit Risk PD & Expected Loss API",
    version="1.0.0",
    description="Calibrated Probability of Default (PD) and Expected Loss (EL = PD x LGD x EAD) underwriting API.",
)

_BUNDLE: dict | None = None


def get_bundle() -> dict:
    global _BUNDLE
    if _BUNDLE is None:
        _BUNDLE = load_bundle()
    return _BUNDLE


class LoanApplication(BaseModel):
    applicant_age: int = Field(..., ge=18, le=85)
    annual_income_usd: float | None = Field(default=None, gt=0)
    employment_years: float | None = Field(default=None, ge=0, le=60)
    loan_amount_usd: float = Field(..., gt=0, le=500000)
    loan_term_months: int = Field(..., ge=3, le=120)
    interest_rate_pct: float = Field(..., ge=1.0, le=60.0)
    debt_to_income_ratio: float = Field(..., ge=0.0, le=1.5)
    credit_utilization_pct: float = Field(..., ge=0.0, le=100.0)
    credit_history_years: float | None = Field(default=None, ge=0, le=60)
    num_open_accounts: int = Field(..., ge=0, le=50)
    delinquencies_2yr: int = Field(..., ge=0, le=20)
    inquiries_6mo: int = Field(..., ge=0, le=20)
    loan_purpose: Literal[
        "SME Working Capital", "Business Expansion", "Equipment", "Education", "Medical", "Personal"
    ]
    collateral_type: Literal["Cash Collateral", "Secured Property", "Secured Vehicle", "Unsecured"]
    region: Literal["Lagos", "Abuja", "Ibadan", "Port Harcourt", "Kano", "Diaspora"]


class RiskAssessmentResponse(BaseModel):
    default_probability: float
    risk_tier: str
    recommended_decision: str
    lgd_rate: float
    exposure_at_default_usd: float
    expected_loss_usd: float
    expected_net_profit_usd: float
    top_risk_drivers: list[str]


@app.get("/health")
def health() -> dict:
    b = get_bundle()
    return {
        "status": "ok",
        "model_name": b["model_name"],
        "version": b["version"],
        "calibration_method": b["calibration_method"],
        "approve_below_pd": b["approve_threshold"],
        "review_below_pd": b["review_upper_threshold"],
        "holdout_metrics": b["holdout_metrics"],
    }


@app.post("/predict", response_model=RiskAssessmentResponse)
def predict(application: LoanApplication) -> RiskAssessmentResponse:
    result = score_application(application.model_dump(), get_bundle())
    return RiskAssessmentResponse(**result)
