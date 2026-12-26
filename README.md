# Credit Risk PD & Expected Loss ML Engine

**Production-style end-to-end Machine Learning system** estimating **12-month Probability of Default (PD)**, **Expected Loss ($EL = PD \times LGD \times EAD$)**, and **profit-optimal underwriting decisions**—complete with zero-leakage `scikit-learn` pipelines, 5-fold stratified CV, out-of-fold probability calibration (`FrozenEstimator`), a **FastAPI** scoring service, model card, and automated `pytest` verification.

> *Note: Trained on **20,000 deterministic synthetic retail/SME loan applications** (`seed=42`, 15.41% default rate, 1,956 realistic missing cells) modeled on realistic underwriting economics. Not intended for live lending without historical bureau validation and fair-lending audits.*

---

## Executive Snapshot (Untouched Holdout Test, `n = 3,000`)

| Metric | Value | Why It Matters |
|--------|------:|----------------|
| **Champion Model** | **LogisticRegression** (`sigmoid` calibrated) | Beat RF & HistGradientBoosting on 5-fold CV PR-AUC |
| **ROC-AUC** | **0.8436** | Strong rank separation across defaulters vs performing loans |
| **PR-AUC (Avg Precision)** | **0.5381** | **3.5× lift** over 15.40% no-skill baseline |
| **Brier Score / ECE** | **0.0977 / 0.0168** | Well-calibrated probabilities for dollar Expected Loss |
| **Profit Lift vs Naive 50%** | **+$68,818.80** | `$4,372,694` vs `$4,303,876` on 3,000 holdout applications |
| **Profit Lift vs Approve-All** | **+$1,537,419.91** | Screens out high-loss unsecured defaults automatically |
| **Model Bundle Size** | **3.5 KB** | Instant startup & trivially auditable for regulated lending |

---

## Architecture

```text
Raw Loan Application (15 features, handles NaN)
        │
        ▼
CreditFeatureEngineer (row-wise, zero cross-row leakage)
  • loan_to_income_ratio · monthly_payment_est · payment_to_income_ratio
  • delinquency_rate_per_year · high_utilization_flag · inquiries_per_account · income_missing_flag
        │
        ▼
ColumnTransformer (SimpleImputer + StandardScaler / OneHotEncoder)
        │
        ▼
Champion Classifier + OOF Platt Scaling (`FrozenEstimator` + `CalibratedClassifierCV`)
        │
        ▼
Actuarial Layer:  EL = PD × LGD × EAD   |   Decision: APPROVE / MANUAL_REVIEW / DECLINE
        │
        ▼
CLI Demo (`src.predict`)  ·  FastAPI Service (`GET /health`, `POST /predict`)
```

---

## Model Evaluation & Diagnostics

### 1. 5-Fold Stratified Cross-Validation (Train Set, `n = 14,000`)
![5-Fold CV Model Comparison](reports/figures/01_model_cv_comparison.png)

| Model | CV ROC-AUC | CV PR-AUC | CV Brier Score | Log Loss |
|-------|-----------:|----------:|---------------:|---------:|
| **LogisticRegression** *(Champion)* | **0.8266 ± 0.0126** | **0.5274 ± 0.0191** | **0.0989 ± 0.0022** | **0.3270** |
| **HistGradientBoosting** | 0.8152 ± 0.0148 | 0.5174 ± 0.0246 | 0.1007 ± 0.0026 | 0.3337 |
| **RandomForest** | 0.8164 ± 0.0159 | 0.5129 ± 0.0261 | 0.1025 ± 0.0023 | 0.3380 |

*Key engineering insight:* More complex tree ensembles did **not** beat a well-engineered regularized linear model once domain financial ratios (`payment_to_income_ratio`, `loan_to_income_ratio`, etc.) linearized the core log-odds signal.

### 2. Holdout ROC & Precision-Recall Curves
![ROC and PR Curves](reports/figures/02_roc_and_pr_curves.png)

### 3. Out-of-Fold Probability Calibration (`sigmoid` vs `isotonic` vs `raw`)
![Calibration Reliability Curve](reports/figures/03_calibration_reliability.png)

An initial in-sample isotonic fit falsely scored `ECE = 0.0000` on validation while overfitting holdout (`ECE = 0.0251`, hard `0%`/`100%` clips). Switching to **5-fold out-of-fold validation selection** (`cross_val_predict`) caught the overfitting:

- `raw` Validation OOF: Brier `0.0911` · ECE `0.0192`
- **`sigmoid` (Platt Scaling — chosen)**: Brier **`0.0909`** · ECE **`0.0116`**
- `isotonic`: Brier `0.0914` · ECE `0.0132`

### 4. Cost-Sensitive Decision Threshold Optimization
![Profit Threshold Optimization](reports/figures/04_profit_threshold_optimization.png)

Optimizing approval threshold on Expected Net Profit (`APPROVE < 0.28`, `REVIEW < 0.42`, `DECLINE >= 0.42`) approves **82.23%** of holdout applications while delivering **+$68,818.80** more realized net profit than a naive `0.50` cutoff.

### 5. Explainability & Monotonic Risk-Tier Validation
![Permutation Importance and Risk Tiers](reports/figures/05_feature_importance_and_risk_tiers.png)

| Risk Tier | Holdout Count | Share | Avg Predicted PD | Observed Default Rate | Expected Loss | Actual Loss |
|-----------|--------------:|------:|-----------------:|----------------------:|--------------:|------------:|
| **LOW_RISK_APPROVE** (`PD < 0.28`) | 2,467 | 82.23% | **7.48%** | **8.55%** | $1,346,785 | $1,618,383 |
| **MEDIUM_RISK_REVIEW** (`0.28 ≤ PD < 0.42`) | 213 | 7.10% | **34.37%** | **30.05%** | $652,512 | $478,842 |
| **HIGH_RISK_DECLINE** (`PD ≥ 0.42`) | 320 | 10.67% | **62.77%** | **58.44%** | $2,114,496 | $2,023,223 |

---

## FastAPI Scoring Service (`src/api.py`)

```bash
uvicorn src.api:app --reload
```

- `GET /health` → model version, calibration method, optimal thresholds, holdout ROC-AUC/PR-AUC
- `POST /predict` → validated Pydantic request returning PD, risk tier, decision, LGD, EAD, Expected Loss, Expected Net Profit, and plain-English risk drivers:

```json
{
  "default_probability": 0.9962,
  "risk_tier": "HIGH_RISK_DECLINE",
  "recommended_decision": "DECLINE",
  "lgd_rate": 0.75,
  "exposure_at_default_usd": 9500.0,
  "expected_loss_usd": 7098.28,
  "expected_net_profit_usd": -7089.9,
  "top_risk_drivers": [
    "Multiple recent delinquencies (2 in 2 yrs)",
    "High debt-to-income ratio (61%)",
    "Elevated credit utilization (91.0%)",
    "Unsecured facility (75% LGD assumption)"
  ]
}
```

---

## Repository Structure

```text
machine-learning/
├── src/
│   ├── data.py              # Deterministic generator (20K rows, 15.41% default, realistic NaNs) & stratified splits
│   ├── features.py          # Zero-leakage CreditFeatureEngineer + ColumnTransformer preprocessor
│   ├── train.py             # 5-fold CV, OOF calibration, profit-threshold optimization, model card & bundle export
│   ├── visualize.py         # 5 diagnostic & business-impact PNG charts
│   ├── predict.py           # Actuarial scoring helper + runnable CLI demo
│   └── api.py               # FastAPI service (/health, /predict) with Pydantic validation
├── models/
│   ├── credit_risk_bundle.joblib   # Compact 3.5 KB serialized inference bundle
│   └── model_card.json             # Governance, metrics, intended use & limitations
├── reports/
│   ├── metrics.json         # Exact CV, calibration, holdout, profit-curve & importance outputs
│   ├── holdout_predictions.csv
│   └── figures/             # 5 PNG charts embedded above
├── docs/
│   └── INTERVIEW_AND_MSC_WALKTHROUGH.md
├── tests/
│   └── test_ml_pipeline.py  # Feature, metric, monotonicity & FastAPI TestClient suite
├── pyproject.toml
└── requirements.txt
```

---

## Reproduce Everything

```bash
pip install -r requirements.txt
python -m src.data
python -m src.train
python -m src.visualize
python -m src.predict
pytest -v
```

*Built by **Adam Najimdeen** — [Portfolio](https://najimdeen-adam-portfolio.netlify.app) · [GitHub](https://github.com/adam-najimdeen) · [LinkedIn](https://www.linkedin.com/in/adam-najimdeen-63b155458)*
