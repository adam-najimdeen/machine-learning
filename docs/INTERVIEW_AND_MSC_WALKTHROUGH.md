# Interview & MSc Admissions Walkthrough — Credit Risk PD & Expected Loss Engine

Use this guide to walk recruiters, hiring engineers, and graduate scholarship committees through the mathematical rigor and production engineering behind this repository.

---

## 60-Second Elevator Pitch

> "I built an end-to-end **Credit Risk Probability of Default (PD) and Expected Loss ($EL = PD \times LGD \times EAD$)** modeling engine using zero-leakage scikit-learn pipelines, **5-fold stratified CV**, **out-of-fold probability calibration**, **cost-sensitive profit threshold optimization**, a **FastAPI** scoring endpoint, and automated `pytest` verification.
>
> Across **20,000 loan applications** (15.41% default rate, 1,956 missing values), **regularized Logistic Regression with domain-ratio features** actually beat both Random Forest and HistGradientBoosting on 5-fold CV PR-AUC (**0.5274** vs 0.5129 / 0.5174). Using **out-of-fold Platt scaling** (`FrozenEstimator`), I achieved **0.8436 ROC-AUC**, **0.5381 PR-AUC**, and **0.0168 ECE** on the untouched 3,000-row holdout test—and optimizing the approval cutoff for Expected Profit (**PD < 28%**) delivered **+$68,818.80 higher holdout net profit** than a naive 50% threshold (and **+$1.54M** vs approving all applicants), packaged into a **3.5 KB** model bundle."

---

## Key Mathematical Formulation

1. **Expected Loss (Basel-style):**
   $$EL_i = PD_i \times LGD(\text{collateral}_i) \times EAD_i$$
   where `LGD` is 20% (Cash Collateral), 35% (Secured Property), 45% (Secured Vehicle), and 75% (Unsecured).
2. **Expected Net Profit per Loan:**
   $$E[\Pi_i] = (1 - PD_i) \cdot \left(EAD_i \cdot r_i \cdot \frac{T_i}{12} \cdot m\right) - PD_i \cdot LGD_i \cdot EAD_i$$
   with net interest margin factor $m = 0.55$ accounting for funding and servicing cost.
3. **Why Calibration Matters:**
   A ranking metric like ROC-AUC only checks *order*. Multiplying `PD × LGD × EAD` requires **true probabilities**—so minimizing **Brier Score** and **Expected Calibration Error (ECE)** directly prevents systematic under- or over-reserving of capital!

---

## 6 Tough ML Interview Questions & Sample Answers

### 1. *"Why did Logistic Regression beat Random Forest and HistGradientBoosting?"*
Because domain feature engineering (`loan_to_income_ratio`, `monthly_payment_est`, `payment_to_income_ratio`, `delinquency_rate_per_year`, `high_utilization_flag`) linearized much of the underlying risk signal, and regularized Logistic Regression has lower variance than trees on smooth log-odds relationships. Plus, it ships in **3.5 KB** and is trivially auditable for regulated lending!

### 2. *"How did you avoid overfitting during probability calibration?"*
My first run evaluated isotonic regression **in-sample on the validation set**—it falsely showed `ECE = 0.0000` on Validation while hurting Holdout (`Brier = 0.0986`, `ECE = 0.0251`) and outputting extreme `0%` / `100%` probabilities. Switching to **5-fold out-of-fold (`cross_val_predict`) validation comparison** immediately caught that overfitting (`isotonic` OOF Brier `0.0914` vs `sigmoid` OOF Brier `0.0909`, `ECE = 0.0116`) and selected **Platt scaling (`sigmoid`)**.

### 3. *"Why optimize a decision threshold for profit instead of F1 or accuracy?"*
At a 15.4% default rate, accuracy rewards predicting "non-default" on almost everyone. F1 treats false positives and false negatives symmetrically—completely wrong for lending, where missing one `$20,000` unsecured default (`-$15,000`) wipes out many performing loans. Optimizing for **Expected Net Profit** aligned the cutoff (`PD < 28%`) directly to the business objective (**+$68,818.80** holdout lift over `0.50`).

### 4. *"What is the biggest limitation of a single flat PD cutoff (`PD < 28%`)?"*
A flat PD cutoff ignores **loan-level LGD and interest rate**. A 25% PD Cash-Collateral loan (`LGD = 20%`) can still have positive expected profit, while a 25% PD Unsecured loan (`LGD = 75%`) loses money. The next production iteration would approve based on **loan-level $E[\Pi_i] > 0$** (plus fair-lending / adverse-action checks).

### 5. *"How did you prevent data leakage across your splits?"*
All imputation (`SimpleImputer`), scaling (`StandardScaler`), and encoding (`OneHotEncoder`) live inside a scikit-learn `Pipeline` / `ColumnTransformer` fit strictly on training folds inside CV. Calibration and threshold tuning happen strictly on the **15% Validation set** using `FrozenEstimator`. The **15% Holdout Test set (3,000 rows)** is touched exactly once at the end.

### 6. *"What would you check before putting this model into live lending?"*
1. Replace synthetic data with time-split historical bureau/repayment data (out-of-time validation!).
2. Run fair-lending disparate impact testing across protected attributes / regions.
3. Add drift monitoring (PSI on input features + rolling observed-vs-predicted PD calibration).
4. Document adverse-action reason codes (SHAP / standardized linear coefficients) for declined applicants.
