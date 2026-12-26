"""Train, cross-validate, calibrate, optimize profit threshold, and evaluate Credit Risk PD model."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline

from src.data import LGD_BY_COLLATERAL, RAW_FEATURES, load_splits
from src.features import CreditFeatureEngineer, build_preprocessor

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
BUNDLE_PATH = MODELS_DIR / "credit_risk_bundle.joblib"
MODEL_CARD_PATH = MODELS_DIR / "model_card.json"
METRICS_PATH = REPORTS_DIR / "metrics.json"
HOLDOUT_PREDS_PATH = REPORTS_DIR / "holdout_predictions.csv"

NET_INTEREST_MARGIN_FACTOR = 0.55  # Net share after funding + servicing cost


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error across quantile/equal-width probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1], right=False)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = bin_ids == b
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_prob[mask])) - float(np.mean(y_true[mask])))
    return float(ece)


def realized_loan_profit(df_X: pd.DataFrame, y_true: np.ndarray) -> np.ndarray:
    """Realized net profit per loan if approved: performing NIM vs default loss (-EAD * LGD)."""
    ead = df_X["loan_amount_usd"].to_numpy(dtype=float)
    rate = df_X["interest_rate_pct"].to_numpy(dtype=float) / 100.0
    term_yrs = df_X["loan_term_months"].to_numpy(dtype=float) / 12.0
    lgd = df_X["collateral_type"].map(LGD_BY_COLLATERAL).to_numpy(dtype=float)

    performing_profit = ead * rate * term_yrs * NET_INTEREST_MARGIN_FACTOR
    default_loss = -ead * lgd
    return np.where(y_true == 0, performing_profit, default_loss)


def make_candidates() -> dict[str, Pipeline]:
    return {
        "LogisticRegression": Pipeline(
            steps=[
                ("fe", CreditFeatureEngineer()),
                ("prep", build_preprocessor()),
                ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=42)),
            ]
        ),
        "RandomForest": Pipeline(
            steps=[
                ("fe", CreditFeatureEngineer()),
                ("prep", build_preprocessor()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=12,
                        min_samples_leaf=15,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            steps=[
                ("fe", CreditFeatureEngineer()),
                ("prep", build_preprocessor()),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=250,
                        learning_rate=0.05,
                        max_leaf_nodes=31,
                        min_samples_leaf=30,
                        l2_regularization=1.0,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def evaluate_probs(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "log_loss": round(float(log_loss(y_true, y_prob)), 4),
        "ece": round(compute_ece(y_true, y_prob), 4),
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_val, X_test, y_train, y_val, y_test = load_splits()
    y_train_arr = y_train.to_numpy()
    y_val_arr = y_val.to_numpy()
    y_test_arr = y_test.to_numpy()

    print(
        f"Data splits | train={len(X_train):,} ({100*y_train_arr.mean():.2f}% def) | "
        f"val={len(X_val):,} ({100*y_val_arr.mean():.2f}% def) | "
        f"test={len(X_test):,} ({100*y_test_arr.mean():.2f}% def)"
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "neg_brier": "neg_brier_score",
        "neg_log_loss": "neg_log_loss",
    }

    candidates = make_candidates()
    cv_summary: dict[str, dict[str, float]] = {}
    fitted_models: dict[str, Pipeline] = {}

    for name, pipe in candidates.items():
        print(f"Cross-validating {name} (5-fold stratified)...")
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        cv_summary[name] = {
            "roc_auc_mean": round(float(np.mean(res["test_roc_auc"])), 4),
            "roc_auc_std": round(float(np.std(res["test_roc_auc"])), 4),
            "pr_auc_mean": round(float(np.mean(res["test_pr_auc"])), 4),
            "pr_auc_std": round(float(np.std(res["test_pr_auc"])), 4),
            "brier_mean": round(float(-np.mean(res["test_neg_brier"])), 4),
            "brier_std": round(float(np.std(res["test_neg_brier"])), 4),
            "log_loss_mean": round(float(-np.mean(res["test_neg_log_loss"])), 4),
        }
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe

    # Select champion by CV PR-AUC (best for imbalanced default risk)
    champion_name = max(cv_summary.keys(), key=lambda k: (cv_summary[k]["pr_auc_mean"], cv_summary[k]["roc_auc_mean"]))
    raw_champion = fitted_models[champion_name]
    print(f"Selected champion from CV: {champion_name} (PR-AUC={cv_summary[champion_name]['pr_auc_mean']:.4f})")

    # Honest out-of-fold probability calibration selection strictly on Validation split
    raw_val_prob = raw_champion.predict_proba(X_val)[:, 1]
    raw_val_metrics = evaluate_probs(y_val_arr, raw_val_prob)

    val_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cal_options: dict[str, tuple[object, dict[str, float]]] = {"none": (raw_champion, raw_val_metrics)}
    for method in ("sigmoid", "isotonic"):
        cal_eval = CalibratedClassifierCV(estimator=FrozenEstimator(raw_champion), method=method)
        oof_val_prob = cross_val_predict(cal_eval, X_val, y_val, cv=val_cv, method="predict_proba")[:, 1]
        oof_metrics = evaluate_probs(y_val_arr, oof_val_prob)
        cal_final = CalibratedClassifierCV(estimator=FrozenEstimator(raw_champion), method=method)
        cal_final.fit(X_val, y_val)
        cal_options[method] = (cal_final, oof_metrics)

    best_cal_method = min(cal_options.keys(), key=lambda m: (cal_options[m][1]["brier_score"], cal_options[m][1]["ece"]))
    best_model = cal_options[best_cal_method][0]
    print(
        f"Calibration OOF comparison (Validation Brier / ECE) | "
        f"raw={raw_val_metrics['brier_score']:.4f}/{raw_val_metrics['ece']:.4f} | "
        f"sigmoid={cal_options['sigmoid'][1]['brier_score']:.4f}/{cal_options['sigmoid'][1]['ece']:.4f} | "
        f"isotonic={cal_options['isotonic'][1]['brier_score']:.4f}/{cal_options['isotonic'][1]['ece']:.4f} "
        f"-> chosen={best_cal_method}"
    )

    # Cost-sensitive profit-maximizing threshold search on Validation split
    # Compare single PD cutoff using risk-adjusted *expected* profit (smoother & lower variance!)
    val_prob = best_model.predict_proba(X_val)[:, 1]
    val_ead = X_val["loan_amount_usd"].to_numpy(dtype=float)
    val_rate = X_val["interest_rate_pct"].to_numpy(dtype=float) / 100.0
    val_term_yrs = X_val["loan_term_months"].to_numpy(dtype=float) / 12.0
    val_lgd = X_val["collateral_type"].map(LGD_BY_COLLATERAL).to_numpy(dtype=float)
    val_exp_profit = (1.0 - val_prob) * (val_ead * val_rate * val_term_yrs * NET_INTEREST_MARGIN_FACTOR) - val_prob * (val_ead * val_lgd)
    val_profit_vec = realized_loan_profit(X_val, y_val_arr)
    thresholds = np.round(np.arange(0.05, 0.56, 0.01), 2)
    val_profit_curve = [float(val_exp_profit[val_prob < t].sum()) for t in thresholds]
    best_idx = int(np.argmax(val_profit_curve))
    approve_threshold = float(thresholds[best_idx])
    review_upper_threshold = round(min(0.48, approve_threshold + 0.14), 2)

    # Final single evaluation on untouched Holdout Test set
    test_prob_raw_champ = raw_champion.predict_proba(X_test)[:, 1]
    test_prob_lr = fitted_models["LogisticRegression"].predict_proba(X_test)[:, 1]
    test_prob_rf = fitted_models["RandomForest"].predict_proba(X_test)[:, 1]
    test_prob = best_model.predict_proba(X_test)[:, 1]

    test_metrics_raw_champ = evaluate_probs(y_test_arr, test_prob_raw_champ)
    test_metrics_cal = evaluate_probs(y_test_arr, test_prob)
    test_metrics_lr = evaluate_probs(y_test_arr, test_prob_lr)
    test_metrics_rf = evaluate_probs(y_test_arr, test_prob_rf)

    test_pred_bin = (test_prob >= approve_threshold).astype(int)
    test_cls_metrics = {
        "precision_at_cutoff": round(float(precision_score(y_test_arr, test_pred_bin, zero_division=0)), 4),
        "recall_at_cutoff": round(float(recall_score(y_test_arr, test_pred_bin, zero_division=0)), 4),
        "f1_at_cutoff": round(float(f1_score(y_test_arr, test_pred_bin, zero_division=0)), 4),
    }

    # Profit curve & naive 0.50 comparison on Holdout Test
    test_profit_vec = realized_loan_profit(X_test, y_test_arr)
    test_profit_curve = [
        {"threshold": float(t), "net_profit_usd": round(float(test_profit_vec[test_prob < t].sum()), 2)}
        for t in thresholds
    ]
    profit_at_opt = round(float(test_profit_vec[test_prob < approve_threshold].sum()), 2)
    profit_at_050 = round(float(test_profit_vec[test_prob < 0.50].sum()), 2)
    profit_approve_all = round(float(test_profit_vec.sum()), 2)
    approval_rate_opt = round(float(100.0 * np.mean(test_prob < approve_threshold)), 2)

    # Risk-tier monotonicity verification on Holdout Test
    ead_test = X_test["loan_amount_usd"].to_numpy(dtype=float)
    lgd_test = X_test["collateral_type"].map(LGD_BY_COLLATERAL).to_numpy(dtype=float)
    el_test = test_prob * lgd_test * ead_test
    actual_loss_test = y_test_arr * lgd_test * ead_test

    tier_labels = np.where(
        test_prob < approve_threshold,
        "LOW_RISK_APPROVE",
        np.where(test_prob < review_upper_threshold, "MEDIUM_RISK_REVIEW", "HIGH_RISK_DECLINE"),
    )
    risk_tiers = []
    for tier in ("LOW_RISK_APPROVE", "MEDIUM_RISK_REVIEW", "HIGH_RISK_DECLINE"):
        m = tier_labels == tier
        risk_tiers.append(
            {
                "tier": tier,
                "count": int(m.sum()),
                "share_pct": round(float(100.0 * m.mean()), 2),
                "avg_predicted_pd_pct": round(float(100.0 * test_prob[m].mean()), 2) if m.any() else 0.0,
                "observed_default_rate_pct": round(float(100.0 * y_test_arr[m].mean()), 2) if m.any() else 0.0,
                "total_ead_usd": round(float(ead_test[m].sum()), 2),
                "expected_loss_usd": round(float(el_test[m].sum()), 2),
                "actual_loss_usd": round(float(actual_loss_test[m].sum()), 2),
            }
        )

    # Permutation feature importance on Holdout Test
    print("Computing permutation feature importance on holdout test...")
    perm = permutation_importance(
        raw_champion, X_test, y_test, n_repeats=8, scoring="roc_auc", random_state=42, n_jobs=-1
    )
    imp_df = (
        pd.DataFrame(
            {
                "feature": RAW_FEATURES,
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    top_importances = [
        {
            "feature": str(row["feature"]),
            "importance_mean": round(float(row["importance_mean"]), 5),
            "importance_std": round(float(row["importance_std"]), 5),
        }
        for _, row in imp_df.iterrows()
    ]

    # Save holdout predictions CSV for visualization script
    preds_df = pd.DataFrame(
        {
            "y_true": y_test_arr,
            "prob_lr": test_prob_lr,
            "prob_rf": test_prob_rf,
            "prob_champ_raw": test_prob_raw_champ,
            "prob_champ_cal": test_prob,
            "risk_tier": tier_labels,
            "loan_amount_usd": ead_test,
            "realized_profit_usd": test_profit_vec,
        }
    )
    preds_df.to_csv(HOLDOUT_PREDS_PATH, index=False)

    # Persist metrics JSON
    metrics = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "total_rows": int(len(X_train) + len(X_val) + len(X_test)),
            "train_rows": int(len(X_train)),
            "val_rows": int(len(X_val)),
            "test_rows": int(len(X_test)),
            "overall_default_rate_pct": round(
                float(100.0 * np.concatenate([y_train_arr, y_val_arr, y_test_arr]).mean()), 2
            ),
            "n_raw_features": len(RAW_FEATURES),
        },
        "cv_5fold_comparison": cv_summary,
        "champion_model": champion_name,
        "calibration_method": best_cal_method,
        "validation_calibration": {k: v[1] for k, v in cal_options.items()},
        "holdout_test_metrics": {
            "LogisticRegression": test_metrics_lr,
            "RandomForest": test_metrics_rf,
            f"{champion_name}_raw": test_metrics_raw_champ,
            f"{champion_name}_calibrated": test_metrics_cal,
        },
        "thresholds": {
            "approve_below_pd": approve_threshold,
            "review_below_pd": review_upper_threshold,
            "classification_at_approve_cutoff": test_cls_metrics,
        },
        "profit_comparison_holdout": {
            "optimal_cutoff_profit_usd": profit_at_opt,
            "naive_050_profit_usd": profit_at_050,
            "approve_all_profit_usd": profit_approve_all,
            "lift_vs_naive_050_usd": round(profit_at_opt - profit_at_050, 2),
            "lift_vs_approve_all_usd": round(profit_at_opt - profit_approve_all, 2),
            "approval_rate_at_optimal_pct": approval_rate_opt,
        },
        "profit_curve_holdout": test_profit_curve,
        "risk_tiers_holdout": risk_tiers,
        "permutation_importance": top_importances,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Save inference bundle + model card
    bundle = {
        "model": best_model,
        "model_name": f"{champion_name} (calibrated={best_cal_method})",
        "version": "1.0.0",
        "champion_base": champion_name,
        "calibration_method": best_cal_method,
        "approve_threshold": approve_threshold,
        "review_upper_threshold": review_upper_threshold,
        "lgd_by_collateral": LGD_BY_COLLATERAL,
        "net_interest_margin_factor": NET_INTEREST_MARGIN_FACTOR,
        "raw_features": RAW_FEATURES,
        "holdout_metrics": test_metrics_cal,
    }
    joblib.dump(bundle, BUNDLE_PATH, compress=3)

    model_card = {
        "model_name": bundle["model_name"],
        "version": bundle["version"],
        "purpose": "Estimate 12-month Probability of Default (PD) and Expected Loss (EL = PD x LGD x EAD) for retail & SME credit applications.",
        "intended_use": "Portfolio research, educational demonstration, and human-in-the-loop credit underwriting triage.",
        "data_note": "Trained on 20,000 deterministic synthetic loan applications (seed=42). Not validated for live lending decisions without real bureau data & fair-lending audits.",
        "thresholds": {
            "LOW_RISK_APPROVE": f"PD < {approve_threshold:.2f}",
            "MEDIUM_RISK_REVIEW": f"{approve_threshold:.2f} <= PD < {review_upper_threshold:.2f}",
            "HIGH_RISK_DECLINE": f"PD >= {review_upper_threshold:.2f}",
        },
        "holdout_metrics": test_metrics_cal,
        "profit_lift_vs_naive_050_usd": round(profit_at_opt - profit_at_050, 2),
        "bundle_size_kb": round(BUNDLE_PATH.stat().st_size / 1024, 1),
    }
    MODEL_CARD_PATH.write_text(json.dumps(model_card, indent=2), encoding="utf-8")

    print("\n=== HOLDOUT TEST SUMMARY ===")
    print(f"Champion          : {bundle['model_name']}")
    print(f"ROC-AUC / PR-AUC  : {test_metrics_cal['roc_auc']:.4f} / {test_metrics_cal['pr_auc']:.4f}")
    print(f"Brier / ECE       : {test_metrics_cal['brier_score']:.4f} / {test_metrics_cal['ece']:.4f}")
    print(f"Thresholds        : APPROVE < {approve_threshold:.2f} | REVIEW < {review_upper_threshold:.2f} | DECLINE >= {review_upper_threshold:.2f}")
    print(f"Holdout Profit    : ${profit_at_opt:,.2f} (opt) vs ${profit_at_050:,.2f} (0.50) | lift=${profit_at_opt - profit_at_050:,.2f}")
    print(f"Bundle size       : {model_card['bundle_size_kb']:.1f} KB")
    print("\nRisk Tiers (Holdout):")
    print(pd.DataFrame(risk_tiers)[["tier", "count", "avg_predicted_pd_pct", "observed_default_rate_pct", "expected_loss_usd", "actual_loss_usd"]].to_string(index=False))


if __name__ == "__main__":
    main()
