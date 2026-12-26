"""Render 5 publication-grade diagnostic & business-impact charts for Credit Risk ML."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
METRICS_PATH = REPORTS_DIR / "metrics.json"
HOLDOUT_PREDS_PATH = REPORTS_DIR / "holdout_predictions.csv"

NAVY = "#0B2545"
TEAL = "#0D9488"
BLUE = "#2563EB"
RED = "#DC2626"
AMBER = "#D97706"
SLATE = "#64748B"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.parse_math": False,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "axes.titlesize": 11.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 180,
    }
)


def plot_cv_comparison(metrics: dict) -> None:
    cv = metrics["cv_5fold_comparison"]
    names = list(cv.keys())
    labels = ["Logistic\nRegression", "Random\nForest", "HistGradient\nBoosting"]
    colors = [SLATE, BLUE, TEAL]

    specs = [
        ("roc_auc_mean", "roc_auc_std", "ROC-AUC (Higher is Better)", (0.70, 0.96)),
        ("pr_auc_mean", "pr_auc_std", "PR-AUC (Higher is Better)", (0.30, 0.82)),
        ("brier_mean", "brier_std", "Brier Score (Lower is Better)", (0.0, 0.16)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.4))
    for ax, (mk, sk, title, ylim) in zip(axes, specs):
        means = [cv[n][mk] for n in names]
        stds = [cv[n][sk] for n in names]
        bars = ax.bar(labels, means, yerr=stds, capsize=5, color=colors, width=0.58, alpha=0.92, error_kw={"ecolor": NAVY, "lw": 1.2})
        ax.set_title(title, color=NAVY, pad=10)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for bar, m, s in zip(bars, means, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                m + s + (ylim[1] - ylim[0]) * 0.025,
                f"{m:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
                color=NAVY,
            )

    fig.suptitle("5-Fold Stratified Cross-Validation Model Comparison (Train Set, n=14,000)", fontsize=13.2, fontweight="bold", color=NAVY, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(FIG_DIR / "01_model_cv_comparison.png")
    plt.close(fig)


def plot_roc_and_pr(preds: pd.DataFrame, metrics: dict) -> None:
    y = preds["y_true"].to_numpy()
    champ_label = f"{metrics['champion_model']} (cal={metrics['calibration_method']})"

    series = [
        ("Logistic Regression", preds["prob_lr"].to_numpy(), SLATE, "--", 1.8),
        ("Random Forest", preds["prob_rf"].to_numpy(), BLUE, "-.", 1.9),
        (champ_label, preds["prob_champ_cal"].to_numpy(), TEAL, "-", 2.5),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.8))
    for lbl, p, col, ls, lw in series:
        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        ax1.plot(fpr, tpr, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} (AUC={auc:.3f})")

        prec, rec, _ = precision_recall_curve(y, p)
        ap = average_precision_score(y, p)
        ax2.plot(rec, prec, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} (AP={ap:.3f})")

    ax1.plot([0, 1], [0, 1], color="#CBD5E1", linestyle=":", linewidth=1.2, label="Random Baseline")
    ax1.set_title("ROC Curve (Holdout Test, n=3,000)", color=NAVY, pad=10)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.grid(linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=8.1, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    base_rate = float(y.mean())
    ax2.axhline(base_rate, color="#CBD5E1", linestyle=":", linewidth=1.3, label=f"No-Skill ({base_rate:.2%})")
    ax2.set_title("Precision-Recall Curve (Imbalanced Defaults)", color=NAVY, pad=10)
    ax2.set_xlabel("Recall (Defaults Caught)")
    ax2.set_ylabel("Precision (True Defaults / Flagged)")
    ax2.grid(linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", fontsize=8.1, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.suptitle("Holdout Test Discrimination Performance", fontsize=13.4, fontweight="bold", color=NAVY, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(FIG_DIR / "02_roc_and_pr_curves.png")
    plt.close(fig)


def plot_calibration_reliability(preds: pd.DataFrame, metrics: dict) -> None:
    y = preds["y_true"].to_numpy()
    p_raw = preds["prob_champ_raw"].to_numpy()
    p_cal = preds["prob_champ_cal"].to_numpy()
    champ = metrics["champion_model"]
    m_raw = metrics["holdout_test_metrics"][f"{champ}_raw"]
    m_cal = metrics["holdout_test_metrics"][f"{champ}_calibrated"]

    frac_raw, mean_raw = calibration_curve(y, p_raw, n_bins=10, strategy="quantile")
    frac_cal, mean_cal = calibration_curve(y, p_cal, n_bins=10, strategy="quantile")

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", linewidth=1.4, label="Perfect Calibration")
    ax.plot(mean_raw, frac_raw, "s--", color=AMBER, linewidth=1.9, markersize=6, label=f"Raw {champ} (Brier={m_raw['brier_score']:.4f}, ECE={m_raw['ece']:.4f})")
    ax.plot(mean_cal, frac_cal, "o-", color=TEAL, linewidth=2.4, markersize=6.5, label=f"Calibrated ({metrics['calibration_method']}) (Brier={m_cal['brier_score']:.4f}, ECE={m_cal['ece']:.4f})")

    max_pt = max(float(max(mean_raw.max(), frac_raw.max(), mean_cal.max(), frac_cal.max())), 0.55)
    ax.set_xlim(0, min(1.0, max_pt + 0.08))
    ax.set_ylim(0, min(1.0, max_pt + 0.08))
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Mean Predicted Probability of Default (PD)")
    ax.set_ylabel("Observed Default Rate")
    ax.set_title("Probability Calibration Reliability Curve (10 Quantile Bins, Holdout)", color=NAVY, pad=12)
    ax.grid(linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "03_calibration_reliability.png")
    plt.close(fig)


def plot_profit_threshold(metrics: dict) -> None:
    curve = pd.DataFrame(metrics["profit_curve_holdout"])
    pc = metrics["profit_comparison_holdout"]
    opt_t = metrics["thresholds"]["approve_below_pd"]

    fig, ax = plt.subplots(figsize=(10.2, 4.9))
    ax.plot(curve["threshold"] * 100, curve["net_profit_usd"] / 1e3, color=NAVY, linewidth=2.5, label="Holdout Net Portfolio Profit ($K)")
    ax.fill_between(curve["threshold"] * 100, curve["net_profit_usd"] / 1e3, color=TEAL, alpha=0.10)

    ax.axvline(opt_t * 100, color=TEAL, linestyle="--", linewidth=2.0, label=f"Optimal Cutoff (PD < {opt_t:.0%}): ${pc['optimal_cutoff_profit_usd']:,.0f}")
    ax.axvline(50.0, color=RED, linestyle=":", linewidth=2.0, label=f"Naive 50% Cutoff: ${pc['naive_050_profit_usd']:,.0f}")

    ax.scatter([opt_t * 100], [pc["optimal_cutoff_profit_usd"] / 1e3], color=TEAL, s=75, zorder=5)
    ax.scatter([50.0], [pc["naive_050_profit_usd"] / 1e3], color=RED, s=75, zorder=5)

    callout = (
        f"Business Impact (Holdout, n=3,000)\n"
        f"• Optimal PD Cutoff: < {opt_t:.0%} ({pc['approval_rate_at_optimal_pct']:.1f}% approved)\n"
        f"• Net Profit Lift vs Naive 50%: +${pc['lift_vs_naive_050_usd']:,.0f}\n"
        f"• Net Profit Lift vs Approve-All: +${pc['lift_vs_approve_all_usd']:,.0f}"
    )
    ax.text(
        0.02,
        0.16,
        callout,
        transform=ax.transAxes,
        va="bottom",
        ha="left",
        fontsize=8.5,
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.45", "fc": "#F0FDFA", "ec": TEAL, "lw": 0.9},
    )

    ax.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}K"))
    ax.set_xlabel("Maximum Approved Probability of Default (PD Threshold)")
    ax.set_ylabel("Realized Net Portfolio Profit ($ Thousands)")
    ax.set_title("Cost-Sensitive Decision Threshold Optimization (Holdout Test)", color=NAVY, pad=12)
    ax.set_ylim(0, max(curve["net_profit_usd"].max() / 1e3 * 1.24, 5200))
    ax.grid(linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "04_profit_threshold_optimization.png")
    plt.close(fig)


def plot_importance_and_tiers(metrics: dict) -> None:
    imp = pd.DataFrame(metrics["permutation_importance"]).head(10).sort_values("importance_mean", ascending=True)
    tiers = pd.DataFrame(metrics["risk_tiers_holdout"])
    short_labels = ["Low Risk\n(Approve)", "Medium Risk\n(Review)", "High Risk\n(Decline)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.0), gridspec_kw={"width_ratios": [1.15, 0.95]})

    clean_names = imp["feature"].str.replace("_", " ").str.title()
    bars = ax1.barh(clean_names, imp["importance_mean"], xerr=imp["importance_std"], color=NAVY, alpha=0.90, height=0.62, capsize=3, error_kw={"ecolor": SLATE, "lw": 1.0})
    ax1.set_xlim(0, imp["importance_mean"].max() * 1.28)
    ax1.set_xlabel("Permutation Importance (ROC-AUC Drop)")
    ax1.set_title("Top 10 Default Risk Drivers (Holdout)", color=NAVY, pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for bar, v, sd in zip(bars, imp["importance_mean"], imp["importance_std"]):
        ax1.text(v + sd + imp["importance_mean"].max() * 0.025, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.0, color=NAVY, fontweight="bold")

    x = np.arange(len(tiers))
    w = 0.34
    b1 = ax2.bar(x - w / 2, tiers["avg_predicted_pd_pct"], width=w, color=BLUE, label="Avg Predicted PD (%)")
    b2 = ax2.bar(x + w / 2, tiers["observed_default_rate_pct"], width=w, color=RED, alpha=0.88, label="Observed Default Rate (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{lbl}\n(n={int(c):,})" for lbl, c in zip(short_labels, tiers["count"])])
    ax2.set_ylabel("Default Rate (%)")
    ax2.set_ylim(0, max(tiers["observed_default_rate_pct"].max(), tiers["avg_predicted_pd_pct"].max()) * 1.24)
    ax2.set_title("Monotonic Risk Tiers: Predicted vs Observed", color=NAVY, pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    for b in (b1, b2):
        for rect in b:
            h = rect.get_height()
            ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.9, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=NAVY)

    fig.suptitle("Explainability & Actuarial Risk-Tier Validation", fontsize=13.4, fontweight="bold", color=NAVY, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(FIG_DIR / "05_feature_importance_and_risk_tiers.png")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    preds = pd.read_csv(HOLDOUT_PREDS_PATH)

    plot_cv_comparison(metrics)
    plot_roc_and_pr(preds, metrics)
    plot_calibration_reliability(preds, metrics)
    plot_profit_threshold(metrics)
    plot_importance_and_tiers(metrics)
    print(f"Saved 5 ML diagnostic charts -> {FIG_DIR}")


if __name__ == "__main__":
    main()
