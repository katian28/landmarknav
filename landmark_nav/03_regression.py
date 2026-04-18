"""
Module 3: Regression Analysis — External Validation (Week 7 Core)
==================================================================
Landmark Nav Mini Capstone
Katia Gwaneza Nkurunziza · Minerva University · 2026

RQ1: Does the multi-factor salience model better predict collective
     attention (Google review count) than a size-only baseline?

Method:
  DV  = log(google_review_count + 1)       [log-transform for heavy tail]
  Model A: log_review ~ baseline_score_z    [size-only]
  Model B: log_review ~ salience_score_z    [multi-factor]

  Compare: R², AIC, 5-fold cross-validated RMSE

Success criterion (pre-registered):
  ΔR² ≥ 0.10  OR  ΔAIC > 2  OR  p(salience coeff) < 0.05

INPUT:   data/kigali_scored.csv
OUTPUT:  outputs/03_regression_results.csv
         outputs/03_regression_report.txt
         outputs/03_regression_plot.png
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

os.makedirs("outputs", exist_ok=True)

# ── OLS helpers (no statsmodels needed) ──────────────────────────────────────

def ols_fit(X, y):
    """
    Fit simple OLS: y = b0 + b1*X.
    Returns dict with coefficients, R², residuals, predictions.
    """
    n = len(y)
    X_mat = np.column_stack([np.ones(n), X])
    beta = np.linalg.lstsq(X_mat, y, rcond=None)[0]
    y_hat = X_mat @ beta
    residuals = y - y_hat
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y - y.mean())**2)
    r2 = 1 - ss_res / ss_tot
    return {"beta": beta, "y_hat": y_hat, "residuals": residuals,
            "ss_res": ss_res, "r2": r2, "n": n}


def compute_aic(ss_res, n, k):
    """
    AIC = n * log(ss_res/n) + 2*k
    k = number of parameters (including intercept)
    Lower is better.
    """
    sigma2 = ss_res / n
    log_lik = -n/2 * (np.log(2*np.pi*sigma2) + 1)
    return 2*k - 2*log_lik


def compute_se_tstat(X, y, beta, ss_res):
    """Standard errors and t-statistics for OLS coefficients."""
    n = len(y)
    X_mat = np.column_stack([np.ones(n), X])
    s2 = ss_res / (n - 2)
    var_beta = s2 * np.linalg.inv(X_mat.T @ X_mat).diagonal()
    se = np.sqrt(var_beta)
    t = beta / se
    # two-tailed p-values from t-distribution
    p = [2 * (1 - stats.t.cdf(abs(ti), df=n-2)) for ti in t]
    return se, t, p


def cross_val_rmse(X, y, k=5, seed=42):
    """K-fold cross-validated RMSE."""
    np.random.seed(seed)
    n = len(y)
    idx = np.random.permutation(n)
    folds = np.array_split(idx, k)
    rmses = []
    for i in range(k):
        test_idx  = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        X_train, y_train = X[train_idx], y[train_idx]
        X_test,  y_test  = X[test_idx],  y[test_idx]
        res = ols_fit(X_train, y_train)
        y_pred = res["beta"][0] + res["beta"][1] * X_test
        rmse = np.sqrt(np.mean((y_test - y_pred)**2))
        rmses.append(rmse)
    return np.mean(rmses), np.std(rmses)


def interpret_r2(r2):
    if r2 >= 0.5:  return "strong"
    if r2 >= 0.25: return "moderate"
    if r2 >= 0.10: return "weak"
    return "negligible"


def main():
    print("[→] Loading scored dataset …")
    df = pd.read_csv("data/kigali_scored.csv")
    df = df.dropna(subset=["log_review", "baseline_score_z", "salience_score_z"])
    n = len(df)
    print(f"    n = {n} POIs for regression")

    y  = df["log_review"].values
    Xa = df["baseline_score_z"].values   # Model A
    Xb = df["salience_score_z"].values   # Model B

    # ── Fit models ────────────────────────────────────────────────────────
    res_a = ols_fit(Xa, y)
    res_b = ols_fit(Xb, y)

    se_a, t_a, p_a = compute_se_tstat(Xa, y, res_a["beta"], res_a["ss_res"])
    se_b, t_b, p_b = compute_se_tstat(Xb, y, res_b["beta"], res_b["ss_res"])

    aic_a = compute_aic(res_a["ss_res"], n, k=2)
    aic_b = compute_aic(res_b["ss_res"], n, k=2)

    rmse_a_cv, rmse_a_sd = cross_val_rmse(Xa, y, k=5)
    rmse_b_cv, rmse_b_sd = cross_val_rmse(Xb, y, k=5)

    # ── Compute deltas ────────────────────────────────────────────────────
    delta_r2  = res_b["r2"]  - res_a["r2"]
    delta_aic = aic_a - aic_b        # positive = B is better
    delta_rmse = rmse_a_cv - rmse_b_cv  # positive = B has lower error

    # ── Success criteria evaluation ───────────────────────────────────────
    criterion_r2   = delta_r2  >= 0.10
    criterion_aic  = delta_aic >  2.0
    criterion_pval = p_b[1] < 0.05
    success = criterion_r2 or criterion_aic or criterion_pval

    # ── Print results ─────────────────────────────────────────────────────
    SEP = "═" * 60
    print(f"\n{SEP}")
    print("  REGRESSION RESULTS — RQ1: PREDICTIVE VALIDITY")
    print(SEP)
    print(f"\n{'Model A (Baseline)':─<50}")
    print(f"  DV: log_review ~ baseline_score_z  (n={n})")
    print(f"  Intercept: {res_a['beta'][0]:.4f}  (SE={se_a[0]:.4f},  t={t_a[0]:.3f},  p={p_a[0]:.4f})")
    print(f"  β_baseline: {res_a['beta'][1]:.4f}  (SE={se_a[1]:.4f},  t={t_a[1]:.3f},  p={p_a[1]:.4f})")
    print(f"  R²        = {res_a['r2']:.4f}  [{interpret_r2(res_a['r2'])} fit]")
    print(f"  AIC       = {aic_a:.2f}")
    print(f"  CV-RMSE   = {rmse_a_cv:.4f} (±{rmse_a_sd:.4f})")

    print(f"\n{'Model B (Salience)':─<50}")
    print(f"  DV: log_review ~ salience_score_z  (n={n})")
    print(f"  Intercept: {res_b['beta'][0]:.4f}  (SE={se_b[0]:.4f},  t={t_b[0]:.3f},  p={p_b[0]:.4f})")
    print(f"  β_salience: {res_b['beta'][1]:.4f}  (SE={se_b[1]:.4f},  t={t_b[1]:.3f},  p={p_b[1]:.4f})")
    print(f"  R²         = {res_b['r2']:.4f}  [{interpret_r2(res_b['r2'])} fit]")
    print(f"  AIC        = {aic_b:.2f}")
    print(f"  CV-RMSE    = {rmse_b_cv:.4f} (±{rmse_b_sd:.4f})")

    print(f"\n{'Comparison':─<50}")
    print(f"  ΔR²   = {delta_r2:+.4f}  (B - A)    criterion: ≥ +0.10  →  {'✓ MET' if criterion_r2 else '✗ not met'}")
    print(f"  ΔAIC  = {delta_aic:+.2f}  (A - B)    criterion: >  +2.0  →  {'✓ MET' if criterion_aic else '✗ not met'}")
    print(f"  p(β)  = {p_b[1]:.4f}             criterion: < 0.05   →  {'✓ MET' if criterion_pval else '✗ not met'}")
    print(f"  ΔRMSE = {delta_rmse:+.4f}  (A - B)    [positive = B wins]")
    print(f"\n  OVERALL: {'✓ SUCCESS — Salience model outperforms baseline' if success else '✗ Salience model does not clearly outperform baseline'}")
    print(f"\n  Interpretation:")
    if success:
        print(f"  The salience model explains {abs(delta_r2)*100:.1f}pp more variance in")
        print(f"  collective digital attention than physical size alone.")
        print(f"  This supports the hypothesis that multi-factor imageability")
        print(f"  captures social salience beyond naive prominence.")
    else:
        print(f"  The salience model does not clearly outperform the baseline.")
        print(f"  This may indicate that Google review counts are primarily driven")
        print(f"  by commercial visibility (commercial bias) rather than Lynch-style salience.")
    print(SEP)

    # ── Build results table ───────────────────────────────────────────────
    results_df = pd.DataFrame([
        {"model": "Model A (Baseline)",
         "predictor": "baseline_score_z",
         "beta": round(res_a["beta"][1], 4),
         "se": round(se_a[1], 4),
         "t_stat": round(t_a[1], 3),
         "p_value": round(p_a[1], 4),
         "r2": round(res_a["r2"], 4),
         "aic": round(aic_a, 2),
         "cv_rmse": round(rmse_a_cv, 4),
         "cv_rmse_sd": round(rmse_a_sd, 4)},
        {"model": "Model B (Salience)",
         "predictor": "salience_score_z",
         "beta": round(res_b["beta"][1], 4),
         "se": round(se_b[1], 4),
         "t_stat": round(t_b[1], 3),
         "p_value": round(p_b[1], 4),
         "r2": round(res_b["r2"], 4),
         "aic": round(aic_b, 2),
         "cv_rmse": round(rmse_b_cv, 4),
         "cv_rmse_sd": round(rmse_b_sd, 4)},
    ])
    results_df.to_csv("outputs/03_regression_results.csv", index=False)

    # ── Write text report ─────────────────────────────────────────────────
    report = f"""REGRESSION ANALYSIS REPORT
Landmark Nav Mini Capstone · Katia Gwaneza Nkurunziza · Minerva 2026
Generated from: data/kigali_scored.csv  (n={n})

RQ1: Does a multi-factor salience model better predict collective attention
     (Google review count) than a size-only baseline?

DV: log(google_review_count + 1) — log-transformed to address heavy tail

MODEL A — BASELINE (size-only)
  Predictor:   baseline_score_z = standardised log(physical_size_m2)
  Intercept:   {res_a['beta'][0]:.4f} (SE={se_a[0]:.4f}, t={t_a[0]:.3f}, p={p_a[0]:.4f})
  β_baseline:  {res_a['beta'][1]:.4f} (SE={se_a[1]:.4f}, t={t_a[1]:.3f}, p={p_a[1]:.4f})
  R²:          {res_a['r2']:.4f}
  AIC:         {aic_a:.2f}
  5-fold RMSE: {rmse_a_cv:.4f} ± {rmse_a_sd:.4f}

MODEL B — SALIENCE (multi-factor)
  Predictor:   salience_score_z = 0.40·visual + 0.35·cultural + 0.25·functional
  Intercept:   {res_b['beta'][0]:.4f} (SE={se_b[0]:.4f}, t={t_b[0]:.3f}, p={p_b[0]:.4f})
  β_salience:  {res_b['beta'][1]:.4f} (SE={se_b[1]:.4f}, t={t_b[1]:.3f}, p={p_b[1]:.4f})
  R²:          {res_b['r2']:.4f}
  AIC:         {aic_b:.2f}
  5-fold RMSE: {rmse_b_cv:.4f} ± {rmse_b_sd:.4f}

COMPARISON
  ΔR²   = {delta_r2:+.4f}  (B − A)    criterion ≥ +0.10 → {'MET' if criterion_r2 else 'not met'}
  ΔAIC  = {delta_aic:+.2f}  (A − B)    criterion > +2.0  → {'MET' if criterion_aic else 'not met'}
  p(β)  = {p_b[1]:.4f}             criterion < 0.05  → {'MET' if criterion_pval else 'not met'}
  ΔRMSE = {delta_rmse:+.4f}  (positive = B is better)

CONCLUSION: {'SUCCESS' if success else 'INCONCLUSIVE/NEGATIVE'}
{'The salience model meets at least one pre-registered success criterion.' if success else 'No pre-registered success criterion is met.'}
"""
    with open("outputs/03_regression_report.txt", "w") as f:
        f.write(report)

    # ── Plots ─────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 10))
    fig.patch.set_facecolor("#F5F2EB")
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

    palette = {"baseline": "#7F8C8D", "salience": "#2C5F3E", "accent": "#D4A853"}

    # 1. Scatter: Baseline vs log_review
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.scatter(Xa, y, color=palette["baseline"], alpha=0.65, s=40, edgecolors="white", lw=0.4)
    xs = np.linspace(Xa.min(), Xa.max(), 100)
    ax1.plot(xs, res_a["beta"][0] + res_a["beta"][1]*xs, color=palette["baseline"], lw=2)
    ax1.set_xlabel("Baseline Score (z)", fontsize=10)
    ax1.set_ylabel("log(Review Count + 1)", fontsize=10)
    ax1.set_title(f"Model A — Baseline\nR² = {res_a['r2']:.3f}", fontsize=11, fontweight="bold")
    ax1.set_facecolor("#FAFAF8")
    ax1.grid(True, alpha=0.3)

    # 2. Scatter: Salience vs log_review
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.scatter(Xb, y, color=palette["salience"], alpha=0.65, s=40, edgecolors="white", lw=0.4)
    xs = np.linspace(Xb.min(), Xb.max(), 100)
    ax2.plot(xs, res_b["beta"][0] + res_b["beta"][1]*xs, color=palette["salience"], lw=2)
    ax2.set_xlabel("Salience Score (z)", fontsize=10)
    ax2.set_ylabel("log(Review Count + 1)", fontsize=10)
    ax2.set_title(f"Model B — Salience\nR² = {res_b['r2']:.3f}", fontsize=11, fontweight="bold")
    ax2.set_facecolor("#FAFAF8")
    ax2.grid(True, alpha=0.3)

    # 3. R² comparison bar
    ax3 = fig.add_subplot(gs[0, 2])
    bars = ax3.bar(["Baseline", "Salience"],
                   [res_a["r2"], res_b["r2"]],
                   color=[palette["baseline"], palette["salience"]],
                   width=0.5, edgecolor="white")
    ax3.set_ylabel("R²", fontsize=10)
    ax3.set_title("R² Comparison", fontsize=11, fontweight="bold")
    ax3.set_ylim(0, max(res_a["r2"], res_b["r2"]) * 1.4)
    ax3.axhline(0, color="black", lw=0.5)
    for bar, val in zip(bars, [res_a["r2"], res_b["r2"]]):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax3.set_facecolor("#FAFAF8")
    ax3.grid(True, alpha=0.3, axis="y")

    # 4. Residual plot: Model A
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.scatter(res_a["y_hat"], res_a["residuals"], color=palette["baseline"], alpha=0.65, s=35, edgecolors="white", lw=0.4)
    ax4.axhline(0, color="black", lw=1, linestyle="--")
    ax4.set_xlabel("Fitted Values", fontsize=10)
    ax4.set_ylabel("Residuals", fontsize=10)
    ax4.set_title("Residuals — Model A", fontsize=11, fontweight="bold")
    ax4.set_facecolor("#FAFAF8")
    ax4.grid(True, alpha=0.3)

    # 5. Residual plot: Model B
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.scatter(res_b["y_hat"], res_b["residuals"], color=palette["salience"], alpha=0.65, s=35, edgecolors="white", lw=0.4)
    ax5.axhline(0, color="black", lw=1, linestyle="--")
    ax5.set_xlabel("Fitted Values", fontsize=10)
    ax5.set_ylabel("Residuals", fontsize=10)
    ax5.set_title("Residuals — Model B", fontsize=11, fontweight="bold")
    ax5.set_facecolor("#FAFAF8")
    ax5.grid(True, alpha=0.3)

    # 6. CV-RMSE comparison
    ax6 = fig.add_subplot(gs[1, 2])
    bars2 = ax6.bar(["Baseline", "Salience"],
                    [rmse_a_cv, rmse_b_cv],
                    yerr=[rmse_a_sd, rmse_b_sd],
                    color=[palette["baseline"], palette["salience"]],
                    width=0.5, edgecolor="white", capsize=5, error_kw={"elinewidth": 1.5})
    ax6.set_ylabel("CV-RMSE (5-fold)", fontsize=10)
    ax6.set_title("Cross-Validated RMSE\n(lower is better)", fontsize=11, fontweight="bold")
    ax6.set_ylim(0, max(rmse_a_cv, rmse_b_cv) * 1.5)
    for bar, val in zip(bars2, [rmse_a_cv, rmse_b_cv]):
        ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.04,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax6.set_facecolor("#FAFAF8")
    ax6.grid(True, alpha=0.3, axis="y")

    fig.suptitle("RQ1: Does Salience Better Predict Collective Attention?\nModel A (Baseline) vs Model B (Salience)",
                 fontsize=13, fontweight="bold", y=0.98)

    plt.savefig("outputs/03_regression_plot.png", dpi=150, bbox_inches="tight",
                facecolor="#F5F2EB")
    plt.close()

    print("\n[✓] Regression results → outputs/03_regression_results.csv")
    print("[✓] Regression report  → outputs/03_regression_report.txt")
    print("[✓] Regression plots   → outputs/03_regression_plot.png")
    return results_df


if __name__ == "__main__":
    main()
