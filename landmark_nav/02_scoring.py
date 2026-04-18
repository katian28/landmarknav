"""
Module 2: Baseline & Salience Scoring
======================================
Landmark Nav Mini Capstone
Katia Gwaneza Nkurunziza · Minerva University · 2026

Computes rankings for all POIs under two models:
  Model A (Baseline):  rank by standardised log(physical_size)
  Model B (Salience):  rank by weighted combination of visual, cultural, functional

Also runs sensitivity analysis: perturbs weights ±10% and checks
ranking stability via Spearman correlation.

INPUT:   data/kigali_pois.csv
OUTPUT:  data/kigali_scored.csv
         outputs/02_rankings_table.csv
         outputs/02_sensitivity_analysis.csv
"""

import os
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings("ignore")

os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ── Weight justifications (document these in your write-up) ──────────────────
"""
W1 = 0.40  Visual prominence
    Lynch (1960) identifies perceptual clarity as the primary driver of
    imageability. Visual contrast and height are the most immediately
    processed cues during navigation. Highest weight.

W2 = 0.35  Cultural indicator
    Named institutions, religious sites, and government buildings carry
    collective social meaning that transcends individual familiarity.
    Near-equal to visual because cultural anchors persist in mental maps
    even when visual cues are obscured.

W3 = 0.25  Functional utility
    Banks, fuel stations, and markets generate repeat visits and are
    commonly referenced in verbal directions ("past the Total station").
    Lower weight because functional landmarks cluster (multiple banks
    on one block) reducing their individual distinctiveness.

Why these three?
    They operationalise Lynch's three sub-components of imageability:
    identity (visual), structure (cultural placement), meaning (functional role).
    No ML — every weight is interpretable and theoretically grounded.

Why 5-fold CV?
    N~50 is small. 5-fold gives 10 training samples per fold — enough for
    a simple linear regression. Leave-one-out would overfit diagnostics;
    10-fold would leave too few test points per fold. 5-fold is the
    standard balance for small datasets (James et al., 2013, p.184).

Why 75m radius?
    Average pedestrian decision horizon at an intersection is 50–100m
    (Raubal & Winter, 2002). 75m is the midpoint, captures the full
    visual field at a typical Kigali junction without pulling in
    landmarks from the next block.
"""

WEIGHTS = {"w1_visual": 0.40, "w2_cultural": 0.35, "w3_functional": 0.25}
PERTURB = 0.10   # ±10% sensitivity check


def zscore(series):
    return (series - series.mean()) / series.std()


def compute_salience(df, w1, w2, w3):
    """Compute salience score for given weights."""
    score = (
        w1 * df["visual_score_z"] +
        w2 * df["cultural_ind"] +
        w3 * df["functional_ut_z"]
    )
    return zscore(score)


def rank_within_node(df, score_col):
    """Rank POIs within each decision node (rank 1 = best landmark)."""
    return df.groupby("node_id")[score_col].rank(ascending=False, method="first")


def sensitivity_analysis(df):
    """
    Perturb each weight by ±10% while holding others constant (re-normalised),
    recompute salience, and measure Spearman rank correlation with nominal model.
    """
    w1, w2, w3 = WEIGHTS["w1_visual"], WEIGHTS["w2_cultural"], WEIGHTS["w3_functional"]
    nominal = compute_salience(df, w1, w2, w3)

    results = []
    for param, delta in [("w1_visual", PERTURB), ("w1_visual", -PERTURB),
                          ("w2_cultural", PERTURB), ("w2_cultural", -PERTURB),
                          ("w3_functional", PERTURB), ("w3_functional", -PERTURB)]:
        dw = {"w1_visual": w1, "w2_cultural": w2, "w3_functional": w3}
        dw[param] += delta
        total = sum(dw.values())
        dw = {k: v/total for k, v in dw.items()}   # re-normalise to sum=1
        perturbed = compute_salience(df, dw["w1_visual"], dw["w2_cultural"], dw["w3_functional"])
        rho, pval = spearmanr(nominal, perturbed)
        results.append({
            "perturbation": f"{param} {'+' if delta>0 else ''}{int(delta*100)}%",
            "w1_visual":    round(dw["w1_visual"], 3),
            "w2_cultural":  round(dw["w2_cultural"], 3),
            "w3_functional": round(dw["w3_functional"], 3),
            "spearman_rho": round(rho, 4),
            "p_value":      round(pval, 4),
            "stable":       rho >= 0.90,
        })
    return pd.DataFrame(results)


def main():
    print("[→] Loading dataset …")
    df = pd.read_csv("data/kigali_pois.csv")
    print(f"    {len(df)} POIs across {df['node_id'].nunique()} decision nodes")

    # ── Recompute z-scores fresh (in case dataset was edited) ────────────
    df["physical_size_z"] = zscore(np.log1p(df["physical_size_m2"]))
    df["visual_score_z"]  = zscore(df["visual_score_raw"])
    df["functional_ut_z"] = zscore(df["functional_ut_raw"])
    df["log_review"]      = np.log1p(df["google_review_count"])

    # ── Baseline score ────────────────────────────────────────────────────
    df["baseline_score_z"] = df["physical_size_z"]

    # ── Salience score ────────────────────────────────────────────────────
    w1, w2, w3 = WEIGHTS["w1_visual"], WEIGHTS["w2_cultural"], WEIGHTS["w3_functional"]
    df["salience_score_z"] = compute_salience(df, w1, w2, w3)

    # ── Rankings within each node ─────────────────────────────────────────
    df["baseline_rank"] = rank_within_node(df, "baseline_score_z").astype(int)
    df["salience_rank"]  = rank_within_node(df, "salience_score_z").astype(int)

    # ── Top-ranked landmark per node under each model ─────────────────────
    top_baseline = df[df["baseline_rank"] == 1][["node_id", "name", "category",
                                                   "baseline_score_z"]].copy()
    top_baseline.columns = ["node_id", "baseline_top", "baseline_category", "baseline_score"]

    top_salience = df[df["salience_rank"] == 1][["node_id", "name", "category",
                                                   "salience_score_z"]].copy()
    top_salience.columns = ["node_id", "salience_top", "salience_category", "salience_score"]

    rankings_table = pd.merge(top_baseline, top_salience, on="node_id")
    rankings_table["same_landmark"] = rankings_table["baseline_top"] == rankings_table["salience_top"]
    print("\n[✓] Top landmarks per node:")
    print(rankings_table[["node_id", "baseline_top", "salience_top", "same_landmark"]].to_string(index=False))

    # ── Sensitivity analysis ──────────────────────────────────────────────
    print("\n[→] Running sensitivity analysis (±10% weight perturbations) …")
    sens_df = sensitivity_analysis(df)
    print(sens_df[["perturbation", "spearman_rho", "stable"]].to_string(index=False))
    all_stable = sens_df["stable"].all()
    print(f"\n    Model is {'STABLE ✓' if all_stable else 'UNSTABLE ✗'} across all perturbations")
    print(f"    (Stability criterion: Spearman ρ ≥ 0.90)")

    # ── Save ──────────────────────────────────────────────────────────────
    df.to_csv("data/kigali_scored.csv", index=False)
    rankings_table.to_csv("outputs/02_rankings_table.csv", index=False)
    sens_df.to_csv("outputs/02_sensitivity_analysis.csv", index=False)
    print("\n[✓] Saved scored dataset → data/kigali_scored.csv")
    print("[✓] Rankings table      → outputs/02_rankings_table.csv")
    print("[✓] Sensitivity results → outputs/02_sensitivity_analysis.csv")
    return df, rankings_table, sens_df


if __name__ == "__main__":
    main()
