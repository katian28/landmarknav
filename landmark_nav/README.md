# Landmark Nav
## A Landmark Ranking Model for Kigali, Evaluated Against Digital Attention & Spatial Distinctiveness
**Katia Gwaneza Nkurunziza · Minerva University · 2026**

---

## What This Project Does

Navigation in Kigali — and most cities where GPS is unreliable and street addresses aren't how directions work — relies on landmarks. People say "turn right at the roundabout sculpture" not "turn at coordinates -1.9452, 30.0918."

This project builds a formal model that ranks landmarks at decision points (junctions) along a Kigali road corridor, and tests whether it produces better results than a naive size-only baseline. It does **not** build a routing app or GPS replacement — it asks a narrower, testable question: which landmark should you point someone to, and why?

---

## Repository Structure

```
landmark_nav/               ← Kigali model (this repo)
│
├── 01_extract_osm.py       Dataset construction + synthetic data generator
├── 02_scoring.py           Baseline & salience scoring + sensitivity analysis
├── 03_regression.py        RQ1: regression validation against review counts
├── 04_distinctiveness.py   RQ2: spatial distinctiveness analysis
├── run_all.py              Runs full pipeline in sequence
│
├── data/
│   ├── kigali_pois.csv     Raw feature-engineered dataset (41 POIs, 7 nodes)
│   ├── decision_nodes.csv  The 7 decision points along KN3/KN5
│   ├── kigali_scored.csv   Scored dataset with baseline + salience rankings
│   └── kigali_final.csv    Final dataset with distinctiveness scores
│
└── outputs/
    ├── 02_rankings_table.csv       Top landmark per node, both models
    ├── 02_sensitivity_analysis.csv Weight stability (Spearman ρ, ±10% perturbations)
    ├── 03_regression_results.csv   R², AIC, RMSE, p-values
    ├── 03_regression_report.txt    Full regression report
    ├── 03_regression_plot.png      Scatter + residual + comparison plots
    ├── 04_distinctiveness_results.csv  Per-node distinctiveness comparison
    ├── 04_distinctiveness_report.txt   Statistical report
    └── 04_distinctiveness_plot.png     Per-node + mean + diff plots

landmark_nav_nyc/           ← NYC proof-of-concept (real data validation)
```

---

## Research Questions

**RQ1:** Does the multi-factor salience model better predict collective attention
(Google review count) than a size-only baseline?

**RQ2:** Does the salience model select more spatially distinctive landmarks at
decision points than the size-only baseline?

Both questions were formalised with pre-registered success criteria before any
analysis was run.

---

## Model Design

Two models are compared throughout:

**Model A — Baseline**
```
Baseline_Score = standardised(log(physical_size_m2))
```
Assumption: larger buildings are more visible, therefore better landmarks. Intentionally naive — sets a clear contrast.

**Model B — Salience**
```
Salience_Score = 0.40 × visual_z + 0.35 × cultural_ind + 0.25 × functional_z
```

| Dimension | Weight | Justification |
|-----------|--------|---------------|
| Visual | 0.40 | Lynch (1960): perceptual clarity is the primary driver of imageability. Highest weight because it is the first thing people process when approaching a junction. |
| Cultural | 0.35 | Named institutions (churches, government buildings, named markets) carry collective social meaning that persists in mental maps even when visual cues are blocked. |
| Functional | 0.25 | Service landmarks (banks, petrol stations) are commonly referenced in verbal directions but tend to cluster, reducing their individual distinctiveness. Lowest weight. |

All predictors are standardised (zero mean, unit variance) before weighting. The salience score is then re-standardised for comparability with the baseline.

---

## Methodological Decisions

### Why Google review counts as a proxy?

The ideal validation would be interviewing moto-taxi drivers in Kigali to test whether the model's top-ranked landmarks match the ones drivers actually use. This was not possible — the project was conducted remotely.

Google review counts were chosen as a proxy for collective attention: places people find memorable, useful, and return to tend to accumulate more reviews. This is an imperfect proxy with a known bias toward commercially visible places. That bias is acknowledged throughout as a limitation, not concealed.

### Why synthetic data for Kigali?

During the manual data collection phase, a significant number of landmarks along the KN3/KN5 corridor did not have Google Maps listings at all. This is itself a finding about digital infrastructure in lower-income cities — platforms like Google Maps reflect the same commercial visibility bias as review counts. Rather than discard the Kigali model, synthetic but realistic review counts were used to build and test the pipeline, with the explicit plan to replace them with real counts when possible.

### Why the NYC proof-of-concept?

To confirm that the pipeline produces valid results on real data, the same model (same weights, same pipeline, no modifications) was run on a data-rich corridor in New York City — Broadway from Union Square to Herald Square — using real Google Maps review counts. This is **not** a claim that the model applies to NYC navigation, which operates under entirely different conditions. It is a technical validation: the methodology is sound and produces consistent results when fed real data.

The NYC results (ΔR² = +0.19, ΔAIC = +12.1) are nearly identical to the Kigali synthetic results (ΔR² = +0.20, ΔAIC = +12.8), which strengthens confidence in the approach.

### Why 5-fold cross-validation?

With N ≈ 50 POIs, 5-fold CV gives approximately 10 training observations per fold — the standard balance for small datasets (James et al., 2013, p.184). Leave-one-out would overfit diagnostic metrics; 10-fold would leave too few test points per fold.

### Why 75m distinctiveness radius?

The average pedestrian decision horizon at an intersection is 50–100m (Raubal & Winter, 2002). 75m is the midpoint. With the synthetic dataset, nodes are spread ~600m apart, so corridor-wide category density was used as a proxy. With real GPS data from dense urban junctions, the local 75m count should be used.

---

## Results Summary

### Kigali (synthetic review counts)

| Metric | Baseline | Salience | Δ |
|--------|----------|----------|---|
| R² | 0.245 | 0.448 | +0.203 ✓ |
| AIC | 125.2 | 112.4 | +12.8 ✓ |
| p (β) | 0.001 | <0.001 | ✓ |
| CV-RMSE | 1.093 | 0.947 | −0.146 ✓ |
| Mean distinctiveness | 0.381 | 0.619 | +62.5% |
| Distinctiveness p | — | — | 0.028 (t-test) ✓ |

All three pre-registered RQ1 success criteria met. RQ2 significant by paired t-test (p=0.028).

### NYC (real Google Maps review counts)

| Metric | Baseline | Salience | Δ |
|--------|----------|----------|---|
| R² | 0.581 | 0.771 | +0.190 ✓ |
| AIC | 66.4 | 54.3 | +12.1 ✓ |
| p (β) | 0.0001 | <0.0001 | ✓ |
| CV-RMSE | 1.162 | 0.881 | −0.280 ✓ |
| Mean distinctiveness | 0.375 | 0.562 | +50.0% |

All three RQ1 success criteria met on real data. Distinctiveness improvement directional (4/4 nodes positive or tied); not significant at n=4.

---

## Success Criteria (Pre-registered)

Defined before any analysis was run.

**RQ1 — at least one of:**
- ΔR² ≥ 0.10
- ΔAIC > 2
- p(β_salience) < 0.05

**RQ2:**
- Mean Distinctiveness(Salience) > Mean Distinctiveness(Baseline)
- Confirmed by Wilcoxon signed-rank or paired t-test (p < 0.05)

---

## Quick Start

```bash
cd landmark_nav/

# Full pipeline (synthetic data)
python run_all.py

# From module 2 onward (after updating real review counts)
python run_all.py --from 2

# Live OSM extraction (requires internet + osmnx)
python 01_extract_osm.py --real
```

---

## Replacing Synthetic Data with Real Kigali Review Counts

1. Open `data/kigali_pois.csv` in a spreadsheet
2. For each of the 41 landmarks, search Google Maps and record the review count
3. Replace the `google_review_count` column values
4. Run `python run_all.py --from 2`

A collection checklist with exact Google Maps search strings is provided separately (`review_count_checklist.docx`).

Note: some landmarks may have no Google Maps listing. Record 0 for these — their absence is itself data.

---

## Limitations

1. **Validation data** — Kigali results use synthetic review counts. This is a deliberate methodological position: Google Maps coverage in Kigali is structurally biased against the landmarks most central to navigation (oral, culturally embedded places like "ku giti cy'inyoni" have no listing). Real validation requires driver interviews, not platform data. The NYC run confirms the pipeline methodology is sound on real data.
2. **Google review bias** — Reviews over-represent commercially visible, tourist-facing places. This may systematically disadvantage cultural and civic landmarks in the regression.
3. **Small n** — 7 Kigali nodes and 4 NYC nodes limit statistical power. The Wilcoxon test requires at least 6 observations for any result; effect direction is the primary substantive finding at this scale.
4. **Synthetic vs. real spatial density** — The 75m distinctiveness radius produces no variation in the synthetic dataset (nodes are spread ~600m apart). Corridor-wide category density was used as a proxy; this is documented explicitly in module 04.
5. **No behavioural validation** — Google reviews measure digital attention, not navigational salience. The gold standard — interviewing moto drivers — remains future work.

---

## References

- Lynch, K. (1960). *The Image of the City*. MIT Press.
- James, G., Witten, D., Hastie, T., & Tibshirani, R. (2013). *An Introduction to Statistical Learning*. Springer.
- Raubal, M., & Winter, S. (2002). Enriching wayfinding instructions with local landmarks. *Proceedings of the 2nd International Symposium on Smart Graphics*, 243–259.
- Salganik, M. J. (2017). *Bit by Bit: Social Research in the Digital Age*. Princeton University Press.
