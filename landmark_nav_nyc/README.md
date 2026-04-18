# Landmark Nav — NYC Proof-of-Concept
## Real-Data Pipeline Validation
**Katia Gwaneza Nkurunziza · Minerva University · 2026**

---

## What This Is

This folder contains a real-data validation run of the Landmark Nav pipeline on a
New York City corridor. It exists for one reason: to confirm the methodology produces
valid, interpretable results when fed actual Google Maps review counts rather than
the synthetic data used in the Kigali model.

**This is not a claim about navigation in New York City.**

NYC was chosen purely because it has dense, reliable Google Maps coverage — the data
problem that prevented real Kigali validation. The theoretical basis of the project
(landmark navigation in GPS-poor environments where verbal directions are the primary
wayfinding method) does not apply to New York, where GPS is ubiquitous and street
addresses are routinely used for navigation.

---

## Corridor

**Broadway, Manhattan — Union Square to Herald Square**
14th Street (Union Square) → 34th Street (Herald Square)
~2km · 4 decision nodes · 20 POIs

| Node | Location |
|------|----------|
| N01 | Union Square (14th St) |
| N02 | Flatiron / Madison Square Park (23rd St) |
| N03 | 27th St / Park Ave South junction |
| N04 | Herald Square (34th St) |

---

## What Was Kept Identical to the Kigali Model

- Same weights: Visual 0.40, Cultural 0.35, Functional 0.25
- Same scoring formulas (z-score standardisation)
- Same regression design (OLS, log-transformed DV, 5-fold CV)
- Same distinctiveness metric (1 / corridor-wide category count)
- Same success criteria

Nothing was changed to improve the NYC results. The point is to test the same model
on real data, not to optimise a new model for NYC.

---

## Data Notes

Review counts in `data/nyc_pois.csv` have three verification statuses:

| Status | Meaning |
|--------|---------|
| `confirmed` | Count verified from published sources (Flatiron: 14,082; Empire State: ~105,000) |
| `VERIFY` | Count estimated from web search — should be checked on Google Maps |
| `estimated` | Count estimated for low-review places (banks, pharmacies) — unlikely to affect results |

Before final submission, open Google Maps and check all entries marked `VERIFY`.

---

## Results

| Metric | Kigali (synthetic) | NYC (real) |
|--------|-------------------|------------|
| Baseline R² | 0.245 | 0.581 |
| Salience R² | 0.448 | 0.771 |
| ΔR² | +0.203 | +0.190 |
| ΔAIC | +12.8 | +12.1 |
| p (β_salience) | <0.001 | <0.001 |
| Δ Distinctiveness | +62.5% | +50.0% |
| Data | Synthetic | Real ✓ |

The near-identical ΔR² and ΔAIC values across two different cities with different
data types strengthen confidence that the salience model is capturing something real,
not fitting noise in a small synthetic dataset.

---

## Files

```
data/
  nyc_pois.csv              20 POIs with real review counts

outputs/
  nyc_results.png           Full 6-panel results plot
  nyc_scored.csv            Scored dataset with rankings
  nyc_distinctiveness.csv   Per-node distinctiveness comparison
  nyc_sensitivity.csv       Weight stability analysis
  comparison_table.csv      Kigali vs NYC side-by-side

run_nyc.py                  Full pipeline (scoring + regression + distinctiveness)
```

---

## How to Run

```bash
cd landmark_nav_nyc/
python run_nyc.py
```

Outputs are written to `outputs/`. No dependencies beyond pandas, numpy, scipy, and matplotlib.
