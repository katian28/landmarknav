# Landmark Nav

**A landmark ranking model for Kigali, evaluated against digital attention and spatial distinctiveness**

Katia Gwaneza Nkurunziza · Minerva University · CP192 Mini Capstone · 2026

---

## What this project does

Navigation in Kigali — and in most cities where GPS is unreliable and street addresses are not how directions work — depends on landmarks. People say *"turn right at the roundabout sculpture"* not *"turn at coordinates -1.9452, 30.0918."*

This project builds a formal model that ranks landmarks at decision points (junctions) along a corridor in Kigali, and tests whether it outperforms a naive size-only baseline. It does **not** build a routing app — it asks a narrower, testable question: which landmark should you point someone to, and why?

The model is grounded in Kevin Lynch's (1960) theory of urban imageability, which proposes that effective landmarks share three properties: visual prominence, cultural significance, and functional utility.

---

## Repository structure

```
landmark-nav/
│
├── README.md                   ← you are here
├── requirements.txt            ← Python dependencies
├── .gitignore
│
├── landmark_nav/               ← Kigali model
│   ├── 01_extract_osm.py       Dataset construction / OSM extraction
│   ├── 02_scoring.py           Baseline & salience scoring + sensitivity analysis
│   ├── 03_regression.py        RQ1: regression validation
│   ├── 04_distinctiveness.py   RQ2: spatial distinctiveness analysis
│   ├── run_all.py              Runs full pipeline in sequence
│   ├── README.md               Kigali-specific documentation
│   ├── PROCESS_LOG.md          Decision log (methodology rationale)
│   ├── data/
│   │   ├── kigali_pois.csv     41 POIs, 7 decision nodes, KN3/KN5 corridor
│   │   ├── decision_nodes.csv  Junction coordinates
│   │   ├── kigali_scored.csv   Scored dataset with rankings
│   │   └── kigali_final.csv    Final dataset with distinctiveness scores
│   └── outputs/
│       ├── 02_rankings_table.csv
│       ├── 02_sensitivity_analysis.csv
│       ├── 03_regression_plot.png
│       ├── 03_regression_report.txt
│       ├── 03_regression_results.csv
│       ├── 04_distinctiveness_plot.png
│       ├── 04_distinctiveness_report.txt
│       └── 04_distinctiveness_results.csv
│
└── landmark_nav_nyc/           ← NYC proof-of-concept (real data validation)
    ├── run_nyc.py
    ├── README.md
    ├── data/
    │   └── nyc_pois.csv        20 POIs, 4 nodes, Broadway corridor
    └── outputs/
        ├── nyc_results.png
        ├── nyc_scored.csv
        ├── nyc_distinctiveness.csv
        ├── nyc_sensitivity.csv
        └── comparison_table.csv
```

---

## Research questions

**RQ1:** Does the multi-factor salience model better predict collective digital attention (Google review counts) than a size-only baseline?

**RQ2:** Does the salience model select more spatially distinctive landmarks at decision points than the size-only baseline?

Both questions were tested using pre-registered success criteria set before any analysis was run.

---

## The model

Two models are compared:

**Model A — Baseline**
```
Baseline_Score = standardised(log(physical_size_m²))
```
Ranks by building size. Intentionally naive — sets the contrast.

**Model B — Salience**
```
Salience_Score = 0.40 × visual_z + 0.35 × cultural_ind + 0.25 × functional_z
```

| Dimension | Weight | Justification |
|-----------|--------|---------------|
| Visual | 0.40 | Lynch (1960): perceptual clarity is what people process first at a junction |
| Cultural | 0.35 | Named institutions persist in mental maps independently of visual salience |
| Functional | 0.25 | Service landmarks cluster, reducing individual distinctiveness — lowest weight |

Weights were set theoretically before any data was collected, not optimised on the data. A sensitivity analysis confirms rankings are stable across ±10% perturbations (Spearman ρ ≥ 0.93 in all cases).

---

## Quick start

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/landmark-nav.git
cd landmark-nav

# Install dependencies
pip install -r requirements.txt

# Run the Kigali pipeline (uses existing dataset)
cd landmark_nav/
python run_all.py

# Run from a specific module (e.g. after updating data)
python run_all.py --from 2

# Run the NYC proof-of-concept
cd ../landmark_nav_nyc/
python run_nyc.py
```

---

## Running with live OSM data

When internet is available, the pipeline can pull real landmark data from OpenStreetMap:

```bash
cd landmark_nav/
pip install osmnx geopandas
python 01_extract_osm.py --real
```

This extracts actual POIs from the KN3/KN5 bounding box and replaces `data/kigali_pois.csv`. Then run from module 2: `python run_all.py --from 2`.

---

## On the validation data

This project does **not** use Google review counts for Kigali validation, and this is a deliberate methodological decision — not a gap.

During data collection, it became clear that the landmarks most central to how Kigali residents navigate — named trees, hills, informal gathering points, places known as *"ku giti cy'inyoni"* (at the tree of birds) — have no Google Maps listing and no reviews. They exist in collective oral memory, not in any database. Using review counts to validate a model of Kigali navigation would measure commercial digital visibility, not spatial salience.

The NYC proof-of-concept run (Broadway corridor, real Google Maps counts) confirms that the pipeline produces valid results on real data when that data is available and appropriate. Real Kigali validation requires a different method: interviews with moto-taxi drivers and residents who navigate by these landmarks daily.

---

## Results summary

| Metric | Kigali (synthetic) | NYC (real) |
|--------|-------------------|------------|
| Baseline R² | 0.245 | 0.581 |
| Salience R² | 0.448 | 0.771 |
| ΔR² | +0.203 ✓ | +0.190 ✓ |
| ΔAIC | +12.8 ✓ | +12.1 ✓ |
| p (β_salience) | <0.001 ✓ | <0.001 ✓ |
| Δ Distinctiveness | +62.5% | +50.0% |
| Distinct. significance | p=0.028 ✓ | p=0.108 (n=4) |

All three pre-registered RQ1 success criteria met in both cities. RQ2 met in Kigali.

---

## Dependencies

See `requirements.txt`. Core: `pandas`, `numpy`, `scipy`, `matplotlib`. Optional for live OSM extraction: `osmnx`, `geopandas`.

---

## References

- Lynch, K. (1960). *The Image of the City*. MIT Press.
- James, G., Witten, D., Hastie, T., & Tibshirani, R. (2013). *An Introduction to Statistical Learning*. Springer.
- Raubal, M., & Winter, S. (2002). Enriching wayfinding instructions with local landmarks. *GIScience 2002*, 243–259.
- Salganik, M. J. (2017). *Bit by Bit: Social Research in the Digital Age*. Princeton University Press.
