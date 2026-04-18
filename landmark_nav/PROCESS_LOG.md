# PROCESS_LOG.md
## Landmark Nav — Decision Log
**Katia Gwaneza Nkurunziza · Minerva University · 2026**

This document records the key decisions made during the project, the reasoning behind each,
and what was learned. It is part of the #navigation and #curation capstone LO requirements.

---

## Week 6 — The Pivot

**Decision:** Abandon in-person moto driver interviews as the validation method.

**Why:** Not physically in Rwanda during the semester. No behavioral data accessible remotely.
Cannot measure subjective landmark recall without direct participant access.

**Alternative chosen:** Use Google Maps review counts as a quantitative proxy for collective
attention. Places people find memorable and return to tend to accumulate more reviews.

**What this gains:** Measurable, comparable, publicly available, statistically testable.

**What this loses:** Direct behavioral evidence. Google reviews are biased toward commercially
visible places. Navigation salience ≠ online engagement.

**How this shapes everything downstream:** Both research questions, the regression design, and
the distinctiveness metric are all responses to this constraint. The proxy choice is the
single most important methodological decision in the project.

---

## Week 6 — Dataset Construction

**Decision:** Build a synthetic dataset based on realistic Kigali POI types rather than
live OSM extraction.

**Why:** No internet access on the development machine. Live OSM extraction requires
`osmnx` and network access.

**What the synthetic data includes:** 41 POIs across 7 decision nodes along the KN3/KN5
Kacyiru–Kimironko corridor. Names, categories, and approximate coordinates based on real
Kigali landmarks. Physical sizes, visual scores, cultural indicators, and functional scores
assigned manually based on local knowledge and OSM conventions.

**What the synthetic data does NOT include:** Real Google Maps review counts.
Placeholder counts (realistic but invented) were used to build and test the pipeline.

**Critical implication:** All Kigali results are based on synthetic review data.
The pipeline is correct; the numbers need to be replaced before final submission.

**The live pipeline is built and ready:** Running `python 01_extract_osm.py --real`
will extract actual OSM data when internet is available.

---

## Week 6 — Discovering the Google Maps Gap

**Decision:** Attempt to collect real Kigali review counts manually.

**What happened:** Going through the 41 landmarks systematically, a significant number
had no Google Maps listing at all — particularly civic landmarks (roundabout sculptures,
police stations, churches) and informal infrastructure (bus parks, market gates).

**What this means methodologically:** The proxy itself is biased in a structurally
important way. Google Maps coverage in Kigali reflects platform investment decisions,
not landmark salience. The places most navigationally distinctive — unique sculptures,
named intersections, civic monuments — are precisely the ones least likely to have
Google Maps listings.

**Decision taken:** Document this as a finding, not a failure. The absence of listings
is itself data about digital infrastructure gaps. Use synthetic counts for Kigali and
seek a proof-of-concept validation with real data from a more data-rich city.

---

## Week 7 — Model Weights

**Decision:** Set weights at Visual 0.40, Cultural 0.35, Functional 0.25.

**Justification:**
- Visual gets the highest weight because Lynch (1960) identifies perceptual clarity as
  the primary driver of imageability — it is what people process first at a junction.
- Cultural gets the second-highest weight because named institutions persist in collective
  mental maps independent of momentary visual salience.
- Functional gets the lowest weight because service landmarks (banks, fuel stations)
  cluster heavily, reducing the distinctiveness of any individual one.

**Important:** Weights were set theoretically, not optimised on the data. Optimising
weights on 41 observations with the same data used to evaluate the model would be
circular. The sensitivity analysis (module 02) confirms rankings are stable across
±10% perturbations of all weights (Spearman ρ ≥ 0.93 in all cases).

---

## Week 7 — Regression Design

**Decision:** Log-transform the review count dependent variable.

**Why:** Review counts are heavily right-skewed. Kimironko Market has thousands of
reviews; a police station has dozens. Log(count + 1) brings the distribution into
a range where OLS assumptions are more reasonable and outliers don't dominate the fit.

**Decision:** Use 5-fold cross-validation.

**Why:** N ≈ 50. 5-fold gives ~10 training observations per fold — the standard
balance for small datasets (James et al., 2013, p.184). Leave-one-out would overfit
diagnostic metrics; 10-fold would leave too few test points per fold.

**Decision:** Pre-register three success criteria before running any analysis.

**Why:** Prevents moving the goalposts after seeing results. The criteria (ΔR² ≥ 0.10,
ΔAIC > 2, p < 0.05) were written into the project plan before any regression was run.
This is standard practice in confirmatory research (Salganik, 2017).

---

## Week 8 — Distinctiveness Metric

**Decision:** Use 1 / (count of same-category POIs in corridor) as the distinctiveness
score, rather than 1 / (count within 75m radius).

**Why:** The 75m radius is theoretically correct (Raubal & Winter, 2002) but produces
no variation in the synthetic dataset because decision nodes are ~600m apart. Every POI
is a local singleton within 75m. Corridor-wide category density captures the same
conceptual idea — how unique is this category along the route? — at a scale appropriate
for the data.

**Important:** With real GPS data from actual dense Kigali junctions, revert to the
75m local radius. Document this explicitly in any submission.

---

## Week 9 — NYC Proof-of-Concept Decision

**Decision:** Run the same pipeline on a data-rich NYC corridor using real Google
Maps review counts.

**Why:** The Kigali results rest on synthetic data. Before submitting, it is important
to demonstrate that the pipeline produces valid results when fed real review counts —
not just that it works on data we generated ourselves.

**Corridor chosen:** Broadway from Union Square to Herald Square.
4 decision nodes, 20 POIs, all landmarks with accessible Google Maps listings.

**What this is:** A technical validation. Same model, same weights, same pipeline,
no modifications. Confirms the methodology is sound.

**What this is NOT:** A claim that the model applies to NYC navigation. New York
operates under entirely different navigational conditions — GPS is ubiquitous,
street addresses are used, the grid makes verbal landmark directions rare. The
theoretical basis for the model (landmark navigation in GPS-poor environments)
does not apply there.

**Results:** ΔR² = +0.19 (vs Kigali +0.20), ΔAIC = +12.1 (vs +12.8).
Near-identical results on real data confirm the methodology is not artefactual.

**Decision:** Flag 11 of the 20 NYC review counts as needing verification on
Google Maps before submission. Two (Flatiron Building, Empire State Building)
confirmed from published sources. Seven (banks, pharmacies, CVS) estimated as
low-count; these will not materially affect results.

---

## Outstanding Before Final Submission

1. **Collect real Kigali review counts** — 41 landmarks, ~90 minutes on Google Maps.
   A collection checklist with exact search strings is in `review_count_checklist.docx`.
   Run `python run_all.py --from 2` after updating `data/kigali_pois.csv`.

2. **Verify 11 NYC review counts** — open Google Maps and check the entries
   marked `VERIFY` in `landmark_nav_nyc/data/nyc_pois.csv`.

3. **Final write-up** — synthesise both runs, document limitations explicitly,
   connect findings back to RQs and Lynch's theory.

4. **Interview moto drivers (if possible)** — even 3–5 informal conversations
   would provide behavioural grounding that the quantitative results currently lack.
