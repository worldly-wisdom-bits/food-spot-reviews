# Berkeley / Bay Area Food Spots — Faceted Browser

Info 202 final project. A faceted browser over **364 review records across 244 venue entries (243 case-normalized names); 234 substantive records manually assessed** (Reddit threads, a food blog, Beli, word of mouth), with:

- **Hand-built facets**: venue type, cuisine, axial codes, coding status, source, city, times mentioned
- **Automatic facets**: unsupervised text clusters (K-means, k=8) and model-predicted axial codes (TF-IDF + logistic regression)
- **Plain-English search**: review-level BM25 ranking aggregated by maximum review score per venue, combinable with any facet or distance filter
- **A map** (Leaflet + Esri tiles) and a per-spot drawer showing every comment with *your* codes beside the *model's*
- **Findings page** (`docs/analysis.html`): what the classifier and clusterer found, what my facets missed, and where they impose structure the data doesn't support

**Live site:** https://worldly-wisdom-bits.github.io/food-spot-reviews/index.html

## Run locally
No build step. Open `docs/index.html` in a browser (data is loaded from `docs/data/spots.js`, so `file://` works). The map needs internet for Leaflet and tiles; everything else works offline.

## Reproduce the analysis
```
pip install pandas scikit-learn scipy matplotlib openpyxl
./run_all.sh        # experiment -> figures -> docs/data/spots.js
```
| File | What it does |
|---|---|
| `data/Bay_Area_Food_Spots-coded.xlsx` | the hand-coded spreadsheet (source of truth) |
| `data/spot_meta.json` | cuisine + coordinates per spot (from the original map page) |
| `analysis/experiment.py` | classifier (grouped CV), K-means / Ward / NMF, facet agreement |
| `analysis/experiment2.py` | repeated CV, always-yes baseline, permutation baselines, theme scan |
| `analysis/figs.py` | figures in `docs/img/` |
| `analysis/export.py` | writes `docs/data/spots.js` and `data/spots.json` for the browser |

## Presentation explorer
The findings page supports K-means and Ward clustering at K=2–15, with real precomputed memberships and silhouette scores, plus held-out classification outcome filters. Run `python3 analysis/explorer.py` to regenerate the explorer data after the experiments. Coordinates have not been independently verified. Map tiles require internet; the review list and model explorer do not.

## Collection and evaluation notes
See DATA.md and CODEBOOK.md. The existing supervised experiment uses 182 positively axial-coded records; 52 additional substantive records were manually assessed as having no retained axial label. The 130 name-only records are not thematic training examples. Stored single grouped CV macro-F1 is 0.405; repeated CV mean is 0.363 (SD 0.021), versus always-positive baseline 0.385. Historical document-level retrieval judgments are not a fresh evaluation of the current venue-level ranking. The analysis export can overwrite browser data; preserve published coordinate overrides before regenerating. GitHub Pages serves the static site; both root and docs copies are maintained. No independent full geographic verification is claimed.
