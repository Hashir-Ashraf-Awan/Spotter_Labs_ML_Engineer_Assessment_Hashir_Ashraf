# EDA findings (reproduce with `python src/eda.py`)

## Setup facts
- Train: 48,000 loads, 2025-01-01 to 2025-10-31. Validation: 12,000 loads, 2025-11-01 to 2025-12-31 (no labels).
  The test is a **forward-in-time forecast**, so validation must be chronological.
- December chart inputs contain only pickup, delivery, distance, equipment, weight and date.
  There is **no market_index or quote_signal**, so the December model cannot depend on them.

## Data-quality issues and handling
| Issue | Evidence | Handling |
|---|---|---|
| Negative weights | 292 train / 145 val; magnitudes look like normal weights | `abs()` + `weight_neg_flag` |
| Missing weight | 300 train / 165 val | left NaN for GBM + `weight_missing_flag` |
| Weight clipped | spike at 47,500 (1,204 train / 301 val), 32 at 5,000 | `weight_clipped_flag` |
| Missing market_index | 374 train / 249 val | left NaN + flag (and a no-market model variant) |
| Distance floored at 70 mi | 48 train / 21 val; e.g. all 9 New Orleans-Shreveport loads = 70.0 | `distance_floored_flag` |
| Distance noise within a lane | median std ~16 mi per lane | model uses distance directly, lane median as extra feature |
| lat/lon are not real geography | 1 coord pair per city; clipped at lat 25.5 / lon -69.5 (Boston, Providence at lon -69.5; LA at 28.6, -116.7); haversine/distance ratio up to 78 | treat as per-city numeric constants, **do not** derive haversine distance |
| Label outliers | 646 train loads (1.35%) with $/mile >5 or <1 (range 0.33 to 14) | compare robust loss vs trimming in validation |
| **8 cities appear only in validation** | Knoxville, Norfolk, Laredo, Allentown, Charlotte, Jackson, Chicago, San Diego = 12.1% of validation loads (736 of 4,214 lanes unseen) | features must generalise: use distance and lat/lon, not city identity alone |

## What drives the rate
- Distance dominates (corr with posted_rate 0.91). $/mile falls with distance: 2.9 for <150 mi to 1.9 for >2,000 mi.
- Equipment: Dry Van 2.12, Flatbed 2.29, Reefer 2.38 $/mile.
- Weight has a positive link to $/mile (log corr 0.11).
- market_index: monotone positive (2.16 to 2.30 $/mile across quintiles; log corr 0.11).
- quote_signal: **U-shaped** against $/mile (2.1 in the middle, 2.7+ at both tails), so linear models would miss it.
- Time: $/mile rises Jan to Jun (2.10 to 2.33), then eases to ~2.2-2.24 in Aug-Oct. Day-of-week effects are tiny (2.19 to 2.25).
- Drift: market_index peaks in May (1.30) and falls to ~0.92 in Nov-Dec, below almost all of train.
  The validation period is out of the typical training range, so extrapolation is the main risk.

Figures are in `reports/figures/`.
