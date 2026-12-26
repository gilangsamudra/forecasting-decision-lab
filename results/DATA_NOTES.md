# Data notes — Online Retail II

## Provenance

* **Dataset:** Online Retail II
* **DOI:** [10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D)
* **URL:** https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip
* **Licence:** UCI Machine Learning Repository; check source licence before redistribution.

The source workbook has two sheets of transactions (2009-12 to 2011-12). Raw
data is never committed; `src/download_data.py` fetches and extracts it into
`data/raw/` (gitignored).

## Cleaning (every exclusion documented)

From the raw transactions we:

1. drop rows with missing invoice, stock code, date, quantity, or price;
2. drop **cancellations** — invoice ids starting with `C`;
3. drop **non-positive quantity** (returns/credit notes) and **non-positive price**;
4. drop **non-product stock codes** (postage, bank charges, manual adjustments, etc.)
   by keeping only genuine product codes matching `^\d{5}[A-Za-z]?$`.

The exact row counts for each exclusion are printed by `src/prepare_data.py`
and logged in `_verify.log`.

## Aggregation & selection

* Units are summed to **Monday-start weeks**.
* The forecast grid is `2010-01-04` → `2011-12-04`.
* The **top 20 SKUs** are chosen by units sold **in 2010 only** — 2011
  outcomes never influence selection.
* Missing weeks are filled with 0 (a genuine product sold nothing that week).

## Backtest

* Target: weekly units per SKU; horizon: 4 weeks.
* **Rolling origin**: the last 12 eligible 2011 origins, each with
  4 future weeks available. Origins:
  2011-08-15, 2011-08-22, 2011-08-29, 2011-09-05, 2011-09-12, 2011-09-19, 2011-09-26, 2011-10-03, 2011-10-10, 2011-10-17, 2011-10-24, 2011-10-31.
* For each origin, models train **only on data up to that origin** — no leakage,
  no random split.

## Models & intervals

* **Seasonal naive** — same week last year (lag 52), clipped at 0. 80% interval =
  empirical 10th/90th percentile of historical lag-52 differences before the origin.
* **ETS** — damped additive trend `(A, Ad, N)`, non-seasonal because two years is
  too short to identify a 52-week seasonal term. 80% interval = in-sample residual
  std × the normal 80% multiplier (z ≈ 1.2816); this approximates residuals as
  homoscedastic and normal. Falls back to the baseline on fit failure
  (0 failures recorded).
* **LightGBM** — global direct-horizon models (one per h=1..4); median + 0.1/0.9
  quantile objectives give the 80% interval (sorted lo ≤ hi). Features: lags
  (1,2,3,4,8,12,26,52), rolling mean/std (4,8,13), week-of-year sin/cos, SKU
  categorical, and a time index.

## Metrics

* **WAPE** = Σ|actual−forecast| / Σ actual (primary).
* **MAPE** only over positive actuals (avoids divide-by-zero on zero-sales weeks).
* **Bias** = mean(forecast − actual) in units; positive = over-forecast.
* **Coverage** = fraction of actuals inside the 80% interval.

## Illustrative cost model (NOT client data)

* **Underage (stockout)** cost = 40% of the SKU's median
  2010 unit price (lost margin).
* **Overage (leftover)** cost = 15% of the SKU's median
  2010 unit price (holding / markdown).
* cost = Σ max(forecast−actual,0)·overage + max(actual−forecast,0)·underage.

These percentages are **assumptions**, not measured costs. A client should
replace them with their own gross margin and holding/markdown rates — the code
takes them as parameters (`src/config.py`), and `results/cost_sensitivity.csv`
shows how the ranking shifts when overage moves between 5% and 30%.
