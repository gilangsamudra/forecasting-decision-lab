# Forecasting Decision Lab

*By [Gilang Samudra Kuswana](https://portfolio.gilangsamudra.workers.dev/) — data scientist and data/AI architect.*

**Which products need stock next week — and does a better forecast actually lower
overstock / stockout cost?**

A fully reproducible, honest weekly demand-forecasting backtest on the public
UCI **Online Retail II** dataset. Three models — a seasonal-naive baseline, a
damped-trend ETS, and a global LightGBM — are compared over the same rolling
origins on the same points, scored on WAPE, bias, interval coverage, and an
**illustrative** inventory cost model.

---

## The question in 30 seconds

An online gift-ware retailer sells ~20 high-volume products. Each week
a planner must decide how much stock to hold for the *next four weeks*. We test
whether a statistical model (ETS) or a machine-learning model (LightGBM) beats
simply ordering "the same as this week last year" (seasonal naive).

* We run 12 rolling weekly origins through 2011 and forecast 1–4 weeks ahead.
* Every model sees **only** data up to its forecast origin — no leakage, no random split.
* The primary score is **WAPE**; we also report bias, 80% interval coverage, and a
  cost index vs the baseline.

**Headline result:** the damped-trend **ETS** reaches WAPE **53.6%**
and **LightGBM** **53.3%**, versus **114.9%**
for the seasonal-naive baseline — which over-orders because 2011 demand fell below 2010.
On the illustrative cost model **ETS (damped trend)** is cheapest at cost index
**78.5** (naive = 100). See
[docs/index.html](docs/index.html) and [DECISION_MEMO.md](results/DECISION_MEMO.md).

## Dataset

* **Name:** Online Retail II
* **Source:** UCI Machine Learning Repository — https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip
* **DOI:** [10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D)
* **Licence:** UCI Machine Learning Repository; check source licence before redistribution.

Two sheets of transactions for a UK-based online gift-ware retailer,
2009-12 to 2011-12. **Raw data is not committed**; it is downloaded on demand into
`data/raw/` (gitignored) by `src/download_data.py`. See [DATA_NOTES.md](results/DATA_NOTES.md).

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/gilangsamudra/forecasting-decision-lab.git
cd forecasting-decision-lab
uv sync --python 3.11          # create .venv + install locked deps
uv run python -m src.run_all  # download, prepare, backtest, figures, docs, tests
```

One command regenerates `results/` (metrics, predictions, figures) and `docs/`.
On a machine without `uv`, `pip install -e . && python -m src.run_all` works the same way.

## Results (overall)

| Model | WAPE | MAPE (positive) | Bias (units) | 80% coverage | Cost index |
|-------|------|-----------------|--------------|--------------|------------|
| Seasonal naive | 114.9% | 434.2% | 358.82 | 72.8% | 100.0 |
| ETS (damped trend) | 53.6% | 153.9% | -52.44 | 91.5% | 78.5 |
| LightGBM | 53.3% | 96.5% | -137.19 | 59.8% | 84.9 |

WAPE by horizon (full table in `results/metrics.csv`):

| Model | h=1 | h=2 | h=3 | h=4 |
|-------|-----|-----|-----|-----|
| Seasonal naive | 120.4% | 119.0% | 105.2% | 115.4% |
| ETS (damped trend) | 54.1% | 54.4% | 52.9% | 53.1% |
| LightGBM | 52.4% | 53.5% | 52.6% | 54.5% |

> MAPE is reported only over positive actuals (it is undefined on zero-sales weeks) and
> is inflated by the baseline's level shift — hence the large values above.

## Architecture

```
src/download_data.py   -> data/raw/online_retail_II.xlsx   (gitignored)
src/prepare_data.py    -> clean + weekly grid + top-20 SKUs (2010 only)   [cached]
src/features.py        -> LightGBM features (lags, rolling stats, calendar, SKU)
src/backtest.py        -> rolling-origin backtest, 3 models + 80% intervals
src/metrics.py         -> WAPE / MAPE / bias / coverage / cost
src/report.py          -> results/*.csv + metrics.json (source of truth)
src/figures.py         -> results/figures/*.png
src/build_docs.py      -> README, DECISION_MEMO, DATA_NOTES, docs/index.html
src/run_all.py         -> one-command entry point (also runs pytest)
```

## Limitations

* **Units sold is a demand proxy**, not true demand: stockouts and cancellations are unobserved.
* **Only two years** of history; the top-20 SKUs are selected on 2010 units only.
* The cost model uses **illustrative** margins (see DATA_NOTES.md), not measured costs.
* Weekly aggregation loses within-week seasonality and promotions.

## What this proves

An end-to-end, leakage-free forecasting pipeline that is reproducible from a
fresh clone with a single command, with honest reporting — including where the
fancier models lose. It demonstrates data cleaning, time-series feature
engineering, backtesting discipline, and clear decision communication.

## Author

Built by [Gilang Samudra Kuswana](https://portfolio.gilangsamudra.workers.dev/). More case studies: https://portfolio.gilangsamudra.workers.dev/.

## Links

* [Decision memo](results/DECISION_MEMO.md) · [Data notes](results/DATA_NOTES.md)
* [Live lab page](https://gilangsamudra.github.io/forecasting-decision-lab/) · [Walkthrough script](docs/walkthrough.md) · [2-minute video](https://gilangsamudra.github.io/forecasting-decision-lab/demo.mp4)
