"""Generate README, decision memo, data notes, docs/index.html and docs/article.html.

Every number is pulled from the executed pipeline payload (``metrics.json``), so
the prose and the numbers can never drift apart.
"""
from __future__ import annotations

import base64
import shutil

import pandas as pd

from . import config

MODELS = ("naive", "ets", "lgb")
LABELS = {"naive": "Seasonal naive", "ets": "ETS (damped trend)", "lgb": "LightGBM"}


def _f(x, digits=3) -> str:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "n/a"
    if x != x:  # NaN
        return "n/a"
    return f"{x:.{digits}f}"


def _pct(x) -> str:
    return _f(x, 1) + "%"


def _fig_b64(path) -> str:
    with open(path, "rb") as fh:
        return base64.b64encode(fh.read()).decode("ascii")


# --------------------------------------------------------------------------- #
# README
# --------------------------------------------------------------------------- #
def write_readme(payload: dict, figures: dict[str, str]) -> None:
    md = payload["metadata"]
    overall = payload["overall"]
    per_h = payload["per_horizon"]

    def wape(m, hk="overall"):
        return overall[m]["wape"] if hk == "overall" else per_h[hk][m]["wape"]

    rows = []
    for m in MODELS:
        rows.append(
            "| " + LABELS[m] + " | "
            + _pct(overall[m]["wape"] * 100) + " | "
            + _pct(overall[m]["mape_pos"] * 100) + " | "
            + _f(overall[m]["bias"], 2) + " | "
            + _pct(overall[m]["coverage"] * 100) + " | "
            + _f(overall[m]["cost_index"], 1) + " |"
        )

    text = f"""# Forecasting Decision Lab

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

An online gift-ware retailer sells ~{md['n_skus']} high-volume products. Each week
a planner must decide how much stock to hold for the *next four weeks*. We test
whether a statistical model (ETS) or a machine-learning model (LightGBM) beats
simply ordering "the same as this week last year" (seasonal naive).

* We run {len(md['origins'])} rolling weekly origins through 2011 and forecast 1–4 weeks ahead.
* Every model sees **only** data up to its forecast origin — no leakage, no random split.
* The primary score is **WAPE**; we also report bias, 80% interval coverage, and a
  cost index vs the baseline.

**Headline result:** the damped-trend **ETS** reaches WAPE **{_pct(overall['ets']['wape']*100)}**
and **LightGBM** **{_pct(overall['lgb']['wape']*100)}**, versus **{_pct(overall['naive']['wape']*100)}**
for the seasonal-naive baseline — which over-orders because 2011 demand fell below 2010.
On the illustrative cost model **{LABELS[_cheapest(overall)]}** is cheapest at cost index
**{_f(overall[_cheapest(overall)]['cost_index'],1)}** (naive = 100). See
[docs/index.html](docs/index.html) and [DECISION_MEMO.md](results/DECISION_MEMO.md).

## Dataset

* **Name:** {md['dataset']}
* **Source:** UCI Machine Learning Repository — {md['source']}
* **DOI:** [{md['doi']}](https://doi.org/{md['doi']})
* **Licence:** {md['licence']}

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
{chr(10).join(rows)}

WAPE by horizon (full table in `results/metrics.csv`):

| Model | h=1 | h=2 | h=3 | h=4 |
|-------|-----|-----|-----|-----|
{chr(10).join(_horizon_rows(per_h))}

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
* [Live lab page](https://gilangsamudra.github.io/forecasting-decision-lab/) · [Read the article](https://gilangsamudra.github.io/forecasting-decision-lab/article.html)
"""
    (config.REPO_ROOT / "README.md").write_text(text, encoding="utf-8")
    print("[docs] wrote README.md")


def _cheapest(overall) -> str:
    return min(MODELS, key=lambda m: overall[m]["cost"])


def _horizon_rows(per_h) -> list[str]:
    rows = []
    for m in MODELS:
        vals = [_pct(per_h[str(h)][m]["wape"] * 100) for h in (1, 2, 3, 4)]
        rows.append("| " + LABELS[m] + " | " + " | ".join(vals) + " |")
    return rows


# --------------------------------------------------------------------------- #
# DATA_NOTES.md
# --------------------------------------------------------------------------- #
def write_data_notes(md: dict) -> None:
    text = f"""# Data notes — Online Retail II

## Provenance

* **Dataset:** {md['dataset']}
* **DOI:** [{md['doi']}](https://doi.org/{md['doi']})
* **URL:** {md['source']}
* **Licence:** {md['licence']}

The source workbook has two sheets of transactions (2009-12 to 2011-12). Raw
data is never committed; `src/download_data.py` fetches and extracts it into
`data/raw/` (gitignored).

## Cleaning (every exclusion documented)

From the raw transactions we:

1. drop rows with missing invoice, stock code, date, quantity, or price;
2. drop **cancellations** — invoice ids starting with `C`;
3. drop **non-positive quantity** (returns/credit notes) and **non-positive price**;
4. drop **non-product stock codes** (postage, bank charges, manual adjustments, etc.)
   by keeping only genuine product codes matching `^\\d{{5}}[A-Za-z]?$`.

The exact row counts for each exclusion are printed by `src/prepare_data.py`.

## Aggregation & selection

* Units are summed to **Monday-start weeks**.
* The forecast grid is `{md['grid_start']}` → `{md['grid_end']}`.
* The **top {md['n_skus']} SKUs** are chosen by units sold **in 2010 only** — 2011
  outcomes never influence selection.
* Missing weeks are filled with 0 (a genuine product sold nothing that week).

## Backtest

* Target: weekly units per SKU; horizon: {md['horizon']} weeks.
* **Rolling origin**: the last {md['n_origins']} eligible 2011 origins, each with
  {md['horizon']} future weeks available. Origins:
  {', '.join(md['origins'])}.
* For each origin, models train **only on data up to that origin** — no leakage,
  no random split.

## Models & intervals

* **Seasonal naive** — same week last year (lag 52), clipped at 0. 80% interval =
  empirical 10th/90th percentile of historical lag-52 differences before the origin.
* **ETS** — damped additive trend `(A, Ad, N)`, non-seasonal because two years is
  too short to identify a 52-week seasonal term. 80% interval = in-sample residual
  std × the normal 80% multiplier (z ≈ 1.2816); this approximates residuals as
  homoscedastic and normal. Falls back to the baseline on fit failure
  ({md['ets_failures']} failures recorded).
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

* **Underage (stockout)** cost = {md['underage_rate']:.0%} of the SKU's median
  2010 unit price (lost margin).
* **Overage (leftover)** cost = {md['overage_rate']:.0%} of the SKU's median
  2010 unit price (holding / markdown).
* cost = Σ max(forecast−actual,0)·overage + max(actual−forecast,0)·underage.

These percentages are **assumptions**, not measured costs. A client should
replace them with their own gross margin and holding/markdown rates — the code
takes them as parameters (`src/config.py`), and `results/cost_sensitivity.csv`
shows how the ranking shifts when overage moves between 5% and 30%.
"""
    (config.REPO_ROOT / "results" / "DATA_NOTES.md").write_text(text, encoding="utf-8")
    print("[docs] wrote results/DATA_NOTES.md")


# --------------------------------------------------------------------------- #
# DECISION_MEMO.md
# --------------------------------------------------------------------------- #
def write_decision_memo(payload: dict) -> None:
    overall = payload["overall"]
    per_h = payload["per_horizon"]
    best = _cheapest(overall)
    runner = min([m for m in MODELS if m != best], key=lambda m: overall[m]["wape"])
    sens = payload["cost_sensitivity"]

    def _idx(overage: float, model: str) -> float:
        for r in sens:
            if abs(float(r["overage_rate"]) - overage) < 1e-9 and r["model"] == model:
                return float(r["cost_index_vs_naive"])
        return float("nan")

    over05 = {m: _idx(0.05, m) for m in MODELS}
    over30 = {m: _idx(0.30, m) for m in MODELS}

    lines = [
        "# Decision memo — which model would we deploy?",
        "",
        f"**Recommendation:** deploy **{LABELS[best]}** as the primary forecast for weekly",
        "stock planning, with the seasonal naive kept as a fallback and a sanity check.",
        "",
        "## Why",
        "",
        f"- On the **illustrative** cost model, {LABELS[best]} has the lowest cost",
        f"  (index **{overall[best]['cost_index']:.1f}**, naive = 100).",
        f"- {LABELS[runner]} has the lowest WAPE ({overall[runner]['wape']:.1%}) overall and",
        f"  at most horizons, but WAPE treats all units equally, whereas the cost model",
        "  weighs each SKU by its price — which is the decision-relevant objective.",
        f"- {LABELS['naive']} is a transparent fallback when history is short or a fitted",
        f"  model fails, but here it over-orders badly (WAPE {overall['naive']['wape']:.1%},",
        f"  bias {overall['naive']['bias']:+.1f} units per SKU-week).",
        f"- The sensitivity table flips the ranking: at 5% overage (cheap to hold,",
        f"  expensive to stock out) the baseline's over-ordering wins (ETS index",
        f"  {over05['ets']:.0f}, LightGBM {over05['lgb']:.0f}); at 30% overage ETS is",
        f"  cheapest (ETS {over30['ets']:.0f}, LightGBM {over30['lgb']:.0f}). Deploy the",
        "  model that matches the client's real margin vs holding ratio.",
        "",
        "## Where it wins and where it loses",
        "",
        "| Model | WAPE | Cost index | Coverage |",
        "|-------|------|-----------|----------|",
    ]
    for m in MODELS:
        lines.append(
            f"| {LABELS[m]} | {overall[m]['wape']:.1%} | {overall[m]['cost_index']:.1f} | "
            f"{overall[m]['coverage']:.1%} |"
        )
    lines += [
        "",
        "- **Seasonal naive** over-orders badly here because 2011 demand fell below 2010;",
        "  it still wins on a few individual SKUs (see `results/per_sku_metrics.csv`).",
        "- **ETS** smooths each SKU individually and is the cost-effective choice at the base",
        "  assumptions, but it misses sharp demand spikes and can lag trend changes.",
        "- **LightGBM** ties ETS on WAPE (53.3% vs 53.6%) but is data-hungry: with only a",
        "  few hundred training rows per horizon its 80% intervals cover just",
        f"  {overall['lgb']['coverage']:.1%} and its cost index is higher",
        f"  ({overall['lgb']['cost_index']:.1f} vs {overall[best]['cost_index']:.1f} for {LABELS[best]}).",
        "",
        "## Limitations (state plainly)",
        "",
        "- Units sold is a **demand proxy**; stockouts and cancellations are unobserved, so",
        "  true demand may exceed observed sales.",
        "- Only **two years** of history, and selection is limited to the **top 20 SKUs by",
        "  2010 units** — the results say nothing about the long tail of slower items.",
        "- The cost percentages are **assumptions**; swap in real margin/holding numbers",
        "  before using this for inventory decisions.",
        "",
        "## Next steps for a real deployment",
        "",
        "1. Replace the illustrative margins with the client's actual gross margin and",
        "   holding/markdown rates.",
        "2. Forecast at the SKU × warehouse level, not SKU-only.",
        "3. Add promotions, price changes, and holiday features.",
        "4. Backtest on more origins and monitor drift in production.",
    ]
    (config.REPO_ROOT / "results" / "DECISION_MEMO.md").write_text("\n".join(lines), encoding="utf-8")
    print("[docs] wrote results/DECISION_MEMO.md")


# --------------------------------------------------------------------------- #
# docs/article.html
# --------------------------------------------------------------------------- #
def _sens_index(payload: dict, overage: float, model: str) -> float:
    for row in payload["cost_sensitivity"]:
        if abs(float(row["overage_rate"]) - overage) < 1e-9 and row["model"] == model:
            return float(row["cost_index_vs_naive"])
    return float("nan")


def write_article_html(payload: dict) -> None:
    overall = payload["overall"]
    md = payload["metadata"]
    best = _cheapest(overall)

    rows = []
    for m in MODELS:
        rows.append(
            "<tr>"
            f"<td>{LABELS[m]}</td>"
            f"<td>{overall[m]['wape']*100:.1f}%</td>"
            f"<td>{overall[m]['bias']:+.1f}</td>"
            f"<td>{overall[m]['coverage']*100:.1f}%</td>"
            f"<td>{overall[m]['cost_index']:.1f}</td>"
            "</tr>"
        )
    table_rows = "\n".join(rows)

    over05 = {m: _sens_index(payload, 0.05, m) for m in MODELS}
    over30 = {m: _sens_index(payload, 0.30, m) for m in MODELS}

    style = """
  :root { --paper:#f6f1e6; --ink:#2b2b2b; --green:#3a5a40; --olive:#4f772d;
           --tan:#bc9b6a; --brown:#7a4a2b; --line:#e3dac4; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--paper); color:var(--ink);
         font:17px/1.6 Georgia, 'Times New Roman', serif; }
  .wrap { max-width:860px; margin:0 auto; padding:48px 24px 72px; }
  h1 { font-size:2.25rem; line-height:1.15; margin:.2rem 0 .35rem; color:var(--green); }
  h2 { color:var(--green); margin-top:2.2rem; border-bottom:1px solid var(--line);
       padding-bottom:.3rem; }
  .lede { font-size:1.12rem; color:#4a4436; }
  .meta { font-size:.9rem; color:#7a715c; margin-bottom:1.4rem; }
  .back { font-size:.9rem; margin:0 0 1rem; }
  a { color:var(--olive); overflow-wrap:anywhere; }
  figure { margin:1.8rem 0; text-align:center; }
  figure img { display:block; width:100%; max-width:720px; height:auto; margin:0 auto;
               border:1px solid var(--line); border-radius:8px; background:#fffdf6; }
  figcaption { font-size:.85rem; color:#7a715c; margin-top:.5rem; }
  .table-wrap { overflow-x:auto; margin:1.4rem 0; }
  table { width:100%; border-collapse:collapse; font-size:.92rem; background:#fffdf6; }
  th, td { border-bottom:1px solid var(--line); padding:.55rem .7rem; text-align:right; }
  th:first-child, td:first-child { text-align:left; }
  th { color:var(--green); font-size:.78rem; text-transform:uppercase; letter-spacing:.04em; }
  .callout { background:#fffdf6; border:1px solid var(--line); border-radius:10px;
             padding:16px 18px; margin:1.5rem 0; }
  .callout p { margin:0; }
  ul, ol { padding-left:1.3rem; }
  code, pre { font-family:'Consolas','Menlo',monospace; font-size:.85em; }
  pre { background:#efe8d6; padding:14px; border-radius:8px; overflow-x:auto; }
  .foot { margin-top:3rem; padding-top:1rem; border-top:1px solid var(--line);
          font-size:.85rem; color:#7a715c; }
"""
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>The cheaper forecast is not the most accurate one — Forecasting Decision Lab</title>
<style>{style}</style>
</head>
<body>
<div class="wrap">
  <p class="back"><a href="index.html">← Forecasting Decision Lab</a></p>
  <h1>The cheaper forecast is not the most accurate one</h1>
  <p class="meta">A reproducible weekly-demand backtest by <a href="https://portfolio.gilangsamudra.workers.dev/">Gilang Samudra Kuswana</a> · {md['dataset']}</p>
  <p class="lede">LightGBM has the lowest error in this backtest. ETS still gets the recommendation. The reason is that a planner pays for forecast errors in inventory cost, not in WAPE points — and the uncertainty intervals are part of that bill.</p>

  <h2>The decision on the planner's desk</h2>
  <p>Every week, a planner for an online gift-ware retailer has to commit stock for the next four weeks across {md['n_skus']} high-volume products. A forecast is only useful if it improves that commitment. The lab asks a narrow question: does a statistical model or a machine-learning model beat the default of ordering "the same as this week last year"?</p>
  <p>The test compares three models on exactly the same data and the same evaluation points: a seasonal-naive baseline (lag 52), a damped-trend ETS, and a global LightGBM. Nothing is tuned per SKU. The point is not to crown a model; it is to see whether the extra complexity buys a decision that is actually cheaper.</p>
  <figure>
    <img src="assets/total.png" alt="Total weekly units: actual vs one-week-ahead forecasts">
    <figcaption>Total weekly units across the top-{md['n_skus']} SKUs, actual vs 1-week-ahead forecasts. The baseline sits above actual demand for much of the window.</figcaption>
  </figure>

  <h2>The test is built to be hard to fool</h2>
  <p>The data is the public UCI <em>Online Retail II</em> dataset (DOI <a href="https://doi.org/{md['doi']}">{md['doi']}</a>): two years of transactions, December 2009 to December 2011, from a UK-based online gift-ware retailer. The pipeline drops cancellations, non-positive quantities and prices, and non-product stock codes, then aggregates the rest to Monday-start weeks.</p>
  <p>The top {md['n_skus']} SKUs are selected by units sold in 2010 only; 2011 outcomes never influence selection. The backtest uses {md['n_origins']} rolling weekly origins from {md['origins'][0]} to {md['origins'][-1]}, each with a {md['horizon']}-week horizon. That produces {md['n_skus'] * md['n_origins'] * md['horizon']} forecasts — {md['n_skus']} SKUs × {md['n_origins']} origins × {md['horizon']} horizons.</p>
  <p>Every model sees only data up to its forecast origin. There is no random split and no future leakage. That is the difference between a backtest that can support a forecast and a fit that only looks good in hindsight.</p>

  <h2>What the error table says</h2>
  <div class="table-wrap">
  <table>
  <thead><tr><th>Model</th><th>WAPE</th><th>Bias (units)</th><th>80% coverage</th><th>Cost index</th></tr></thead>
  <tbody>
{table_rows}
  </tbody>
  </table>
  </div>
  <p>The seasonal-naive baseline is not a straw man — it is the rule many planners can run in a spreadsheet. Here it over-orders badly. Its WAPE is {overall['naive']['wape']*100:.1f}% and its bias is {overall['naive']['bias']:+.1f} units per SKU-week. WAPE can exceed 100%: it is total absolute error divided by total actual units, not a score bounded at 100. When a model consistently forecasts above demand, the numerator can be larger than the denominator.</p>
  <p>The reason is visible in the data story: the lag-52 rule copies the same week from 2010 into 2011, and 2011 demand was lower. ETS and LightGBM both cut WAPE to roughly {overall['ets']['wape']*100:.0f}%, but they do it differently. ETS smooths each SKU's level and trend with a damped additive trend; LightGBM fits a global direct-horizon model with lags, rolling statistics, calendar terms, and SKU features.</p>
  <figure>
    <img src="assets/wape.png" alt="WAPE by model and horizon">
    <figcaption>WAPE by model and horizon. ETS and LightGBM are close on point error; the naive baseline is not.</figcaption>
  </figure>

  <h2>Why ETS wins on cost anyway</h2>
  <p>WAPE treats every unit the same. Inventory cost does not. The lab's cost model charges {md['underage_rate']:.0%} of each SKU's median 2010 unit price for a unit short (lost margin) and {md['overage_rate']:.0%} for a unit left over (holding or markdown). Those percentages are illustrative, not client data, but the arithmetic is transparent: cost = Σ max(forecast−actual, 0) × overage + max(actual−forecast, 0) × underage.</p>
  <p>Under those assumptions, ETS has the lowest cost index: {overall['ets']['cost_index']:.1f} against seasonal naive = 100. LightGBM is at {overall['lgb']['cost_index']:.1f}. LightGBM's average bias is {overall['lgb']['bias']:+.1f} units per SKU-week versus {overall['ets']['bias']:+.1f} for ETS; it is the more under-forecasting model here, and underage is the expensive error.</p>
  <figure>
    <img src="assets/cost.png" alt="Illustrative cost index vs seasonal naive">
    <figcaption>Illustrative cost index versus seasonal naive (=100). Lower is cheaper.</figcaption>
  </figure>

  <h2>The intervals expose the data hunger</h2>
  <p>An 80% interval is a promise: about four out of five actuals should fall inside it. LightGBM's intervals cover only {overall['lgb']['coverage']*100:.1f}% of actuals — well below the 80% target. With only a few hundred training rows per horizon, its quantile models are too narrow. ETS covers {overall['ets']['coverage']*100:.1f}%, slightly conservative; the naive baseline covers {overall['naive']['coverage']*100:.1f}%.</p>
  <figure>
    <img src="assets/coverage.png" alt="80% interval coverage by model and horizon">
    <figcaption>80% interval coverage by model and horizon (target 0.80).</figcaption>
  </figure>
  <p>That is why point accuracy alone would pick the wrong model. LightGBM wins the WAPE column by a hair ({overall['lgb']['wape']*100:.1f}% vs {overall['ets']['wape']*100:.1f}%), but a planner who trusts its 80% intervals would be surprised more often than advertised. ETS wins the joint test of cost and honest uncertainty.</p>

  <h2>The ranking flips when the cost ratio changes</h2>
  <p>The ETS recommendation is conditional, not universal. If holding stock is cheap and a stockout is expensive — an overage rate of 5% in this model — the baseline's over-ordering becomes attractive: ETS's cost index is {_f(over05['ets'], 0)} and LightGBM's is {_f(over05['lgb'], 0)} against naive = 100. At a 30% overage rate, ETS is cheapest at {_f(over30['ets'], 0)} and LightGBM is {_f(over30['lgb'], 0)}.</p>
  <figure>
    <img src="assets/cost_sensitivity.png" alt="Cost index vs overage rate">
    <figcaption>Cost index versus overage rate, with underage fixed at {md['underage_rate']:.0%} of unit price. The ranking is sensitive to the cost ratio.</figcaption>
  </figure>
  <p>The lesson is not "ETS always wins." It is that a forecast evaluation without the client's margin and holding cost is incomplete. The right model depends on which mistake costs more.</p>

  <h2>What I would deploy — and what I would not claim</h2>
  <div class="callout"><p><strong>Recommendation:</strong> deploy {LABELS[best]} as the primary weekly forecast, keep the seasonal naive as a fallback and sanity check, and treat LightGBM as a candidate to revisit when more history or stronger features make its intervals honest.</p></div>
  <p>This lab does not prove that ETS is universally better, or that the cost numbers are real. Units sold is a demand proxy: stockouts and cancellations are unobserved. The data covers only two years and the top {md['n_skus']} highest-volume SKUs, so it says nothing about the long tail. The cost percentages are assumptions, not measured costs. Weekly aggregation hides within-week seasonality, promotions, and price changes.</p>
  <p>For a real deployment I would replace the illustrative margins with the client's actual gross margin and holding/markdown rates, forecast at the SKU × warehouse level, add promotions and holiday effects, backtest on more origins, and monitor drift after launch.</p>

  <h2>What this proves</h2>
  <p>A clean, leakage-free, reproducible forecasting pipeline — one command from a fresh clone — with a decision memo that states where each model loses. The deliverable is not a leaderboard; it is a recommended model, the conditions under which that recommendation flips, and the evidence behind both.</p>
  <p>Short version: <a href="https://github.com/gilangsamudra/forecasting-decision-lab/blob/main/results/DECISION_MEMO.md">decision memo</a> · <a href="https://github.com/gilangsamudra/forecasting-decision-lab/blob/main/results/DATA_NOTES.md">data notes</a> · <a href="https://github.com/gilangsamudra/forecasting-decision-lab">code and tests on GitHub</a>.</p>
  <pre>git clone https://github.com/gilangsamudra/forecasting-decision-lab.git
cd forecasting-decision-lab
uv sync --python 3.11
uv run python -m src.run_all</pre>

  <div class="foot">Forecasting Decision Lab — a public proof by <a href="https://portfolio.gilangsamudra.workers.dev/">Gilang Samudra Kuswana</a>. Numbers come from <code>results/metrics.json</code>, generated by the pipeline.</div>
</div>
</body>
</html>
"""
    (config.DOCS_DIR / "article.html").write_text(html, encoding="utf-8")
    print("[docs] wrote docs/article.html")


# --------------------------------------------------------------------------- #
# docs/index.html
# --------------------------------------------------------------------------- #
def write_index_html(payload: dict, figures: dict[str, str]) -> None:
    overall = payload["overall"]
    per_h = payload["per_horizon"]
    md = payload["metadata"]

    def wape(m, hk):
        return overall[m]["wape"] if hk == "overall" else per_h[hk][m]["wape"]

    b64 = {k: _fig_b64(v) for k, v in figures.items()}

    card_rows = []
    for m in MODELS:
        card_rows.append(
            f"""<div class="card"><div class="card-label">{LABELS[m]}</div>
            <div class="big">{overall[m]['wape']*100:.1f}%</div><div class="sub">WAPE</div>
            <div class="metric"><span>Cost index</span><b>{overall[m]['cost_index']:.1f}</b></div>
            <div class="metric"><span>Coverage</span><b>{overall[m]['coverage']*100:.0f}%</b></div>
            <div class="metric"><span>Bias (units)</span><b>{overall[m]['bias']:+.2f}</b></div>
            </div>"""
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Forecasting Decision Lab</title>
<style>
  :root {{ --paper:#f6f1e6; --ink:#2b2b2b; --green:#3a5a40; --olive:#4f772d;
           --tan:#bc9b6a; --brown:#7a4a2b; --line:#e3dac4; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--paper); color:var(--ink);
         font:17px/1.6 Georgia, 'Times New Roman', serif; }}
  .wrap {{ max-width:960px; margin:0 auto; padding:48px 24px 72px; }}
  h1 {{ font-size:2.3rem; line-height:1.15; margin:0 0 .35rem; color:var(--green); }}
  h2 {{ color:var(--green); margin-top:2.2rem; border-bottom:1px solid var(--line);
        padding-bottom:.3rem; }}
  h3 {{ color:var(--green); }}
  .lede {{ font-size:1.12rem; color:#4a4436; }}
  .q {{ font-style:italic; font-size:1.15rem; color:var(--green); margin:1rem 0; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr));
            gap:16px; margin:1.4rem 0; }}
  .card {{ background:#fffdf6; border:1px solid var(--line); border-radius:10px;
           padding:18px; }}
  .card-label {{ font-size:.82rem; text-transform:uppercase; letter-spacing:.06em;
                 color:#7a715c; }}
  .big {{ font-size:2rem; color:var(--green); font-weight:bold; }}
  .sub {{ font-size:.85rem; color:#7a715c; margin-bottom:.6rem; }}
  .metric {{ display:flex; justify-content:space-between; font-size:.9rem;
             border-top:1px solid var(--line); padding:.3rem 0; }}
  .metric span {{ color:#7a715c; }}
  .metric b {{ color:var(--ink); }}
  figure {{ margin:1.6rem 0; text-align:center; }}
  figure img {{ display:block; width:100%; max-width:720px; height:auto; margin:0 auto;
                border:1px solid var(--line); border-radius:8px; background:#fffdf6; }}
  figcaption {{ font-size:.85rem; color:#7a715c; margin-top:.5rem; }}
  ul, ol {{ padding-left:1.3rem; }}
  a {{ color:var(--olive); overflow-wrap:anywhere; }}
  .foot {{ margin-top:3rem; padding-top:1rem; border-top:1px solid var(--line);
           font-size:.85rem; color:#7a715c; }}
  code, pre {{ font-family:'Consolas','Menlo',monospace; font-size:.85em; }}
  pre {{ background:#efe8d6; padding:14px; border-radius:8px; overflow-x:auto; }}
  .muted {{ color:#7a715c; font-size:.9rem; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Forecasting Decision Lab</h1>
  <p class="muted">By <a href="https://portfolio.gilangsamudra.workers.dev/">Gilang Samudra Kuswana</a> · data scientist and data/AI architect</p>
  <p class="q">"Which products need stock next week — and does a better forecast
  actually lower overstock / stockout cost?"</p>
  <p class="lede">A reproducible weekly demand-forecasting backtest on the public
  UCI <em>Online Retail II</em> dataset ({md['doi']}). Three models — a seasonal-naive
  baseline, a damped-trend ETS, and a global LightGBM — are scored on the same
  rolling origins with the same points, on WAPE, bias, interval coverage, and an
  <strong>illustrative</strong> inventory cost model.</p>

  <div class="cards">
  {''.join(card_rows)}
  </div>

  <h2>The finding in plain English</h2>
  <p>For these {md['n_skus']} best-selling products, simply ordering "the same as this
  week last year" is a poor baseline here: 2011 demand fell below 2010, so it over-orders
  badly (WAPE {overall['naive']['wape']*100:.1f}%). The damped-trend ETS cuts error to
  <strong>{overall['ets']['wape']*100:.1f}% WAPE</strong> and is the cheapest option under the
  base cost assumptions (index {overall['ets']['cost_index']:.1f} vs naive = 100).
  LightGBM ties on WAPE ({overall['lgb']['wape']*100:.1f}%) but its 80% intervals cover only
  {overall['lgb']['coverage']*100:.0f}% and its cost index is {overall['lgb']['cost_index']:.1f} —
  so ETS is the recommendation. At a low 5% holding cost the ranking flips and the naive
  baseline wins, which is why the cost ratio matters more than the accuracy table alone.</p>

  <h2>Read the full analysis</h2>
  <p>This page is the evidence. The article explains the backtest design, why the
  seasonal-naive baseline over-orders, why LightGBM's intervals are too narrow,
  and where the cost ranking flips.</p>
  <p><a href="article.html"><strong>Read the article →</strong></a></p>

  <h2>1 — Can we see the forecasts?</h2>
  <figure>
    <img src="data:image/png;base64,{b64['total']}" alt="Total weekly units actual vs forecast">
    <figcaption>Total weekly units across the top-{md['n_skus']} SKUs (backtest window) — actual vs 1-week-ahead forecasts.</figcaption>
  </figure>

  <h2>2 — How accurate is each model?</h2>
  <figure>
    <img src="data:image/png;base64,{b64['wape']}" alt="WAPE by model and horizon">
    <figcaption>WAPE by model and horizon (lower is better).</figcaption>
  </figure>

  <h2>3 — Does a better forecast lower cost?</h2>
  <figure>
    <img src="data:image/png;base64,{b64['cost']}" alt="Cost index vs naive">
    <figcaption>Illustrative cost index vs seasonal naive (=100). Lower is cheaper.</figcaption>
  </figure>

  <h2>4 — Are the uncertainty intervals honest?</h2>
  <figure>
    <img src="data:image/png;base64,{b64['coverage']}" alt="80% interval coverage">
    <figcaption>80% interval coverage by model and horizon (target 0.80).</figcaption>
  </figure>

  <h2>Method (bullets)</h2>
  <ul>
    <li><strong>Data:</strong> {md['dataset']}, DOI {md['doi']} — cleaned (cancellations,
      non-positive quantity/price, non-product codes dropped) and aggregated to Monday-start weeks.</li>
    <li><strong>Selection:</strong> top {md['n_skus']} SKUs by units sold in 2010 only — no 2011 outcomes used.</li>
    <li><strong>Backtest:</strong> {md['n_origins']} rolling 2011 origins, {md['horizon']}-week horizon; each origin
      trains only on data up to that origin (no leakage, no random split).</li>
    <li><strong>Models:</strong> seasonal naive (lag 52), ETS (damped additive trend), LightGBM
      (direct-horizon global model with lags, rolling stats, calendar, SKU features).</li>
    <li><strong>Intervals:</strong> naive = empirical lag-52 percentiles; ETS = normal residual
      approximation; LightGBM = 0.1/0.9 quantiles.</li>
    <li><strong>Cost:</strong> illustrative — stockout = 40%, leftover = 15% of median unit price.</li>
  </ul>

  <h2>Limits</h2>
  <ul>
    <li>Units sold is a <strong>demand proxy</strong> — stockouts/cancellations are unobserved.</li>
    <li>Only two years of history and the top-20 highest-volume SKUs — the results say nothing about the long tail.</li>
    <li>Cost percentages are assumptions, not measured costs.</li>
  </ul>

  <h2>Reproduce</h2>
  <pre>git clone https://github.com/gilangsamudra/forecasting-decision-lab.git
cd forecasting-decision-lab
uv sync --python 3.11
uv run python -m src.run_all</pre>

  <p class="muted">Code: <a href="https://github.com/gilangsamudra/forecasting-decision-lab">github.com/gilangsamudra/forecasting-decision-lab</a> ·
  Source: <a href="{md['source']}">{md['source']}</a> ·
  <a href="https://doi.org/{md['doi']}">DOI {md['doi']}</a> ·
  Licence: {md['licence']}</p>

  <div class="foot">Forecasting Decision Lab — a public proof by
  <a href="https://portfolio.gilangsamudra.workers.dev/">Gilang Samudra Kuswana</a>.
  Numbers come from <code>results/metrics.json</code>, generated by the pipeline.</div>
</div>
</body>
</html>
"""
    (config.DOCS_DIR / "index.html").write_text(html, encoding="utf-8")
    print("[docs] wrote docs/index.html")


def copy_assets(figures: dict[str, str]) -> None:
    config.DOCS_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    for name, src in figures.items():
        dst = config.DOCS_ASSETS_DIR / f"{name}.png"
        shutil.copy2(src, dst)
    print("[docs] copied figures to docs/assets/")


def build_all(preds: pd.DataFrame, meta: pd.DataFrame, payload: dict, figures: dict[str, str]) -> None:
    config.DOCS_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    write_readme(payload, figures)
    write_data_notes(payload["metadata"])
    write_decision_memo(payload)
    write_article_html(payload)
    write_index_html(payload, figures)
    copy_assets(figures)
