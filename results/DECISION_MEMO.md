# Decision memo — which model would we deploy?

**Recommendation:** deploy **ETS (damped trend)** as the primary forecast for weekly
stock planning, with the seasonal naive kept as a fallback and a sanity check.

## Why

- On the **illustrative** cost model, ETS (damped trend) has the lowest cost
  (index **78.5**, naive = 100).
- LightGBM has the lowest WAPE (53.3%) overall and
  at most horizons, but WAPE treats all units equally, whereas the cost model
  weighs each SKU by its price — which is the decision-relevant objective.
- Seasonal naive is a transparent fallback when history is short or a fitted
  model fails, but here it over-orders badly (WAPE 114.9%,
  bias +358.8 units per SKU-week).
- The sensitivity table flips the ranking: at 5% overage (cheap to hold,
  expensive to stock out) the baseline's over-ordering wins (ETS index
  123, LightGBM 138); at 30% overage ETS is
  cheapest (ETS 55, LightGBM 57). Deploy the
  model that matches the client's real margin vs holding ratio.

## Where it wins and where it loses

| Model | WAPE | Cost index | Coverage |
|-------|------|-----------|----------|
| Seasonal naive | 114.9% | 100.0 | 72.8% |
| ETS (damped trend) | 53.6% | 78.5 | 91.5% |
| LightGBM | 53.3% | 84.9 | 59.8% |

- **Seasonal naive** over-orders badly here because 2011 demand fell below 2010;
  it still wins on a few individual SKUs (see `results/per_sku_metrics.csv`).
- **ETS** smooths each SKU individually and is the cost-effective choice at the base
  assumptions, but it misses sharp demand spikes and can lag trend changes.
- **LightGBM** ties ETS on WAPE (53.3% vs 53.6%) but is data-hungry: with only a
  few hundred training rows per horizon its 80% intervals cover just
  59.8% and its cost index is higher
  (84.9 vs 78.5 for ETS (damped trend)).

## Limitations (state plainly)

- Units sold is a **demand proxy**; stockouts and cancellations are unobserved, so
  true demand may exceed observed sales.
- Only **two years** of history, and selection is limited to the **top 20 SKUs by
  2010 units** — the results say nothing about the long tail of slower items.
- The cost percentages are **assumptions**; swap in real margin/holding numbers
  before using this for inventory decisions.

## Next steps for a real deployment

1. Replace the illustrative margins with the client's actual gross margin and
   holding/markdown rates.
2. Forecast at the SKU × warehouse level, not SKU-only.
3. Add promotions, price changes, and holiday features.
4. Backtest on more origins and monitor drift in production.