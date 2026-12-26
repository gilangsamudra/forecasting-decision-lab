# Walkthrough script (docs)

A ~2-minute narrated tour of the lab (video: `docs/demo.mp4`), for screenshare or a short demo.

1. **The question.** "Which products need stock next week, and does a better
   forecast lower overstock/stockout cost?" — 20 top SKUs, 4-week
   horizon, rolling-origin backtest on public UCI Online Retail II data.

2. **One command.** `uv sync --python 3.11 && uv run python -m src.run_all`
   regenerates everything from a fresh clone.

3. **The chart that matters.** `docs/index.html` → "Total weekly units": actual
   vs the three models' 1-week-ahead forecasts. The seasonal-naive baseline
   over-orders sharply; ETS tracks the level better but misses the late spike.

4. **The scoreboard.** WAPE chart (ETS and LightGBM tie near 53%, naive 115%)
   and the cost-index chart (naive = 100, ETS 78.5, LightGBM 84.9).

5. **Honesty.** Open `results/DECISION_MEMO.md` and `DATA_NOTES.md` — where each
   model loses, the demand-proxy caveat, and the illustrative cost assumptions.

6. **Close.** What this proves: a clean, leakage-free, reproducible forecasting
   pipeline with honest reporting — not a marketing dashboard.
