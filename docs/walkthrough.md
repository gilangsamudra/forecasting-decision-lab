# Walkthrough script (docs)

A ~3-minute narrated tour of the lab, for screenshare or a short demo.

1. **The question.** "Which products need stock next week, and does a better
   forecast lower overstock/stockout cost?" — 20 top SKUs, 4-week
   horizon, rolling-origin backtest on public UCI Online Retail II data.

2. **One command.** `uv sync --python 3.11 && .venv/Scripts/python.exe -m src.run_all`
   regenerates everything from a fresh clone.

3. **The chart that matters.** `docs/index.html` → "Total weekly units": actual
   vs the three models' 1-week-ahead forecasts. Note how closely they track, and
   where they diverge on peaks.

4. **The scoreboard.** WAPE chart (ETS/LightGBM vs naive) and the cost-index
   chart (naive = 100).

5. **Honesty.** Open `results/DECISION_MEMO.md` and `DATA_NOTES.md` — where each
   model loses, the demand-proxy caveat, and the illustrative cost assumptions.

6. **Close.** What this proves: a clean, leakage-free, reproducible forecasting
   pipeline with honest reporting — not a marketing dashboard.
