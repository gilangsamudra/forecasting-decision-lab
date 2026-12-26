"""Rolling-origin backtest.

Produces one row per (SKU, origin, horizon) with ``actual``, the point forecast
and 80% interval for each of the three models, plus the SKU's median 2010 price
(needed for the cost model). No random split, no leakage: for every origin the
models only ever see data at or before that origin.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, features, metrics, models

MODELS = ("naive", "ets", "lgb")


def eligible_origins(weeks: pd.DatetimeIndex, horizon: int | None = None,
                     n_origins: int | None = None) -> np.ndarray:
    """Last ``n_origins`` 2011 week-indices with ``horizon`` future weeks available."""
    horizon = config.FORECAST_HORIZON if horizon is None else horizon
    n_origins = config.N_BACKTEST_ORIGINS if n_origins is None else n_origins
    N = len(weeks)
    years = weeks.year.values
    eligible = [i for i in range(N) if years[i] == config.SELECTION_YEAR + 1 and i + horizon <= N - 1]
    return np.asarray(eligible[-n_origins:], dtype=int)


def run_backtest(grid: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    series, y, woy, skus = features.pivot_grid(grid)
    weeks = series.index
    origins = eligible_origins(weeks)
    n_skus = y.shape[0]

    price = {r["stock_code"]: float(r["median_price_2010"]) for _, r in meta.iterrows()}
    sku_price = np.asarray([price.get(s, np.nan) for s in skus], dtype=float)

    rows: list[dict] = []
    ets_failures = 0

    for i in origins.tolist():
        for h in range(1, config.FORECAST_HORIZON + 1):
            # ---- LightGBM: train on data up to origin i (target weeks <= i) ----
            train_start = 52
            train_end = i - h  # training origins whose target week j+h <= i
            if train_end >= train_start:
                Xtr = features.build_feature_frame(y, woy, train_start, train_end, h)
                tgt = np.asarray(
                    [y[s, j + h] for j in range(train_start, train_end + 1) for s in range(n_skus)],
                    dtype=float,
                )
                lgb_med = models.train_lgb(Xtr, tgt, 0.5)
                lgb_q10 = models.train_lgb(Xtr, tgt, 0.1)
                lgb_q90 = models.train_lgb(Xtr, tgt, 0.9)
            Xte = features.build_feature_frame(y, woy, i, i, h)
            if train_end >= train_start:
                f_med = lgb_med.predict(Xte)
                f_q10 = lgb_q10.predict(Xte)
                f_q90 = lgb_q90.predict(Xte)
            else:
                f_med = np.zeros(n_skus)
                f_q10 = np.zeros(n_skus)
                f_q90 = np.zeros(n_skus)

            for s in range(n_skus):
                actual = float(y[s, i + h])

                # Baseline
                lag_diffs = models.lag52_differences(y[s], upto=i)
                n_point, n_lo, n_hi = models.seasonal_naive(y[s], i, h, lag_diffs)

                # ETS
                hist = y[s, : i + 1]
                fc, std = models.ets_forecast(hist, h)
                if fc is None:
                    ets_failures += 1
                    e_point, e_lo, e_hi = n_point, n_lo, n_hi
                else:
                    e_point = float(fc[h - 1])
                    elo, ehi = models.ets_interval(fc, std)
                    e_lo = float(elo[h - 1])
                    e_hi = float(ehi[h - 1])

                # LightGBM (per-SKU prediction)
                g_point = float(np.clip(f_med[s], 0.0, None))
                g_lo = float(np.clip(min(f_q10[s], f_q90[s]), 0.0, None))
                g_hi = float(max(f_q10[s], f_q90[s]))

                rows.append(
                    {
                        "sku": skus[s],
                        "origin": weeks[i],
                        "horizon": h,
                        "target_week": weeks[i + h],
                        "actual": actual,
                        "median_price_2010": sku_price[s],
                        "naive": n_point,
                        "naive_lo": n_lo,
                        "naive_hi": n_hi,
                        "ets": e_point,
                        "ets_lo": e_lo,
                        "ets_hi": e_hi,
                        "lgb": g_point,
                        "lgb_lo": g_lo,
                        "lgb_hi": g_hi,
                    }
                )

    preds = pd.DataFrame(rows)
    preds.attrs["ets_failures"] = ets_failures
    preds.attrs["origins"] = list(weeks[origins])
    preds.attrs["n_skus"] = n_skus
    return preds


def model_columns(model: str) -> tuple[str, str, str]:
    return f"{model}", f"{model}_lo", f"{model}_hi"
