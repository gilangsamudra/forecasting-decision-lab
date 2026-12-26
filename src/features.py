"""Feature engineering for the LightGBM global model.

Features are built **only from data up to the forecast origin** ``j``:

* lags ``lag_k = y[j - k]`` for ``k in LAG_WINDOWS`` (lag 1 = one week before the origin);
* shifted rolling mean / std of the last ``w`` weeks *up to and including* the origin,
  for ``w in ROLLING_WINDOWS``;
* ``week_sin`` / ``week_cos`` of the **target** week's position in the year (calendar
  information only, no outcome data);
* ``t`` a simple integer time index (weeks since grid start);
* ``sku`` the SKU's categorical code.

The smallest feasible origin is ``j = 52`` because ``lag_52`` must exist; all backtest
origins are far later, so no feature ever touches the future.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def pivot_grid(grid: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Return (series, y, woy, skus) where series is week x SKU units."""
    series = grid.pivot(index="week", columns="stock_code", values="units").sort_index()
    skus = series.columns.values
    y = series.values.T.astype(float)          # (n_skus, n_weeks)
    woy = series.index.isocalendar().week.values  # (n_weeks,)
    return series, y, woy, skus


def _roll(win: np.ndarray, ddof: int = 1) -> float:
    return win.std(ddof=ddof) if win.size > 1 else 0.0


def build_feature_frame(y: np.ndarray, woy: np.ndarray, j_start: int, j_end: int, h: int) -> pd.DataFrame:
    """Feature rows for origins ``j in [j_start, j_end]`` at horizon ``h``.

    Row order is deterministic: outer loop over origin, inner over SKU.
    """
    n_skus = y.shape[0]
    rows = []
    for j in range(j_start, j_end + 1):
        for s in range(n_skus):
            feat: dict[str, float] = {}
            for k in config.LAG_WINDOWS:
                feat[f"lag_{k}"] = float(y[s, j - k])
            for w in config.ROLLING_WINDOWS:
                win = y[s, j - w + 1 : j + 1]
                feat[f"roll_mean_{w}"] = float(win.mean())
                feat[f"roll_std_{w}"] = _roll(win)
            ang = 2.0 * np.pi * (woy[j + h] - 1) / 52.0
            feat["week_sin"] = float(np.sin(ang))
            feat["week_cos"] = float(np.cos(ang))
            feat["t"] = float(j)
            feat["sku"] = float(s)
            rows.append(feat)
    df = pd.DataFrame(rows)
    df["sku"] = df["sku"].astype("category")
    return df
