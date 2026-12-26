"""Metric math. Pure NumPy functions so the tests can pin them down.

* **WAPE** (primary)  — sum(|actual - forecast|) / sum(actual).
* **MAPE**            — only over positive actuals (documented; undefined when
  actuals are 0 so we never divide by zero).
* **Bias**            — mean(forecast - actual), in units; positive = over-forecast.
* **Coverage**        — fraction of actuals inside the 80% interval [lo, hi].
* **Cost**            — sum of underage (stockout) and overage (leftover) costs
  from an illustrative cost model (see DATA_NOTES.md).
"""
from __future__ import annotations

import numpy as np


def wape(actual, forecast) -> float:
    a = np.asarray(actual, dtype=float)
    f = np.asarray(forecast, dtype=float)
    denom = float(a.sum())
    if denom <= 0:
        return float("nan")
    return float(np.abs(a - f).sum() / denom)


def mape_pos(actual, forecast) -> float:
    a = np.asarray(actual, dtype=float)
    f = np.asarray(forecast, dtype=float)
    mask = a > 0
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs(a[mask] - f[mask]) / a[mask]))


def bias(actual, forecast) -> float:
    a = np.asarray(actual, dtype=float)
    f = np.asarray(forecast, dtype=float)
    return float(np.mean(f - a))


def coverage(actual, lo, hi) -> float:
    a = np.asarray(actual, dtype=float)
    l = np.asarray(lo, dtype=float)
    h = np.asarray(hi, dtype=float)
    return float(np.mean((a >= l) & (a <= h)))


def point_cost(actual, forecast, overage, underage) -> np.ndarray:
    """Per-point cost: max(f-a,0)*overage + max(a-f,0)*underage."""
    a = np.asarray(actual, dtype=float)
    f = np.asarray(forecast, dtype=float)
    over = np.maximum(f - a, 0.0) * np.asarray(overage, dtype=float)
    under = np.maximum(a - f, 0.0) * np.asarray(underage, dtype=float)
    return over + under


def total_cost(actual, forecast, overage, underage) -> float:
    return float(point_cost(actual, forecast, overage, underage).sum())


def cost_index(actual, forecast, overage, underage, baseline_forecast) -> float:
    """Cost of a model indexed against the seasonal-naive baseline (= 100)."""
    base = total_cost(actual, baseline_forecast, overage, underage)
    mod = total_cost(actual, forecast, overage, underage)
    if base <= 0:
        return float("nan")
    return float(100.0 * mod / base)
