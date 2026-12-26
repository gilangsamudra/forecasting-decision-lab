"""The three forecasting models and their 80% intervals.

Each model produces, for a SKU history ``hist`` and horizon ``h``, a point
forecast plus lower/upper bounds for an 80% interval:

1. **Seasonal naive** — the same week last year (lag 52 on the *target* week),
   clipped at 0. Interval = empirical 10th/90th percentile of historical lag-52
   differences available before the origin.
2. **ETS (damped additive trend)** — ``statsmodels`` ``ETSModel`` with
   ``(A, Ad, N)``; non-seasonal because only two years of history exist (a
   weekly seasonal term is not identified). Interval = in-sample residual std x
   the normal 80% multiplier (z = 1.2816); this is an approximation that treats
   residuals as homoscedastic and normal. Falls back to the baseline on fit
   failure (recorded).
3. **LightGBM (global)** — direct horizon models (one per h = 1..4) with
   median (0.5), 0.1 and 0.9 quantile objectives; the 80% interval is the pair
   of quantile predictions, sorted so lower <= upper.
"""
from __future__ import annotations

import numpy as np

from . import config

NORMAL_80_Z = 1.2815515655446004  # Phi^-1(0.90)


# --------------------------------------------------------------------------- #
# 1. Seasonal naive
# --------------------------------------------------------------------------- #
def seasonal_naive(y: np.ndarray, i: int, h: int, lag_diffs: np.ndarray) -> tuple[float, float, float]:
    """Seasonal naive: point = same week last year of the target week ``i + h``,
    i.e. ``y[i + h - 52]``, clipped at 0.

    ``lag_diffs`` is the series of historical lag-52 differences
    ``y[t] - y[t-52]`` observed strictly before the origin ``i`` (used only for
    the 80% interval: point + 10th/90th percentile).
    """
    idx = i + h - 52
    point = max(0.0, float(y[idx])) if idx >= 0 else 0.0

    if lag_diffs.size >= 10:
        lo = point + float(np.percentile(lag_diffs, 10))
        hi = point + float(np.percentile(lag_diffs, 90))
    else:
        lo = point
        hi = point
    lo = max(0.0, lo)
    hi = max(lo, hi)
    return point, lo, hi


def lag52_differences(y: np.ndarray, upto: int) -> np.ndarray:
    """``y[t] - y[t-52]`` for all t with 52 <= t < ``upto`` (strictly before origin)."""
    if upto <= 52:
        return np.array([], dtype=float)
    t_max = upto - 1
    lo = np.arange(52, t_max + 1)
    return y[lo] - y[lo - 52]


# --------------------------------------------------------------------------- #
# 2. ETS (damped additive trend)
# --------------------------------------------------------------------------- #
def ets_forecast(hist: np.ndarray, h: int) -> tuple[np.ndarray | None, float | None]:
    """Fit ``ETSModel(A, Ad, N)`` and forecast ``h`` steps.

    Returns ``(forecast array clipped at 0, residual std)`` or ``(None, None)``
    on failure so the caller can fall back to the baseline. Optimiser warnings
    (non-convergence on small series) are suppressed — they are expected for a
    two-year weekly series and do not indicate an invalid forecast.
    """
    import warnings

    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    series = np.asarray(hist, dtype=float)
    if series.size < 6:
        return None, None
    for init_method in ("heuristic", "estimated"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = ETSModel(
                    series,
                    error="add",
                    trend="add",
                    damped_trend=True,
                    seasonal=None,
                    initialization_method=init_method,
                )
                fit = model.fit(disp=False)
            fc = np.asarray(fit.forecast(h), dtype=float)
            if not np.all(np.isfinite(fc)):
                continue
            resid = np.asarray(fit.resid, dtype=float)
            resid = resid[np.isfinite(resid)]
            std = float(resid.std(ddof=1)) if resid.size > 1 else 0.0
            if not np.isfinite(std):
                std = 0.0
            return np.clip(fc, 0.0, None), std
        except Exception:
            continue
    return None, None


def ets_interval(fc: np.ndarray, std: float) -> tuple[np.ndarray, np.ndarray]:
    lo = np.clip(fc - NORMAL_80_Z * std, 0.0, None)
    hi = fc + NORMAL_80_Z * std
    return lo, hi


# --------------------------------------------------------------------------- #
# 3. LightGBM (global)
# --------------------------------------------------------------------------- #
def lgb_params(alpha: float) -> dict:
    params = dict(config.LIGHTGBM_PARAMS)
    params["alpha"] = alpha
    return params


def train_lgb(X, y, alpha: float):
    import warnings

    import lightgbm as lgb

    # `sku` is a pandas category column; "auto" lets LightGBM treat it as categorical.
    model = lgb.LGBMRegressor(**lgb_params(alpha), categorical_feature="auto")
    with warnings.catch_warnings():
        # LightGBM logs benign "categorical_feature ... overridden" notices.
        warnings.filterwarnings("ignore", message="categorical_feature")
        model.fit(X, y)
    return model
