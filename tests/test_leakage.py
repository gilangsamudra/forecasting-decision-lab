"""No-leakage tests: origin eligibility and feature timing."""
import numpy as np
import pandas as pd

from src import backtest, features, models


def test_eligible_origins_are_2011_and_have_future_weeks():
    weeks = pd.date_range("2010-01-04", "2011-12-04", freq="W-MON")
    origins = backtest.eligible_origins(weeks)
    N = len(weeks)
    assert origins.size == 12
    assert all(weeks[i].year == 2011 for i in origins)
    assert all(i + 4 <= N - 1 for i in origins)
    # last 12 -> strictly increasing
    assert all(origins[k] < origins[k + 1] for k in range(origins.size - 1))


def test_eligible_origins_respects_horizon_and_n():
    weeks = pd.date_range("2010-01-04", "2011-12-04", freq="W-MON")
    o2 = backtest.eligible_origins(weeks, horizon=4, n_origins=2)
    assert o2.size == 2


def test_seasonal_naive_uses_same_week_last_year():
    y = np.arange(200.0, dtype=float)  # y[k] = k
    i, h = 100, 4
    lag_diffs = models.lag52_differences(y, upto=i)
    point, _, _ = models.seasonal_naive(y, i, h, lag_diffs)
    assert point == y[i + h - 52]  # == (i + h - 52)


def test_feature_frame_ignores_future_values():
    n_skus, n_weeks = 2, 120
    rng = np.random.default_rng(0)
    y = rng.integers(0, 50, size=(n_skus, n_weeks)).astype(float)
    woy = (np.arange(n_weeks) % 52) + 1
    j = 90
    before = features.build_feature_frame(y, woy, j, j, h=1)
    # Corrupt every value strictly after the origin; features must not change.
    y_corrupt = y.copy()
    y_corrupt[:, j + 1:] = 99999.0
    after = features.build_feature_frame(y_corrupt, woy, j, j, h=1)
    pd.testing.assert_frame_equal(before, after)


def test_feature_frame_has_expected_columns():
    n_skus, n_weeks = 2, 120
    rng = np.random.default_rng(0)
    y = rng.integers(0, 50, size=(n_skus, n_weeks)).astype(float)
    woy = (np.arange(n_weeks) % 52) + 1
    df = features.build_feature_frame(y, woy, 60, 62, h=1)
    expected = {"lag_1", "lag_2", "lag_3", "lag_4", "lag_8", "lag_12", "lag_26", "lag_52",
                "roll_mean_4", "roll_std_4", "roll_mean_8", "roll_std_8",
                "roll_mean_13", "roll_std_13", "week_sin", "week_cos", "t", "sku"}
    assert set(df.columns) == expected
    assert len(df) == (62 - 60 + 1) * n_skus
