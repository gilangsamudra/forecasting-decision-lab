"""WAPE / bias / MAPE / coverage math."""
import numpy as np

from src import metrics


def test_wape_known_value():
    a = np.array([10.0, 20.0, 30.0])
    f = np.array([8.0, 24.0, 30.0])
    # abs errors: 2 + 4 + 0 = 6; sum(a)=60 -> 0.1
    assert metrics.wape(a, f) == 0.1


def test_wape_perfect_is_zero():
    a = np.array([1.0, 2.0, 3.0])
    assert metrics.wape(a, a) == 0.0


def test_wape_zero_denominator_is_nan():
    a = np.zeros(3)
    f = np.ones(3)
    assert np.isnan(metrics.wape(a, f))


def test_bias_positive_means_overforecast():
    a = np.array([10.0, 10.0])
    f = np.array([12.0, 10.0])  # mean(f-a) = 1
    assert metrics.bias(a, f) == 1.0


def test_mape_pos_ignores_zero_actuals():
    a = np.array([0.0, 10.0, 20.0])
    f = np.array([5.0, 11.0, 18.0])  # errors on positives: 1/10=0.1, 2/20=0.1 -> 0.1
    assert abs(metrics.mape_pos(a, f) - 0.1) < 1e-12


def test_mape_pos_all_zero_is_nan():
    a = np.zeros(3)
    f = np.ones(3)
    assert np.isnan(metrics.mape_pos(a, f))


def test_coverage():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    lo = np.array([0.0, 2.0, 3.0, 3.5])
    hi = np.array([2.0, 2.5, 3.0, 5.0])
    inside = [True, True, True, True]
    assert metrics.coverage(a, lo, hi) == np.mean(inside)
    # a[1]=2 is inside [2,2.5]; a[3]=4 inside [3.5,5]; all inside -> 1.0
    assert metrics.coverage(a, lo, hi) == 1.0
