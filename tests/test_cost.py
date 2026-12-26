"""Illustrative cost model math."""
import numpy as np

from src import metrics


def test_point_cost_symmetry():
    a = np.array([10.0, 10.0])
    f = np.array([15.0, 5.0])
    # point 1: overage (f>a) -> 5*overage; point 2: underage -> 5*underage
    overage = np.array([2.0, 2.0])
    underage = np.array([3.0, 3.0])
    cost = metrics.point_cost(a, f, overage, underage)
    assert cost[0] == 5.0 * 2.0
    assert cost[1] == 5.0 * 3.0


def test_total_cost():
    a = np.array([10.0])
    f = np.array([12.0])
    assert metrics.total_cost(a, f, 1.0, 1.0) == 2.0


def test_cost_index_baseline_is_100():
    a = np.array([10.0, 20.0, 30.0])
    f = np.array([10.0, 22.0, 28.0])
    assert metrics.cost_index(a, f, 1.0, 1.0, f) == 100.0


def test_cost_index_lower_for_better_forecast():
    a = np.array([10.0, 20.0, 30.0])
    base = np.array([0.0, 0.0, 0.0])   # terrible baseline
    good = np.array([10.0, 20.0, 30.0])  # perfect forecast -> zero cost
    idx = metrics.cost_index(a, good, 1.0, 1.0, base)
    assert idx == 0.0
