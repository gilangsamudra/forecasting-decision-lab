"""End-to-end pipeline shape tests on small synthetic data (no network needed)."""
import numpy as np
import pandas as pd

from src import backtest, config, figures, prepare_data, report


def _make_synthetic():
    weeks = prepare_data.week_grid()
    skus = ["10001", "10002", "10003"]
    rng = np.random.default_rng(7)
    rows = []
    for si, sku in enumerate(skus):
        base = 30.0 + 20.0 * si
        for k in range(len(weeks)):
            seasonal = 10.0 * np.sin(2.0 * np.pi * k / 52.0)
            units = float(max(0, int(round(base + seasonal + rng.normal(0, 5)))))
            rows.append((sku, weeks[k], units))
    grid = pd.DataFrame(rows, columns=["stock_code", "week", "units"])
    meta = pd.DataFrame(
        [
            {"stock_code": "10001", "description": "A", "median_price_2010": 5.0, "units_2010": 5000.0},
            {"stock_code": "10002", "description": "B", "median_price_2010": 8.0, "units_2010": 4000.0},
            {"stock_code": "10003", "description": "C", "median_price_2010": 12.0, "units_2010": 3000.0},
        ]
    )
    return grid, meta


def test_backtest_output_shape_and_columns(monkeypatch):
    monkeypatch.setattr(config, "N_BACKTEST_ORIGINS", 2)
    grid, meta = _make_synthetic()
    preds = backtest.run_backtest(grid, meta)

    assert len(preds) == 3 * 2 * config.FORECAST_HORIZON  # skus x origins x horizons
    for m in ("naive", "ets", "lgb"):
        assert m in preds.columns
        assert f"{m}_lo" in preds.columns
        assert f"{m}_hi" in preds.columns
    assert {"sku", "origin", "horizon", "target_week", "actual", "median_price_2010"} <= set(preds.columns)

    # Actuals must match the grid at the target week (no fabrication).
    grid_lookup = grid.set_index(["stock_code", "week"])["units"]
    sample = preds.sample(5, random_state=1)
    for _, r in sample.iterrows():
        assert r["actual"] == grid_lookup.loc[(r["sku"], r["target_week"])]

    # Intervals are sane: lower <= upper, point clipped at >= 0.
    assert (preds["naive"] >= 0).all()
    assert (preds["ets"] >= 0).all()
    assert (preds["lgb"] >= 0).all()
    assert (preds["lgb_lo"] <= preds["lgb_hi"]).all()


def test_report_outputs(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path / "results" / "figures")
    grid, meta = _make_synthetic()
    monkeypatch.setattr(config, "N_BACKTEST_ORIGINS", 2)
    preds = backtest.run_backtest(grid, meta)

    payload = report.write_results(preds, meta)
    assert (tmp_path / "results" / "metrics.json").exists()
    assert (tmp_path / "results" / "metrics.csv").exists()
    assert (tmp_path / "results" / "predictions.csv").exists()
    assert (tmp_path / "results" / "per_sku_metrics.csv").exists()
    assert (tmp_path / "results" / "cost_sensitivity.csv").exists()

    metrics_csv = pd.read_csv(tmp_path / "results" / "metrics.csv")
    # 3 models x (overall + 4 horizons) rows
    assert len(metrics_csv) == 3 * 5
    per_sku = pd.read_csv(tmp_path / "results" / "per_sku_metrics.csv")
    assert len(per_sku) == 3
    # metadata carries the model list and horizon
    assert payload["metadata"]["horizon"] == config.FORECAST_HORIZON
    assert set(payload["metadata"]["models"]) == {"naive", "ets", "lgb"}


def test_figures_produce_pngs(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path / "results" / "figures")
    grid, meta = _make_synthetic()
    monkeypatch.setattr(config, "N_BACKTEST_ORIGINS", 2)
    preds = backtest.run_backtest(grid, meta)
    payload = report.write_results(preds, meta)

    paths = figures.make_all(preds, meta, payload)
    assert len(paths) == 6
    for name, p in paths.items():
        assert p.exists() and p.stat().st_size > 1000, f"{name} figure is missing/empty"
