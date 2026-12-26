"""Compute metrics tables and write the ``results/`` artefacts.

``results/metrics.json`` is the machine-readable source of truth; the CSV files
are human-friendly mirrors of the same numbers.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config, metrics

MODELS = ("naive", "ets", "lgb")


def _cost_units(preds: pd.DataFrame, overage_rate: float, underage_rate: float):
    price = preds["median_price_2010"].to_numpy(dtype=float)
    return overage_rate * price, underage_rate * price


def _subset_metrics(sub: pd.DataFrame, overage_rate: float, underage_rate: float) -> dict:
    a = sub["actual"].to_numpy(dtype=float)
    over, under = _cost_units(sub, overage_rate, underage_rate)
    out = {}
    for m in MODELS:
        f = sub[m].to_numpy(dtype=float)
        lo = sub[f"{m}_lo"].to_numpy(dtype=float)
        hi = sub[f"{m}_hi"].to_numpy(dtype=float)
        out[m] = {
            "wape": metrics.wape(a, f),
            "mape_pos": metrics.mape_pos(a, f),
            "bias": metrics.bias(a, f),
            "coverage": metrics.coverage(a, lo, hi),
            "cost": metrics.total_cost(a, f, over, under),
        }
    naive_cost = out["naive"]["cost"]
    for m in MODELS:
        out[m]["cost_index"] = (100.0 * out[m]["cost"] / naive_cost) if naive_cost > 0 else float("nan")
    return out


def overall_metrics(preds: pd.DataFrame) -> dict:
    return _subset_metrics(
        preds, config.OVERAGE_RATE, config.UNDERAGE_RATE
    )


def per_horizon_metrics(preds: pd.DataFrame) -> dict:
    out = {}
    for h in sorted(preds["horizon"].unique()):
        out[str(h)] = _subset_metrics(
            preds[preds["horizon"] == h], config.OVERAGE_RATE, config.UNDERAGE_RATE
        )
    return out


def per_sku_metrics(preds: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    info = meta.set_index("stock_code")
    for sku, sub in preds.groupby("sku"):
        a = sub["actual"].to_numpy(dtype=float)
        row = {
            "sku": sku,
            "description": str(info.loc[sku, "description"]) if sku in info.index else "",
            "units_2010": float(info.loc[sku, "units_2010"]) if sku in info.index else float("nan"),
            "median_price_2010": float(info.loc[sku, "median_price_2010"]) if sku in info.index else float("nan"),
            "actual_total": float(a.sum()),
        }
        for m in MODELS:
            f = sub[m].to_numpy(dtype=float)
            row[f"{m}_wape"] = metrics.wape(a, f)
            row[f"{m}_bias"] = metrics.bias(a, f)
        rows.append(row)
    df = pd.DataFrame(rows)
    return df.sort_values("actual_total", ascending=False).reset_index(drop=True)


def cost_sensitivity(preds: pd.DataFrame) -> pd.DataFrame:
    """2D-lite grid: overage in {5%, 15%, 30%}, underage fixed at 40%."""
    rows = []
    for overage in config.OVERAGE_SENSITIVITY:
        for m in MODELS:
            a = preds["actual"].to_numpy(dtype=float)
            f = preds[m].to_numpy(dtype=float)
            over, under = _cost_units(preds, overage, config.UNDERAGE_RATE)
            cost = metrics.total_cost(a, f, over, under)
            n_over, n_under = _cost_units(preds, overage, config.UNDERAGE_RATE)
            naive_cost = metrics.total_cost(a, preds["naive"].to_numpy(dtype=float), n_over, n_under)
            rows.append(
                {
                    "overage_rate": overage,
                    "underage_rate": config.UNDERAGE_RATE,
                    "model": m,
                    "cost": cost,
                    "cost_index_vs_naive": (100.0 * cost / naive_cost) if naive_cost > 0 else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def write_results(preds: pd.DataFrame, meta: pd.DataFrame) -> dict:
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    overall = overall_metrics(preds)
    per_h = per_horizon_metrics(preds)
    ps_metrics = per_sku_metrics(preds, meta)
    sensitivity = cost_sensitivity(preds)

    payload = {
        "metadata": {
            "dataset": config.DATASET_NAME,
            "doi": config.DATASET_DOI,
            "source": config.DATASET_URL,
            "licence": config.DATASET_LICENCE,
            "grid_start": config.GRID_START,
            "grid_end": config.GRID_END,
            "horizon": config.FORECAST_HORIZON,
            "n_origins": int(preds["origin"].nunique()),
            "origins": sorted(preds["origin"].dt.strftime("%Y-%m-%d").unique().tolist()),
            "n_skus": int(preds["sku"].nunique()),
            "n_rows": int(len(preds)),
            "ets_failures": int(preds.attrs.get("ets_failures", 0)),
            "underage_rate": config.UNDERAGE_RATE,
            "overage_rate": config.OVERAGE_RATE,
            "models": list(MODELS),
        },
        "overall": overall,
        "per_horizon": per_h,
        "cost_sensitivity": sensitivity.to_dict(orient="records"),
    }

    with open(config.RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=True)

    # metrics.csv — long format: model x horizon(0=overall) x metric
    csv_rows = []
    for m in MODELS:
        row = {"model": m, "horizon": "overall"}
        row.update(overall[m])
        csv_rows.append(row)
        for h in sorted(per_h):
            r = {"model": m, "horizon": str(h)}
            r.update(per_h[h][m])
            csv_rows.append(r)
    pd.DataFrame(csv_rows).to_csv(config.RESULTS_DIR / "metrics.csv", index=False)

    # predictions sample
    preds.to_csv(config.RESULTS_DIR / "predictions.csv", index=False)
    ps_metrics.to_csv(config.RESULTS_DIR / "per_sku_metrics.csv", index=False)
    sensitivity.to_csv(config.RESULTS_DIR / "cost_sensitivity.csv", index=False)

    return payload
