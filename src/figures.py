"""Generate the PNG figures under ``results/figures/``.

A single warm-paper / forest-green palette is shared so the figures match the
``docs/index.html`` editorial look.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config, metrics  # noqa: E402

MODELS = ("naive", "ets", "lgb")
COLORS = {"naive": "#bc9b6a", "ets": "#4f772d", "lgb": "#7a4a2b"}
LABELS = {"naive": "Seasonal naive", "ets": "ETS (damped trend)", "lgb": "LightGBM"}
ACTUAL_COLOR = "#3a5a40"
PAPER = "#f6f1e6"
INK = "#2b2b2b"


def _style_ax(ax):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK, labelsize=8)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def _new_fig(nrows=1, ncols=1, figsize=(7, 4)):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, facecolor=PAPER, squeeze=False)
    return fig, axes


def _save(fig, name):
    path = config.FIGURES_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[figures] wrote {path}")
    return path


def total_forecast_series(preds: pd.DataFrame, h: int = 1) -> pd.DataFrame:
    """Total units (actual + each model's h-step forecast) per target week."""
    sub = preds[preds["horizon"] == h]
    cols = ["actual"] + [m for m in MODELS]
    return sub.groupby("target_week")[cols].sum().reset_index()


def fig_total_actual_vs_forecast(preds: pd.DataFrame) -> str:
    df = total_forecast_series(preds, h=1)
    fig, axes = _new_fig(1, 1, figsize=(7.5, 3.8))
    ax = axes[0][0]
    x = df["target_week"]
    ax.plot(x, df["actual"], color=ACTUAL_COLOR, linewidth=2.2, marker="o", ms=4, label="Actual (total)")
    for m in MODELS:
        ax.plot(x, df[m], color=COLORS[m], linewidth=1.4, marker="s", ms=3, label=LABELS[m])
    ax.set_title("Total weekly units — top-20 SKUs, 1-week-ahead (backtest window)")
    ax.set_xlabel("target week (Mon)")
    ax.set_ylabel("units / week")
    ax.legend(fontsize=8, frameon=False, ncol=2)
    ax.tick_params(axis="x", rotation=30)
    _style_ax(ax)
    return _save(fig, "total_actual_vs_forecast.png")


def fig_top_skus(preds: pd.DataFrame, meta: pd.DataFrame, top_n: int = 4) -> str:
    info = meta.set_index("stock_code")
    order = (
        preds.groupby("sku")["actual"].sum().sort_values(ascending=False).head(top_n).index.tolist()
    )
    fig, axes = _new_fig(2, 2, figsize=(8, 5.6))
    for k, sku in enumerate(order):
        ax = axes[k // 2][k % 2]
        sub = preds[preds["sku"] == sku]
        h1 = sub[sub["horizon"] == 1].sort_values("target_week")
        ax.plot(h1["target_week"], h1["actual"], color=ACTUAL_COLOR, marker="o", ms=3.5, linewidth=2, label="Actual")
        for m in MODELS:
            ax.plot(h1["target_week"], h1[m], color=COLORS[m], marker="s", ms=2.5, linewidth=1.2, label=LABELS[m])
        desc = str(info.loc[sku, "description"])[:28] if sku in info.index else sku
        ax.set_title(f"{sku} · {desc}", fontsize=8.5)
        ax.tick_params(axis="x", rotation=30, labelsize=6.5)
        _style_ax(ax)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Top SKUs — actual vs 1-week-ahead forecasts", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    return _save(fig, "top_skus_forecast.png")


def fig_wape(payload: dict) -> str:
    overall = payload["overall"]
    per_h = payload["per_horizon"]
    horizons = ["overall"] + [str(h) for h in sorted(int(k) for k in per_h)]
    fig, axes = _new_fig(1, 1, figsize=(7, 3.8))
    ax = axes[0][0]
    x = np.arange(len(horizons))
    w = 0.26
    for j, m in enumerate(MODELS):
        vals = []
        for hk in horizons:
            src = overall if hk == "overall" else per_h[hk]
            vals.append(src[m]["wape"])
        ax.bar(x + (j - 1) * w, vals, width=w, color=COLORS[m], label=LABELS[m])
    ax.set_xticks(x)
    ax.set_xticklabels(horizons)
    ax.set_title("WAPE by model and horizon (lower is better)")
    ax.set_xlabel("horizon")
    ax.set_ylabel("WAPE")
    ax.legend(fontsize=8, frameon=False, ncol=3)
    _style_ax(ax)
    return _save(fig, "wape_by_model.png")


def fig_cost_index(payload: dict) -> str:
    overall = payload["overall"]
    fig, axes = _new_fig(1, 1, figsize=(6.2, 3.8))
    ax = axes[0][0]
    models = list(MODELS)
    vals = [overall[m]["cost_index"] for m in models]
    cols = [COLORS[m] for m in models]
    ax.bar(models, vals, color=cols)
    ax.axhline(100, color="#999999", linestyle="--", linewidth=1)
    ax.text(0.02, 101.5, "seasonal naive = 100", fontsize=7.5, color="#666666")
    ax.set_title("Cost index vs seasonal naive (=100, lower is cheaper)")
    ax.set_ylabel("cost index")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([LABELS[m].split(" ")[0] for m in models])
    _style_ax(ax)
    return _save(fig, "cost_index.png")


def fig_coverage(payload: dict) -> str:
    overall = payload["overall"]
    per_h = payload["per_horizon"]
    horizons = ["overall"] + [str(h) for h in sorted(int(k) for k in per_h)]
    fig, axes = _new_fig(1, 1, figsize=(7, 3.8))
    ax = axes[0][0]
    x = np.arange(len(horizons))
    w = 0.26
    for j, m in enumerate(MODELS):
        vals = []
        for hk in horizons:
            src = overall if hk == "overall" else per_h[hk]
            vals.append(src[m]["coverage"])
        ax.bar(x + (j - 1) * w, vals, width=w, color=COLORS[m], label=LABELS[m])
    ax.axhline(0.80, color="#999999", linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(horizons)
    ax.set_title("80% interval coverage (target: 0.80)")
    ax.set_xlabel("horizon")
    ax.set_ylabel("coverage")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, frameon=False, ncol=3)
    _style_ax(ax)
    return _save(fig, "coverage.png")


def fig_cost_sensitivity(preds: pd.DataFrame) -> str:
    fig, axes = _new_fig(1, 1, figsize=(6.5, 3.8))
    ax = axes[0][0]
    for m in MODELS:
        xs, ys = [], []
        for overage in config.OVERAGE_SENSITIVITY:
            a = preds["actual"].to_numpy(dtype=float)
            f = preds[m].to_numpy(dtype=float)
            price = preds["median_price_2010"].to_numpy(dtype=float)
            cost = metrics.total_cost(a, f, overage * price, config.UNDERAGE_RATE * price)
            n_cost = metrics.total_cost(a, preds["naive"].to_numpy(dtype=float), overage * price, config.UNDERAGE_RATE * price)
            xs.append(overage)
            ys.append(100.0 * cost / n_cost if n_cost > 0 else float("nan"))
        ax.plot(xs, ys, marker="o", color=COLORS[m], label=LABELS[m], linewidth=1.6)
    ax.axhline(100, color="#999999", linestyle="--", linewidth=1)
    ax.set_title("Cost index vs overage rate (underage fixed at 40%)")
    ax.set_xlabel("overage (holding/markdown) rate")
    ax.set_ylabel("cost index vs naive (=100)")
    ax.legend(fontsize=8, frameon=False)
    _style_ax(ax)
    return _save(fig, "cost_sensitivity.png")


def make_all(preds: pd.DataFrame, meta: pd.DataFrame, payload: dict) -> dict[str, str]:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return {
        "total": fig_total_actual_vs_forecast(preds),
        "top_skus": fig_top_skus(preds, meta),
        "wape": fig_wape(payload),
        "cost": fig_cost_index(payload),
        "coverage": fig_coverage(payload),
        "cost_sensitivity": fig_cost_sensitivity(preds),
    }
