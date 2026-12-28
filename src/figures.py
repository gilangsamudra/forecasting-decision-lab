"""Generate the PNG figures under ``results/figures/``.

The charts use the same warm-paper / forest-green palette as the article and
follow the editorial rules from *Storytelling with Data*: one clear takeaway
per title, direct labels where possible, muted context, and no chartjunk.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from . import config, metrics  # noqa: E402

MODELS = ("naive", "ets", "lgb")
COLORS = {"naive": "#b08a57", "ets": "#4f772d", "lgb": "#7a4a2b"}
LABELS = {"naive": "Seasonal naive", "ets": "ETS (damped trend)", "lgb": "LightGBM"}
NAIVE_TEXT = "#8f6a3a"
MARKERS = {"naive": "s", "ets": "^", "lgb": "D"}
ACTUAL_COLOR = "#3a5a40"
PAPER = "#f6f1e6"
CARD = "#fffdf6"
INK = "#2b2b2b"
MUTED = "#7a715c"
GRID = "#e7ddc8"
RULE = "#d8cdb7"
TITLE_GREEN = "#2f4a37"


def _available_font(preferred: str, fallback: str) -> str:
    names = {f.name for f in font_manager.fontManager.ttflist}
    return preferred if preferred in names else fallback


TITLE_FONT = _available_font("Georgia", "DejaVu Serif")
BODY_FONT = "DejaVu Sans"


def _style_ax(ax, *, grid_axis: str | None = "y") -> None:
    ax.set_facecolor(CARD)
    ax.grid(False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(RULE)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=8.2, length=0, pad=4)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.xaxis.label.set_fontsize(8.7)
    ax.yaxis.label.set_fontsize(8.7)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)


def _new_fig(nrows=1, ncols=1, figsize=(7, 4)):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, facecolor=CARD, squeeze=False)
    fig.patch.set_facecolor(CARD)
    return fig, axes


def _header(fig, title: str, subtitle: str) -> None:
    fig.text(
        0.012,
        0.985,
        title,
        fontsize=13.8,
        fontweight="bold",
        color=TITLE_GREEN,
        family=TITLE_FONT,
        ha="left",
        va="top",
    )
    fig.text(
        0.012,
        0.905,
        subtitle,
        fontsize=8.8,
        color=MUTED,
        ha="left",
        va="top",
    )


def _source(fig, text: str) -> None:
    fig.text(0.012, 0.012, text, fontsize=6.9, color=MUTED, ha="left", va="bottom")


def _save(fig, name: str) -> str:
    path = config.FIGURES_DIR / name
    fig.savefig(
        path,
        dpi=150,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
        pad_inches=0.10,
    )
    plt.close(fig)
    print(f"[figures] wrote {path}")
    return path


def _pct(x, _pos=None) -> str:
    return f"{x:.0%}"


def total_forecast_series(preds: pd.DataFrame, h: int = 1) -> pd.DataFrame:
    """Total units (actual + each model's h-step forecast) per target week."""
    sub = preds[preds["horizon"] == h]
    cols = ["actual"] + [m for m in MODELS]
    return sub.groupby("target_week")[cols].sum().reset_index()


def fig_total_actual_vs_forecast(preds: pd.DataFrame) -> str:
    df = total_forecast_series(preds, h=1).copy()
    df["target_week"] = pd.to_datetime(df["target_week"])
    df = df.sort_values("target_week")

    fig, axes = _new_fig(1, 1, figsize=(7.6, 4.15))
    ax = axes[0][0]
    _style_ax(ax)
    x = df["target_week"]

    for m in MODELS:
        ax.plot(
            x,
            df[m],
            color=COLORS[m],
            linewidth=1.7,
            marker=MARKERS[m],
            markersize=3.0,
            markeredgecolor=CARD,
            markeredgewidth=0.5,
            label=LABELS[m],
            zorder=2,
        )
    ax.plot(
        x,
        df["actual"],
        color=ACTUAL_COLOR,
        linewidth=2.5,
        marker="o",
        markersize=3.8,
        markeredgecolor=CARD,
        markeredgewidth=0.6,
        label="Actual",
        zorder=4,
    )

    ymax = float(df[["actual", *MODELS]].to_numpy().max())
    ax.set_ylim(0, ymax * 1.14)
    ax.set_xlim(x.min() - pd.Timedelta(days=4), x.max() + pd.Timedelta(days=18))
    tick_idx = [i for i in (0, 3, 6, 9, 11) if i < len(x)]
    ax.set_xticks(x.iloc[tick_idx])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _p: f"{int(v):,}"))
    ax.set_ylabel("units / week")

    last = df.iloc[-1]
    direct = {
        "naive": ("Seasonal naive", NAIVE_TEXT, 4),
        "actual": ("Actual", ACTUAL_COLOR, -1),
        "ets": ("ETS", COLORS["ets"], 7),
        "lgb": ("LightGBM", COLORS["lgb"], -8),
    }
    for key, (label, colour, dy) in direct.items():
        ax.annotate(
            label,
            xy=(last["target_week"], last[key]),
            xytext=(8, dy),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=8.1,
            color=colour,
            fontweight="bold" if key == "actual" else "normal",
        )

    _header(
        fig,
        "Naive over-orders when 2011 demand falls",
        "Total weekly units · top 20 SKUs · actual vs 1-week-ahead forecasts",
    )
    _source(fig, "Source: UCI Online Retail II · 12 weekly origins · 1-week-ahead backtest")
    fig.subplots_adjust(top=0.73, bottom=0.20, left=0.075, right=0.985)
    return _save(fig, "total_actual_vs_forecast.png")


def fig_top_skus(preds: pd.DataFrame, meta: pd.DataFrame, top_n: int = 4) -> str:
    info = meta.set_index("stock_code")
    order = (
        preds.groupby("sku")["actual"].sum().sort_values(ascending=False).head(top_n).index.tolist()
    )
    preds = preds.copy()
    preds["target_week"] = pd.to_datetime(preds["target_week"])

    fig, axes = _new_fig(2, 2, figsize=(8, 5.9))
    for k, sku in enumerate(order):
        ax = axes[k // 2][k % 2]
        _style_ax(ax)
        sub = preds[preds["sku"] == sku]
        h1 = sub[sub["horizon"] == 1].sort_values("target_week")
        for m in MODELS:
            ax.plot(
                h1["target_week"],
                h1[m],
                color=COLORS[m],
                marker=MARKERS[m],
                markersize=2.6,
                markeredgecolor=CARD,
                markeredgewidth=0.4,
                linewidth=1.3,
                label=LABELS[m],
            )
        ax.plot(
            h1["target_week"],
            h1["actual"],
            color=ACTUAL_COLOR,
            marker="o",
            markersize=3.2,
            markeredgecolor=CARD,
            markeredgewidth=0.5,
            linewidth=2.1,
            label="Actual",
            zorder=4,
        )
        desc = str(info.loc[sku, "description"]).title() if sku in info.index else str(sku)
        if len(desc) > 32:
            desc = desc[:31].rstrip() + "…"
        ax.set_title(
            f"{sku} · {desc}",
            loc="left",
            fontsize=9.6,
            fontweight="bold",
            color=INK,
            family=TITLE_FONT,
            pad=7,
        )
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.tick_params(axis="x", labelsize=6.7)
        ax.tick_params(axis="y", labelsize=6.9)
        if k // 2 == 0:
            ax.tick_params(labelbottom=False)

    handles, labels = axes[0][0].get_legend_handles_labels()
    # Keep the legend in the same order as the other charts: actual first, then models.
    order_idx = [3, 0, 1, 2]
    handles = [handles[i] for i in order_idx]
    labels = [labels[i] for i in order_idx]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        fontsize=7.9,
        frameon=False,
        bbox_to_anchor=(0.5, 0.003),
        handlelength=1.7,
        columnspacing=1.5,
    )
    _header(
        fig,
        "Four SKUs, same pattern: naive spikes, ETS holds",
        "Actual vs 1-week-ahead forecasts · top 4 SKUs by units sold",
    )
    fig.subplots_adjust(top=0.80, bottom=0.16, left=0.07, right=0.985, hspace=0.55, wspace=0.22)
    return _save(fig, "top_skus_forecast.png")


def _horizon_keys(payload: dict) -> list[tuple[str, str]]:
    per_h = payload["per_horizon"]
    keys = [("overall", "Overall")]
    keys.extend((str(h), f"{h}-week") for h in sorted(int(k) for k in per_h))
    return keys


def fig_wape(payload: dict) -> str:
    overall = payload["overall"]
    per_h = payload["per_horizon"]
    rows = _horizon_keys(payload)
    y = np.arange(len(rows))[::-1]

    fig, axes = _new_fig(1, 1, figsize=(7.2, 3.75))
    ax = axes[0][0]
    _style_ax(ax, grid_axis="x")
    ax.grid(axis="y", visible=False)

    for m in MODELS:
        vals = [
            (overall if hk == "overall" else per_h[hk])[m]["wape"] * 100
            for hk, _label in rows
        ]
        ax.scatter(
            vals,
            y,
            s=72 if m == "naive" else 60,
            color=COLORS[m],
            edgecolor=CARD,
            linewidth=1.0,
            zorder=3,
        )

    for yi, (hk, _label) in zip(y, rows):
        src = overall if hk == "overall" else per_h[hk]
        lo, hi = sorted((src["ets"]["wape"] * 100, src["lgb"]["wape"] * 100))
        ax.plot([lo, hi], [yi, yi], color=RULE, linewidth=1.8, zorder=1)

    ax.set_yticks(y)
    ax.set_yticklabels([label for _hk, label in rows], color=INK, fontsize=8.8)
    ax.set_xlim(0, 128)
    ax.set_xticks([0, 25, 50, 75, 100, 125])
    ax.set_xlabel("WAPE (%) — lower is better")
    ax.set_ylim(-0.55, len(rows) - 0.35)

    y0 = y[0]
    ax.annotate(
        f"Naive {overall['naive']['wape'] * 100:.1f}%",
        xy=(overall["naive"]["wape"] * 100, y0),
        xytext=(-4, 10),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=8.4,
        color=NAIVE_TEXT,
        fontweight="bold",
    )
    ax.annotate(
        f"ETS {overall['ets']['wape'] * 100:.1f}%",
        xy=(overall["ets"]["wape"] * 100, y0),
        xytext=(-4, 11),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=8.1,
        color=COLORS["ets"],
    )
    ax.annotate(
        f"LightGBM {overall['lgb']['wape'] * 100:.1f}%",
        xy=(overall["lgb"]["wape"] * 100, y0),
        xytext=(4, -15),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=8.1,
        color=COLORS["lgb"],
    )

    _header(
        fig,
        "Naive doubles the error; ETS and LightGBM tie",
        "WAPE by forecast horizon · lower is better · one dot per model",
    )
    _source(fig, "Source: UCI Online Retail II · top 20 SKUs · 12 weekly origins")
    fig.subplots_adjust(top=0.75, bottom=0.22, left=0.115, right=0.975)
    return _save(fig, "wape_by_model.png")


def fig_cost_index(payload: dict) -> str:
    overall = payload["overall"]
    models = list(MODELS)
    vals = [overall[m]["cost_index"] for m in models]
    y = np.arange(len(models))[::-1]

    fig, axes = _new_fig(1, 1, figsize=(6.8, 3.25))
    ax = axes[0][0]
    _style_ax(ax, grid_axis="x")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)

    ax.barh(
        y,
        vals,
        height=0.58,
        color=[COLORS[m] for m in models],
        zorder=2,
    )
    ax.axvline(100, color=RULE, linewidth=1.0, linestyle=(0, (3, 3)), zorder=0)
    for m, yi, v in zip(models, y, vals):
        ax.text(
            v + 1.8,
            yi,
            f"{v:.1f}",
            va="center",
            ha="left",
            fontsize=9.7,
            fontweight="bold",
            color=NAIVE_TEXT if m == "naive" else COLORS[m],
        )

    ax.set_yticks(y)
    ax.set_yticklabels([LABELS[m] for m in models], color=INK, fontsize=9.0)
    ax.set_xlim(0, 111)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Illustrative cost index — lower is better")
    ax.set_ylim(-0.55, len(models) - 0.2)
    ax.text(100, len(models) - 0.34, "baseline = 100", ha="center", va="bottom", fontsize=7.4, color=MUTED)

    _header(
        fig,
        "ETS is the cheapest model under the base assumptions",
        "Illustrative cost index · seasonal naive = 100 · lower is better",
    )
    _source(fig, "Illustrative cost model: 40% underage, 15% overage of median 2010 price")
    fig.subplots_adjust(top=0.73, bottom=0.23, left=0.19, right=0.975)
    return _save(fig, "cost_index.png")


def fig_coverage(payload: dict) -> str:
    overall = payload["overall"]
    per_h = payload["per_horizon"]
    rows = _horizon_keys(payload)
    y = np.arange(len(rows))[::-1]

    fig, axes = _new_fig(1, 1, figsize=(7.2, 3.75))
    ax = axes[0][0]
    _style_ax(ax, grid_axis="x")
    ax.grid(axis="y", visible=False)

    ax.axvline(80, color=RULE, linewidth=1.0, linestyle=(0, (3, 3)), zorder=0)
    ax.text(80, len(rows) - 0.32, "80% target", ha="center", va="bottom", fontsize=7.8, color=MUTED)

    for m in MODELS:
        vals = [
            (overall if hk == "overall" else per_h[hk])[m]["coverage"] * 100
            for hk, _label in rows
        ]
        ax.scatter(
            vals,
            y,
            s=72 if m == "naive" else 60,
            color=COLORS[m],
            edgecolor=CARD,
            linewidth=1.0,
            zorder=3,
        )

    ax.set_yticks(y)
    ax.set_yticklabels([label for _hk, label in rows], color=INK, fontsize=8.8)
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _p: f"{v:.0f}%"))
    ax.set_xlabel("share of actuals inside the 80% interval")
    ax.set_ylim(-0.55, len(rows) - 0.35)

    y0 = y[0]
    ax.annotate(
        f"Naive {overall['naive']['coverage'] * 100:.1f}%",
        xy=(overall["naive"]["coverage"] * 100, y0),
        xytext=(-4, 10),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=8.2,
        color=NAIVE_TEXT,
    )
    ax.annotate(
        f"ETS {overall['ets']['coverage'] * 100:.1f}%",
        xy=(overall["ets"]["coverage"] * 100, y0),
        xytext=(5, 2),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=8.2,
        color=COLORS["ets"],
        fontweight="bold",
    )
    ax.annotate(
        f"LightGBM {overall['lgb']['coverage'] * 100:.1f}%",
        xy=(overall["lgb"]["coverage"] * 100, y0),
        xytext=(-4, -15),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=8.1,
        color=COLORS["lgb"],
    )

    _header(
        fig,
        "ETS clears the 80% target; LightGBM falls short",
        "Share of actuals inside the 80% forecast interval · target 0.80",
    )
    _source(fig, "Source: UCI Online Retail II · top 20 SKUs · 12 weekly origins")
    fig.subplots_adjust(top=0.75, bottom=0.22, left=0.115, right=0.975)
    return _save(fig, "coverage.png")


def fig_cost_sensitivity(preds: pd.DataFrame) -> str:
    fig, axes = _new_fig(1, 1, figsize=(7.0, 3.95))
    ax = axes[0][0]
    _style_ax(ax)
    ax.grid(axis="x", visible=False)

    a = preds["actual"].to_numpy(dtype=float)
    price = preds["median_price_2010"].to_numpy(dtype=float)
    naive_cost = {}
    for overage in config.OVERAGE_SENSITIVITY:
        naive_cost[overage] = metrics.total_cost(
            a,
            preds["naive"].to_numpy(dtype=float),
            overage * price,
            config.UNDERAGE_RATE * price,
        )
    for m in MODELS:
        xs, ys = [], []
        for overage in config.OVERAGE_SENSITIVITY:
            f = preds[m].to_numpy(dtype=float)
            cost = metrics.total_cost(a, f, overage * price, config.UNDERAGE_RATE * price)
            n_cost = naive_cost[overage]
            xs.append(overage)
            ys.append(100.0 * cost / n_cost if n_cost > 0 else float("nan"))
        ax.plot(
            xs,
            ys,
            marker="o",
            markersize=5.4,
            markeredgecolor=CARD,
            markeredgewidth=0.8,
            color=COLORS[m],
            label=LABELS[m],
            linewidth=2.0 if m in ("naive", "ets") else 1.8,
            zorder=3,
        )

    ax.axvspan(0.043, 0.061, color="#efe3cb", alpha=0.75, linewidth=0, zorder=0)
    ax.axhline(100, color=RULE, linewidth=0.8, linestyle=(0, (2, 2)), zorder=0)

    # Direct labels beside the 5% points, where the three models are well separated.
    label_specs = {
        "lgb": ("LightGBM", (0.058, 139.5), COLORS["lgb"]),
        "ets": ("ETS", (0.058, 122.0), COLORS["ets"]),
        "naive": ("Seasonal naive", (0.058, 102.2), NAIVE_TEXT),
    }
    for _m, (label, xy, colour) in label_specs.items():
        ax.text(xy[0], xy[1], label, ha="left", va="center", fontsize=8.1, color=colour)

    ax.set_xlim(0.038, 0.325)
    ax.set_ylim(45, 148)
    ax.set_xticks(list(config.OVERAGE_SENSITIVITY))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(_pct))
    ax.set_yticks([60, 80, 100, 120, 140])
    ax.set_xlabel("overage (holding / markdown) rate")
    ax.set_ylabel("cost index vs naive (= 100)")

    _header(
        fig,
        "Cheap holding costs flip the recommendation to naive",
        "Cost index vs overage rate · underage fixed at 40% of unit price",
    )
    _source(fig, "Illustrative cost model · lower is better · seasonal naive is the 100 line")
    fig.subplots_adjust(top=0.75, bottom=0.22, left=0.10, right=0.975)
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
