"""Clean, aggregate, and grid the Online Retail II transactions.

Steps (each exclusion documented in DATA_NOTES.md):

1. read both sheets of the workbook, normalise column names;
2. drop cancellations (invoice id starting with 'C'), non-positive quantity,
   non-positive price, missing dates/stock codes;
3. keep only genuine product stock codes (5-digit, optional letter suffix);
4. aggregate to Monday-start weekly units per SKU;
5. select the top 20 SKUs by units sold in 2010 only;
6. build the complete SKU x week grid over 2010-01-04 .. 2011-12-04,
   filling missing weeks with 0.

Cached intermediates live in ``data/processed/`` (gitignored) so a re-run is
fast and does not re-parse the workbook.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import config

_GENUINE_STOCK_CODE = re.compile(r"^\d{5}[A-Za-z]?$")

CACHE_CLEANED = config.DATA_PROCESSED_DIR / "cleaned.csv.gz"
CACHE_WEEKLY = config.DATA_PROCESSED_DIR / "weekly_all.csv"
CACHE_META = config.DATA_PROCESSED_DIR / "sku_meta_all.csv"


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {
        "invoice": "invoice",
        "stockcode": "stock_code",
        "description": "description",
        "quantity": "quantity",
        "price": "unit_price",
        "unitprice": "unit_price",
        "customer id": "customer_id",
        "customerid": "customer_id",
        "invoicedate": "invoice_date",
        "country": "country",
    }
    rename = {c: mapping[c.strip().lower()] for c in df.columns if c.strip().lower() in mapping}
    return df.rename(columns=rename)


def read_raw() -> pd.DataFrame:
    """Read both sheets of the workbook into a single DataFrame."""
    sheets = pd.read_excel(config.RAW_XLSX, sheet_name=None)
    parts = [_normalise_columns(s) for s in sheets.values()]
    raw = pd.concat(parts, ignore_index=True)
    # InvoiceDate can be text "dd/mm/yyyy hh:mm" or a real datetime; force parse.
    raw["invoice_date"] = pd.to_datetime(raw["invoice_date"], dayfirst=True, errors="coerce")
    return raw


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply the documented exclusions and return a minimal cleaned frame."""
    df = raw[["invoice", "stock_code", "description", "quantity", "unit_price", "invoice_date"]].copy()

    n0 = len(df)
    counts = {"raw rows": n0}

    # Missing key fields.
    df = df.dropna(subset=["invoice", "stock_code", "invoice_date", "quantity", "unit_price"])
    counts["missing key fields"] = n0 - len(df)

    # Cancellations: invoice id begins with 'C'.
    m_cancel = df["invoice"].astype(str).str.upper().str.startswith("C", na=False)
    df = df.loc[~m_cancel]
    counts["cancellation invoices"] = int(m_cancel.sum())

    # Non-positive quantity / price.
    m_badq = df["quantity"] <= 0
    m_badp = df["unit_price"] <= 0
    df = df.loc[~(m_badq | m_badp)]
    counts["non-positive quantity"] = int(m_badq.sum())
    counts["non-positive price"] = int(m_badp.sum())

    # Normalise stock codes to strings (numeric Excel cells read as int/float;
    # strip a trailing ".0" so "10002.0" -> "10002").
    df["stock_code"] = df["stock_code"].astype(str).str.replace(r"\.0$", "", regex=True)

    # Keep genuine product stock codes only.
    m_good = df["stock_code"].str.match(_GENUINE_STOCK_CODE)
    df = df.loc[m_good]
    counts["non-product stock codes"] = int((~m_good).sum())

    # Monday-start week, floored to midnight so it aligns with the grid index.
    df["week"] = df["invoice_date"].dt.normalize() - pd.to_timedelta(df["invoice_date"].dt.day_of_week, unit="D")
    df["quantity"] = df["quantity"].astype(float)
    df["unit_price"] = df["unit_price"].astype(float)

    # Attach counts as metadata for the data notes.
    df.attrs["exclusions"] = counts
    df.attrs["rows_kept"] = len(df)
    return df


def aggregate_weekly(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Sum quantity per (stock_code, week) across all history."""
    weekly = (
        cleaned.groupby(["stock_code", "week"], as_index=False)["quantity"]
        .sum()
        .rename(columns={"quantity": "units"})
    )
    return weekly


def week_grid() -> pd.DatetimeIndex:
    """Monday-start weeks from GRID_START to GRID_END inclusive."""
    return pd.date_range(config.GRID_START, config.GRID_END, freq="W-MON")


def _units_in_year(weekly: pd.DataFrame, year: int) -> pd.DataFrame:
    w = weekly[weekly["week"].dt.year == year]
    return w.groupby("stock_code", as_index=False)["units"].sum()


def select_skus(weekly: pd.DataFrame, year: int = config.SELECTION_YEAR, top_n: int = 20) -> list[str]:
    """Top ``top_n`` SKUs by units sold in ``year`` only."""
    by_year = _units_in_year(weekly, year)
    return list(by_year.sort_values("units", ascending=False).head(top_n)["stock_code"])


def build_grid(weekly: pd.DataFrame, skus: list[str]) -> pd.DataFrame:
    """Complete SKU x week grid with 0-fill for missing weeks."""
    weeks = week_grid()
    idx = pd.MultiIndex.from_product([skus, weeks], names=["stock_code", "week"])
    grid = (
        weekly[weekly["stock_code"].isin(skus)]
        .set_index(["stock_code", "week"])
        .reindex(idx, fill_value=0.0)
        .reset_index()
    )
    return grid


def sku_meta(cleaned: pd.DataFrame, weekly: pd.DataFrame, skus: list[str],
             year: int = config.SELECTION_YEAR) -> pd.DataFrame:
    """Description (mode), median 2010 unit price, and 2010 units per SKU."""
    sub = cleaned[cleaned["stock_code"].isin(skus)]
    desc = (
        sub.groupby("stock_code")["description"]
        .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else "")
        .rename("description")
    )
    p2010 = (
        sub[sub["invoice_date"].dt.year == year]
        .groupby("stock_code")["unit_price"]
        .median()
        .rename("median_price_2010")
    )
    u2010 = (
        _units_in_year(weekly[weekly["stock_code"].isin(skus)], year)
        .set_index("stock_code")["units"]
        .rename("units_2010")
    )
    meta = pd.concat([desc, p2010, u2010], axis=1).reset_index()
    return meta


def load_prepared(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Return (grid, meta, skus). Uses caches unless ``force``."""
    config.DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if not force and CACHE_WEEKLY.exists() and CACHE_META.exists():
        weekly = pd.read_csv(CACHE_WEEKLY, parse_dates=["week"], dtype={"stock_code": str})
        meta = pd.read_csv(CACHE_META, dtype={"stock_code": str})
    else:
        raw = read_raw()
        cleaned = clean(raw)
        cleaned.to_csv(CACHE_CLEANED, index=False, compression="gzip")
        weekly = aggregate_weekly(cleaned)
        weekly.to_csv(CACHE_WEEKLY, index=False)
        meta = sku_meta(cleaned, weekly, weekly["stock_code"].unique())
        meta.to_csv(CACHE_META, index=False)
        _log_exclusions(cleaned)

    skus = select_skus(weekly)
    grid = build_grid(weekly, skus)
    meta = meta[meta["stock_code"].isin(skus)].reset_index(drop=True)
    return grid, meta, skus


def _log_exclusions(cleaned: pd.DataFrame) -> None:
    counts = cleaned.attrs.get("exclusions", {})
    kept = cleaned.attrs.get("rows_kept", len(cleaned))
    print("[prepare] exclusion summary:")
    for k, v in counts.items():
        print(f"[prepare]   {k}: {v:,}")
    print(f"[prepare]   rows kept: {kept:,}")


def main(force: bool = False) -> None:
    grid, meta, skus = load_prepared(force=force)
    n_weeks = grid["week"].nunique()
    print(f"[prepare] selected {len(skus)} SKUs, grid {len(grid):,} rows x {n_weeks} weeks")
    print(f"[prepare] top-5 SKUs (by 2010 units): {', '.join(skus[:5])}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    main(force=args.force)
