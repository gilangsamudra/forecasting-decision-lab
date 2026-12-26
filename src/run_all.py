"""Single entry point: download -> prepare -> backtest -> report -> figures -> docs -> tests.

Run from the repo root:

    .venv/Scripts/python.exe -m src.run_all          # full pipeline
    .venv/Scripts/python.exe -m src.run_all --force  # ignore caches and rebuild
    .venv/Scripts/python.exe -m src.run_all --skip-tests
"""
from __future__ import annotations

import subprocess
import sys
import time

from . import config, build_docs, backtest, download_data, figures, prepare_data, report


def _section(title: str) -> None:
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def run_tests() -> int:
    _section("Tests (pytest)")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        cwd=str(config.REPO_ROOT),
    )
    return result.returncode


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Forecasting Decision Lab pipeline")
    parser.add_argument("--force", action="store_true", help="ignore caches and rebuild")
    parser.add_argument("--skip-tests", action="store_true", help="skip pytest")
    args = parser.parse_args()

    t0 = time.time()

    _section("1/6 Download data")
    download_data.main()

    _section("2/6 Prepare data")
    prepare_data.main(force=args.force)

    _section("3/6 Backtest")
    grid, meta, skus = prepare_data.load_prepared(force=False)
    preds = backtest.run_backtest(grid, meta)
    print(f"[backtest] {len(preds)} prediction rows "
          f"({preds['sku'].nunique()} SKUs x {preds['origin'].nunique()} origins "
          f"x {preds['horizon'].nunique()} horizons)")
    print(f"[backtest] ETS fit failures (fell back to baseline): {preds.attrs.get('ets_failures', 0)}")

    _section("4/6 Metrics + results")
    payload = report.write_results(preds, meta)
    overall = payload["overall"]
    print("[report] overall WAPE  naive=%.3f  ets=%.3f  lgb=%.3f"
          % (overall["naive"]["wape"], overall["ets"]["wape"], overall["lgb"]["wape"]))
    print("[report] overall cost index  naive=%.1f  ets=%.1f  lgb=%.1f"
          % (overall["naive"]["cost_index"], overall["ets"]["cost_index"], overall["lgb"]["cost_index"]))

    _section("5/6 Figures")
    figures_paths = figures.make_all(preds, meta, payload)

    _section("6/6 Docs")
    build_docs.build_all(preds, meta, payload, figures_paths)

    rc = 0
    if args.skip_tests:
        print("\n[done] tests skipped (--skip-tests)")
    else:
        rc = run_tests()
        if rc == 0:
            print("[done] all tests passed")
        else:
            print(f"[done] tests exited with code {rc}")

    dt = time.time() - t0
    print(f"[done] pipeline finished in {dt:.1f}s")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
