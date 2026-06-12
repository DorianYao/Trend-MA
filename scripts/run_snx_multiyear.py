#!/usr/bin/env python3
"""
SNXUSDT Dual MA Backtest — Multi-Period Analysis
Run: python3 scripts/run_snx.py

Tests: 2023, 2024, 2025 individually + 3-year combined (2023-2025)
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import INTERVAL, OUTPUT_DIR, INITIAL_CAPITAL
from data.binance_loader import BinanceDataLoader
from backtest.runner import run_period_backtest, PeriodResult
from report.multi_period_report import MultiPeriodReportGenerator

SYMBOL = "SNXUSDT"
OUTPUT_BASE = OUTPUT_DIR / "archive" / "snx"

# Test periods: 3 calendar years + combined
PERIODS = [
    ("2023", "2023-01-01", "2023-12-31"),
    ("2024", "2024-01-01", "2024-12-31"),
    ("2025", "2025-01-01", "2025-12-31"),
    ("三年综合", "2023-01-01", "2025-12-31"),
]

DATA_START = "2023-01-01"
DATA_END = "2025-12-31"


def plot_yearly_comparison(results: list[PeriodResult], output_dir: Path) -> Path:
    """Bar chart comparing key metrics across periods."""
    labels = [r.period_label for r in results]
    spot_ret = [r.spot_best.get("total_return", 0) * 100 for r in results]
    fut_ret = [r.futures_best.get("total_return", 0) * 100 for r in results]
    bh_ret = [r.buy_hold_return * 100 for r in results]

    x = range(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar([i - width for i in x], spot_ret, width, label="现货最佳", color="#2196F3")
    ax.bar(x, fut_ret, width, label="合约最佳", color="#FF9800")
    ax.bar([i + width for i in x], bh_ret, width, label="买入持有", color="#9E9E9E")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("收益率 (%)")
    ax.set_title(f"{SYMBOL} 跨周期收益率对比")
    ax.legend()
    ax.axhline(0, color="black", linewidth=0.5)
    plt.tight_layout()
    path = output_dir / "yearly_comparison.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_yearly_sharpe(results: list[PeriodResult], output_dir: Path) -> Path:
    labels = [r.period_label for r in results]
    spot_sh = [r.spot_best.get("sharpe_ratio", 0) for r in results]
    fut_sh = [r.futures_best.get("sharpe_ratio", 0) for r in results]

    x = range(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar([i - width / 2 for i in x], spot_sh, width, label="现货最佳", color="#4CAF50")
    ax.bar([i + width / 2 for i in x], fut_sh, width, label="合约最佳", color="#E91E63")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Sharpe Ratio")
    ax.set_title(f"{SYMBOL} 跨周期 Sharpe 对比")
    ax.legend()
    plt.tight_layout()
    path = output_dir / "yearly_sharpe.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    print("=" * 60)
    print(f"  {SYMBOL} Multi-Period Dual MA Backtest")
    print("=" * 60)

    OUTPUT_BASE.mkdir(parents=True, exist_ok=True)

    # Download full 3-year dataset once
    print(f"\n[1/3] Downloading {SYMBOL} data ({DATA_START} ~ {DATA_END})...", flush=True)
    loader = BinanceDataLoader(symbol=SYMBOL, interval=INTERVAL)
    df_spot = loader.download(start_date=DATA_START, end_date=DATA_END, market="spot")
    df_futures = loader.download(start_date=DATA_START, end_date=DATA_END, market="futures")
    print(f"  Spot: {len(df_spot)} bars ({df_spot.index[0]} ~ {df_spot.index[-1]})")
    print(f"  Futures: {len(df_futures)} bars")

    # Run each period
    print(f"\n[2/3] Running backtests for {len(PERIODS)} periods...", flush=True)
    period_results: list[PeriodResult] = []

    for label, start, end in PERIODS:
        print(f"\n{'─' * 40}")
        print(f"  Period: {label} ({start} ~ {end})")
        print(f"{'─' * 40}")

        period_dir = OUTPUT_BASE / label.replace("三年综合", "combined")
        gen_charts = label in ("2025", "三年综合")

        try:
            result = run_period_backtest(
                df_spot, df_futures,
                period_label=label,
                start_date=start,
                end_date=end,
                output_dir=period_dir,
                generate_charts=gen_charts,
                run_walk_forward=True,
            )
            period_results.append(result)

            print(f"  Spot best:    {result.spot_best.get('total_return', 0):.2%} "
                  f"(EMA{result.spot_best.get('short_ma')}/{result.spot_best.get('long_ma')})")
            print(f"  Futures best: {result.futures_best.get('total_return', 0):.2%}")
            print(f"  Buy & Hold:   {result.buy_hold_return:.2%}")
            print(f"  Runs:         {len(result.comparison_df)}")

        except ValueError as e:
            print(f"  SKIPPED: {e}")

    if not period_results:
        print("No periods completed. Exiting.")
        return

    # Cross-period charts
    print(f"\n[3/3] Generating multi-period report...", flush=True)
    plot_yearly_comparison(period_results, OUTPUT_BASE)
    plot_yearly_sharpe(period_results, OUTPUT_BASE)

    report_gen = MultiPeriodReportGenerator(OUTPUT_BASE)
    report_path = report_gen.generate(SYMBOL, period_results)

    # Summary table to CSV
    summary_rows = []
    for pr in period_results:
        spot = pr.comparison_df[pr.comparison_df["mode"] == "spot"]
        fut = pr.comparison_df[pr.comparison_df["mode"] == "futures"]
        summary_rows.append({
            "period": pr.period_label,
            "start": pr.start_date,
            "end": pr.end_date,
            "bars": pr.spot_bars,
            "buy_hold_return": pr.buy_hold_return,
            "spot_best_return": pr.spot_best.get("total_return"),
            "futures_best_return": pr.futures_best.get("total_return"),
            "spot_best_sharpe": pr.spot_best.get("sharpe_ratio"),
            "futures_best_sharpe": pr.futures_best.get("sharpe_ratio"),
            "spot_median_return": spot["total_return"].median() if len(spot) else None,
            "futures_median_return": fut["total_return"].median() if len(fut) else None,
            "spot_best_params": (
                f"{pr.spot_best.get('ma_type')} "
                f"{pr.spot_best.get('short_ma')}/{pr.spot_best.get('long_ma')}"
            ),
            "futures_best_params": (
                f"{pr.futures_best.get('ma_type')} "
                f"{pr.futures_best.get('short_ma')}/{pr.futures_best.get('long_ma')} "
                f"{pr.futures_best.get('leverage')}x"
            ),
        })
    pd.DataFrame(summary_rows).to_csv(OUTPUT_BASE / "yearly_summary.csv", index=False)

    print("\n" + "=" * 60)
    print("  SNX BACKTEST COMPLETE")
    print("=" * 60)
    for pr in period_results:
        print(f"  {pr.period_label:8s}  Spot: {pr.spot_best.get('total_return', 0):7.2%}  "
              f"Futures: {pr.futures_best.get('total_return', 0):7.2%}  "
              f"B&H: {pr.buy_hold_return:7.2%}")
    print(f"\n  Report:  {report_path}")
    print(f"  Output:  {OUTPUT_BASE}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
