#!/usr/bin/env python3
"""Legacy: BEATUSDT 15m 双均线全量回测。Run: python3 scripts/run_beat_15m.py"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

warnings.filterwarnings("ignore")

from config import SYMBOL, INTERVAL, START_DATE, OUTPUT_DIR, RISK_SCHEMES, LEVERAGE_LEVELS, INITIAL_CAPITAL
from data.binance_loader import BinanceDataLoader
from backtest.engine import BacktestEngine
from backtest.metrics import compute_metrics, statistical_significance
from backtest.optimizer import GridOptimizer
from backtest.walk_forward import WalkForwardAnalyzer
from report.charts import ChartGenerator
from report.report_generator import ReportGenerator
from backtest.vectorbt_runner import run_vectorbt_validation


def main():
    print("=" * 60)
    print("  [Legacy] BEATUSDT 15m Dual MA Backtest")
    print("=" * 60)

    out = OUTPUT_DIR / "archive" / "beat_15m"
    out.mkdir(parents=True, exist_ok=True)

    loader = BinanceDataLoader(symbol=SYMBOL, interval=INTERVAL)
    df_spot = loader.download(start_date=START_DATE, market="spot", force=False)
    df_futures = loader.download(start_date=START_DATE, market="futures", force=False)

    engine = BacktestEngine(initial_capital=INITIAL_CAPITAL)
    optimizer = GridOptimizer(engine)
    comparison_df = optimizer.run_full_comparison(df_spot)
    comparison_df.to_csv(out / "comparison_results.csv", index=False)

    spot_grid = optimizer.run_grid_search(df_spot, mode="spot")
    futures_parts = [optimizer.run_grid_search(df_futures, mode="futures", leverage=lev) for lev in LEVERAGE_LEVELS]
    futures_grid = pd.concat(futures_parts, ignore_index=True)

    spot_df = comparison_df[comparison_df["mode"] == "spot"]
    futures_df = comparison_df[comparison_df["mode"] == "futures"]
    spot_best = GridOptimizer.find_best(spot_df, "total_return")
    futures_best = GridOptimizer.find_best(futures_df, "total_return")

    def _run_best(df, best, mode):
        filt = best["filters"].split(",") if best.get("filters", "none") != "none" else []
        return engine.run(
            df, int(best["short_ma"]), int(best["long_ma"]),
            best.get("ma_type", "EMA"), mode, int(best.get("leverage", 1)),
            RISK_SCHEMES[best.get("risk_scheme", "A")], filt, best.get("risk_scheme", "A"),
        )

    spot_result = _run_best(df_spot, spot_best, "spot")
    futures_result = _run_best(df_futures, futures_best, "futures")

    wf = WalkForwardAnalyzer(engine)
    stat_test = statistical_significance(
        spot_result.equity_curve.pct_change().dropna(),
        df_spot["close"].pct_change().dropna(),
    )

    chart_gen = ChartGenerator(out)
    chart_paths = chart_gen.generate_all(spot_result, "spot_best")
    ReportGenerator(out).generate(
        comparison_df, spot_best, futures_best, spot_grid, futures_grid,
        wf.run(df_spot), wf.run(df_futures, leverage=1),
        stat_test, chart_paths, spot_result, futures_result, SYMBOL, START_DATE,
    )
    print(f"Done: {out}/")


if __name__ == "__main__":
    main()
