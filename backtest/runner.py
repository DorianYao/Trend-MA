"""Reusable backtest pipeline for a single symbol and date range."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from config import RISK_SCHEMES, LEVERAGE_LEVELS, INITIAL_CAPITAL, INTERVAL
from data.binance_loader import BinanceDataLoader
from backtest.engine import BacktestEngine, BacktestResult
from backtest.metrics import compute_metrics, statistical_significance
from backtest.optimizer import GridOptimizer
from backtest.walk_forward import WalkForwardAnalyzer
from report.charts import ChartGenerator
from backtest.vectorbt_runner import run_vectorbt_validation


@dataclass
class PeriodResult:
    period_label: str
    start_date: str
    end_date: str
    comparison_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    spot_grid: pd.DataFrame = field(default_factory=pd.DataFrame)
    futures_grid: pd.DataFrame = field(default_factory=pd.DataFrame)
    spot_best: pd.Series = field(default_factory=pd.Series)
    futures_best: pd.Series = field(default_factory=pd.Series)
    spot_result: BacktestResult | None = None
    futures_result: BacktestResult | None = None
    wf_spot: dict = field(default_factory=dict)
    wf_futures: dict = field(default_factory=dict)
    stat_test: dict = field(default_factory=dict)
    vbt_result: dict = field(default_factory=dict)
    buy_hold_return: float = 0.0
    chart_paths: dict = field(default_factory=dict)
    spot_bars: int = 0
    futures_bars: int = 0


def slice_period(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Slice OHLCV dataframe to [start, end] inclusive."""
    return df.loc[start:end].copy()


def run_period_backtest(
    df_spot_full: pd.DataFrame,
    df_futures_full: pd.DataFrame,
    period_label: str,
    start_date: str,
    end_date: str,
    output_dir: Path,
    generate_charts: bool = True,
    run_walk_forward: bool = True,
) -> PeriodResult:
    """Run full backtest suite on a date slice."""
    output_dir.mkdir(parents=True, exist_ok=True)

    df_spot = slice_period(df_spot_full, start_date, end_date)
    df_futures = slice_period(df_futures_full, start_date, end_date)

    if len(df_spot) < 500:
        raise ValueError(
            f"Insufficient data for {period_label}: only {len(df_spot)} bars"
        )

    bh_ret = df_spot["close"].iloc[-1] / df_spot["close"].iloc[0] - 1

    engine = BacktestEngine(initial_capital=INITIAL_CAPITAL)
    optimizer = GridOptimizer(engine)

    print(f"\n  [{period_label}] Running comparison ({len(df_spot)} bars)...", flush=True)
    comparison_df = optimizer.run_full_comparison(df_spot)
    comparison_df.to_csv(output_dir / "comparison_results.csv", index=False)

    spot_grid = optimizer.run_grid_search(df_spot, mode="spot")
    spot_grid.to_csv(output_dir / "spot_grid_search.csv", index=False)

    futures_parts = []
    for lev in LEVERAGE_LEVELS:
        fg = optimizer.run_grid_search(df_futures, mode="futures", leverage=lev)
        futures_parts.append(fg)
    futures_grid = pd.concat(futures_parts, ignore_index=True)
    futures_grid.to_csv(output_dir / "futures_grid_search.csv", index=False)

    spot_df = comparison_df[comparison_df["mode"] == "spot"]
    futures_df = comparison_df[comparison_df["mode"] == "futures"]
    spot_best = GridOptimizer.find_best(spot_df, "total_return")
    futures_best = GridOptimizer.find_best(futures_df, "total_return")

    if spot_best.empty:
        spot_best = pd.Series({
            "short_ma": 5, "long_ma": 20, "ma_type": "EMA",
            "risk_scheme": "A", "filters": "none",
        })
    if futures_best.empty:
        futures_best = pd.Series({
            "short_ma": 5, "long_ma": 20, "ma_type": "EMA",
            "risk_scheme": "A", "filters": "none", "leverage": 1,
        })

    spot_filters = (
        spot_best["filters"].split(",")
        if spot_best.get("filters", "none") != "none" else []
    )
    spot_result = engine.run(
        df_spot,
        int(spot_best["short_ma"]), int(spot_best["long_ma"]),
        spot_best.get("ma_type", "EMA"), "spot", 1,
        RISK_SCHEMES[spot_best.get("risk_scheme", "A")],
        spot_filters, spot_best.get("risk_scheme", "A"),
    )
    spot_result.metrics = compute_metrics(spot_result)

    fut_filters = (
        futures_best["filters"].split(",")
        if futures_best.get("filters", "none") != "none" else []
    )
    futures_result = engine.run(
        df_futures,
        int(futures_best["short_ma"]), int(futures_best["long_ma"]),
        futures_best.get("ma_type", "EMA"), "futures",
        int(futures_best.get("leverage", 1)),
        RISK_SCHEMES[futures_best.get("risk_scheme", "A")],
        fut_filters, futures_best.get("risk_scheme", "A"),
    )
    futures_result.metrics = compute_metrics(futures_result)

    wf_spot, wf_futures = {}, {}
    if run_walk_forward:
        wf = WalkForwardAnalyzer(engine)
        wf_spot = wf.run(df_spot, mode="spot")
        wf_futures = wf.run(df_futures, mode="futures", leverage=1)

    bh_returns = df_spot["close"].pct_change().dropna()
    strat_returns = spot_result.equity_curve.pct_change().dropna()
    stat_test = statistical_significance(strat_returns, bh_returns)
    vbt_result = run_vectorbt_validation(df_spot, 5, 20, "EMA")

    chart_paths = {}
    if generate_charts:
        chart_gen = ChartGenerator(output_dir)
        chart_paths.update(chart_gen.generate_all(spot_result, "spot_best"))
        chart_paths.update({
            k.replace("spot_best", "futures_best"): v
            for k, v in chart_gen.generate_all(futures_result, "futures_best").items()
        })
        if not comparison_df.empty:
            chart_paths["comparison_return"] = chart_gen.plot_comparison_bar(
                comparison_df, "total_return", "comparison_return"
            )
            chart_paths["comparison_sharpe"] = chart_gen.plot_comparison_bar(
                comparison_df, "sharpe_ratio", "comparison_sharpe"
            )

    return PeriodResult(
        period_label=period_label,
        start_date=start_date,
        end_date=end_date,
        comparison_df=comparison_df,
        spot_grid=spot_grid,
        futures_grid=futures_grid,
        spot_best=spot_best,
        futures_best=futures_best,
        spot_result=spot_result,
        futures_result=futures_result,
        wf_spot=wf_spot,
        wf_futures=wf_futures,
        stat_test=stat_test,
        vbt_result=vbt_result,
        buy_hold_return=bh_ret,
        chart_paths=chart_paths,
        spot_bars=len(df_spot),
        futures_bars=len(df_futures),
    )
