"""Trend MA strategy backtest runner with grid search."""

from __future__ import annotations

from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from config import (
    TREND_MA_SYMBOLS, TREND_MA_INTERVALS, TREND_MA_LOWER_TF,
    TREND_MA_BARS_PER_YEAR, TREND_MA_FAST_PERIODS, TREND_MA_SLOW_PERIODS,
    TREND_MA_WAIT_BARS, TREND_MA_LEVERAGES, OUTPUT_DIR,
    MIN_TRADES_GRID, MIN_TRADES_PICK, PARAM_STABILITY_MIN, FUNDING_ENABLED,
)
from data.binance_loader import BinanceDataLoader
from backtest.trend_ma_engine import TrendMAEngine
from backtest.engine import BacktestResult
from backtest.metrics import compute_metrics
from strategy.trend_ma_strategy import TrendMAConfig
from backtest.trend_ma_types import RunResult


def load_data(symbol: str, interval: str, start: str) -> pd.DataFrame:
    return BinanceDataLoader(symbol=symbol, interval=interval).download(
        start_date=start, market="futures", force=False
    )


def load_funding(symbol: str, interval: str, start: str) -> pd.Series | None:
    """Load real funding-rate history; None lets the engine use a constant."""
    if not FUNDING_ENABLED:
        return None
    try:
        s = BinanceDataLoader(symbol=symbol, interval=interval).download_funding(
            start_date=start, force=False
        )
        return s if len(s) > 0 else None
    except Exception:
        return None


def grid_search(
    df: pd.DataFrame, interval: str, lower_df: pd.DataFrame | None = None,
    slippage_pct: float | None = None, funding: pd.Series | None = None,
) -> pd.DataFrame:
    rows = []
    bpy = TREND_MA_BARS_PER_YEAR[interval]
    combos = [
        (f, s, w, lev, False)
        for f, s, w, lev in product(
            TREND_MA_FAST_PERIODS, TREND_MA_SLOW_PERIODS,
            TREND_MA_WAIT_BARS, TREND_MA_LEVERAGES,
        )
        if f < s
    ]
    for f, s, lev in product(TREND_MA_FAST_PERIODS, TREND_MA_SLOW_PERIODS, TREND_MA_LEVERAGES):
        if f < s and lower_df is not None:
            combos.append((f, s, 0, lev, True))

    for i, (fast, slow, wait, lev, lower_confirm) in enumerate(combos):
        if i % 50 == 0:
            print(f"      grid {i}/{len(combos)}...", flush=True)
        cfg = TrendMAConfig(
            fast_period=fast, slow_period=slow,
            wait_bars=wait, leverage=lev,
            confirm_lower_tf=lower_confirm,
        )
        try:
            res = TrendMAEngine(cfg, slippage_pct=slippage_pct).run(
                df, lower_df if lower_confirm else None, funding=funding
            )
            m = compute_metrics(res, bars_per_year=bpy)
            if m["total_trades"] < MIN_TRADES_GRID:
                continue
            rows.append({
                "fast": fast, "slow": slow, "wait": wait, "leverage": lev,
                "lower_tf_confirm": lower_confirm, **m,
            })
        except Exception:
            continue
    return pd.DataFrame(rows)


def pick_best(grid: pd.DataFrame) -> pd.Series:
    """Pick highest-Sharpe config, preferring parameter-stable neighborhoods.

    Among the top Sharpe candidates that clear the trade-count floor, prefer the
    first whose ±1 fast / ±5 slow neighborhood is profitable enough
    (``PARAM_STABILITY_MIN``); fall back to plain max Sharpe otherwise.
    """
    if grid.empty:
        return pd.Series(dtype=float)
    valid = grid[grid["sharpe_ratio"].notna() & (grid["total_trades"] >= MIN_TRADES_PICK)]
    if valid.empty:
        valid = grid[grid["sharpe_ratio"].notna()]
    if valid.empty:
        valid = grid

    candidates = valid.sort_values("sharpe_ratio", ascending=False).head(5)
    try:
        from backtest.heatmap import parameter_stability
        for _, row in candidates.iterrows():
            st = parameter_stability(grid, row)
            ratio = st.get("stability_ratio")
            if ratio is not None and not pd.isna(ratio) and ratio >= PARAM_STABILITY_MIN:
                return row
    except Exception:
        pass
    return candidates.iloc[0]


def run_best(
    symbol: str, interval: str, best: pd.Series,
    df: pd.DataFrame, lower_df: pd.DataFrame | None,
    slippage_pct: float | None = None, funding: pd.Series | None = None,
) -> RunResult:
    cfg = TrendMAConfig(
        fast_period=int(best["fast"]), slow_period=int(best["slow"]),
        wait_bars=int(best["wait"]), leverage=int(best["leverage"]),
        confirm_lower_tf=bool(best.get("lower_tf_confirm", False)),
    )
    res = TrendMAEngine(cfg, slippage_pct=slippage_pct).run(
        df, lower_df if cfg.confirm_lower_tf else None, funding=funding
    )
    m = compute_metrics(res, bars_per_year=TREND_MA_BARS_PER_YEAR[interval])
    bh = df["close"].iloc[-1] / df["close"].iloc[0] - 1
    mode = "lower_tf" if cfg.confirm_lower_tf else f"wait_{cfg.wait_bars}"
    return RunResult(symbol, interval, cfg, res, m, bh, mode)


def run_full_backtest(output_dir: Path | None = None) -> list[RunResult]:
    """Run grid search + report for all configured symbols/intervals."""
    out = output_dir or OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    all_grids: dict[str, pd.DataFrame] = {}
    best_runs: list[RunResult] = []

    for symbol, start in TREND_MA_SYMBOLS.items():
        print(f"\n=== {symbol} ===", flush=True)
        for interval in TREND_MA_INTERVALS:
            print(f"  [{interval}] loading...", flush=True)
            df = load_data(symbol, interval, start)

            lower_df = None
            lower_interval = TREND_MA_LOWER_TF.get(interval)
            if lower_interval:
                try:
                    lower_df = load_data(symbol, lower_interval, start)
                except Exception:
                    pass

            funding = load_funding(symbol, interval, start)

            print(f"  [{interval}] grid search ({len(df)} bars)...", flush=True)
            grid = grid_search(df, interval, lower_df, funding=funding)
            key = f"{symbol}_{interval}"
            all_grids[key] = grid
            grid.to_csv(out / f"grid_{symbol}_{interval}.csv", index=False)

            if grid.empty:
                print(f"  [{interval}] no valid results")
                continue

            best = pick_best(grid)
            run = run_best(symbol, interval, best, df, lower_df, funding=funding)
            best_runs.append(run)
            m = run.metrics
            print(
                f"  [{interval}] BEST: EMA{int(best['fast'])}/SMA{int(best['slow'])} "
                f"{int(best['leverage'])}x wait={int(best['wait'])} "
                f"ret={m['total_return']:.2%} sharpe={m['sharpe_ratio']:.2f} "
                f"trades={m['total_trades']}"
            )

    if best_runs:
        from report.trend_ma_report import generate_report, plot_summary
        plot_summary(best_runs, out / "summary.png")
        generate_report(all_grids, best_runs, out / "report.md")
        pd.DataFrame([{
            "symbol": r.symbol, "interval": r.interval,
            "fast": r.cfg.fast_period, "slow": r.cfg.slow_period,
            "leverage": r.cfg.leverage, "confirm": r.confirm_mode,
            "return": r.metrics["total_return"], "buy_hold": r.buy_hold,
            "sharpe": r.metrics["sharpe_ratio"],
            "max_dd": r.metrics["max_drawdown"],
            "trades": r.metrics["total_trades"],
        } for r in best_runs]).to_csv(out / "summary.csv", index=False)

    return best_runs
