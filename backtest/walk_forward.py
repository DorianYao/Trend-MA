"""Walk-Forward Analysis for out-of-sample validation."""

from __future__ import annotations

import pandas as pd
import numpy as np

from config import WF_TRAIN_BARS, WF_TEST_BARS, WF_STEP_BARS, RISK_SCHEMES, GRID_SHORT_MA, GRID_LONG_MA
from backtest.engine import BacktestEngine
from backtest.metrics import compute_metrics, overfitting_risk


class WalkForwardAnalyzer:
    """Rolling window walk-forward analysis."""

    def __init__(
        self,
        engine: BacktestEngine | None = None,
        train_bars: int = WF_TRAIN_BARS,
        test_bars: int = WF_TEST_BARS,
        step_bars: int = WF_STEP_BARS,
    ):
        self.engine = engine or BacktestEngine()
        self.train_bars = train_bars
        self.test_bars = test_bars
        self.step_bars = step_bars

    def run(
        self,
        df: pd.DataFrame,
        mode: str = "spot",
        leverage: int = 1,
        risk_scheme_name: str = "A",
        ma_type: str = "EMA",
    ) -> dict:
        """Execute walk-forward analysis with grid search on each train window."""
        risk = RISK_SCHEMES[risk_scheme_name]
        oos_results = []
        is_sharpes = []
        oos_sharpes = []
        window_params = []

        n = len(df)
        start = 0
        window_idx = 0

        while start + self.train_bars + self.test_bars <= n:
            train_end = start + self.train_bars
            test_end = train_end + self.test_bars

            train_df = df.iloc[start:train_end]
            test_df = df.iloc[train_end:test_end]

            # Optimize on train window
            best_sharpe = -np.inf
            best_params = (5, 20)
            best_is_sharpe = np.nan

            combos = [
                (s, l) for s in GRID_SHORT_MA for l in GRID_LONG_MA if s < l
            ]
            for short_ma, long_ma in combos:
                try:
                    train_result = self.engine.run(
                        train_df, short_ma, long_ma, ma_type, mode, leverage,
                        risk, [], risk_scheme_name,
                    )
                    m = compute_metrics(train_result)
                    if m["sharpe_ratio"] > best_sharpe:
                        best_sharpe = m["sharpe_ratio"]
                        best_params = (short_ma, long_ma)
                        best_is_sharpe = m["sharpe_ratio"]
                except Exception:
                    continue

            # Test on OOS window with best params
            short_ma, long_ma = best_params
            try:
                test_result = self.engine.run(
                    test_df, short_ma, long_ma, ma_type, mode, leverage,
                    risk, [], risk_scheme_name,
                )
                oos_metrics = compute_metrics(test_result)
                oos_results.append(oos_metrics)
                is_sharpes.append(best_is_sharpe)
                oos_sharpes.append(oos_metrics["sharpe_ratio"])
                window_params.append({
                    "window": window_idx,
                    "train_start": train_df.index[0],
                    "test_start": test_df.index[0],
                    "test_end": test_df.index[-1],
                    "short_ma": short_ma,
                    "long_ma": long_ma,
                    **oos_metrics,
                })
            except Exception:
                pass

            start += self.step_bars
            window_idx += 1

        if not oos_results:
            return {"windows": 0, "message": "Insufficient data for walk-forward"}

        avg_oos_return = np.mean([r["total_return"] for r in oos_results])
        avg_oos_sharpe = np.nanmean(oos_sharpes)
        avg_is_sharpe = np.nanmean(is_sharpes)

        overfit = overfitting_risk(avg_is_sharpe, avg_oos_sharpe)

        return {
            "windows": len(oos_results),
            "avg_oos_return": avg_oos_return,
            "avg_oos_sharpe": avg_oos_sharpe,
            "avg_is_sharpe": avg_is_sharpe,
            "overfitting": overfit,
            "window_details": pd.DataFrame(window_params),
            "oos_positive_windows": sum(
                1 for r in oos_results if r["total_return"] > 0
            ),
        }


def trend_ma_walk_forward(
    df: pd.DataFrame,
    interval: str,
    lower_df: pd.DataFrame | None = None,
    *,
    train_bars: int,
    test_bars: int,
    step_bars: int,
    slippage_pct: float | None = None,
    funding: pd.Series | None = None,
) -> dict:
    """Rolling walk-forward for the Trend MA strategy.

    On each train window we run the full Trend MA grid search and pick the best
    (stability-aware) config, then evaluate it untouched on the subsequent OOS
    test window. Reports in-sample vs out-of-sample Sharpe and overfitting risk.
    """
    from config import TREND_MA_BARS_PER_YEAR
    from backtest.trend_ma_runner import grid_search, pick_best
    from backtest.trend_ma_engine import TrendMAEngine
    from strategy.trend_ma_strategy import TrendMAConfig

    bpy = TREND_MA_BARS_PER_YEAR[interval]

    def _slice_lower(window: pd.DataFrame) -> pd.DataFrame | None:
        if lower_df is None or len(window) == 0:
            return None
        return lower_df[
            (lower_df.index >= window.index[0]) & (lower_df.index <= window.index[-1])
        ]

    windows: list[dict] = []
    is_sharpes: list[float] = []
    oos_sharpes: list[float] = []

    n = len(df)
    start = 0
    widx = 0
    while start + train_bars + test_bars <= n:
        train_df = df.iloc[start:start + train_bars]
        test_df = df.iloc[start + train_bars:start + train_bars + test_bars]

        grid = grid_search(
            train_df, interval, _slice_lower(train_df),
            slippage_pct=slippage_pct, funding=funding,
        )
        if grid.empty:
            start += step_bars
            widx += 1
            continue

        best = pick_best(grid)
        cfg = TrendMAConfig(
            fast_period=int(best["fast"]), slow_period=int(best["slow"]),
            wait_bars=int(best["wait"]), leverage=int(best["leverage"]),
            confirm_lower_tf=bool(best.get("lower_tf_confirm", False)),
        )
        ldf_test = _slice_lower(test_df) if cfg.confirm_lower_tf else None
        res = TrendMAEngine(cfg, slippage_pct=slippage_pct).run(
            test_df, ldf_test, funding=funding
        )
        oos = compute_metrics(res, bars_per_year=bpy)

        is_sharpes.append(float(best["sharpe_ratio"]))
        oos_sharpes.append(oos["sharpe_ratio"])
        windows.append({
            "window": widx,
            "train_start": train_df.index[0],
            "test_start": test_df.index[0],
            "test_end": test_df.index[-1],
            "fast": cfg.fast_period,
            "slow": cfg.slow_period,
            "wait": cfg.wait_bars,
            "leverage": cfg.leverage,
            "lower_tf_confirm": cfg.confirm_lower_tf,
            "is_sharpe": float(best["sharpe_ratio"]),
            **oos,
        })
        start += step_bars
        widx += 1

    if not windows:
        return {"windows": 0, "message": "Insufficient data for walk-forward"}

    avg_is = float(np.nanmean(is_sharpes))
    avg_oos = float(np.nanmean(oos_sharpes))
    return {
        "windows": len(windows),
        "avg_is_sharpe": avg_is,
        "avg_oos_sharpe": avg_oos,
        "avg_oos_return": float(np.nanmean([w["total_return"] for w in windows])),
        "oos_positive_windows": sum(1 for w in windows if w["total_return"] > 0),
        "overfitting": overfitting_risk(avg_is, avg_oos),
        "window_details": pd.DataFrame(windows),
    }
