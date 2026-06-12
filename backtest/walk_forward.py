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
