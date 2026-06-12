"""Grid search parameter optimizer."""

from __future__ import annotations

from typing import Literal

import pandas as pd

from config import (
    GRID_SHORT_MA, GRID_LONG_MA, RISK_SCHEMES,
    PRESET_MA_COMBOS, LEVERAGE_LEVELS,
    FILTER_VOLUME, FILTER_TREND, FILTER_ADX,
)
from backtest.engine import BacktestEngine
from backtest.metrics import compute_metrics


class GridOptimizer:
    """Run grid search over MA parameters and configurations."""

    def __init__(self, engine: BacktestEngine | None = None):
        self.engine = engine or BacktestEngine()

    def run_grid_search(
        self,
        df: pd.DataFrame,
        mode: Literal["spot", "futures"] = "spot",
        leverage: int = 1,
        risk_scheme_name: str = "A",
        filters: list[str] | None = None,
    ) -> pd.DataFrame:
        """Grid search over short/long MA combinations."""
        filters = filters or []
        risk = RISK_SCHEMES[risk_scheme_name]
        results = []

        combos = [
            (s, l) for s in GRID_SHORT_MA for l in GRID_LONG_MA if s < l
        ]

        for short_ma, long_ma in combos:
            try:
                result = self.engine.run(
                    df, short_ma, long_ma, "EMA", mode, leverage,
                    risk, filters, risk_scheme_name,
                )
                metrics = compute_metrics(result)
                results.append({
                    "short_ma": short_ma,
                    "long_ma": long_ma,
                    "ma_type": "EMA",
                    "mode": mode,
                    "leverage": leverage,
                    "risk_scheme": risk_scheme_name,
                    "filters": ",".join(filters) if filters else "none",
                    **metrics,
                })
            except Exception:
                continue

        return pd.DataFrame(results)

    def run_full_comparison(
        self,
        df: pd.DataFrame,
        progress: bool = True,
    ) -> pd.DataFrame:
        """Run all preset combos, risk schemes, filters, modes."""
        all_results = []
        filter_combos = [
            [],
            [FILTER_VOLUME],
            [FILTER_TREND],
            [FILTER_ADX],
            [FILTER_VOLUME, FILTER_TREND],
            [FILTER_VOLUME, FILTER_ADX],
            [FILTER_TREND, FILTER_ADX],
            [FILTER_VOLUME, FILTER_TREND, FILTER_ADX],
        ]

        tasks = []
        for combo in PRESET_MA_COMBOS:
            for risk_name in RISK_SCHEMES:
                for filt in filter_combos:
                    tasks.append(("spot", combo, 1, risk_name, filt))
        for combo in PRESET_MA_COMBOS:
            for lev in LEVERAGE_LEVELS:
                for risk_name in RISK_SCHEMES:
                    for filt in filter_combos:
                        tasks.append(("futures", combo, lev, risk_name, filt))

        total = len(tasks)
        for i, (mode, combo, lev, risk_name, filt) in enumerate(tasks):
            if progress and i % 100 == 0:
                print(f"  Progress: {i}/{total} ({100*i/total:.1f}%)", flush=True)

            short_ma, long_ma, ma_type = combo
            try:
                result = self.engine.run(
                    df, short_ma, long_ma, ma_type, mode, lev,
                    RISK_SCHEMES[risk_name], filt, risk_name,
                )
                metrics = compute_metrics(result)
                all_results.append({
                    "mode": mode, "short_ma": short_ma, "long_ma": long_ma,
                    "ma_type": ma_type, "leverage": lev,
                    "risk_scheme": risk_name,
                    "filters": ",".join(filt) if filt else "none",
                    **metrics,
                })
            except Exception:
                continue

        return pd.DataFrame(all_results)

    @staticmethod
    def find_best(df: pd.DataFrame, metric: str = "total_return") -> pd.Series:
        if df.empty:
            return pd.Series(dtype=float)
        valid = df[df[metric].notna()]
        if valid.empty:
            return pd.Series(dtype=float)
        return valid.loc[valid[metric].idxmax()]

    @staticmethod
    def find_best_sharpe(df: pd.DataFrame) -> pd.Series:
        return GridOptimizer.find_best(df, "sharpe_ratio")

    @staticmethod
    def find_lowest_drawdown(df: pd.DataFrame) -> pd.Series:
        if df.empty:
            return pd.Series(dtype=float)
        valid = df[df["max_drawdown"].notna()]
        if valid.empty:
            return pd.Series(dtype=float)
        return valid.loc[valid["max_drawdown"].idxmin()]
