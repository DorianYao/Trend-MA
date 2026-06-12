"""Shared types for Trend MA backtest."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from backtest.engine import BacktestResult
from strategy.trend_ma_strategy import TrendMAConfig


@dataclass
class RunResult:
    symbol: str
    interval: str
    cfg: TrendMAConfig
    result: BacktestResult
    metrics: dict
    buy_hold: float
    confirm_mode: str


@dataclass
class PoolRunResult:
    group: str
    group_label: str
    run: RunResult
    stability: dict
    grid: "pd.DataFrame"
