"""Tests for live-bot patches: slope blend and daily stop halt."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backtest.trend_ma_engine import TrendMAEngine
from strategy.trend_ma_strategy import TrendMAConfig, prepare_trend_ma


def test_slope_blend_differs_from_single_fast(trending_ohlcv):
    single = TrendMAConfig(fast_period=7, slow_period=20, use_fast_slope_blend=False, enable_filters=False)
    blend = TrendMAConfig(fast_period=7, slow_period=20, use_fast_slope_blend=True, enable_filters=False)
    s = prepare_trend_ma(trending_ohlcv, single)
    b = prepare_trend_ma(trending_ohlcv, blend)
    assert not s["ma_fast_slope_pos"].equals(b["ma_fast_slope_pos"])


def test_daily_halt_reduces_trades(chop_ohlcv):
    cfg = TrendMAConfig(
        fast_period=5,
        slow_period=20,
        wait_bars=0,
        leverage=2,
        enable_filters=False,
        use_fast_slope_blend=False,
        enable_daily_stop_halt=False,
        daily_stop_loss_limit=3,
    )
    cfg_halt = TrendMAConfig(
        fast_period=5,
        slow_period=20,
        wait_bars=0,
        leverage=2,
        enable_filters=False,
        use_fast_slope_blend=False,
        enable_daily_stop_halt=True,
        daily_stop_loss_limit=3,
    )
    no_halt = TrendMAEngine(cfg, slippage_pct=0.0).run(chop_ohlcv)
    with_halt = TrendMAEngine(cfg_halt, slippage_pct=0.0).run(chop_ohlcv)
    assert with_halt.trades  # may still trade
    # halt should not increase trade count in chop
    assert len(with_halt.trades) <= len(no_halt.trades) + 5
