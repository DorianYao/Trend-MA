"""Tests for slippage impact in Trend MA engine."""

from __future__ import annotations

from backtest.metrics import compute_metrics
from backtest.trend_ma_engine import TrendMAEngine
from strategy.trend_ma_strategy import TrendMAConfig


def test_slippage_reduces_returns(trending_ohlcv):
    cfg = TrendMAConfig(
        fast_period=5,
        slow_period=20,
        wait_bars=0,
        leverage=2,
        enable_filters=False,
    )
    no_slip = TrendMAEngine(cfg, slippage_pct=0.0).run(trending_ohlcv)
    with_slip = TrendMAEngine(cfg, slippage_pct=0.0005).run(trending_ohlcv)

    m0 = compute_metrics(no_slip, bars_per_year=24 * 365)
    m1 = compute_metrics(with_slip, bars_per_year=24 * 365)

    if m0["total_trades"] > 0 and m1["total_trades"] > 0:
        assert m1["total_return"] <= m0["total_return"]


def test_engine_runs_on_chop_data(chop_ohlcv):
    cfg = TrendMAConfig(
        fast_period=7,
        slow_period=25,
        wait_bars=1,
        leverage=2,
        enable_filters=True,
    )
    result = TrendMAEngine(cfg, slippage_pct=0.0004).run(chop_ohlcv)
    metrics = compute_metrics(result, bars_per_year=24 * 365)
    assert "max_stagnation_days" in metrics
    assert metrics["total_trades"] >= 0
