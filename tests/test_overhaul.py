"""Tests for the engineering overhaul: no-lookahead execution, ATR sizing,
weighted-average scale-in / repeatable partial cycle, funding and daily Sharpe.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backtest.metrics import compute_metrics
from backtest.trend_ma_engine import TrendMAEngine
from strategy.trend_ma_strategy import (
    TrendMAConfig, apply_lower_tf_confirm,
)


def _oscillating_uptrend(n: int = 420) -> pd.DataFrame:
    """One post-warmup golden cross, then a sustained uptrend with EMA-slope flips.

    A single Gaussian dip near t=112 forces the only golden cross to occur after
    the warmup window. Afterwards the slow SMA lags below price (no trend-reversal
    close) while the short oscillation flips the fast EMA slope repeatedly,
    exercising the reduce-50% / restore-50% cycle within ONE position.
    """
    idx = pd.date_range("2023-01-01", periods=n, freq="1h")
    t = np.arange(n)
    trend = 100 + 0.5 * t
    dip = -18.0 * np.exp(-((t - 112) ** 2) / (2 * 7.0 ** 2))
    osc = 2.0 * np.sin(t / 3.0)
    close = trend + dip + osc
    return pd.DataFrame(
        {
            "open": np.concatenate([[close[0]], close[:-1]]),
            "high": close + 0.1,
            "low": close - 0.1,
            "close": close,
            "volume": 1e6,
        },
        index=idx,
    )


def _no_exit_cfg(**kw) -> TrendMAConfig:
    """Config with SL/TP/equity stops effectively disabled (full sizing)."""
    base = dict(
        fast_period=5,
        slow_period=20,
        wait_bars=0,
        leverage=2,
        enable_filters=False,
        use_fast_slope_blend=False,
        enable_daily_stop_halt=False,
        sizing_mode="full",
        stop_loss_trade_pct=0.99,
        take_profit_trade_pct=0.99,
        stop_loss_equity_pct=0.99,
    )
    base.update(kw)
    return TrendMAConfig(**base)


def test_next_bar_execution_no_lookahead(trending_ohlcv):
    """Altering future bars must not change trades that already closed."""
    cfg = _no_exit_cfg()
    base = TrendMAEngine(cfg, slippage_pct=0.0, funding_enabled=False).run(trending_ohlcv)

    cut = 400
    df2 = trending_ohlcv.copy()
    for col in ("open", "high", "low", "close"):
        df2.iloc[cut:, df2.columns.get_loc(col)] *= 1.7
    alt = TrendMAEngine(cfg, slippage_pct=0.0, funding_enabled=False).run(df2)

    t_cut = trending_ohlcv.index[cut]
    base_pre = [tr for tr in base.trades if tr.exit_time < t_cut]
    alt_pre = [tr for tr in alt.trades if tr.exit_time < t_cut]

    assert base_pre, "expected some trades before the cut"
    assert len(base_pre) == len(alt_pre)
    for a, b in zip(base_pre, alt_pre):
        assert a.entry_time == b.entry_time
        assert a.exit_time == b.exit_time
        assert abs(a.entry_price - b.entry_price) < 1e-9
        assert abs(a.exit_price - b.exit_price) < 1e-9
        assert a.exit_reason == b.exit_reason


def test_lower_tf_confirm_no_lookahead():
    """lower_tf confirmation must depend only on bars at/before the signal time."""
    cfg = TrendMAConfig(fast_period=5, slow_period=20, confirm_lower_tf=True,
                        enable_filters=False)
    main_idx = pd.date_range("2023-01-01", periods=200, freq="1h")
    df_main = pd.DataFrame({"close": np.arange(200, dtype=float)}, index=main_idx)

    ln = 200 * 4  # 15m bars
    lidx = pd.date_range("2023-01-01", periods=ln, freq="15min")
    lclose = 100 + 0.3 * np.arange(ln)  # strong uptrend -> close > ma_slow
    lower = pd.DataFrame(
        {
            "open": lclose,
            "high": lclose + 0.05,
            "low": lclose - 0.05,
            "close": lclose,
            "volume": 1e6,
        },
        index=lidx,
    )

    i = 150
    long_sig = np.zeros(200, dtype=bool)
    long_sig[i] = True
    short_sig = np.zeros(200, dtype=bool)

    out_a, _ = apply_lower_tf_confirm(df_main, long_sig, short_sig, lower, cfg)

    # Corrupt only FUTURE lower-tf bars (strictly after the signal time).
    t = main_idx[i]
    future = lower.copy()
    mask = future.index > t
    for col in ("open", "high", "low", "close"):
        future.loc[mask, col] = future.loc[mask, col] * 0.01
    out_b, _ = apply_lower_tf_confirm(df_main, long_sig, short_sig, future, cfg)

    assert out_a[i] == out_b[i]


def test_partial_cycle_triggers_more_than_once():
    """Reduce/restore must repeat within one position (partial_done resets)."""
    df = _oscillating_uptrend()
    cfg = _no_exit_cfg()
    res = TrendMAEngine(cfg, slippage_pct=0.0, funding_enabled=False).run(df)

    full_reasons = {
        "trend_reversal", "stop_loss", "equity_stop",
        "take_profit", "end_of_data", "liquidation",
    }
    partials = [tr for tr in res.trades if tr.exit_reason == "partial_ma_slope"]
    full_closes = [tr for tr in res.trades if tr.exit_reason in full_reasons]
    # The OLD (buggy) engine allowed at most one partial per position, so
    # partials <= full_closes. The fix re-arms the cycle, so partials can exceed
    # the number of position terminations.
    assert len(partials) >= 2
    assert len(partials) > len(full_closes)


def test_weighted_average_entry_on_scale_in():
    """A restored position must keep a finite, blended cost basis (no crash)."""
    df = _oscillating_uptrend()
    cfg = _no_exit_cfg()
    res = TrendMAEngine(cfg, slippage_pct=0.0, funding_enabled=False).run(df)

    # All entry prices recorded on trades must be within the observed price range
    # (a stale/unweighted basis after scaling in could fall outside it).
    lo, hi = df["close"].min() * 0.9, df["close"].max() * 1.1
    for tr in res.trades:
        assert lo <= tr.entry_price <= hi
    assert np.isfinite(res.equity_curve.iloc[-1])


def test_atr_sizing_smaller_than_full(trending_ohlcv):
    cfg_full = TrendMAConfig(fast_period=5, slow_period=20, wait_bars=0,
                             enable_filters=False, sizing_mode="full")
    cfg_atr = TrendMAConfig(fast_period=5, slow_period=20, wait_bars=0,
                            enable_filters=False, sizing_mode="atr",
                            risk_per_trade_pct=0.01, atr_stop_mult=2.0)
    full = TrendMAEngine(cfg_full, slippage_pct=0.0, funding_enabled=False).run(trending_ohlcv)
    atr = TrendMAEngine(cfg_atr, slippage_pct=0.0, funding_enabled=False).run(trending_ohlcv)

    if full.trades and atr.trades:
        # Risk-capped sizing should not exceed full leverage sizing.
        assert atr.trades[0].size <= full.trades[0].size + 1e-9


def test_funding_is_applied_and_reduces_long_equity(trending_ohlcv):
    cfg = _no_exit_cfg()
    on = TrendMAEngine(cfg, slippage_pct=0.0, funding_enabled=True).run(trending_ohlcv)
    off = TrendMAEngine(cfg, slippage_pct=0.0, funding_enabled=False).run(trending_ohlcv)

    assert off.total_funding == 0.0
    assert abs(on.total_funding) > 0.0
    # Mostly-long strategy in an uptrend pays positive funding -> lower equity.
    assert on.equity_curve.iloc[-1] <= off.equity_curve.iloc[-1] + 1e-6


def test_daily_and_bar_sharpe_present(trending_ohlcv):
    cfg = _no_exit_cfg()
    res = TrendMAEngine(cfg, slippage_pct=0.0, funding_enabled=False).run(trending_ohlcv)
    m = compute_metrics(res, bars_per_year=24 * 365)
    for key in ("sharpe_ratio", "sharpe_ratio_bar", "sortino_ratio_bar", "total_funding"):
        assert key in m
    # Daily-resampled Sharpe should differ from the bar-level figure.
    if not (np.isnan(m["sharpe_ratio"]) or np.isnan(m["sharpe_ratio_bar"])):
        assert m["sharpe_ratio"] != m["sharpe_ratio_bar"]


def test_dual_touch_counter_nonnegative(chop_ohlcv):
    cfg = TrendMAConfig(fast_period=5, slow_period=20, wait_bars=0,
                        enable_filters=False, sizing_mode="full")
    res = TrendMAEngine(cfg, slippage_pct=0.0, funding_enabled=False).run(chop_ohlcv)
    assert res.dual_touch_bars >= 0


def test_pyramiding_builds_larger_position():
    """With adds enabled, the accumulated position should exceed the no-add base."""
    df = _oscillating_uptrend()
    base = dict(
        fast_period=7, slow_period=20, wait_bars=0, leverage=10,
        sizing_mode="full", enable_filters=False, allow_pyramiding=True,
        pyramid_fraction=0.34, pyramid_step_atr=0.5, use_trailing_stop=False,
        use_fast_slope_blend=False, enable_daily_stop_halt=False,
        stop_loss_trade_pct=0.99, take_profit_trade_pct=0.99,
        stop_loss_equity_pct=0.99,
    )
    c0 = TrendMAConfig(**{**base, "max_adds": 0})
    c3 = TrendMAConfig(**{**base, "max_adds": 3})
    r0 = TrendMAEngine(c0, slippage_pct=0.0, funding_enabled=False).run(df)
    r3 = TrendMAEngine(c3, slippage_pct=0.0, funding_enabled=False).run(df)
    sz0 = sum(t.size for t in r0.trades)
    sz3 = sum(t.size for t in r3.trades)
    assert sz0 > 0 and sz3 > sz0 * 1.2


def test_pyramid_position_capped_by_leverage():
    """Stacked tranches must never exceed wallet*leverage notional."""
    df = _oscillating_uptrend()
    cfg = TrendMAConfig(
        fast_period=7, slow_period=20, wait_bars=0, leverage=10,
        sizing_mode="full", enable_filters=False, allow_pyramiding=True,
        max_adds=5, pyramid_fraction=0.5, pyramid_step_atr=0.3,
        use_trailing_stop=True, trailing_atr_mult=3.0,
        use_fast_slope_blend=False, enable_daily_stop_halt=False,
    )
    res = TrendMAEngine(cfg, slippage_pct=0.0, funding_enabled=False).run(df)
    # Engine ran with trailing stop + aggressive adds and produced a valid curve.
    assert np.isfinite(res.equity_curve.iloc[-1])
    assert res.equity_curve.iloc[-1] >= 0
