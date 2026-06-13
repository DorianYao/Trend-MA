"""Trend-following MA strategy with Gemini-suggested filters."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import ta

from strategy.indicators import compute_ma, compute_adx, compute_atr


@dataclass
class TrendMAConfig:
    fast_period: int = 7
    slow_period: int = 25
    fast_type: str = "EMA"      # Gemini: EMA fast
    slow_type: str = "SMA"      # Gemini: MA slow
    wait_bars: int = 1          # 交叉后等待K线数 (0/1/2)
    confirm_lower_tf: bool = False  # 使用更小周期确认
    adx_period: int = 14
    adx_min: float = 25.0       # ADX低于此值暂停开仓
    bb_period: int = 20
    bb_squeeze_pct: float = 0.25  # 布林带宽度处于历史低分位
    ma_slow_flat_lookback: int = 20
    ma_slow_flat_threshold: float = 0.002  # MA慢线斜率近零阈值(占价格比例)
    enable_filters: bool = True       # ADX/布林带/MA走平震荡过滤
    # Volume confirmation (auxiliary entry filter)
    use_volume_filter: bool = False   # 仅在成交量放大时入场（过滤缩量假突破）
    volume_ma_period: int = 20        # 成交量均线周期
    volume_mult: float = 1.0          # 入场要求 volume >= volume_ma * mult
    partial_exit_ratio: float = 0.5   # 斜率反转时平仓比例
    stop_loss_trade_pct: float = 0.03   # 单笔止损% (sizing_mode="full" 时使用)
    stop_loss_equity_pct: float = 0.05    # 全仓资金止损%
    take_profit_trade_pct: float = 0.08   # 止盈% (sizing_mode="full" 时使用)
    leverage: int = 2
    # Live-bot patches (anti overfitting + micro-chop protection)
    use_fast_slope_blend: bool = True     # 斜率用 (EMA[n-1]+EMA[n]+EMA[n+1])/3
    enable_daily_stop_halt: bool = True   # 单日连续止损熔断
    daily_stop_loss_limit: int = 3        # 连续止损次数阈值
    halt_hours: float = 48.0              # 熔断暂停小时数
    # ATR risk-based sizing (sizing_mode="atr") + ATR stops
    sizing_mode: str = "atr"              # "atr" 风险定仓 | "full" 满仓×杠杆
    risk_per_trade_pct: float = 0.01      # 单笔风险占账户权益比例
    atr_stop_mult: float = 2.0            # 止损距离 = atr_stop_mult * ATR
    tp_r_multiple: float = 2.0            # 止盈 = tp_r_multiple * R (atr 模式)
    # Execution realism
    stop_slippage_pct: float = 0.0010     # 止损额外滑点（叠加普通滑点）
    # Aggressive mode: pyramiding (multi-tranche scale-in) + trailing stop
    allow_pyramiding: bool = False        # 趋势延续时分批加仓堆叠
    max_adds: int = 2                     # 初始仓之外的最大加仓次数
    pyramid_fraction: float = 0.34        # 每批 = 满额名义 × 该比例（受杠杆封顶）
    pyramid_step_atr: float = 1.0         # 顺势再走 N×ATR 才加下一批
    use_trailing_stop: bool = False       # ATR 移动止损（让利润奔跑）
    trailing_atr_mult: float = 3.0        # 移动止损距离 = N×ATR（从极值回撤）


def prepare_trend_ma(df: pd.DataFrame, cfg: TrendMAConfig) -> pd.DataFrame:
    """Compute indicators and raw signals for trend MA strategy."""
    r = df.copy()
    r["ma_fast"] = compute_ma(r["close"], cfg.fast_period, cfg.fast_type)
    r["ma_slow"] = compute_ma(r["close"], cfg.slow_period, cfg.slow_type)
    r["ma_short"] = r["ma_fast"]
    r["ma_long"] = r["ma_slow"]

    r["uptrend"] = r["close"] > r["ma_slow"]
    r["downtrend"] = r["close"] < r["ma_slow"]

    if cfg.use_fast_slope_blend and cfg.fast_period > 1:
        p = cfg.fast_period
        ema_lo = compute_ma(r["close"], p - 1, cfg.fast_type)
        ema_hi = compute_ma(r["close"], p + 1, cfg.fast_type)
        ma_fast_blend = (ema_lo + r["ma_fast"] + ema_hi) / 3.0
        slope = ma_fast_blend.diff()
    else:
        slope = r["ma_fast"].diff()
    r["ma_fast_slope_pos"] = slope > 0
    r["ma_fast_slope_neg"] = slope < 0
    r["ma_slow_slope"] = r["ma_slow"].diff() / r["close"]
    r["ma_slow_flat"] = (
        r["ma_slow_slope"].rolling(cfg.ma_slow_flat_lookback).std()
        < cfg.ma_slow_flat_threshold
    )

    r["golden_cross"] = (
        (r["ma_fast"] > r["ma_slow"])
        & (r["ma_fast"].shift(1) <= r["ma_slow"].shift(1))
    )
    r["death_cross"] = (
        (r["ma_fast"] < r["ma_slow"])
        & (r["ma_fast"].shift(1) >= r["ma_slow"].shift(1))
    )

    r["adx"] = compute_adx(r, cfg.adx_period)
    r["atr"] = compute_atr(r, 14)

    bb = ta.volatility.BollingerBands(
        close=r["close"], window=cfg.bb_period, window_dev=2
    )
    r["bb_upper"] = bb.bollinger_hband()
    r["bb_lower"] = bb.bollinger_lband()
    r["bb_mid"] = bb.bollinger_mavg()
    r["bb_width"] = (r["bb_upper"] - r["bb_lower"]) / r["bb_mid"]
    r["bb_squeeze"] = (
        r["bb_width"]
        < r["bb_width"].rolling(100, min_periods=20).quantile(cfg.bb_squeeze_pct)
    )

    if cfg.enable_filters:
        r["can_trade"] = (
            (r["adx"] >= cfg.adx_min)
            & ~r["bb_squeeze"]
            & ~r["ma_slow_flat"]
        )
    else:
        r["can_trade"] = True

    # Volume confirmation: only enter when the breakout bar trades on expanding
    # volume (volume >= volume_ma * mult). Uses only the current bar's volume,
    # which is known at its close, so the next-bar-open execution has no leak.
    r["volume_ma"] = r["volume"].rolling(cfg.volume_ma_period).mean()
    r["volume_ratio"] = r["volume"] / r["volume_ma"]
    if cfg.use_volume_filter:
        r["volume_ok"] = r["volume_ratio"] >= cfg.volume_mult
    else:
        r["volume_ok"] = True

    # Raw entry intents (before wait/confirm)
    r["raw_long_entry"] = r["golden_cross"] & r["uptrend"] & r["volume_ok"]
    r["raw_short_entry"] = r["death_cross"] & r["downtrend"] & r["volume_ok"]

    # Chart helpers
    r["signal_long_entry"] = r["raw_long_entry"] & r["can_trade"]
    r["signal_short_entry"] = r["raw_short_entry"] & r["can_trade"]
    r["signal_long_exit"] = r["ma_fast_slope_neg"] | (r["close"] < r["ma_slow"])
    r["signal_short_exit"] = r["ma_fast_slope_pos"] | (r["close"] > r["ma_slow"])

    return r


def apply_wait_bars(signals: np.ndarray, wait: int) -> np.ndarray:
    """Shift entry signals forward by wait bars (confirmed after delay)."""
    if wait <= 0:
        return signals.copy()
    out = np.zeros(len(signals), dtype=bool)
    pending = -1
    for i in range(len(signals)):
        if signals[i]:
            pending = i + wait
        if pending == i:
            out[i] = True
            pending = -1
    return out


def apply_lower_tf_confirm(
    df_main: pd.DataFrame,
    long_sig: np.ndarray,
    short_sig: np.ndarray,
    lower_df: pd.DataFrame,
    cfg: TrendMAConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Confirm 1h/1d signals on 15m/1h lower timeframe.

    No look-ahead: a signal at main bar `i` (decision made at its close, time `t`)
    is confirmed using only lower-timeframe bars that have ALREADY closed by `t`
    (the window `(t - 1 main bar, t]`). The downstream engine then executes the
    confirmed entry at the NEXT main bar's open, so no future information is used.
    """
    long_out = np.zeros(len(df_main), dtype=bool)
    short_out = np.zeros(len(df_main), dtype=bool)

    ldf = prepare_trend_ma(lower_df, cfg)
    step = (
        df_main.index[1] - df_main.index[0]
        if len(df_main) > 1
        else pd.Timedelta(hours=1)
    )

    for i in range(len(df_main)):
        if not long_sig[i] and not short_sig[i]:
            continue
        t = df_main.index[i]
        # 确认窗口: 截至 t（含）已收盘的小周期K线，不使用任何未来数据
        win_start = t - step
        mask = (ldf.index > win_start) & (ldf.index <= t)
        chunk = ldf.loc[mask]
        if len(chunk) < 2:
            continue
        if long_sig[i]:
            ok = (chunk["close"] > chunk["ma_slow"]).mean() >= 0.6
            if ok:
                long_out[i] = True
        if short_sig[i]:
            ok = (chunk["close"] < chunk["ma_slow"]).mean() >= 0.6
            if ok:
                short_out[i] = True

    return long_out, short_out
