"""Futures engine for optimized trend-following MA strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import INITIAL_CAPITAL, TAKER_FEE, SLIPPAGE_PCT, MAINTENANCE_MARGIN_RATE
from backtest.engine import BacktestResult, Trade
from strategy.trend_ma_strategy import (
    TrendMAConfig, prepare_trend_ma, apply_wait_bars, apply_lower_tf_confirm,
)


class TrendMAEngine:
    """Trend MA strategy with partial exits, SL/TP, and filters."""

    def __init__(self, cfg: TrendMAConfig | None = None, slippage_pct: float | None = None):
        self.cfg = cfg or TrendMAConfig()
        self.initial_capital = INITIAL_CAPITAL
        self.taker_fee = TAKER_FEE
        self.slippage_pct = SLIPPAGE_PCT if slippage_pct is None else slippage_pct

    def run(
        self,
        df: pd.DataFrame,
        lower_df: pd.DataFrame | None = None,
    ) -> BacktestResult:
        cfg = self.cfg
        sig = prepare_trend_ma(df, cfg)
        warmup = max(cfg.slow_period, 100) + 5
        sig = sig.iloc[warmup:].copy()

        can_trade = sig["can_trade"].values
        uptrend = sig["uptrend"].values
        downtrend = sig["downtrend"].values
        ma_fast_pos = sig["ma_fast_slope_pos"].values
        ma_fast_neg = sig["ma_fast_slope_neg"].values
        close = sig["close"].values
        high = sig["high"].values
        low = sig["low"].values
        ma_slow = sig["ma_slow"].values
        idx = sig.index

        raw_long = (sig["raw_long_entry"] & sig["can_trade"]).values
        raw_short = (sig["raw_short_entry"] & sig["can_trade"]).values

        if cfg.confirm_lower_tf and lower_df is not None:
            long_entry, short_entry = apply_lower_tf_confirm(
                sig, raw_long, raw_short, lower_df, cfg
            )
        else:
            long_entry = apply_wait_bars(raw_long, cfg.wait_bars)
            short_entry = apply_wait_bars(raw_short, cfg.wait_bars)

        wallet = self.initial_capital
        position = 0.0
        entry_price = 0.0
        entry_i = 0
        partial_done = False
        trades: list[Trade] = []
        total_fees = 0.0
        liquidated = False
        equity = np.empty(len(sig))
        lev = cfg.leverage
        halt_until: pd.Timestamp | None = None
        consecutive_sl = 0
        current_day = None
        stop_reasons = {"stop_loss", "equity_stop"}

        def is_halted(bar_i: int) -> bool:
            if not cfg.enable_daily_stop_halt or halt_until is None:
                return False
            return idx[bar_i] < halt_until

        def register_stop_loss(bar_i: int) -> None:
            nonlocal halt_until, consecutive_sl, current_day
            bar_day = idx[bar_i].date()
            if current_day != bar_day:
                current_day = bar_day
                consecutive_sl = 0
            consecutive_sl += 1
            if consecutive_sl >= cfg.daily_stop_loss_limit:
                halt_until = idx[bar_i] + pd.Timedelta(hours=cfg.halt_hours)

        def register_non_stop_close(bar_i: int) -> None:
            nonlocal consecutive_sl, current_day
            bar_day = idx[bar_i].date()
            if current_day != bar_day:
                current_day = bar_day
            consecutive_sl = 0

        def max_size() -> float:
            if wallet <= 0:
                return 0.0
            return (wallet * lev) / close[i]

        def exec_price(bar_i: int, direction: str, is_open: bool) -> float:
            """Apply slippage: buys worse (higher), sells worse (lower)."""
            mid = close[bar_i]
            slip = self.slippage_pct
            if direction == "long":
                return mid * (1 + slip) if is_open else mid * (1 - slip)
            return mid * (1 - slip) if is_open else mid * (1 + slip)

        def open_pos(direction: str, fraction: float, bar_i: int, reason: str):
            nonlocal position, entry_price, entry_i, total_fees, partial_done
            if is_halted(bar_i):
                return
            was_flat = abs(position) < 1e-12
            size = max_size() * fraction
            if size <= 0:
                return
            price = exec_price(bar_i, direction, is_open=True)
            notional = size * price
            fee = notional * self.taker_fee
            if direction == "long":
                position += (notional - fee) / price
            else:
                position -= (notional - fee) / price
            if was_flat:
                entry_price = price
                entry_i = bar_i
            total_fees += fee
            if was_flat:
                partial_done = False

        def close_fraction(frac: float, bar_i: int, reason: str):
            nonlocal position, wallet, total_fees, entry_price, entry_i, partial_done
            if position == 0:
                return
            direction = "long" if position > 0 else "short"
            price = exec_price(bar_i, direction, is_open=False)
            close_size = abs(position) * frac
            if close_size <= 0:
                return
            signed = close_size if position > 0 else -close_size
            fee = close_size * price * self.taker_fee
            pnl = signed * (price - entry_price) - fee
            wallet += pnl
            total_fees += fee
            trades.append(Trade(
                idx[entry_i], idx[bar_i],
                "long" if position > 0 else "short",
                entry_price, price, close_size, pnl, fee, reason,
            ))
            if position > 0:
                position -= close_size
            else:
                position += close_size
            fully_closed = abs(position) < 1e-12
            if fully_closed:
                position = 0.0
                entry_price = 0.0
                partial_done = False
            else:
                partial_done = True
            if reason in stop_reasons:
                register_stop_loss(bar_i)
            elif fully_closed:
                register_non_stop_close(bar_i)

        for i in range(len(sig)):
            if liquidated:
                equity[i] = 0.0
                continue

            bar_day = idx[i].date()
            if current_day != bar_day:
                current_day = bar_day
                consecutive_sl = 0

            price = close[i]

            # Liquidation
            if position != 0:
                unrealized = position * (price - entry_price)
                margin_used = abs(position * entry_price) / lev
                if wallet + unrealized < margin_used * MAINTENANCE_MARGIN_RATE * lev:
                    liquidated = True
                    trades.append(Trade(
                        idx[entry_i], idx[i],
                        "long" if position > 0 else "short",
                        entry_price, price, abs(position), -(wallet), 0, "liquidation",
                    ))
                    wallet = 0.0
                    position = 0.0
                    equity[i] = 0.0
                    continue

            # SL / TP (per-trade)
            if position > 0:
                sl = entry_price * (1 - cfg.stop_loss_trade_pct)
                tp = entry_price * (1 + cfg.take_profit_trade_pct)
                if low[i] <= sl:
                    close_fraction(1.0, i, "stop_loss")
                elif high[i] >= tp:
                    close_fraction(1.0, i, "take_profit")
            elif position < 0:
                sl = entry_price * (1 + cfg.stop_loss_trade_pct)
                tp = entry_price * (1 - cfg.take_profit_trade_pct)
                if high[i] >= sl:
                    close_fraction(1.0, i, "stop_loss")
                elif low[i] <= tp:
                    close_fraction(1.0, i, "take_profit")

            # Equity-based stop
            if position != 0:
                unrealized = position * (price - entry_price)
                eq = wallet + unrealized
                if unrealized < 0 and abs(unrealized) > eq * cfg.stop_loss_equity_pct:
                    close_fraction(1.0, i, "equity_stop")

            # ── Position management (partial exit per Gemini) ──
            if position > 0:
                if not partial_done and ma_fast_neg[i]:
                    close_fraction(cfg.partial_exit_ratio, i, "partial_ma_slope")
                elif partial_done and ma_fast_pos[i] and uptrend[i] and can_trade[i]:
                    open_pos("long", cfg.partial_exit_ratio, i, "restore_partial")
                if price < ma_slow[i]:
                    close_fraction(1.0, i, "trend_reversal")

            elif position < 0:
                if not partial_done and ma_fast_pos[i]:
                    close_fraction(cfg.partial_exit_ratio, i, "partial_ma_slope")
                elif partial_done and ma_fast_neg[i] and downtrend[i] and can_trade[i]:
                    open_pos("short", cfg.partial_exit_ratio, i, "restore_partial")
                if price > ma_slow[i]:
                    close_fraction(1.0, i, "trend_reversal")

            # ── New entries (flat only) ──
            if position == 0 and wallet > 0 and can_trade[i]:
                if long_entry[i] and uptrend[i]:
                    open_pos("long", 1.0, i, "golden_cross")
                elif short_entry[i] and downtrend[i]:
                    open_pos("short", 1.0, i, "death_cross")

            unrealized = position * (price - entry_price) if position != 0 else 0
            equity[i] = wallet + unrealized

        if position != 0 and not liquidated:
            close_fraction(1.0, len(sig) - 1, "end_of_data")
            equity[-1] = wallet

        eq_series = pd.Series(equity, index=idx, name="equity")
        peak = eq_series.cummax()
        dd = (eq_series - peak) / peak

        return BacktestResult(
            mode="futures",
            short_ma=cfg.fast_period,
            long_ma=cfg.slow_period,
            ma_type=f"{cfg.fast_type}/{cfg.slow_type}",
            risk_scheme="trend_ma",
            filters=["adx", "bb_squeeze", "ma_flat"],
            leverage=lev,
            equity_curve=eq_series,
            drawdown_curve=dd,
            trades=trades,
            total_fees=total_fees,
            liquidated=liquidated,
            signals_df=sig,
        )
