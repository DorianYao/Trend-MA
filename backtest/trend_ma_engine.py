"""Futures engine for optimized trend-following MA strategy.

Execution model: signals are confirmed at bar ``i`` (using only information
available at its close) and **executed at the next bar's open** (``open[i+1]``).
Stop-loss / take-profit / liquidation are intrabar events on the current bar
(using ``high[i]`` / ``low[i]``). Perpetual funding is charged at 8h settlement
boundaries while a position is held.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    INITIAL_CAPITAL,
    TAKER_FEE,
    SLIPPAGE_PCT,
    MAINTENANCE_MARGIN_RATE,
    FUNDING_ENABLED,
    FUNDING_INTERVAL_HOURS,
    DEFAULT_FUNDING_RATE,
)
from backtest.engine import BacktestResult, Trade
from strategy.trend_ma_strategy import (
    TrendMAConfig, prepare_trend_ma, apply_wait_bars, apply_lower_tf_confirm,
)

_FUNDING_EPOCH = pd.Timestamp("1970-01-01")


class TrendMAEngine:
    """Trend MA strategy with partial exits, ATR sizing/stops, funding and filters."""

    def __init__(
        self,
        cfg: TrendMAConfig | None = None,
        slippage_pct: float | None = None,
        funding_enabled: bool | None = None,
    ):
        self.cfg = cfg or TrendMAConfig()
        self.initial_capital = INITIAL_CAPITAL
        self.taker_fee = TAKER_FEE
        self.slippage_pct = SLIPPAGE_PCT if slippage_pct is None else slippage_pct
        self.funding_enabled = (
            FUNDING_ENABLED if funding_enabled is None else funding_enabled
        )

    # ── Funding helpers ──
    @staticmethod
    def _funding_marks_leq(ts: pd.Timestamp) -> int:
        """Number of 8h funding settlement marks at or before ``ts`` (since epoch)."""
        delta = ts - _FUNDING_EPOCH
        return int(np.floor(delta / pd.Timedelta(hours=FUNDING_INTERVAL_HOURS))) + 1

    def _funding_per_bar(
        self, idx: pd.DatetimeIndex, funding: pd.Series | None
    ) -> np.ndarray:
        """Total funding rate applied at each bar (sum over settlement marks in the bar)."""
        n = len(idx)
        rates = np.zeros(n)
        if not self.funding_enabled or n == 0:
            return rates
        step = (idx[1] - idx[0]) if n >= 2 else pd.Timedelta(hours=FUNDING_INTERVAL_HOURS)

        if funding is not None and len(funding) > 0:
            f = funding.sort_index()
            for i in range(n):
                start = (idx[i] - step) if i == 0 else idx[i - 1]
                mask = (f.index > start) & (f.index <= idx[i])
                if mask.any():
                    rates[i] = float(f.loc[mask].sum())
        else:
            rate = DEFAULT_FUNDING_RATE
            for i in range(n):
                start = (idx[i] - step) if i == 0 else idx[i - 1]
                marks = self._funding_marks_leq(idx[i]) - self._funding_marks_leq(start)
                rates[i] = rate * marks
        return rates

    def run(
        self,
        df: pd.DataFrame,
        lower_df: pd.DataFrame | None = None,
        funding: pd.Series | None = None,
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
        open_ = sig["open"].values
        high = sig["high"].values
        low = sig["low"].values
        ma_slow = sig["ma_slow"].values
        atr = sig["atr"].values
        idx = sig.index
        n = len(sig)

        raw_long = (sig["raw_long_entry"] & sig["can_trade"]).values
        raw_short = (sig["raw_short_entry"] & sig["can_trade"]).values

        if cfg.confirm_lower_tf and lower_df is not None:
            long_entry, short_entry = apply_lower_tf_confirm(
                sig, raw_long, raw_short, lower_df, cfg
            )
        else:
            long_entry = apply_wait_bars(raw_long, cfg.wait_bars)
            short_entry = apply_wait_bars(raw_short, cfg.wait_bars)

        funding_rate = self._funding_per_bar(idx, funding)

        wallet = self.initial_capital
        position = 0.0
        entry_price = 0.0
        entry_i = 0
        stop_price: float | None = None
        tp_price: float | None = None
        partial_done = False
        partial_reduced_qty = 0.0
        adds_done = 0
        last_add_price = 0.0
        best_price = 0.0
        trades: list[Trade] = []
        total_fees = 0.0
        total_funding = 0.0
        liquidated = False
        dual_touch_bars = 0
        equity = np.empty(n)
        lev = cfg.leverage
        halt_until: pd.Timestamp | None = None
        consecutive_sl = 0
        current_day = None
        stop_reasons = {"stop_loss", "equity_stop"}
        pending: tuple | None = None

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

        def slip(base: float, direction: str, is_open: bool) -> float:
            """Normal slippage: opens fill worse, closes fill worse."""
            s = self.slippage_pct
            if direction == "long":
                return base * (1 + s) if is_open else base * (1 - s)
            return base * (1 - s) if is_open else base * (1 + s)

        def compute_stops(
            direction: str, entry_p: float, atr_val: float
        ) -> tuple[float, float]:
            if cfg.sizing_mode == "atr" and atr_val > 0:
                sd = cfg.atr_stop_mult * atr_val
                td = cfg.tp_r_multiple * sd
            else:
                sd = entry_p * cfg.stop_loss_trade_pct
                td = entry_p * cfg.take_profit_trade_pct
            if direction == "long":
                return entry_p - sd, entry_p + td
            return entry_p + sd, entry_p - td

        def target_qty(price: float, atr_val: float) -> float:
            if wallet <= 0 or price <= 0:
                return 0.0
            max_q = (wallet * lev) / price
            if cfg.sizing_mode == "atr" and atr_val > 0:
                stop_dist = cfg.atr_stop_mult * atr_val
                if stop_dist <= 0:
                    return max_q
                risk_q = (wallet * cfg.risk_per_trade_pct) / stop_dist
                return min(risk_q, max_q)
            return max_q

        def enter(
            direction: str, bar_i: int, base_price: float, atr_val: float,
            fraction: float = 1.0,
        ) -> None:
            nonlocal position, entry_price, entry_i, total_fees
            nonlocal partial_done, partial_reduced_qty, stop_price, tp_price
            nonlocal adds_done, last_add_price, best_price
            if is_halted(bar_i) or wallet <= 0:
                return
            price = slip(base_price, direction, is_open=True)
            qty = target_qty(price, atr_val) * fraction
            if qty <= 0:
                return
            notional = qty * price
            fee = notional * self.taker_fee
            net_qty = (notional - fee) / price
            position = net_qty if direction == "long" else -net_qty
            entry_price = price
            entry_i = bar_i
            partial_done = False
            partial_reduced_qty = 0.0
            adds_done = 0
            last_add_price = price
            best_price = price
            total_fees += fee
            stop_price, tp_price = compute_stops(direction, entry_price, atr_val)

        def scale_in(
            direction: str, add_qty: float, bar_i: int, base_price: float,
            atr_val: float, is_pyramid: bool = False,
        ) -> None:
            nonlocal position, entry_price, total_fees
            nonlocal partial_done, partial_reduced_qty, stop_price, tp_price
            nonlocal adds_done, last_add_price
            if is_halted(bar_i) or add_qty <= 0 or wallet <= 0:
                return
            price = slip(base_price, direction, is_open=True)
            notional = add_qty * price
            fee = notional * self.taker_fee
            net_add = (notional - fee) / price
            old_qty = abs(position)
            new_qty = old_qty + net_add
            if new_qty <= 0:
                return
            entry_price = (old_qty * entry_price + net_add * price) / new_qty
            position = new_qty if direction == "long" else -new_qty
            total_fees += fee
            if is_pyramid:
                adds_done += 1
                last_add_price = price
            else:
                partial_done = False
                partial_reduced_qty = 0.0
            stop_price, tp_price = compute_stops(direction, entry_price, atr_val)

        def pyramid_tranche_qty(price: float) -> float:
            """Tranche size capped so total notional never exceeds wallet*lev."""
            if price <= 0 or wallet <= 0:
                return 0.0
            max_q = (wallet * lev) / price
            remaining = max_q - abs(position)
            if remaining <= 0:
                return 0.0
            return min(max_q * cfg.pyramid_fraction, remaining)

        def close_fraction(
            frac: float, bar_i: int, reason: str, fill_price: float
        ) -> None:
            nonlocal position, wallet, total_fees, entry_price
            nonlocal partial_done, partial_reduced_qty
            if position == 0:
                return
            close_size = abs(position) * frac
            if close_size <= 0:
                return
            signed = close_size if position > 0 else -close_size
            fee = close_size * fill_price * self.taker_fee
            pnl = signed * (fill_price - entry_price) - fee
            wallet += pnl
            total_fees += fee
            trades.append(Trade(
                idx[entry_i], idx[bar_i],
                "long" if position > 0 else "short",
                entry_price, fill_price, close_size, pnl, fee, reason,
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
                partial_reduced_qty = 0.0
            else:
                partial_done = True
                partial_reduced_qty = close_size
            if reason in stop_reasons:
                register_stop_loss(bar_i)
            elif fully_closed:
                register_non_stop_close(bar_i)

        def stop_fill_price(bar_i: int, direction: str, trigger: float) -> float:
            """Worst of trigger vs open on a gap, plus normal + stop slippage."""
            extra = self.slippage_pct + cfg.stop_slippage_pct
            if direction == "long":
                base = min(trigger, open_[bar_i])
                return base * (1 - extra)
            base = max(trigger, open_[bar_i])
            return base * (1 + extra)

        for i in range(n):
            if liquidated:
                equity[i] = 0.0
                continue

            bar_day = idx[i].date()
            if current_day != bar_day:
                current_day = bar_day
                consecutive_sl = 0

            # ── 1. Execute pending actions at this bar's open ──
            if pending is not None:
                kind = pending[0]
                init_frac = cfg.pyramid_fraction if cfg.allow_pyramiding else 1.0
                if kind == "enter_long":
                    enter("long", i, open_[i], atr[i], fraction=init_frac)
                elif kind == "enter_short":
                    enter("short", i, open_[i], atr[i], fraction=init_frac)
                elif kind == "close" and position != 0:
                    direction = "long" if position > 0 else "short"
                    fill = slip(open_[i], direction, is_open=False)
                    close_fraction(pending[1], i, pending[2], fill)
                elif kind == "restore_long" and position > 0 and partial_reduced_qty > 0:
                    scale_in("long", partial_reduced_qty, i, open_[i], atr[i])
                elif kind == "restore_short" and position < 0 and partial_reduced_qty > 0:
                    scale_in("short", partial_reduced_qty, i, open_[i], atr[i])
                elif kind == "pyramid_long" and position > 0:
                    q = pyramid_tranche_qty(slip(open_[i], "long", is_open=True))
                    scale_in("long", q, i, open_[i], atr[i], is_pyramid=True)
                elif kind == "pyramid_short" and position < 0:
                    q = pyramid_tranche_qty(slip(open_[i], "short", is_open=True))
                    scale_in("short", q, i, open_[i], atr[i], is_pyramid=True)
                pending = None

            price = close[i]

            # ── 2. Liquidation (intrabar) ──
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

            # ── 3. SL / TP (intrabar, current bar high/low) ──
            if position != 0 and stop_price is not None:
                if position > 0:
                    hit_sl = low[i] <= stop_price
                    hit_tp = tp_price is not None and high[i] >= tp_price
                else:
                    hit_sl = high[i] >= stop_price
                    hit_tp = tp_price is not None and low[i] <= tp_price
                if hit_sl and hit_tp:
                    dual_touch_bars += 1
                if hit_sl:
                    direction = "long" if position > 0 else "short"
                    close_fraction(
                        1.0, i, "stop_loss", stop_fill_price(i, direction, stop_price)
                    )
                elif hit_tp:
                    if position > 0:
                        fill = tp_price * (1 - self.slippage_pct)
                    else:
                        fill = tp_price * (1 + self.slippage_pct)
                    close_fraction(1.0, i, "take_profit", fill)

            # ── 4. Equity-based stop (intrabar) ──
            if position != 0:
                unrealized = position * (price - entry_price)
                eq = wallet + unrealized
                if unrealized < 0 and abs(unrealized) > eq * cfg.stop_loss_equity_pct:
                    direction = "long" if position > 0 else "short"
                    close_fraction(
                        1.0, i, "equity_stop", slip(price, direction, is_open=False)
                    )

            # ── 5. Funding settlement ──
            if self.funding_enabled and position != 0 and funding_rate[i] != 0.0:
                pay = position * price * funding_rate[i]
                wallet -= pay
                total_funding += pay

            # ── 5b. Trailing stop ratchet (updates stop for SUBSEQUENT bars) ──
            if cfg.use_trailing_stop and position != 0 and atr[i] > 0:
                if position > 0:
                    best_price = max(best_price, high[i])
                    trail = best_price - cfg.trailing_atr_mult * atr[i]
                    if stop_price is None or trail > stop_price:
                        stop_price = trail
                else:
                    best_price = low[i] if best_price <= 0 else min(best_price, low[i])
                    trail = best_price + cfg.trailing_atr_mult * atr[i]
                    if stop_price is None or trail < stop_price:
                        stop_price = trail

            # ── 6. Decide pending action for NEXT bar (based on close[i]) ──
            pending = None
            if position > 0:
                if price < ma_slow[i]:
                    pending = ("close", 1.0, "trend_reversal")
                elif cfg.allow_pyramiding:
                    if (adds_done < cfg.max_adds and uptrend[i] and can_trade[i]
                            and ma_fast_pos[i] and atr[i] > 0
                            and price >= last_add_price + cfg.pyramid_step_atr * atr[i]):
                        pending = ("pyramid_long",)
                elif not partial_done and ma_fast_neg[i]:
                    pending = ("close", cfg.partial_exit_ratio, "partial_ma_slope")
                elif partial_done and ma_fast_pos[i] and uptrend[i] and can_trade[i]:
                    pending = ("restore_long",)
            elif position < 0:
                if price > ma_slow[i]:
                    pending = ("close", 1.0, "trend_reversal")
                elif cfg.allow_pyramiding:
                    if (adds_done < cfg.max_adds and downtrend[i] and can_trade[i]
                            and ma_fast_neg[i] and atr[i] > 0
                            and price <= last_add_price - cfg.pyramid_step_atr * atr[i]):
                        pending = ("pyramid_short",)
                elif not partial_done and ma_fast_pos[i]:
                    pending = ("close", cfg.partial_exit_ratio, "partial_ma_slope")
                elif partial_done and ma_fast_neg[i] and downtrend[i] and can_trade[i]:
                    pending = ("restore_short",)
            elif wallet > 0:
                if long_entry[i] and uptrend[i] and can_trade[i]:
                    pending = ("enter_long",)
                elif short_entry[i] and downtrend[i] and can_trade[i]:
                    pending = ("enter_short",)

            unrealized = position * (price - entry_price) if position != 0 else 0
            equity[i] = wallet + unrealized

        if position != 0 and not liquidated:
            direction = "long" if position > 0 else "short"
            close_fraction(
                1.0, n - 1, "end_of_data", slip(close[-1], direction, is_open=False)
            )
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
            total_funding=total_funding,
            liquidated=liquidated,
            dual_touch_bars=dual_touch_bars,
            signals_df=sig,
        )
