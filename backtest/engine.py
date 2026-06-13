"""Event-driven backtest engine for spot and futures trading."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from config import INITIAL_CAPITAL, MAKER_FEE, TAKER_FEE, MAINTENANCE_MARGIN_RATE
from strategy.indicators import compute_indicators
from strategy.signals import generate_signals


@dataclass
class Trade:
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    direction: str
    entry_price: float
    exit_price: float
    size: float
    pnl: float
    fee: float
    exit_reason: str


@dataclass
class BacktestResult:
    mode: str
    short_ma: int
    long_ma: int
    ma_type: str
    risk_scheme: str
    filters: list[str]
    leverage: int = 1
    equity_curve: pd.Series = field(default_factory=pd.Series)
    drawdown_curve: pd.Series = field(default_factory=pd.Series)
    trades: list[Trade] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    signals_df: pd.DataFrame | None = None
    total_fees: float = 0.0
    total_funding: float = 0.0
    liquidated: bool = False
    dual_touch_bars: int = 0


class BacktestEngine:
    """Bar-by-bar backtest engine supporting spot and leveraged futures."""

    def __init__(
        self,
        initial_capital: float = INITIAL_CAPITAL,
        maker_fee: float = MAKER_FEE,
        taker_fee: float = TAKER_FEE,
    ):
        self.initial_capital = initial_capital
        self.maker_fee = maker_fee
        self.taker_fee = taker_fee
        self._indicator_cache: dict = {}

    def run(
        self,
        df: pd.DataFrame,
        short_ma: int,
        long_ma: int,
        ma_type: str = "EMA",
        mode: Literal["spot", "futures"] = "spot",
        leverage: int = 1,
        risk_scheme: dict | None = None,
        filters: list[str] | None = None,
        risk_scheme_name: str = "A",
    ) -> BacktestResult:
        risk_scheme = risk_scheme or {"type": "none"}
        filters = filters or []

        cache_key = (short_ma, long_ma, ma_type, id(df))
        if cache_key not in self._indicator_cache:
            self._indicator_cache[cache_key] = compute_indicators(
                df, short_ma, long_ma, ma_type
            )
        ind_df = self._indicator_cache[cache_key]
        sig_df = generate_signals(ind_df, mode=mode, filters=filters)

        warmup = max(long_ma, 200) + 5
        sig_df = sig_df.iloc[warmup:].copy()

        if mode == "spot":
            return self._run_spot(
                sig_df, short_ma, long_ma, ma_type, risk_scheme,
                filters, risk_scheme_name,
            )
        return self._run_futures(
            sig_df, short_ma, long_ma, ma_type, leverage, risk_scheme,
            filters, risk_scheme_name,
        )

    def _run_spot(
        self, df: pd.DataFrame, short_ma: int, long_ma: int, ma_type: str,
        risk_scheme: dict, filters: list[str], risk_scheme_name: str,
    ) -> BacktestResult:
        idx = df.index
        close = df["close"].values
        high = df["high"].values
        low = df["low"].values
        atr = df["atr"].values if "atr" in df.columns else np.zeros(len(df))
        long_entry = df["signal_long_entry"].values
        long_exit = df["signal_long_exit"].values

        cash = self.initial_capital
        position = 0.0
        entry_price = 0.0
        entry_i = 0
        sl_price = tp_price = None
        trades: list[Trade] = []
        total_fees = 0.0
        equity = np.empty(len(df))

        for i in range(len(df)):
            price = close[i]

            if position > 0 and sl_price is not None:
                hit_sl = low[i] <= sl_price
                hit_tp = tp_price is not None and high[i] >= tp_price
                if hit_sl or hit_tp:
                    exit_p = sl_price if hit_sl else tp_price
                    reason = "stop_loss" if hit_sl else "take_profit"
                    fee = position * exit_p * self.taker_fee
                    pnl = position * (exit_p - entry_price) - fee
                    cash += position * exit_p - fee
                    total_fees += fee
                    trades.append(Trade(
                        idx[entry_i], idx[i], "long", entry_price, exit_p,
                        position, pnl, fee, reason,
                    ))
                    position = 0.0
                    sl_price = tp_price = None

            if position > 0 and long_exit[i]:
                fee = position * price * self.taker_fee
                pnl = position * (price - entry_price) - fee
                cash += position * price - fee
                total_fees += fee
                trades.append(Trade(
                    idx[entry_i], idx[i], "long", entry_price, price,
                    position, pnl, fee, "signal",
                ))
                position = 0.0
                sl_price = tp_price = None

            if position == 0 and long_entry[i] and cash > 0:
                fee = cash * self.taker_fee
                position = (cash - fee) / price
                cash = 0.0
                entry_price = price
                entry_i = i
                total_fees += fee
                sl_price, tp_price = self._calc_sl_tp(
                    price, "long", risk_scheme, atr[i]
                )

            equity[i] = cash + position * price

        if position > 0:
            last_price = close[-1]
            fee = position * last_price * self.taker_fee
            pnl = position * (last_price - entry_price) - fee
            cash += position * last_price - fee
            total_fees += fee
            trades.append(Trade(
                idx[entry_i], idx[-1], "long", entry_price, last_price,
                position, pnl, fee, "end_of_data",
            ))
            equity[-1] = cash

        eq_series = pd.Series(equity, index=idx, name="equity")
        return BacktestResult(
            mode="spot", short_ma=short_ma, long_ma=long_ma, ma_type=ma_type,
            risk_scheme=risk_scheme_name, filters=filters,
            equity_curve=eq_series, drawdown_curve=self._drawdown(eq_series),
            trades=trades, total_fees=total_fees, signals_df=df,
        )

    def _run_futures(
        self, df: pd.DataFrame, short_ma: int, long_ma: int, ma_type: str,
        leverage: int, risk_scheme: dict, filters: list[str], risk_scheme_name: str,
    ) -> BacktestResult:
        idx = df.index
        close = df["close"].values
        high = df["high"].values
        low = df["low"].values
        atr = df["atr"].values if "atr" in df.columns else np.zeros(len(df))
        long_entry = df["signal_long_entry"].values
        long_exit = df["signal_long_exit"].values
        short_entry = df["signal_short_entry"].values
        short_exit = df["signal_short_exit"].values

        wallet = self.initial_capital
        position = 0.0
        entry_price = 0.0
        entry_i = 0
        sl_price = tp_price = None
        trades: list[Trade] = []
        total_fees = 0.0
        liquidated = False
        equity = np.empty(len(df))

        for i in range(len(df)):
            if liquidated:
                equity[i] = 0.0
                continue

            price = close[i]

            if position != 0:
                unrealized = position * (price - entry_price)
                margin_used = abs(position * entry_price) / leverage
                if wallet + unrealized < margin_used * MAINTENANCE_MARGIN_RATE * leverage:
                    liquidated = True
                    trades.append(Trade(
                        idx[entry_i], idx[i],
                        "long" if position > 0 else "short",
                        entry_price, price, abs(position), -wallet, 0, "liquidation",
                    ))
                    wallet = 0.0
                    position = 0.0
                    equity[i] = 0.0
                    continue

            if position != 0 and sl_price is not None:
                if position > 0:
                    hit_sl = low[i] <= sl_price
                    hit_tp = tp_price is not None and high[i] >= tp_price
                else:
                    hit_sl = high[i] >= sl_price
                    hit_tp = tp_price is not None and low[i] <= tp_price

                if hit_sl or hit_tp:
                    exit_p = sl_price if hit_sl else tp_price
                    reason = "stop_loss" if hit_sl else "take_profit"
                    pnl, fee = self._close_futures(
                        wallet, position, entry_price, exit_p, leverage
                    )
                    wallet += pnl
                    total_fees += fee
                    trades.append(Trade(
                        idx[entry_i], idx[i],
                        "long" if position > 0 else "short",
                        entry_price, exit_p, abs(position), pnl, fee, reason,
                    ))
                    position = 0.0
                    sl_price = tp_price = None

            if position > 0 and long_exit[i]:
                pnl, fee = self._close_futures(wallet, position, entry_price, price, leverage)
                wallet += pnl
                total_fees += fee
                trades.append(Trade(
                    idx[entry_i], idx[i], "long", entry_price, price,
                    abs(position), pnl, fee, "signal",
                ))
                position = 0.0
                sl_price = tp_price = None

            if position < 0 and short_exit[i]:
                pnl, fee = self._close_futures(wallet, position, entry_price, price, leverage)
                wallet += pnl
                total_fees += fee
                trades.append(Trade(
                    idx[entry_i], idx[i], "short", entry_price, price,
                    abs(position), pnl, fee, "signal",
                ))
                position = 0.0
                sl_price = tp_price = None

            if position == 0 and wallet > 0:
                if long_entry[i]:
                    notional = wallet * leverage
                    fee = notional * self.taker_fee
                    position = (notional - fee) / price
                    entry_price = price
                    entry_i = i
                    total_fees += fee
                    sl_price, tp_price = self._calc_sl_tp(
                        price, "long", risk_scheme, atr[i]
                    )
                elif short_entry[i]:
                    notional = wallet * leverage
                    fee = notional * self.taker_fee
                    position = -(notional - fee) / price
                    entry_price = price
                    entry_i = i
                    total_fees += fee
                    sl_price, tp_price = self._calc_sl_tp(
                        price, "short", risk_scheme, atr[i]
                    )

            unrealized = position * (price - entry_price) if position != 0 else 0
            equity[i] = wallet + unrealized

        if position != 0 and not liquidated:
            last_price = close[-1]
            pnl, fee = self._close_futures(
                wallet, position, entry_price, last_price, leverage
            )
            wallet += pnl
            total_fees += fee
            trades.append(Trade(
                idx[entry_i], idx[-1],
                "long" if position > 0 else "short",
                entry_price, last_price, abs(position), pnl, fee, "end_of_data",
            ))
            equity[-1] = wallet

        eq_series = pd.Series(equity, index=idx, name="equity")
        return BacktestResult(
            mode="futures", short_ma=short_ma, long_ma=long_ma, ma_type=ma_type,
            risk_scheme=risk_scheme_name, filters=filters, leverage=leverage,
            equity_curve=eq_series, drawdown_curve=self._drawdown(eq_series),
            trades=trades, total_fees=total_fees, liquidated=liquidated,
            signals_df=df,
        )

    def _close_futures(
        self, wallet: float, position: float, entry: float, exit_p: float, leverage: int
    ) -> tuple[float, float]:
        fee = abs(position) * exit_p * self.taker_fee
        pnl = position * (exit_p - entry) - fee
        return pnl, fee

    def _calc_sl_tp(
        self, price: float, direction: str, risk: dict, atr: float
    ) -> tuple[float | None, float | None]:
        if risk["type"] == "none":
            return None, None
        if risk["type"] == "fixed":
            sl_pct, tp_pct = risk["stop_loss"], risk["take_profit"]
            if direction == "long":
                return price * (1 - sl_pct), price * (1 + tp_pct)
            return price * (1 + sl_pct), price * (1 - tp_pct)
        if risk["type"] == "atr" and atr > 0:
            sl_dist = risk["sl_mult"] * atr
            tp_dist = risk["tp_mult"] * atr
            if direction == "long":
                return price - sl_dist, price + tp_dist
            return price + sl_dist, price - tp_dist
        return None, None

    @staticmethod
    def _drawdown(equity: pd.Series) -> pd.Series:
        peak = equity.cummax()
        return (equity - peak) / peak
