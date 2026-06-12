"""Futures backtest engine for MA99-slope regime strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import INITIAL_CAPITAL, TAKER_FEE, MAINTENANCE_MARGIN_RATE
from backtest.engine import BacktestResult, Trade
from strategy.ma99_slope import prepare_strategy_data


class MA99SlopeEngine:
    """
    MA99 slope regime strategy (2x leverage futures).

    MA99 slope > 0 (多头制度):
      - Golden cross → long
      - MA7 slope < 0 → close long + open short
      - MA7 slope > 0 → close short

    MA99 slope < 0 (空头制度):
      - Death cross → short
      - MA7 slope > 0 → close short + open long
      - MA7 slope < 0 → close long
    """

    def __init__(
        self,
        initial_capital: float = INITIAL_CAPITAL,
        leverage: int = 2,
        taker_fee: float = TAKER_FEE,
    ):
        self.initial_capital = initial_capital
        self.leverage = leverage
        self.taker_fee = taker_fee

    def run(self, df: pd.DataFrame, symbol: str = "") -> BacktestResult:
        sig_df = prepare_strategy_data(df)
        warmup = 100
        sig_df = sig_df.iloc[warmup:].copy()

        idx = sig_df.index
        close = sig_df["close"].values

        gc = sig_df["golden_cross"].values
        dc = sig_df["death_cross"].values
        ma7_pos = sig_df["ma7_slope_pos"].values
        ma7_neg = sig_df["ma7_slope_neg"].values
        ma99_pos = sig_df["ma99_slope_pos"].values
        ma99_neg = sig_df["ma99_slope_neg"].values

        wallet = self.initial_capital
        position = 0.0
        entry_price = 0.0
        entry_i = 0
        trades: list[Trade] = []
        total_fees = 0.0
        liquidated = False
        equity = np.empty(len(sig_df))

        def open_pos(direction: str, i: int):
            nonlocal position, entry_price, entry_i, total_fees
            if wallet <= 0:
                return
            price = close[i]
            notional = wallet * self.leverage
            fee = notional * self.taker_fee
            size = (notional - fee) / price
            position = size if direction == "long" else -size
            entry_price = price
            entry_i = i
            total_fees += fee

        def close_pos(i: int, reason: str):
            nonlocal position, wallet, total_fees
            if position == 0:
                return
            price = close[i]
            fee = abs(position) * price * self.taker_fee
            pnl = position * (price - entry_price) - fee
            wallet += pnl
            total_fees += fee
            trades.append(Trade(
                idx[entry_i], idx[i],
                "long" if position > 0 else "short",
                entry_price, price, abs(position), pnl, fee, reason,
            ))
            position = 0.0

        for i in range(len(sig_df)):
            if liquidated:
                equity[i] = 0.0
                continue

            price = close[i]

            if position != 0:
                unrealized = position * (price - entry_price)
                margin_used = abs(position * entry_price) / self.leverage
                if wallet + unrealized < margin_used * MAINTENANCE_MARGIN_RATE * self.leverage:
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

            # ── Regime-aware position management ──
            if ma99_pos[i]:
                # 多头制度
                if position > 0 and ma7_neg[i]:
                    close_pos(i, "ma7_slope_neg_close_long")
                    open_pos("short", i)          # 同时做空
                elif position < 0 and ma7_pos[i]:
                    close_pos(i, "ma7_slope_pos_close_short")
                elif position == 0 and gc[i]:
                    open_pos("long", i)

            elif ma99_neg[i]:
                # 空头制度
                if position < 0 and ma7_pos[i]:
                    close_pos(i, "ma7_slope_pos_close_short")
                    open_pos("long", i)             # 同时做多
                elif position > 0 and ma7_neg[i]:
                    close_pos(i, "ma7_slope_neg_close_long")
                elif position == 0 and dc[i]:
                    open_pos("short", i)

            unrealized = position * (price - entry_price) if position != 0 else 0
            equity[i] = wallet + unrealized

        if position != 0 and not liquidated:
            close_pos(len(sig_df) - 1, "end_of_data")
            equity[-1] = wallet

        eq_series = pd.Series(equity, index=idx, name="equity")
        peak = eq_series.cummax()
        dd_series = (eq_series - peak) / peak

        return BacktestResult(
            mode="futures",
            short_ma=7,
            long_ma=25,
            ma_type="SMA",
            risk_scheme="ma99_slope",
            filters=[],
            leverage=self.leverage,
            equity_curve=eq_series,
            drawdown_curve=dd_series,
            trades=trades,
            total_fees=total_fees,
            liquidated=liquidated,
            signals_df=sig_df,
        )
