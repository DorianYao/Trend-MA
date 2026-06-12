"""VectorBT-based validation for dual MA strategy (spot mode)."""

from __future__ import annotations

import pandas as pd
import numpy as np

try:
    import vectorbt as vbt
    HAS_VBT = True
except ImportError:
    HAS_VBT = False

from config import INITIAL_CAPITAL, TAKER_FEE


def run_vectorbt_validation(
    df: pd.DataFrame,
    short_ma: int = 5,
    long_ma: int = 20,
    ma_type: str = "EMA",
) -> dict:
    """
    Run vectorbt MA crossover backtest for cross-validation.
    Returns key metrics dict.
    """
    if not HAS_VBT:
        return {"error": "vectorbt not installed"}

    close = df["close"]
    if ma_type.upper() == "EMA":
        fast = close.ewm(span=short_ma, adjust=False).mean()
        slow = close.ewm(span=long_ma, adjust=False).mean()
    else:
        fast = close.rolling(short_ma).mean()
        slow = close.rolling(long_ma).mean()

    entries = (fast > slow) & (fast.shift(1) <= slow.shift(1))
    exits = (fast < slow) & (fast.shift(1) >= slow.shift(1))

    pf = vbt.Portfolio.from_signals(
        close,
        entries=entries,
        exits=exits,
        init_cash=INITIAL_CAPITAL,
        fees=TAKER_FEE,
        freq="15min",
    )

    stats = pf.stats()
    return {
        "total_return": float(pf.total_return()),
        "sharpe_ratio": float(stats.get("Sharpe Ratio", np.nan)),
        "max_drawdown": float(stats.get("Max Drawdown [%]", np.nan)) / 100,
        "total_trades": int(stats.get("Total Trades", 0)),
        "win_rate": float(stats.get("Win Rate [%]", np.nan)) / 100,
        "final_value": float(pf.final_value()),
    }
