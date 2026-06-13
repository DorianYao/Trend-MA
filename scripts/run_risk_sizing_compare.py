#!/usr/bin/env python3
"""Compare ATR risk-based position sizing at 1% / 3% / 5% / 10% risk-per-trade.

Holds the strategy fixed (EMA7/SMA20, wait1, ATR sizing + ATR stops) and varies
ONLY ``risk_per_trade_pct`` so you can see how the position-size knob scales both
return and drawdown. Also reports average notional/equity to reveal when the
leverage cap (``leverage * equity``) starts clipping the requested risk.

Run: python3 scripts/run_risk_sizing_compare.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from config import TREND_MA_BARS_PER_YEAR
from backtest.trend_ma_runner import load_data, load_funding
from backtest.trend_ma_engine import TrendMAEngine
from backtest.metrics import compute_metrics
from strategy.trend_ma_strategy import TrendMAConfig

# (symbol, interval, history_start) — representative healthy performers
SYMBOLS: list[tuple[str, str, str]] = [
    ("MEMEUSDT", "30m", "2023-11-03"),
    ("WIFUSDT", "1h", "2024-03-01"),
    ("ORDIUSDT", "1h", "2023-12-01"),
    ("PLAYUSDT", "1h", "2024-06-01"),
    ("STGUSDT", "1h", "2023-01-01"),
    ("AIOUSDT", "1h", "2024-06-01"),
]
RISK_LEVELS = [0.01, 0.03, 0.05, 0.10]
LEVERAGE = 3          # cap; lets 10% risk express on ~2.5% ATR names
SLIPPAGE = 0.0004


def _avg_notional_ratio(res) -> float:
    """Mean (entry notional / equity-at-entry) across trades — reveals lev cap."""
    eq = res.equity_curve
    if not res.trades or eq is None or len(eq) == 0:
        return 0.0
    ratios = []
    for t in res.trades:
        equity = float(eq.asof(t.entry_time))
        notional = abs(t.size * t.entry_price)
        if equity > 0 and notional > 0:
            ratios.append(notional / equity)
    return float(np.mean(ratios)) if ratios else 0.0


def main() -> None:
    print("=" * 78)
    print(f"  ATR 风险定仓对比  | 固定 EMA7/SMA20 wait1 | leverage={LEVERAGE} | "
          f"全历史")
    print("=" * 78)

    for sym, interval, start in SYMBOLS:
        try:
            df = load_data(sym, interval, start)
        except Exception as exc:
            print(f"\n{sym} {interval}: 数据不可用 ({exc})")
            continue
        funding = load_funding(sym, interval, start)
        bpy = TREND_MA_BARS_PER_YEAR[interval]

        print(f"\n{sym} {interval}  (bars={len(df)})")
        print(f"  {'risk/trade':>10s}{'return':>10s}{'sharpe':>8s}"
              f"{'maxDD':>9s}{'trades':>8s}{'notional/eq':>13s}")
        for risk in RISK_LEVELS:
            cfg = TrendMAConfig(
                fast_period=7, slow_period=20, wait_bars=1, leverage=LEVERAGE,
                sizing_mode="atr", risk_per_trade_pct=risk,
            )
            res = TrendMAEngine(cfg, slippage_pct=SLIPPAGE).run(df, funding=funding)
            m = compute_metrics(res, bars_per_year=bpy)
            sh = m["sharpe_ratio"]
            sh = 0.0 if sh != sh else sh
            print(f"  {risk:>9.0%}{m['total_return']:>10.1%}{sh:>8.2f}"
                  f"{m['max_drawdown']:>9.1%}{m['total_trades']:>8d}"
                  f"{_avg_notional_ratio(res):>12.2f}x")

    print("\n" + "=" * 78)
    print("  说明：收益随风险比例近似线性放大；当 notional/eq 触及 leverage 即被封顶。")
    print("=" * 78)


if __name__ == "__main__":
    main()
