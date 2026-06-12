#!/usr/bin/env python3
"""
趋势均线策略 — 主入口
Run: python3 main.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from backtest.trend_ma_runner import run_full_backtest


def main():
    print("=" * 60)
    print("  趋势均线策略回测 (Trend MA)")
    print("=" * 60)

    results = run_full_backtest()

    print("\n" + "=" * 60)
    print("  完成 — 输出目录: output/")
    print("=" * 60)
    for r in results:
        print(
            f"  {r.symbol:10s} {r.interval:4s}  "
            f"{r.metrics['total_return']:8.2%}  Sharpe {r.metrics['sharpe_ratio']:.2f}"
        )


if __name__ == "__main__":
    main()
