#!/usr/bin/env python3
"""
分层代币池回测 — 15+ 币种分类抽样测试
Run: python3 scripts/run_pool_backtest.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backtest.pool_runner import pool_symbol_count, run_pool_backtest
from config import TREND_MA_POOL_OUTPUT_DIR


def main():
    print("=" * 60)
    print("  趋势均线策略 — 分层代币池回测")
    print(f"  代币数: {pool_symbol_count()} | 输出: {TREND_MA_POOL_OUTPUT_DIR}/")
    print("=" * 60)

    results = run_pool_backtest()

    print("\n" + "=" * 60)
    print(f"  完成 — {len(results)} 组有效结果")
    print("=" * 60)
    for pr in results:
        m = pr.run.metrics
        print(
            f"  [{pr.group_label[:4]}] {pr.run.symbol:10s} {pr.run.interval:4s}  "
            f"{m['total_return']:8.2%}  Sharpe {m['sharpe_ratio']:.2f}  "
            f"停滞 {m['max_stagnation_days']:.0f}d"
        )


if __name__ == "__main__":
    main()
