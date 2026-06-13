#!/usr/bin/env python3
"""
2026 盈利币种二次验证 — 固定最优参数 + 实盘补丁
Run: python3 scripts/run_pool_2026.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backtest.pool_2026_runner import run_pool_2026_backtest
from config import TREND_MA_POOL_2026_OUTPUT_DIR, TREND_MA_POOL_2026_START


def main():
    print("=" * 60)
    print("  趋势均线 — 2026 样本外验证（参数仅用 < 2026 数据选取）")
    print(f"  选参区间: < {TREND_MA_POOL_2026_START} | 输出: {TREND_MA_POOL_2026_OUTPUT_DIR}/")
    print("=" * 60)

    results = run_pool_2026_backtest(compare_baseline=True, reselect_pre_period=True)
    patched = [r for r in results if r.patched]

    print("\n" + "=" * 60)
    print(f"  完成 — Patched 模式 {len(patched)} 组")
    print("=" * 60)
    for r in sorted(patched, key=lambda x: x.metrics["total_return"], reverse=True)[:10]:
        m = r.metrics
        print(
            f"  {r.symbol:14s} {r.interval:4s}  "
            f"{m['total_return']:8.2%}  Sharpe {m['sharpe_ratio']:.2f}  "
            f"trades={m['total_trades']}"
        )


if __name__ == "__main__":
    main()
