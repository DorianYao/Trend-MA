#!/usr/bin/env python3
"""2026 comparison: ATR sizing vs full sizing vs aggressive (10x pyramiding).

Three variants on identical signals, evaluated on 2026-01-01 ~ now:
  - atr_2x   : ATR risk-based sizing, 2x (current default) - reference
  - full_2x  : ATR sizing OFF (full = all-in x leverage), 2x
  - aggr_10x : aggressive preset - full sizing, 10x, pyramiding + trailing stop

Answers "关闭 ATR 定仓再测" (atr_2x vs full_2x) and shows the aggressive build.
Uses cached data; funding uses the constant fallback (no network).

Run: python3 scripts/run_aggressive_2026.py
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

from config import (
    SLIPPAGE_PCT, TREND_MA_BARS_PER_YEAR, TREND_MA_POOL_GROUPS,
    TREND_MA_POOL_2026_START, TREND_MA_AGGRESSIVE, OUTPUT_DIR,
)
from backtest.metrics import compute_period_metrics
from backtest.trend_ma_engine import TrendMAEngine
from backtest.trend_ma_runner import load_data
from strategy.trend_ma_strategy import TrendMAConfig

START = TREND_MA_POOL_2026_START


def _variants() -> dict[str, TrendMAConfig]:
    return {
        "atr_2x": TrendMAConfig(fast_period=7, slow_period=20, wait_bars=1,
                                leverage=2, sizing_mode="atr"),
        "full_2x": TrendMAConfig(fast_period=7, slow_period=20, wait_bars=1,
                                 leverage=2, sizing_mode="full"),
        "aggr_10x": TrendMAConfig(**TREND_MA_AGGRESSIVE),
    }


def main() -> None:
    out = OUTPUT_DIR / "aggressive_2026"
    out.mkdir(parents=True, exist_ok=True)
    variants = _variants()

    print("=" * 70)
    print("  2026 对比 — ATR定仓 vs 关闭ATR(full) vs 激进(10x金字塔+移动止损)")
    print(f"  区间: {START} ~ 今 | 滑点 {SLIPPAGE_PCT:.4%} + 资金费率")
    print("=" * 70)

    rows: list[dict] = []
    for group_key, group_cfg in TREND_MA_POOL_GROUPS.items():
        for symbol, data_start in group_cfg["symbols"].items():
            for interval in group_cfg["intervals"]:
                try:
                    df = load_data(symbol, interval, data_start)
                except Exception as exc:
                    print(f"  [{symbol} {interval}] SKIP — {exc}")
                    continue
                if len(df[df.index >= pd.Timestamp(START)]) < 2:
                    continue
                bpy = TREND_MA_BARS_PER_YEAR[interval]

                line = f"  [{symbol:13s} {interval:3s}]"
                for vname, cfg in variants.items():
                    res = TrendMAEngine(cfg, slippage_pct=SLIPPAGE_PCT).run(df)
                    m = compute_period_metrics(res, START, bars_per_year=bpy)
                    rows.append({
                        "group": group_key, "symbol": symbol, "interval": interval,
                        "variant": vname, "return": m["total_return"],
                        "sharpe": m["sharpe_ratio"], "max_dd": m["max_drawdown"],
                        "trades": m["total_trades"], "liquidated": res.liquidated,
                    })
                    line += (f"  {vname}: {m['total_return']:+.1%} "
                             f"S{m['sharpe_ratio']:.2f} dd{m['max_drawdown']:.0%}"
                             f"{'!liq' if res.liquidated else ''}")
                print(line, flush=True)

    df_all = pd.DataFrame(rows)
    df_all.to_csv(out / "aggressive_2026.csv", index=False)
    _summarize(df_all, out / "aggressive_2026.md", list(variants))


def _summarize(df: pd.DataFrame, path: Path, vnames: list[str]) -> None:
    if df.empty:
        print("No results.")
        return
    lines = ["# 2026 对比 — ATR定仓 / 关闭ATR / 激进 10x", "",
             f"区间 {START} ~ 今，同一套信号，仅定仓与杠杆/加仓不同。", "",
             "| 变体 | 盈利组 | 平均收益 | 中位收益 | 平均Sharpe | 平均回撤 | 爆仓数 | 总交易 |",
             "|------|--------|----------|----------|------------|----------|--------|--------|"]
    for v in vnames:
        sub = df[df["variant"] == v]
        sh = sub["sharpe"].replace([np.inf, -np.inf], np.nan).dropna()
        lines.append(
            f"| {v} | {int((sub['return']>0).sum())}/{len(sub)} | "
            f"{sub['return'].mean():+.2%} | {sub['return'].median():+.2%} | "
            f"{sh.mean():.2f} | {sub['max_dd'].mean():.2%} | "
            f"{int(sub['liquidated'].sum())} | {int(sub['trades'].sum())} |"
        )
    lines += ["", "## 激进策略逐币（按 2026 收益排序）", "",
              "| 币种 | 周期 | 收益 | Sharpe | 回撤 | 交易 | 爆仓 |",
              "|------|------|------|--------|------|------|------|"]
    aggr = df[df["variant"] == "aggr_10x"].sort_values("return", ascending=False)
    for _, r in aggr.iterrows():
        lines.append(
            f"| {r['symbol']} | {r['interval']} | {r['return']:+.1%} | "
            f"{r['sharpe']:.2f} | {r['max_dd']:.1%} | {int(r['trades'])} | "
            f"{'是' if r['liquidated'] else ''} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")

    print("\n" + "=" * 70)
    for v in vnames:
        sub = df[df["variant"] == v]
        sh = sub["sharpe"].replace([np.inf, -np.inf], np.nan).dropna()
        print(f"  {v:9s}  盈利 {int((sub['return']>0).sum())}/{len(sub)}  "
              f"平均收益 {sub['return'].mean():+.2%}  中位 {sub['return'].median():+.2%}  "
              f"Sharpe {sh.mean():.2f}  爆仓 {int(sub['liquidated'].sum())}")
    print(f"  报告: {path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
