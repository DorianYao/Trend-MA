#!/usr/bin/env python3
"""A/B test: does a volume-confirmation entry filter improve 2026 results?

Controlled experiment — identical params across the whole pool, the ONLY thing
that changes is the volume filter (off vs volume >= volume_ma * mult). Evaluated
on 2026-01-01 ~ now only. Uses cached data; funding uses the constant fallback.

Run: python3 scripts/run_volume_2026.py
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
    TREND_MA_POOL_2026_START, OUTPUT_DIR,
)
from backtest.metrics import compute_period_metrics
from backtest.trend_ma_engine import TrendMAEngine
from backtest.trend_ma_runner import load_data
from strategy.trend_ma_strategy import TrendMAConfig

# Fixed params for the controlled A/B (no lower_tf confirm -> fast & comparable).
BASE = dict(fast_period=7, slow_period=20, wait_bars=1, leverage=2)
VARIANTS = [
    ("vol_off", False, 0.0),
    ("vol_x1.0", True, 1.0),
    ("vol_x1.5", True, 1.5),
    ("vol_x2.0", True, 2.0),
]
START = TREND_MA_POOL_2026_START


def _cfg(use_vol: bool, mult: float) -> TrendMAConfig:
    return TrendMAConfig(
        **BASE,
        use_volume_filter=use_vol,
        volume_mult=mult,
    )


def main() -> None:
    out = OUTPUT_DIR / "volume_2026"
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 64)
    print("  成交量过滤 A/B 测试 — 2026 样本，固定参数 EMA7/SMA20 wait1 2x")
    print(f"  变体: {[v[0] for v in VARIANTS]} | 区间: {START} ~ 今")
    print("=" * 64)

    rows: list[dict] = []
    for group_key, group_cfg in TREND_MA_POOL_GROUPS.items():
        for symbol, data_start in group_cfg["symbols"].items():
            for interval in group_cfg["intervals"]:
                try:
                    df = load_data(symbol, interval, data_start)
                except Exception as exc:
                    print(f"  [{symbol} {interval}] SKIP — {exc}")
                    continue
                bpy = TREND_MA_BARS_PER_YEAR[interval]
                if len(df[df.index >= pd.Timestamp(START)]) < 2:
                    continue

                for vname, use_vol, mult in VARIANTS:
                    res = TrendMAEngine(
                        _cfg(use_vol, mult), slippage_pct=SLIPPAGE_PCT,
                    ).run(df)
                    m = compute_period_metrics(res, START, bars_per_year=bpy)
                    rows.append({
                        "group": group_key, "symbol": symbol, "interval": interval,
                        "variant": vname,
                        "return": m["total_return"], "sharpe": m["sharpe_ratio"],
                        "max_dd": m["max_drawdown"], "trades": m["total_trades"],
                    })
                base = next(r for r in rows[-len(VARIANTS):] if r["variant"] == "vol_off")
                print(f"  [{symbol:13s} {interval:3s}] "
                      + " | ".join(
                          f"{r['variant']}: {r['return']:+.1%} S{r['sharpe']:.2f} t{int(r['trades'])}"
                          for r in rows[-len(VARIANTS):]
                      ))

    df_all = pd.DataFrame(rows)
    df_all.to_csv(out / "volume_2026.csv", index=False)
    _summarize(df_all, out / "volume_2026.md")


def _summarize(df: pd.DataFrame, path: Path) -> None:
    if df.empty:
        print("No results.")
        return

    lines = ["# 成交量过滤 A/B — 2026 样本外", "",
             f"固定参数 EMA7/SMA20 wait_1 2x，唯一变量为成交量过滤。区间 {START} ~ 今。", "",
             "## 各变体汇总", "",
             "| 变体 | 盈利组数 | 平均收益 | 平均Sharpe | 平均回撤 | 平均交易 | 总交易 |",
             "|------|----------|----------|------------|----------|----------|--------|"]

    summary = {}
    for v in [x[0] for x in VARIANTS]:
        sub = df[df["variant"] == v]
        n_pos = int((sub["return"] > 0).sum())
        sharpes = sub["sharpe"].replace([np.inf, -np.inf], np.nan).dropna()
        summary[v] = sub
        lines.append(
            f"| {v} | {n_pos}/{len(sub)} | {sub['return'].mean():+.2%} | "
            f"{sharpes.mean():.2f} | {sub['max_dd'].mean():.2%} | "
            f"{sub['trades'].mean():.1f} | {int(sub['trades'].sum())} |"
        )

    # Per-symbol delta vs vol_off for the best volume variant by mean Sharpe.
    base = summary["vol_off"].set_index(["symbol", "interval"])
    lines += ["", "## 相对 vol_off 的增量（按平均 Sharpe 选最优成交量变体）", ""]
    vol_variants = [x[0] for x in VARIANTS if x[1]]
    best_v = max(
        vol_variants,
        key=lambda v: summary[v]["sharpe"].replace([np.inf, -np.inf], np.nan).mean(),
    )
    lines.append(f"最优成交量变体：**{best_v}**")
    lines += ["", "| 币种 | 周期 | off收益 | off Sharpe | off交易 | "
              f"{best_v}收益 | {best_v} Sharpe | {best_v}交易 | Δ收益 | ΔSharpe |",
              "|------|------|---------|------------|---------|---------|-----------|-----------|-------|--------|"]
    cur = summary[best_v].set_index(["symbol", "interval"])
    improved = 0
    for key in base.index:
        if key not in cur.index:
            continue
        b, c = base.loc[key], cur.loc[key]
        d_ret = c["return"] - b["return"]
        d_sh = (c["sharpe"] if np.isfinite(c["sharpe"]) else 0) - (b["sharpe"] if np.isfinite(b["sharpe"]) else 0)
        if d_sh > 0:
            improved += 1
        lines.append(
            f"| {key[0]} | {key[1]} | {b['return']:+.1%} | {b['sharpe']:.2f} | {int(b['trades'])} | "
            f"{c['return']:+.1%} | {c['sharpe']:.2f} | {int(c['trades'])} | {d_ret:+.1%} | {d_sh:+.2f} |"
        )
    lines += ["", f"- {best_v} Sharpe 优于 off 的组数：**{improved}/{len(cur)}**", ""]

    path.write_text("\n".join(lines), encoding="utf-8")

    print("\n" + "=" * 64)
    for v in [x[0] for x in VARIANTS]:
        sub = summary[v]
        sharpes = sub["sharpe"].replace([np.inf, -np.inf], np.nan).dropna()
        print(f"  {v:9s}  盈利 {int((sub['return']>0).sum())}/{len(sub)}  "
              f"平均收益 {sub['return'].mean():+.2%}  平均Sharpe {sharpes.mean():.2f}  "
              f"总交易 {int(sub['trades'].sum())}")
    print(f"  报告: {path}")
    print("=" * 64)


if __name__ == "__main__":
    main()
