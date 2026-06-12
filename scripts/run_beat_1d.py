#!/usr/bin/env python3
"""BEATUSDT 日线专项回测 — 优化趋势均线策略"""

from __future__ import annotations

import sys
import warnings
from datetime import datetime
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import INITIAL_CAPITAL, TAKER_FEE, OUTPUT_DIR
from data.binance_loader import BinanceDataLoader
from backtest.trend_ma_engine import TrendMAEngine
from backtest.metrics import compute_metrics
from strategy.trend_ma_strategy import TrendMAConfig
from report.charts import ChartGenerator

SYMBOL = "BEATUSDT"
INTERVAL = "1d"
START = "2025-11-12"
OUTPUT = OUTPUT_DIR / "archive" / "beat_1d"
BARS_PER_YEAR = 365
LOWER_TF = "1h"

FAST = [5, 7, 8, 10]
SLOW = [15, 20, 25, 30]
WAIT = [0, 1, 2]
LEV = [2, 3]


def _df_to_md(df: pd.DataFrame) -> str:
    cols = df.columns.tolist()
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for row in df.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append(f"{v:.4f}" if abs(v) < 10 else f"{v:.2%}" if "return" in str(cols[len(cells)]).lower() or "rate" in str(cols[len(cells)]).lower() or "drawdown" in str(cols[len(cells)]).lower() else f"{v:.2f}")
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep] + rows)


def run_cfg(df, lower_df, cfg: TrendMAConfig) -> dict | None:
    try:
        res = TrendMAEngine(cfg).run(df, lower_df if cfg.confirm_lower_tf else None)
        m = compute_metrics(res, bars_per_year=BARS_PER_YEAR)
        if m["total_trades"] < 1:
            return None
        return {**m, "result": res, "cfg": cfg}
    except Exception:
        return None


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    print(f"BEATUSDT 日线回测 ({START} ~ latest)\n")

    df = BinanceDataLoader(SYMBOL, INTERVAL).download(START, market="futures")
    lower_df = BinanceDataLoader(SYMBOL, LOWER_TF).download(START, market="futures")
    bh = df["close"].iloc[-1] / df["close"].iloc[0] - 1
    print(f"K线: {len(df)} 根 | 价格 {df['close'].iloc[0]:.4f} → {df['close'].iloc[-1]:.4f}")
    print(f"买入持有: {bh:.2%}\n")

    rows = []
    combos = list(product(FAST, SLOW, WAIT, LEV)) + [
        (f, s, 0, lev) for f, s, lev in product(FAST, SLOW, LEV) if f < s
    ]
    seen = set()
    for fast, slow, wait, lev in combos:
        if fast >= slow:
            continue
        for lower_tf in (False, True):
            key = (fast, slow, wait, lev, lower_tf)
            if key in seen:
                continue
            seen.add(key)
            for use_filters in (True, False):
                cfg = TrendMAConfig(
                    fast_period=fast, slow_period=slow,
                    wait_bars=wait, leverage=lev,
                    confirm_lower_tf=lower_tf,
                    enable_filters=use_filters,
                )
                r = run_cfg(df, lower_df, cfg)
                if r:
                    rows.append({
                        "fast": fast, "slow": slow, "wait": wait,
                        "leverage": lev, "lower_tf": lower_tf,
                        "filters": use_filters,
                        "total_return": r["total_return"],
                        "sharpe_ratio": r["sharpe_ratio"],
                        "max_drawdown": r["max_drawdown"],
                        "win_rate": r["win_rate"],
                        "total_trades": r["total_trades"],
                        "total_fees": r["total_fees"],
                        "final_equity": r["final_equity"],
                    })

    grid = pd.DataFrame(rows)
    grid.to_csv(OUTPUT / "grid_results.csv", index=False)

    if grid.empty:
        print("无有效回测结果（数据量过少）")
        return

    best = grid.loc[grid["sharpe_ratio"].idxmax()]
    cfg = TrendMAConfig(
        fast_period=int(best["fast"]), slow_period=int(best["slow"]),
        wait_bars=int(best["wait"]), leverage=int(best["leverage"]),
        confirm_lower_tf=bool(best["lower_tf"]),
        enable_filters=bool(best["filters"]),
    )
    res = TrendMAEngine(cfg).run(df, lower_df if cfg.confirm_lower_tf else None)
    metrics = compute_metrics(res, bars_per_year=BARS_PER_YEAR)

    charts = ChartGenerator(OUTPUT).generate_all(res, "best")

    # Report
    def pct(v): return f"{v:.2%}"
    confirm = "小周期1h确认" if cfg.confirm_lower_tf else f"等待{cfg.wait_bars}根K线"
    filt = "开启" if best["filters"] else "关闭"

    lines = [
        f"# BEATUSDT 日线回测报告",
        "",
        f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**区间**: {df.index[0].date()} ~ {df.index[-1].date()}（{len(df)} 根日线）",
        f"**买入持有**: {pct(bh)}",
        "",
        "## 最优参数",
        "",
        f"- EMA{cfg.fast_period} / SMA{cfg.slow_period}",
        f"- 杠杆 {cfg.leverage}x | 确认: {confirm} | 震荡过滤: {filt}",
        "",
        "## 绩效",
        "",
        f"| 指标 | 数值 |",
        f"|------|------|",
        f"| 总收益率 | {pct(metrics['total_return'])} |",
        f"| 最大回撤 | {pct(metrics['max_drawdown'])} |",
        f"| Sharpe | {metrics['sharpe_ratio']:.2f} |",
        f"| 胜率 | {pct(metrics['win_rate'])} |",
        f"| 交易次数 | {metrics['total_trades']} |",
        f"| 手续费 | {metrics['total_fees']:.2f} USDT |",
        f"| 期末资金 | {metrics['final_equity']:.2f} USDT |",
        "",
        f"vs 买入持有: {'跑赢' if metrics['total_return'] > bh else '跑输'}（差距 {pct(metrics['total_return'] - bh)}）",
        "",
        "## Top 10 (Sharpe)",
        "",
        _df_to_md(grid.nlargest(10, "sharpe_ratio")),
        "",
        "## 说明",
        "",
        "BEATUSDT 上市约 7 个月，日线仅 200+ 根K线，样本量有限。",
        "开启震荡过滤时可能无交易信号，报告中同时测试了过滤开/关两种情况。",
    ]
    (OUTPUT / "report.md").write_text("\n".join(lines), encoding="utf-8")

    # Summary bar chart
    top = grid.nlargest(8, "sharpe_ratio")
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = [f"E{f}/S{s} {int(l)}x" for f, s, l in zip(top["fast"], top["slow"], top["leverage"])]
    ax.barh(labels, top["total_return"] * 100, color="#2196F3")
    ax.set_xlabel("收益率 (%)")
    ax.set_title("BEATUSDT 日线 Top 8 参数")
    ax.invert_yaxis()
    plt.tight_layout()
    fig.savefig(OUTPUT / "top_params.png", dpi=150)
    plt.close()

    print("=" * 50)
    print(f"最优: EMA{cfg.fast_period}/SMA{cfg.slow_period} {cfg.leverage}x")
    print(f"收益: {metrics['total_return']:.2%}  B&H: {bh:.2%}")
    print(f"Sharpe: {metrics['sharpe_ratio']:.2f}  回撤: {metrics['max_drawdown']:.2%}")
    print(f"交易: {metrics['total_trades']} 笔")
    print(f"报告: {OUTPUT / 'report.md'}")
    print("=" * 50)


if __name__ == "__main__":
    main()
