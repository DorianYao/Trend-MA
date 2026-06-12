#!/usr/bin/env python3
"""
优化趋势均线策略 — 多周期 / 多参数回测
Run: python3 scripts/run_trend_ma.py
"""

from __future__ import annotations

import sys
import warnings
from dataclasses import dataclass, field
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
from backtest.engine import BacktestResult
from backtest.metrics import compute_metrics
from strategy.trend_ma_strategy import TrendMAConfig

OUTPUT_BASE = OUTPUT_DIR / "archive" / "trend_ma"

SYMBOLS = {
    "BEATUSDT": "2025-11-12",
    "SNXUSDT": "2020-07-09",
}

INTERVALS = ["1d", "1h", "30m"]
LOWER_TF_MAP = {"1d": "1h", "1h": "15m", "30m": "5m"}
BARS_PER_YEAR = {"1d": 365, "1h": 24 * 365, "30m": 48 * 365}

FAST_PERIODS = [5, 7, 8, 10]
SLOW_PERIODS = [20, 25, 30, 50]
WAIT_BARS = [0, 1, 2]
LEVERAGES = [2, 3]


@dataclass
class RunResult:
    symbol: str
    interval: str
    cfg: TrendMAConfig
    result: BacktestResult
    metrics: dict
    buy_hold: float
    confirm_mode: str


def load_data(symbol: str, interval: str, start: str) -> pd.DataFrame:
    loader = BinanceDataLoader(symbol=symbol, interval=interval)
    return loader.download(start_date=start, market="futures", force=False)


def grid_search(
    df: pd.DataFrame,
    interval: str,
    lower_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    rows = []
    bpy = BARS_PER_YEAR[interval]
    combos = [
        (f, s, w, lev, False)
        for f, s, w, lev in product(FAST_PERIODS, SLOW_PERIODS, WAIT_BARS, LEVERAGES)
        if f < s
    ]
    # Add lower-TF confirm for one representative combo per fast/slow/lev
    for f, s, lev in product(FAST_PERIODS, SLOW_PERIODS, LEVERAGES):
        if f < s and lower_df is not None:
            combos.append((f, s, 0, lev, True))

    total = len(combos)
    for i, (fast, slow, wait, lev, lower_confirm) in enumerate(combos):
        if i % 50 == 0:
            print(f"      grid {i}/{total}...", flush=True)
        cfg = TrendMAConfig(
            fast_period=fast, slow_period=slow,
            wait_bars=wait, leverage=lev,
            confirm_lower_tf=lower_confirm,
        )
        try:
            engine = TrendMAEngine(cfg)
            res = engine.run(df, lower_df if lower_confirm else None)
            m = compute_metrics(res, bars_per_year=bpy)
            if m["total_trades"] < 3:
                continue
            rows.append({
                "fast": fast, "slow": slow, "wait": wait, "leverage": lev,
                "lower_tf_confirm": lower_confirm,
                **m,
            })
        except Exception:
            continue
    return pd.DataFrame(rows)


def pick_best(grid: pd.DataFrame) -> pd.Series:
    if grid.empty:
        return pd.Series(dtype=float)
    valid = grid[grid["sharpe_ratio"].notna() & (grid["total_trades"] >= 5)]
    if valid.empty:
        valid = grid
    return valid.loc[valid["sharpe_ratio"].idxmax()]


def run_best(
    symbol: str, interval: str, start: str, best: pd.Series, df: pd.DataFrame,
    lower_df: pd.DataFrame | None,
) -> RunResult:
    cfg = TrendMAConfig(
        fast_period=int(best["fast"]),
        slow_period=int(best["slow"]),
        wait_bars=int(best["wait"]),
        leverage=int(best["leverage"]),
        confirm_lower_tf=bool(best.get("lower_tf_confirm", False)),
    )
    engine = TrendMAEngine(cfg)
    res = engine.run(df, lower_df if cfg.confirm_lower_tf else None)
    m = compute_metrics(res, bars_per_year=BARS_PER_YEAR[interval])
    bh = df["close"].iloc[-1] / df["close"].iloc[0] - 1
    mode = "lower_tf" if cfg.confirm_lower_tf else f"wait_{cfg.wait_bars}"
    return RunResult(symbol, interval, cfg, res, m, bh, mode)


def plot_summary(results: list[RunResult], path: Path):
    labels = [f"{r.symbol[:3]}\n{r.interval}" for r in results]
    rets = [r.metrics["total_return"] * 100 for r in results]
    bh = [r.buy_hold * 100 for r in results]

    fig, ax = plt.subplots(figsize=(12, 5))
    x = range(len(labels))
    w = 0.35
    ax.bar([i - w / 2 for i in x], rets, w, label="策略", color="#2196F3")
    ax.bar([i + w / 2 for i in x], bh, w, label="买入持有", color="#9E9E9E")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("收益率 (%)")
    ax.set_title("优化趋势均线策略 — 各币种/周期最优参数")
    ax.legend()
    ax.axhline(0, color="black", linewidth=0.5)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def generate_report(
    all_grids: dict, best_runs: list[RunResult], path: Path
):
    def pct(v):
        return "N/A" if pd.isna(v) else f"{v:.2%}"

    def num(v):
        return "N/A" if pd.isna(v) else f"{v:.4f}"

    lines = [
        "# 优化趋势均线策略回测报告",
        "",
        f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 策略说明",
        "",
        "### 核心规则",
        "",
        "- **趋势判断**: 收盘价在慢线(MA25)之上 = 上行，之下 = 下行",
        "- **快线**: EMA7（可优化） | **慢线**: SMA25（可优化）",
        "- **上行**: 快线上穿慢线 → 做多；快线斜率转负 → 减仓50%",
        "- **下行**: 快线下穿慢线 → 做空；快线斜率转正 → 减仓50%",
        "- **走势反转**: 价格跌破/突破慢线 → 全部平仓",
        "- **斜率回转**: 减仓后斜率恢复 → 回补50%仓位（Gemini分批出场）",
        "",
        "### 过滤器（震荡识别）",
        "",
        "| 过滤器 | 规则 |",
        "|--------|------|",
        "| ADX | < 25 暂停开仓 |",
        "| 布林带收口 | 宽度处于历史低25%分位 → 震荡，不操作 |",
        "| MA慢线走平 | 过去20根K线斜率标准差极低 → 缠绕震荡 |",
        "",
        "### 确认机制（Gemini建议）",
        "",
        "- **等待确认**: 交叉后等 0/1/2 根K线再入场",
        "- **小周期确认**: 1h→15m, 1d→1h, 30m→5m 检查价格站稳慢线",
        "",
        "### 风控",
        "",
        f"- 杠杆: 2-3x | 单笔止损: 3% | 全仓止损: 5% | 止盈: 8%",
        f"- 初始资金: {INITIAL_CAPITAL:,.0f} USDT | 手续费: {TAKER_FEE:.2%}",
        "",
        "---",
        "",
        "## 最优参数总览",
        "",
        "| 币种 | 周期 | 快线 | 慢线 | 杠杆 | 确认方式 | 收益 | 持有 | Sharpe | 回撤 | 交易数 |",
        "|------|------|------|------|------|----------|------|------|--------|------|--------|",
    ]

    for r in best_runs:
        m = r.metrics
        c = r.cfg
        lines.append(
            f"| {r.symbol} | {r.interval} | EMA{c.fast_period} | "
            f"SMA{c.slow_period} | {c.leverage}x | {r.confirm_mode} | "
            f"{pct(m['total_return'])} | {pct(r.buy_hold)} | "
            f"{num(m['sharpe_ratio'])} | {pct(m['max_drawdown'])} | "
            f"{m['total_trades']} |"
        )

    lines.extend(["", "---", ""])

    for r in best_runs:
        m = r.metrics
        c = r.cfg
        key = f"{r.symbol}_{r.interval}"
        grid = all_grids.get(key, pd.DataFrame())

        reasons: dict[str, int] = {}
        for t in r.result.trades:
            reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1

        lines.extend([
            f"## {r.symbol} — {r.interval}",
            "",
            f"**最优参数**: EMA{c.fast_period} / SMA{c.slow_period}, "
            f"{c.leverage}x, 确认={r.confirm_mode}",
            "",
            f"| 总收益 | {pct(m['total_return'])} | 年化 | {pct(m['annual_return'])} |",
            f"| 最大回撤 | {pct(m['max_drawdown'])} | Sharpe | {num(m['sharpe_ratio'])} |",
            f"| 胜率 | {pct(m['win_rate'])} | 盈亏比 | {num(m['profit_factor'])} |",
            f"| 交易次数 | {m['total_trades']} | 手续费 | {num(m['total_fees'])} |",
            f"| 买入持有 | {pct(r.buy_hold)} | 期末资金 | {num(m['final_equity'])} |",
            "",
            "**平仓原因**: " + ", ".join(f"{k}={v}" for k, v in sorted(reasons.items(), key=lambda x: -x[1])),
            "",
        ])

        if not grid.empty:
            top5 = grid.nlargest(5, "sharpe_ratio")
            lines.append("**Top 5 参数 (by Sharpe)**:")
            lines.append("")
            lines.append("| fast | slow | wait | lev | lower_tf | return | sharpe | dd | trades |")
            lines.append("|------|------|------|-----|----------|--------|--------|-----|--------|")
            for _, row in top5.iterrows():
                lines.append(
                    f"| {int(row['fast'])} | {int(row['slow'])} | {int(row['wait'])} | "
                    f"{int(row['leverage'])} | {row.get('lower_tf_confirm', False)} | "
                    f"{pct(row['total_return'])} | {num(row['sharpe_ratio'])} | "
                    f"{pct(row['max_drawdown'])} | {int(row['total_trades'])} |"
                )
            lines.append("")

        lines.extend(["---", ""])

    lines.extend([
        "## 综合结论",
        "",
        "### Gemini 建议采纳情况",
        "",
        "1. **EMA快线 + SMA慢线**: 已采用，快线捕捉斜率变化，慢线锚定趋势",
        "2. **收盘价计算MA**: 已采用（未使用开盘价）",
        "3. **分批出场50%**: 斜率反转时先平一半，趋势反转时全平，斜率恢复可回补",
        "4. **ADX/布林带/MA走平**: 三重震荡过滤，减少假信号",
        "5. **交叉确认**: 测试了等待K线和小周期确认两种方案",
        "6. **严格止损**: 单笔3% + 全仓5% + 止盈8%",
        "7. **低杠杆2-3x**: 避免高杠杆爆仓",
        "",
        "### 跨周期观察",
        "",
    ])

    for r in best_runs:
        beat = r.metrics["total_return"] > r.buy_hold
        lines.append(
            f"- **{r.symbol} {r.interval}**: 策略 {pct(r.metrics['total_return'])} vs "
            f"持有 {pct(r.buy_hold)}（{'跑赢' if beat else '跑输'}），"
            f"EMA{r.cfg.fast_period}/SMA{r.cfg.slow_period} {r.cfg.leverage}x"
        )

    lines.extend([
        "",
        "> 免责声明：历史回测不代表未来表现，不构成投资建议。",
    ])

    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report: {path}")


def main():
    print("=" * 60)
    print("  Optimized Trend MA Strategy Backtest")
    print("=" * 60)

    OUTPUT_BASE.mkdir(parents=True, exist_ok=True)
    all_grids: dict[str, pd.DataFrame] = {}
    best_runs: list[RunResult] = []

    for symbol, start in SYMBOLS.items():
        print(f"\n=== {symbol} ===", flush=True)
        data_cache: dict[str, pd.DataFrame] = {}

        for interval in INTERVALS:
            print(f"  [{interval}] loading...", flush=True)
            df = load_data(symbol, interval, start)
            data_cache[interval] = df

            lower_interval = LOWER_TF_MAP.get(interval)
            lower_df = None
            if lower_interval:
                try:
                    lower_df = load_data(symbol, lower_interval, start)
                except Exception:
                    pass

            print(f"  [{interval}] grid search ({len(df)} bars)...", flush=True)
            grid = grid_search(df, interval, lower_df)
            key = f"{symbol}_{interval}"
            all_grids[key] = grid
            grid.to_csv(OUTPUT_BASE / f"grid_{symbol}_{interval}.csv", index=False)

            if grid.empty:
                print(f"  [{interval}] no valid results")
                continue

            best = pick_best(grid)
            run = run_best(symbol, interval, start, best, df, lower_df)
            best_runs.append(run)
            m = run.metrics
            print(
                f"  [{interval}] BEST: EMA{int(best['fast'])}/SMA{int(best['slow'])} "
                f"{int(best['leverage'])}x wait={int(best['wait'])} "
                f"ret={m['total_return']:.2%} sharpe={m['sharpe_ratio']:.2f} "
                f"trades={m['total_trades']}"
            )

    if best_runs:
        plot_summary(best_runs, OUTPUT_BASE / "summary.png")
        generate_report(all_grids, best_runs, OUTPUT_BASE / "report.md")

        summary = [{
            "symbol": r.symbol, "interval": r.interval,
            "fast": r.cfg.fast_period, "slow": r.cfg.slow_period,
            "leverage": r.cfg.leverage, "confirm": r.confirm_mode,
            "return": r.metrics["total_return"], "buy_hold": r.buy_hold,
            "sharpe": r.metrics["sharpe_ratio"],
            "max_dd": r.metrics["max_drawdown"],
            "trades": r.metrics["total_trades"],
        } for r in best_runs]
        pd.DataFrame(summary).to_csv(OUTPUT_BASE / "summary.csv", index=False)

    print("\n" + "=" * 60)
    print("  DONE — output/trend_ma/")
    print("=" * 60)


if __name__ == "__main__":
    main()
