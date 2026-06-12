"""Report generation for Trend MA strategy."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from config import INITIAL_CAPITAL, TAKER_FEE
from backtest.trend_ma_types import RunResult


def plot_summary(results: list[RunResult], path: Path) -> None:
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
    ax.set_title("趋势均线策略 — 各币种/周期最优参数")
    ax.legend()
    ax.axhline(0, color="black", linewidth=0.5)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def generate_report(
    all_grids: dict, best_runs: list[RunResult], path: Path,
) -> None:
    def pct(v):
        return "N/A" if pd.isna(v) else f"{v:.2%}"

    def num(v):
        return "N/A" if pd.isna(v) else f"{v:.4f}"

    lines = [
        "# 趋势均线策略回测报告",
        "",
        f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 策略说明",
        "",
        "### 核心规则",
        "",
        "- **趋势判断**: 收盘价在慢线之上 = 上行，之下 = 下行",
        "- **快线**: EMA（可优化） | **慢线**: SMA（可优化）",
        "- **上行**: 快线上穿慢线 → 做多；快线斜率转负 → 减仓50%",
        "- **下行**: 快线下穿慢线 → 做空；快线斜率转正 → 减仓50%",
        "- **走势反转**: 价格跌破/突破慢线 → 全部平仓",
        "- **斜率回转**: 减仓后斜率恢复 → 回补50%仓位",
        "",
        "### 过滤器（震荡识别）",
        "",
        "| 过滤器 | 规则 |",
        "|--------|------|",
        "| ADX | < 25 暂停开仓 |",
        "| 布林带收口 | 宽度处于历史低25%分位 |",
        "| MA慢线走平 | 斜率标准差极低 → 缠绕震荡 |",
        "",
        "### 确认机制",
        "",
        "- 交叉后等待 0/1/2 根K线，或小周期确认（1h→15m 等）",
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
        "| 币种 | 周期 | 快线 | 慢线 | 杠杆 | 确认 | 收益 | 持有 | Sharpe | 回撤 | 交易数 |",
        "|------|------|------|------|------|------|------|------|--------|------|--------|",
    ]

    for r in best_runs:
        m, c = r.metrics, r.cfg
        lines.append(
            f"| {r.symbol} | {r.interval} | EMA{c.fast_period} | "
            f"SMA{c.slow_period} | {c.leverage}x | {r.confirm_mode} | "
            f"{pct(m['total_return'])} | {pct(r.buy_hold)} | "
            f"{num(m['sharpe_ratio'])} | {pct(m['max_drawdown'])} | "
            f"{m['total_trades']} |"
        )

    lines.extend(["", "---", ""])

    for r in best_runs:
        m, c = r.metrics, r.cfg
        grid = all_grids.get(f"{r.symbol}_{r.interval}", pd.DataFrame())
        reasons: dict[str, int] = {}
        for t in r.result.trades:
            reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1

        lines.extend([
            f"## {r.symbol} — {r.interval}",
            "",
            f"**最优参数**: EMA{c.fast_period} / SMA{c.slow_period}, "
            f"{c.leverage}x, 确认={r.confirm_mode}",
            "",
            f"| 总收益 | {pct(m['total_return'])} | Sharpe | {num(m['sharpe_ratio'])} |",
            f"| 最大回撤 | {pct(m['max_drawdown'])} | 胜率 | {pct(m['win_rate'])} |",
            f"| 交易次数 | {m['total_trades']} | 买入持有 | {pct(r.buy_hold)} |",
            "",
            "**平仓原因**: " + ", ".join(
                f"{k}={v}" for k, v in sorted(reasons.items(), key=lambda x: -x[1])
            ),
            "",
        ])

        if not grid.empty:
            lines.append("**Top 5 参数 (by Sharpe)**:")
            lines.append("")
            for _, row in grid.nlargest(5, "sharpe_ratio").iterrows():
                lines.append(
                    f"- EMA{int(row['fast'])}/SMA{int(row['slow'])} "
                    f"{int(row['leverage'])}x wait={int(row['wait'])} → "
                    f"{pct(row['total_return'])}, Sharpe {num(row['sharpe_ratio'])}"
                )
            lines.append("")
        lines.extend(["---", ""])

    lines.extend([
        "## 综合结论",
        "",
        "> 免责声明：历史回测不代表未来表现，不构成投资建议。",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report: {path}")
