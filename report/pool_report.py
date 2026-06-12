"""Report generation for classified multi-symbol pool backtest."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from config import INITIAL_CAPITAL, TAKER_FEE, TREND_MA_POOL_GROUPS
from backtest.trend_ma_types import PoolRunResult


def plot_group_summary(results: list[PoolRunResult], path: Path) -> None:
    """Bar chart of returns by group."""
    by_group: dict[str, list[float]] = {}
    labels_map = {k: v["label"] for k, v in TREND_MA_POOL_GROUPS.items()}
    for pr in results:
        by_group.setdefault(pr.group, []).append(pr.run.metrics["total_return"] * 100)

    groups = list(TREND_MA_POOL_GROUPS.keys())
    means = [sum(by_group.get(g, [0])) / max(len(by_group.get(g, [1])), 1) for g in groups]
    labels = [labels_map[g] for g in groups]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#1565C0", "#E65100", "#C62828", "#6A1B9A"]
    ax.bar(labels, means, color=colors[: len(labels)])
    ax.set_ylabel("平均收益率 (%)")
    ax.set_title("分层代币池 — 各组平均最优收益")
    ax.axhline(0, color="black", linewidth=0.5)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def generate_pool_report(
    results: list[PoolRunResult],
    all_grids: dict[str, pd.DataFrame],
    path: Path,
    slippage_pct: float = 0.0,
) -> None:
    def pct(v):
        return "N/A" if pd.isna(v) else f"{v:.2%}"

    def num(v):
        return "N/A" if pd.isna(v) else f"{v:.4f}"

    lines = [
        "# 分层代币池回测报告",
        "",
        f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 测试设计",
        "",
        "按币性（市值、波动率、赛道）分类抽样，非随机选币：",
        "",
    ]

    for key, cfg in TREND_MA_POOL_GROUPS.items():
        syms = ", ".join(cfg["symbols"].keys())
        intervals = ", ".join(cfg["intervals"])
        lines.append(f"- **{cfg['label']}** ({key}): {syms}")
        lines.append(f"  - 周期: {intervals}")
        lines.append(f"  - 目的: {cfg['purpose']}")
        lines.append("")

    lines.extend([
        "## 回测成本",
        "",
        f"- 初始资金: {INITIAL_CAPITAL:,.0f} USDT",
        f"- 手续费 (Taker): {TAKER_FEE:.2%}",
        f"- 滑点: {slippage_pct:.4%}",
        "",
        "## 核心指标说明",
        "",
        "- **Max Stagnation Period**: 净值从峰值回落到再次创新高的最长天数",
        "- **Parameter Stability**: 最优参数周围邻居参数的盈利比例（越高越不易过拟合）",
        "",
        "---",
        "",
        "## 全池汇总",
        "",
        "| 分组 | 币种 | 周期 | 参数 | 收益 | Sharpe | 回撤 | 交易 | 停滞(天) | 稳定性 |",
        "|------|------|------|------|------|--------|------|------|----------|--------|",
    ])

    for pr in results:
        r, m, c = pr.run, pr.run.metrics, pr.run.cfg
        lines.append(
            f"| {pr.group_label} | {r.symbol} | {r.interval} | "
            f"EMA{c.fast_period}/SMA{c.slow_period} {c.leverage}x | "
            f"{pct(m['total_return'])} | {num(m['sharpe_ratio'])} | "
            f"{pct(m['max_drawdown'])} | {m['total_trades']} | "
            f"{m['max_stagnation_days']:.0f} | {pr.stability['overfitting_risk']} |"
        )

    lines.extend(["", "---", ""])

    for group_key, group_cfg in TREND_MA_POOL_GROUPS.items():
        group_results = [pr for pr in results if pr.group == group_key]
        if not group_results:
            continue

        lines.extend([
            f"## {group_cfg['label']}",
            "",
            f"**测试目的**: {group_cfg['purpose']}",
            "",
        ])

        rets = [pr.run.metrics["total_return"] for pr in group_results]
        sharpes = [pr.run.metrics["sharpe_ratio"] for pr in group_results]
        stagnations = [pr.run.metrics["max_stagnation_days"] for pr in group_results]
        trades = [pr.run.metrics["total_trades"] for pr in group_results]

        lines.extend([
            f"- 样本数: {len(group_results)}",
            f"- 平均收益: {sum(rets) / len(rets):.2%}",
            f"- 平均 Sharpe: {sum(sharpes) / len(sharpes):.2f}",
            f"- 平均最大停滞: {sum(stagnations) / len(stagnations):.0f} 天",
            f"- 平均交易次数: {sum(trades) / len(trades):.0f}",
            "",
        ])

        if group_key == "chop":
            low_trade = sum(1 for t in trades if t <= 20)
            lines.append(
                f"- 震荡过滤效果: {low_trade}/{len(trades)} 个样本交易次数 ≤ 20"
            )
            lines.append("")

        for pr in group_results:
            r, m, c = pr.run, pr.run.metrics, pr.run.cfg
            grid_key = f"{group_key}_{r.symbol}_{r.interval}"
            lines.extend([
                f"### {r.symbol} — {r.interval}",
                "",
                f"- 最优: EMA{c.fast_period}/SMA{c.slow_period}, {c.leverage}x, {r.confirm_mode}",
                f"- 收益 {pct(m['total_return'])} | 持有 {pct(r.buy_hold)} | Sharpe {num(m['sharpe_ratio'])}",
                f"- 最大停滞 {m['max_stagnation_days']:.0f} 天 ({m['stagnation_episodes']} 次)",
                f"- 参数稳定性: {pr.stability['profitable_neighbors']}/{pr.stability['neighbor_count']} "
                f"邻居盈利 (risk={pr.stability['overfitting_risk']})",
                f"- 热力图: `heatmaps/{group_key}/{r.symbol}_{r.interval}_sharpe.png`",
                "",
            ])

            grid = all_grids.get(grid_key, pd.DataFrame())
            if not grid.empty:
                lines.append("**Top 3 参数 (by Sharpe)**:")
                for _, row in grid.nlargest(3, "sharpe_ratio").iterrows():
                    lines.append(
                        f"- EMA{int(row['fast'])}/SMA{int(row['slow'])} "
                        f"{int(row['leverage'])}x → {pct(row['total_return'])}, "
                        f"Sharpe {num(row['sharpe_ratio'])}"
                    )
                lines.append("")

        lines.extend(["---", ""])

    lines.extend([
        "## 结论提示",
        "",
        "1. **锚定组** 重点看 4h/1h Sharpe 与停滞期，评估是否适合主仓位",
        "2. **Beta 组** 重点看盈亏比与斜率止盈能否锁住暴涨利润",
        "3. **小盘组** 重点看止损触发频率与滑点后的净收益",
        "4. **绞肉机组** 交易次数应极低，否则震荡过滤器失效",
        "",
        "> 免责声明：历史回测不代表未来表现，不构成投资建议。",
    ])

    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Pool report: {path}")
