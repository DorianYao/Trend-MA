"""Report for 2026 YTD pool retest with live-bot patches."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from backtest.pool_2026_runner import Pool2026Result


def generate_pool_2026_report(
    results: list[Pool2026Result],
    path: Path,
    period_start: str = "2026-01-01",
) -> None:
    def pct(v):
        return "N/A" if pd.isna(v) else f"{v:.2%}"

    def num(v):
        return "N/A" if pd.isna(v) else f"{v:.4f}"

    optimal = [r for r in results if r.confirm_variant == "optimal"]
    no_wait = [r for r in results if r.confirm_variant == "no_wait"]
    baseline = [r for r in results if r.confirm_variant == "baseline"]

    lines = [
        "# 2026 盈利币种二次验证报告",
        "",
        f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**测试区间**: {period_start} ~ 今",
        "",
        "## 实盘补丁（optimal / no_wait 均启用 Patched）",
        "",
        "1. **快线斜率平滑**: `(EMA[n-1]+EMA[n]+EMA[n+1])/3` 差分算斜率",
        "2. **单日连续止损熔断**: 连续止损 ≥ 3 次 → 暂停开新仓 48 小时",
        "",
        "### 确认机制对比说明",
        "",
        "| 模式 | 说明 |",
        "|------|------|",
        "| **optimal** | 全池最优确认（wait_0/1/2 或 lower_tf） |",
        "| **no_wait** | **禁用 wait_0/1/2**，改为即时入场；原 lower_tf 配置保留 |",
        "",
        "---",
        "",
        "## Optimal 确认 — 2026 汇总（Patched）",
        "",
        "| 分组 | 币种 | 周期 | 原确认 | 参数 | 2026收益 | Sharpe | 回撤 | 交易 |",
        "|------|------|------|--------|------|----------|--------|------|------|",
    ]

    for r in sorted(optimal, key=lambda x: x.metrics.get("total_return", 0), reverse=True):
        m, c = r.metrics, r.cfg
        lines.append(
            f"| {r.group_label} | {r.symbol} | {r.interval} | {r.original_confirm} | "
            f"EMA{c.fast_period}/SMA{c.slow_period} {c.leverage}x | "
            f"{pct(m['total_return'])} | {num(m['sharpe_ratio'])} | "
            f"{pct(m['max_drawdown'])} | {m['total_trades']} |"
        )

    if no_wait:
        lines.extend([
            "",
            "---",
            "",
            "## 禁用 wait 确认 vs Optimal（2026，Patched）",
            "",
            "no_wait：去掉 wait_0/1/2 延时，金叉/死叉后**立即**尝试入场（lower_tf 不变）。",
            "",
            "| 币种 | 周期 | 原确认 | Optimal收益 | no_wait收益 | Δ收益 | "
            "Optimal Sharpe | no_wait Sharpe | Optimal回撤 | no_wait回撤 | Optimal交易 | no_wait交易 |",
            "|------|------|--------|-------------|-------------|-------|"
            "--------------|----------------|-------------|-------------|-------------|-------------|",
        ])
        by_key: dict[tuple[str, str], dict] = {}
        for r in results:
            if r.confirm_variant not in ("optimal", "no_wait"):
                continue
            key = (r.symbol, r.interval)
            by_key.setdefault(key, {})[r.confirm_variant] = r

        improved_ret = 0
        improved_sharpe = 0
        wait_affected = 0
        for key, pair in sorted(by_key.items()):
            if "optimal" not in pair or "no_wait" not in pair:
                continue
            o, n = pair["optimal"], pair["no_wait"]
            if not o.original_confirm.startswith("wait_"):
                same = (
                    o.metrics["total_return"] == n.metrics["total_return"]
                    and o.metrics["total_trades"] == n.metrics["total_trades"]
                )
                if same:
                    continue
            else:
                wait_affected += 1
            d_ret = n.metrics["total_return"] - o.metrics["total_return"]
            if d_ret > 0:
                improved_ret += 1
            if (n.metrics.get("sharpe_ratio") or 0) > (o.metrics.get("sharpe_ratio") or 0):
                improved_sharpe += 1
            lines.append(
                f"| {key[0]} | {key[1]} | {o.original_confirm} | "
                f"{pct(o.metrics['total_return'])} | {pct(n.metrics['total_return'])} | {pct(d_ret)} | "
                f"{num(o.metrics['sharpe_ratio'])} | {num(n.metrics['sharpe_ratio'])} | "
                f"{pct(o.metrics['max_drawdown'])} | {pct(n.metrics['max_drawdown'])} | "
                f"{o.metrics['total_trades']} | {n.metrics['total_trades']} |"
            )

        lines.extend([
            "",
            f"- 原使用 wait_* 的样本: **{wait_affected}** 组",
            f"- no_wait 收益更高: **{improved_ret}/{len(by_key)}** 组",
            f"- no_wait Sharpe 更高: **{improved_sharpe}/{len(by_key)}** 组",
        ])

        sharpe09_opt = sum(
            1 for r in optimal
            if (r.metrics.get("sharpe_ratio") or 0) > 0.9
        )
        sharpe09_now = sum(
            1 for r in no_wait
            if (r.metrics.get("sharpe_ratio") or 0) > 0.9
        )
        lines.extend([
            "",
            f"- Sharpe > 0.9：optimal **{sharpe09_opt}** 组 → no_wait **{sharpe09_now}** 组",
        ])

    if baseline and optimal:
        lines.extend([
            "",
            "---",
            "",
            "## Baseline vs Optimal Patched（2026）",
            "",
            "| 币种 | 周期 | Baseline | Optimal | Δ收益 |",
            "|------|------|----------|---------|-------|",
        ])
        by_key2: dict[tuple[str, str], dict] = {}
        for r in results:
            key = (r.symbol, r.interval)
            if r.confirm_variant == "baseline":
                by_key2.setdefault(key, {})["baseline"] = r
            elif r.confirm_variant == "optimal":
                by_key2.setdefault(key, {})["optimal"] = r
        for key, pair in sorted(by_key2.items()):
            if "baseline" not in pair or "optimal" not in pair:
                continue
            b, o = pair["baseline"], pair["optimal"]
            lines.append(
                f"| {key[0]} | {key[1]} | {pct(b.metrics['total_return'])} | "
                f"{pct(o.metrics['total_return'])} | "
                f"{pct(o.metrics['total_return'] - b.metrics['total_return'])} |"
            )

    lines.extend(["", "---", "", "## 分组统计（Optimal Patched）", ""])
    groups: dict[str, list[Pool2026Result]] = {}
    for r in optimal:
        groups.setdefault(r.group_label, []).append(r)

    for label, items in groups.items():
        rets = [x.metrics["total_return"] for x in items]
        sharpes = [x.metrics["sharpe_ratio"] for x in items if not pd.isna(x.metrics["sharpe_ratio"])]
        win_2026 = sum(1 for x in rets if x > 0)
        lines.append(f"### {label}")
        lines.append(f"- 样本: {len(items)} | 2026 盈利: {win_2026}/{len(items)}")
        lines.append(f"- 平均 2026 收益: {sum(rets)/len(rets):.2%}")
        if sharpes:
            lines.append(f"- 平均 Sharpe: {sum(sharpes)/len(sharpes):.2f}")
        lines.append("")

    profitable = [r for r in optimal if r.metrics["total_return"] > 0]
    lines.extend([
        "## 结论",
        "",
        f"- Optimal Patched：{len(profitable)}/{len(optimal)} 组 2026 仍盈利",
    ])
    if no_wait:
        profitable_nw = [r for r in no_wait if r.metrics["total_return"] > 0]
        lines.append(
            f"- no_wait Patched：{len(profitable_nw)}/{len(no_wait)} 组 2026 仍盈利"
        )
        lines.append(
            "- wait 延时在 2026 短样本中：若 no_wait 全面更差，说明防骗线有效；"
            "若 no_wait 更优，可考虑实盘去掉 wait 或缩短"
        )
    lines.extend([
        "",
        "> 免责声明：2026 样本较短，不代表未来表现。",
    ])

    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"2026 report: {path}")
