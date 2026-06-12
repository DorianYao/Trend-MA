#!/usr/bin/env python3
"""
MA99斜率制度 + MA7/MA25 合约策略 — 1小时K线
Run: python3 scripts/run_ma99_slope.py
"""

from __future__ import annotations

import sys
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import INITIAL_CAPITAL, TAKER_FEE, OUTPUT_DIR
from data.binance_loader import BinanceDataLoader
from backtest.ma99_engine import MA99SlopeEngine
from backtest.engine import BacktestResult
from backtest.metrics import compute_metrics, statistical_significance
from report.charts import ChartGenerator

INTERVAL = "1h"
BARS_PER_YEAR = 24 * 365
LEVERAGE = 2
OUTPUT_BASE = OUTPUT_DIR / "archive" / "ma99_slope"

SYMBOL_CONFIG = {
    "BEATUSDT": {"start_date": "2025-11-12"},
    "SNXUSDT": {"start_date": "2020-07-09"},
}


@dataclass
class SymbolResult:
    symbol: str
    start_date: str
    end_date: str
    bars: int
    price_start: float
    price_end: float
    buy_hold_return: float
    result: BacktestResult
    metrics: dict
    stat_test: dict
    chart_paths: dict = field(default_factory=dict)


def run_symbol(symbol: str, cfg: dict) -> SymbolResult:
    loader = BinanceDataLoader(symbol=symbol, interval=INTERVAL)
    df = loader.download(
        start_date=cfg["start_date"], market="futures", force=False
    )

    engine = MA99SlopeEngine(leverage=LEVERAGE)
    result = engine.run(df, symbol)
    metrics = compute_metrics(result, bars_per_year=BARS_PER_YEAR)

    bh_ret = df["close"].iloc[-1] / df["close"].iloc[0] - 1
    bh_returns = df["close"].pct_change().dropna()
    strat_returns = result.equity_curve.pct_change().dropna()
    stat_test = statistical_significance(strat_returns, bh_returns)

    sym_dir = OUTPUT_BASE / symbol.lower().replace("usdt", "")
    chart_gen = ChartGenerator(sym_dir)
    chart_paths = chart_gen.generate_all(result, "ma99")

    return SymbolResult(
        symbol=symbol,
        start_date=str(df.index[0].date()),
        end_date=str(df.index[-1].date()),
        bars=len(df),
        price_start=df["close"].iloc[0],
        price_end=df["close"].iloc[-1],
        buy_hold_return=bh_ret,
        result=result,
        metrics=metrics,
        stat_test=stat_test,
        chart_paths=chart_paths,
    )


def plot_comparison(results: list[SymbolResult], output_dir: Path) -> None:
    labels = [r.symbol.replace("USDT", "") for r in results]
    strat = [r.metrics["total_return"] * 100 for r in results]
    bh = [r.buy_hold_return * 100 for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = range(len(labels))
    w = 0.35

    axes[0].bar([i - w / 2 for i in x], strat, w, label="MA99策略", color="#2196F3")
    axes[0].bar([i + w / 2 for i in x], bh, w, label="买入持有", color="#9E9E9E")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("收益率 (%)")
    axes[0].set_title(f"策略 vs 买入持有 ({LEVERAGE}x 合约)")
    axes[0].legend()
    axes[0].axhline(0, color="black", linewidth=0.5)

    sharpes = [r.metrics.get("sharpe_ratio", 0) for r in results]
    dds = [r.metrics.get("max_drawdown", 0) * 100 for r in results]
    axes[1].bar([i - w / 2 for i in x], sharpes, w, label="Sharpe", color="#4CAF50")
    axes[1].bar([i + w / 2 for i in x], dds, w, label="最大回撤%", color="#F44336")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_title("风险指标")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(output_dir / "comparison.png", dpi=150)
    plt.close(fig)


def generate_report(results: list[SymbolResult], output_dir: Path) -> Path:
    def pct(v):
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "N/A"
        return f"{v:.2%}"

    def num(v):
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "N/A"
        return f"{v:.4f}"

    lines = [
        "# MA99斜率制度 + MA7/MA25 合约策略回测报告",
        "",
        f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 策略规则",
        "",
        "| 项目 | 配置 |",
        "|------|------|",
        "| K线周期 | 1小时 |",
        "| 均线 | SMA7 / SMA25 / SMA99 |",
        f"| 杠杆 | {LEVERAGE}x 全仓合约 |",
        f"| 初始资金 | {INITIAL_CAPITAL:,.0f} USDT |",
        f"| 手续费 | Taker {TAKER_FEE:.2%} |",
        "",
        "### MA99 斜率为正（多头制度）",
        "",
        "1. MA7 上穿 MA25 → **2倍做多**",
        "2. MA7 斜率转负 → **平多 + 2倍做空**",
        "3. MA7 斜率转正 → **平空**",
        "",
        "### MA99 斜率为负（空头制度）",
        "",
        "1. MA7 下穿 MA25 → **2倍做空**",
        "2. MA7 斜率转正 → **平空 + 2倍做多**",
        "3. MA7 斜率转负 → **平多**",
        "",
        "> 斜率定义：当前均线值 > 上一根K线均线值 → 斜率为正，反之为负。",
        "",
        "---",
        "",
        "## 跨币种对比",
        "",
        "| 币种 | 数据区间 | K线数 | 策略收益 | 买入持有 | Sharpe | 最大回撤 | 胜率 | 交易次数 | 爆仓 | vs基准 |",
        "|------|----------|-------|----------|----------|--------|----------|------|----------|------|--------|",
    ]

    for r in results:
        m = r.metrics
        beat = m["total_return"] > r.buy_hold_return
        liq = "是" if m.get("liquidated") else "否"
        lines.append(
            f"| {r.symbol} | {r.start_date} ~ {r.end_date} | {r.bars:,} | "
            f"{pct(m['total_return'])} | {pct(r.buy_hold_return)} | "
            f"{num(m['sharpe_ratio'])} | {pct(m['max_drawdown'])} | "
            f"{pct(m['win_rate'])} | {m['total_trades']} | {liq} | "
            f"{'跑赢' if beat else '跑输'} |"
        )

    lines.extend(["", "---", ""])

    for r in results:
        m = r.metrics
        beat = m["total_return"] > r.buy_hold_return
        sig = "是" if r.stat_test.get("significant_95") else "否"

        # Trade breakdown by exit reason
        reasons: dict[str, int] = {}
        for t in r.result.trades:
            reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1

        lines.extend([
            f"## {r.symbol} 详细结果",
            "",
            f"- **数据区间**: {r.start_date} ~ {r.end_date}（{r.bars:,} 根 1h K线，合约）",
            f"- **价格**: {r.price_start:.6f} → {r.price_end:.6f} USDT",
            f"- **买入持有**: {pct(r.buy_hold_return)}",
            "",
            "### 策略绩效",
            "",
            f"| 指标 | 数值 |",
            f"|------|------|",
            f"| 总收益率 | {pct(m['total_return'])} |",
            f"| 年化收益率 | {pct(m['annual_return'])} |",
            f"| 最大回撤 | {pct(m['max_drawdown'])} |",
            f"| Sharpe Ratio | {num(m['sharpe_ratio'])} |",
            f"| Sortino Ratio | {num(m['sortino_ratio'])} |",
            f"| Calmar Ratio | {num(m['calmar_ratio'])} |",
            f"| 胜率 | {pct(m['win_rate'])} |",
            f"| 盈亏比 | {num(m['profit_factor'])} |",
            f"| 总交易次数 | {m['total_trades']} |",
            f"| 平均持仓时间 | {num(m['avg_hold_hours'])} 小时 |",
            f"| 手续费总额 | {num(m['total_fees'])} USDT |",
            f"| 期末资金 | {num(m['final_equity'])} USDT |",
            f"| 是否爆仓 | {'是' if m.get('liquidated') else '否'} |",
            "",
            "### 平仓原因分布",
            "",
        ])
        for reason, count in sorted(reasons.items(), key=lambda x: -x[1]):
            lines.append(f"- {reason}: {count} 笔")
        lines.extend([
            "",
            "### 统计检验",
            "",
            f"- **vs 买入持有**: {'跑赢' if beat else '跑输'}（差距 {pct(m['total_return'] - r.buy_hold_return)}）",
            f"- **统计显著性**: {sig}（p={num(r.stat_test.get('p_value'))}）",
            "",
            "### 图表",
            "",
        ])

        for key, label in {
            "price_ma": "价格+均线", "signals": "买卖点",
            "equity": "资金曲线", "drawdown": "回撤",
            "pnl_dist": "收益分布", "monthly_heatmap": "月度热力图",
        }.items():
            p = r.chart_paths.get(key)
            if p:
                prefix = r.symbol.lower().replace("usdt", "")
                lines.append(f"![{label}]({prefix}/{p.name})")
                lines.append("")

        lines.extend(["---", ""])

    lines.extend([
        "## 综合结论",
        "",
    ])
    for r in results:
        m = r.metrics
        beat = m["total_return"] > r.buy_hold_return
        lines.append(
            f"- **{r.symbol}**: 策略 {pct(m['total_return'])} vs 持有 {pct(r.buy_hold_return)}，"
            f"{'跑赢' if beat else '跑输'}；{m['total_trades']} 笔交易，"
            f"回撤 {pct(m['max_drawdown'])}"
            f"{'' if not m.get('liquidated') else '（已爆仓）'}"
        )

    lines.extend([
        "",
        "MA99 斜率制度通过长期趋势方向过滤开仓方向，"
        "MA7 斜率变化驱动持仓管理和多空翻转，"
        "在趋势明确时顺势交易，在短期反转时快速调头。",
        "",
        "> 免责声明：历史回测不代表未来表现，不构成投资建议。",
    ])

    path = output_dir / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report saved to {path}")
    return path


def main():
    print("=" * 60)
    print(f"  MA99 Slope Regime Strategy — 1H Futures {LEVERAGE}x")
    print("=" * 60)

    OUTPUT_BASE.mkdir(parents=True, exist_ok=True)
    results: list[SymbolResult] = []

    for symbol, cfg in SYMBOL_CONFIG.items():
        print(f"\n>>> {symbol} futures ({cfg['start_date']} ~ latest)...", flush=True)
        sr = run_symbol(symbol, cfg)
        results.append(sr)
        m = sr.metrics
        print(f"    Bars: {sr.bars:,}  Return: {m['total_return']:.2%}  "
              f"B&H: {sr.buy_hold_return:.2%}  Trades: {m['total_trades']}  "
              f"Liq: {m.get('liquidated', False)}")

    plot_comparison(results, OUTPUT_BASE)
    report_path = generate_report(results, OUTPUT_BASE)

    rows = [{
        "symbol": r.symbol, "start": r.start_date, "end": r.end_date,
        "bars": r.bars, "strategy_return": r.metrics["total_return"],
        "buy_hold_return": r.buy_hold_return,
        "sharpe": r.metrics["sharpe_ratio"],
        "max_drawdown": r.metrics["max_drawdown"],
        "win_rate": r.metrics["win_rate"],
        "total_trades": r.metrics["total_trades"],
        "total_fees": r.metrics["total_fees"],
        "final_equity": r.metrics["final_equity"],
        "liquidated": r.metrics.get("liquidated", False),
    } for r in results]
    pd.DataFrame(rows).to_csv(OUTPUT_BASE / "summary.csv", index=False)

    print("\n" + "=" * 60)
    for r in results:
        print(f"  {r.symbol:10s}  Strategy: {r.metrics['total_return']:8.2%}  "
              f"B&H: {r.buy_hold_return:8.2%}")
    print(f"\n  Report: {report_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
