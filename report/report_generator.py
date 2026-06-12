"""Markdown report generation."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np

from backtest.engine import BacktestResult
from backtest.metrics import statistical_significance


class ReportGenerator:
    """Generate comprehensive markdown backtest report."""

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)

    def generate(
        self,
        comparison_df: pd.DataFrame,
        spot_best: pd.Series,
        futures_best: pd.Series,
        spot_grid: pd.DataFrame,
        futures_grid: pd.DataFrame,
        wf_spot: dict,
        wf_futures: dict,
        stat_test: dict,
        chart_paths: dict[str, Path],
        spot_result: BacktestResult | None = None,
        futures_result: BacktestResult | None = None,
        symbol: str = "BEATUSDT",
        start_date: str = "2025-11-18",
    ) -> Path:
        lines = [
            f"# BEATUSDT 双均线策略回测报告",
            "",
            f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"**交易对**: {symbol}",
            f"**时间周期**: 15分钟",
            f"**回测区间**: {start_date} 至最新",
            "",
            "---",
            "",
            "## 1. 执行摘要",
            "",
            self._summary_section(spot_best, futures_best),
            "",
            "---",
            "",
            "## 2. 现货模式最佳参数",
            "",
            self._format_series(spot_best),
            "",
            "---",
            "",
            "## 3. 合约模式最佳参数",
            "",
            self._format_series(futures_best),
            "",
            "---",
            "",
            "## 4. 网格搜索最优参数",
            "",
            "### 4.1 现货 - 收益率最高",
            "",
            self._format_series(
                spot_grid.loc[spot_grid["total_return"].idxmax()]
                if not spot_grid.empty else pd.Series()
            ),
            "",
            "### 4.2 现货 - Sharpe最高",
            "",
            self._format_series(
                spot_grid.loc[spot_grid["sharpe_ratio"].idxmax()]
                if not spot_grid.empty and spot_grid["sharpe_ratio"].notna().any()
                else pd.Series()
            ),
            "",
            "### 4.3 现货 - 回撤最低",
            "",
            self._format_series(
                spot_grid.loc[spot_grid["max_drawdown"].idxmin()]
                if not spot_grid.empty else pd.Series()
            ),
            "",
            "### 4.4 合约 - 收益率最高",
            "",
            self._format_series(
                futures_grid.loc[futures_grid["total_return"].idxmax()]
                if not futures_grid.empty else pd.Series()
            ),
            "",
            "### 4.5 合约 - Sharpe最高",
            "",
            self._format_series(
                futures_grid.loc[futures_grid["sharpe_ratio"].idxmax()]
                if not futures_grid.empty and futures_grid["sharpe_ratio"].notna().any()
                else pd.Series()
            ),
            "",
            "---",
            "",
            "## 5. 各方案对比表",
            "",
            self._comparison_table(comparison_df),
            "",
            "---",
            "",
            "## 6. 最佳配置详情",
            "",
            "### 6.1 最佳杠杆倍数",
            "",
            self._best_leverage_section(comparison_df),
            "",
            "### 6.2 最佳止盈止损方案",
            "",
            self._best_risk_section(comparison_df),
            "",
            "### 6.3 最佳过滤器组合",
            "",
            self._best_filter_section(comparison_df),
            "",
            "---",
            "",
            "## 7. Walk-Forward Analysis",
            "",
            self._wf_section(wf_spot, wf_futures),
            "",
            "---",
            "",
            "## 8. 统计显著性分析",
            "",
            self._stat_section(stat_test),
            "",
            "---",
            "",
            "## 9. 过拟合风险评估",
            "",
            self._overfit_section(wf_spot, wf_futures),
            "",
            "---",
            "",
            "## 10. 图表",
            "",
            self._charts_section(chart_paths),
            "",
            "---",
            "",
            "## 11. 回测结论",
            "",
            self._conclusions(
                spot_best, futures_best, comparison_df, wf_spot, stat_test
            ),
            "",
        ]

        report_path = self.output_dir / "report.md"
        report_path.write_text("\n".join(lines), encoding="utf-8")
        print(f"Report saved to {report_path}")
        return report_path

    def _summary_section(self, spot_best, futures_best) -> str:
        spot_ret = spot_best.get("total_return", np.nan)
        fut_ret = futures_best.get("total_return", np.nan)
        return (
            f"- **现货最佳收益率**: {self._pct(spot_ret)}\n"
            f"- **合约最佳收益率**: {self._pct(fut_ret)}\n"
            f"- **现货最佳参数**: {self._params_str(spot_best)}\n"
            f"- **合约最佳参数**: {self._params_str(futures_best)}"
        )

    def _format_series(self, s: pd.Series) -> str:
        if s.empty:
            return "*无数据*"
        metrics = [
            ("短均线", s.get("short_ma", "N/A")),
            ("长均线", s.get("long_ma", "N/A")),
            ("均线类型", s.get("ma_type", "N/A")),
            ("模式", s.get("mode", "N/A")),
            ("杠杆", s.get("leverage", 1)),
            ("风控方案", s.get("risk_scheme", "N/A")),
            ("过滤器", s.get("filters", "none")),
            ("总收益率", self._pct(s.get("total_return"))),
            ("年化收益率", self._pct(s.get("annual_return"))),
            ("最大回撤", self._pct(s.get("max_drawdown"))),
            ("Sharpe Ratio", self._num(s.get("sharpe_ratio"))),
            ("Sortino Ratio", self._num(s.get("sortino_ratio"))),
            ("Calmar Ratio", self._num(s.get("calmar_ratio"))),
            ("胜率", self._pct(s.get("win_rate"))),
            ("盈亏比", self._num(s.get("profit_factor"))),
            ("总交易次数", s.get("total_trades", 0)),
            ("平均持仓时间(h)", self._num(s.get("avg_hold_hours"))),
            ("手续费总额", self._num(s.get("total_fees"))),
        ]
        return "\n".join(f"- **{k}**: {v}" for k, v in metrics)

    def _comparison_table(self, df: pd.DataFrame) -> str:
        if df.empty:
            return "*无对比数据*"

        # Top 20 by total return
        top = df.nlargest(20, "total_return")
        cols = [
            "mode", "short_ma", "long_ma", "ma_type", "leverage",
            "risk_scheme", "filters", "total_return", "sharpe_ratio",
            "max_drawdown", "win_rate", "total_trades",
        ]
        top = top[cols].copy()
        top["total_return"] = top["total_return"].apply(lambda x: f"{x:.2%}")
        top["max_drawdown"] = top["max_drawdown"].apply(lambda x: f"{x:.2%}")
        top["win_rate"] = top["win_rate"].apply(lambda x: f"{x:.2%}")
        top["sharpe_ratio"] = top["sharpe_ratio"].apply(lambda x: f"{x:.2f}")

        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        rows = [
            "| " + " | ".join(str(v) for v in row) + " |"
            for row in top.values
        ]
        return "\n".join([header, sep] + rows)

    def _best_leverage_section(self, df: pd.DataFrame) -> str:
        fut = df[df["mode"] == "futures"]
        if fut.empty:
            return "*无合约数据*"
        best_per_lev = []
        for lev in sorted(fut["leverage"].unique()):
            sub = fut[fut["leverage"] == lev]
            best = sub.loc[sub["total_return"].idxmax()]
            best_per_lev.append(
                f"- **{lev}x**: 收益率 {self._pct(best['total_return'])}, "
                f"Sharpe {self._num(best['sharpe_ratio'])}, "
                f"回撤 {self._pct(best['max_drawdown'])}"
            )
        overall = fut.loc[fut["total_return"].idxmax()]
        best_per_lev.append(
            f"\n**综合最佳杠杆**: {overall['leverage']}x"
        )
        return "\n".join(best_per_lev)

    def _best_risk_section(self, df: pd.DataFrame) -> str:
        lines = []
        for scheme in sorted(df["risk_scheme"].unique()):
            sub = df[df["risk_scheme"] == scheme]
            best = sub.loc[sub["total_return"].idxmax()]
            lines.append(
                f"- **方案{scheme}**: 收益率 {self._pct(best['total_return'])}, "
                f"Sharpe {self._num(best['sharpe_ratio'])}, "
                f"回撤 {self._pct(best['max_drawdown'])}"
            )
        overall = df.loc[df["total_return"].idxmax()]
        lines.append(f"\n**综合最佳风控**: 方案{overall['risk_scheme']}")
        return "\n".join(lines)

    def _best_filter_section(self, df: pd.DataFrame) -> str:
        lines = []
        for filt in sorted(df["filters"].unique()):
            sub = df[df["filters"] == filt]
            best = sub.loc[sub["total_return"].idxmax()]
            lines.append(
                f"- **{filt}**: 收益率 {self._pct(best['total_return'])}, "
                f"Sharpe {self._num(best['sharpe_ratio'])}, "
                f"交易次数 {best['total_trades']}"
            )
        overall = df.loc[df["total_return"].idxmax()]
        lines.append(f"\n**综合最佳过滤器**: {overall['filters']}")
        return "\n".join(lines)

    def _wf_section(self, wf_spot: dict, wf_futures: dict) -> str:
        lines = ["### 现货 Walk-Forward", ""]
        lines.append(self._wf_detail(wf_spot))
        lines.extend(["", "### 合约 Walk-Forward", ""])
        lines.append(self._wf_detail(wf_futures))
        return "\n".join(lines)

    def _wf_detail(self, wf: dict) -> str:
        if wf.get("windows", 0) == 0:
            return "*数据不足，无法执行 Walk-Forward 分析*"
        overfit = wf.get("overfitting", {})
        return (
            f"- **窗口数**: {wf['windows']}\n"
            f"- **平均样本外收益率**: {self._pct(wf.get('avg_oos_return'))}\n"
            f"- **平均样本外 Sharpe**: {self._num(wf.get('avg_oos_sharpe'))}\n"
            f"- **平均样本内 Sharpe**: {self._num(wf.get('avg_is_sharpe'))}\n"
            f"- **盈利窗口占比**: "
            f"{wf.get('oos_positive_windows', 0)}/{wf['windows']}\n"
            f"- **Sharpe 衰减**: {self._pct(overfit.get('sharpe_degradation'))}\n"
            f"- **过拟合风险**: {overfit.get('overfitting_risk', 'N/A')}"
        )

    def _stat_section(self, stat: dict) -> str:
        return (
            f"- **t统计量**: {self._num(stat.get('t_stat'))}\n"
            f"- **p值**: {self._num(stat.get('p_value'))}\n"
            f"- **95%置信区间**: "
            f"[{self._num(stat.get('ci_95_low'))}, {self._num(stat.get('ci_95_high'))}]\n"
            f"- **统计显著 (α=0.05)**: "
            f"{'是' if stat.get('significant_95') else '否'}\n"
            f"- **超额收益均值**: {self._num(stat.get('excess_return_mean'))}"
        )

    def _overfit_section(self, wf_spot: dict, wf_futures: dict) -> str:
        spot_of = wf_spot.get("overfitting", {})
        fut_of = wf_futures.get("overfitting", {})
        return (
            f"### 现货\n"
            f"- 样本内 Sharpe: {self._num(spot_of.get('in_sample_sharpe'))}\n"
            f"- 样本外 Sharpe: {self._num(spot_of.get('out_sample_sharpe'))}\n"
            f"- 过拟合风险: **{spot_of.get('overfitting_risk', 'N/A')}**\n\n"
            f"### 合约\n"
            f"- 样本内 Sharpe: {self._num(fut_of.get('in_sample_sharpe'))}\n"
            f"- 样本外 Sharpe: {self._num(fut_of.get('out_sample_sharpe'))}\n"
            f"- 过拟合风险: **{fut_of.get('overfitting_risk', 'N/A')}**\n\n"
            f"**评估说明**: Sharpe 衰减超过 50% 视为高过拟合风险，"
            f"25%-50% 为中等风险，低于 25% 为低风险。"
        )

    def _charts_section(self, paths: dict) -> str:
        labels = {
            "price_ma": "价格 + 均线图",
            "signals": "买卖点标记图",
            "equity": "资金曲线图",
            "drawdown": "回撤曲线图",
            "pnl_dist": "收益分布图",
            "monthly_heatmap": "月度收益热力图",
            "comparison_return": "收益率对比图",
            "comparison_sharpe": "Sharpe对比图",
        }
        lines = []
        for key, label in labels.items():
            if key in paths:
                p = paths[key]
                lines.append(f"### {label}")
                lines.append(f"![{label}]({p.name})")
                lines.append("")
        return "\n".join(lines)

    def _conclusions(self, spot_best, futures_best, comparison_df, wf_spot, stat_test):
        spot_ret = spot_best.get("total_return", 0)
        fut_ret = futures_best.get("total_return", 0)
        significant = stat_test.get("significant_95", False)
        overfit_risk = wf_spot.get("overfitting", {}).get("overfitting_risk", "unknown")

        conclusions = [
            "1. **策略有效性**: "
            + ("策略超额收益具有统计显著性。" if significant
               else "策略超额收益未通过统计显著性检验，需谨慎对待结果。"),
            "",
            f"2. **现货 vs 合约**: "
            f"现货最佳收益率 {self._pct(spot_ret)}，"
            f"合约最佳收益率 {self._pct(fut_ret)}。"
            + ("合约杠杆放大了收益。" if fut_ret > spot_ret
               else "现货模式表现更稳健。"),
            "",
            f"3. **过拟合风险**: 样本外验证显示过拟合风险为 **{overfit_risk}**。",
            "",
            "4. **EMA vs SMA**: 在15分钟加密货币级别，"
            "EMA组合通常对价格变化响应更快，建议优先使用EMA参数。",
            "",
            "5. **过滤器效果**: 成交量和ADX过滤器可减少假信号但可能降低交易频率；"
            "EMA200趋势过滤器有助于顺势交易。",
            "",
            "6. **风控建议**: ATR动态止损（方案D）在波动较大的加密货币市场中"
            "通常比固定百分比止损更适应市场节奏。",
            "",
            "7. **实盘建议**: 建议从低杠杆（1-2x）起步，"
            "结合趋势过滤器，并严格控制单笔风险。",
        ]
        return "\n".join(conclusions)

    @staticmethod
    def _pct(v) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "N/A"
        return f"{v:.2%}"

    @staticmethod
    def _num(v) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "N/A"
        return f"{v:.4f}"

    @staticmethod
    def _params_str(s: pd.Series) -> str:
        if s.empty:
            return "N/A"
        return (
            f"{s.get('ma_type', 'EMA')}{s.get('short_ma')}/{s.get('long_ma')} "
            f"方案{s.get('risk_scheme', 'A')} "
            f"过滤器={s.get('filters', 'none')}"
        )
