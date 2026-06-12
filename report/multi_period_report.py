"""Multi-period markdown report generator."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np

from backtest.runner import PeriodResult
from report.report_generator import ReportGenerator


class MultiPeriodReportGenerator:
    """Generate combined report across multiple backtest periods."""

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self._fmt = ReportGenerator(output_dir)

    def generate(
        self,
        symbol: str,
        period_results: list[PeriodResult],
    ) -> Path:
        lines = [
            f"# {symbol} 双均线策略多周期回测报告",
            "",
            f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"**交易对**: {symbol}",
            f"**时间周期**: 15分钟",
            f"**测试结构**: 按年独立测试 + 三年综合测试",
            "",
            "---",
            "",
            "## 1. 跨周期对比总览",
            "",
            self._yearly_overview_table(period_results),
            "",
            "---",
            "",
            "## 2. 买入持有基准对比",
            "",
            self._buyhold_section(period_results),
            "",
            "---",
            "",
            "## 3. 各周期详细结果",
            "",
        ]

        for pr in period_results:
            lines.extend(self._period_section(pr))

        lines.extend([
            "---",
            "",
            "## 4. 跨周期分析结论",
            "",
            self._cross_period_conclusions(period_results),
            "",
        ])

        path = self.output_dir / "report.md"
        path.write_text("\n".join(lines), encoding="utf-8")
        print(f"Multi-period report saved to {path}")
        return path

    def _yearly_overview_table(self, results: list[PeriodResult]) -> str:
        cols = [
            "周期", "区间", "K线数", "现货最佳收益", "合约最佳收益",
            "现货最佳Sharpe", "合约最佳Sharpe", "现货中位收益", "合约中位收益",
            "买入持有", "现货显著性",
        ]
        rows = []
        for pr in results:
            spot = pr.comparison_df[pr.comparison_df["mode"] == "spot"]
            fut = pr.comparison_df[pr.comparison_df["mode"] == "futures"]
            sig = "是" if pr.stat_test.get("significant_95") else "否"
            rows.append([
                pr.period_label,
                f"{pr.start_date} ~ {pr.end_date}",
                str(pr.spot_bars),
                self._fmt._pct(pr.spot_best.get("total_return")),
                self._fmt._pct(pr.futures_best.get("total_return")),
                self._fmt._num(pr.spot_best.get("sharpe_ratio")),
                self._fmt._num(pr.futures_best.get("sharpe_ratio")),
                self._fmt._pct(spot["total_return"].median() if len(spot) else np.nan),
                self._fmt._pct(fut["total_return"].median() if len(fut) else np.nan),
                self._fmt._pct(pr.buy_hold_return),
                sig,
            ])

        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        body = ["| " + " | ".join(r) + " |" for r in rows]
        return "\n".join([header, sep] + body)

    def _buyhold_section(self, results: list[PeriodResult]) -> str:
        lines = []
        for pr in results:
            spot_ret = pr.spot_best.get("total_return", 0)
            beat_bh = spot_ret > pr.buy_hold_return
            lines.append(
                f"- **{pr.period_label}**: 买入持有 {self._fmt._pct(pr.buy_hold_return)}, "
                f"策略最佳 {self._fmt._pct(spot_ret)} "
                f"({'跑赢' if beat_bh else '跑输'}基准)"
            )
        return "\n".join(lines)

    def _period_section(self, pr: PeriodResult) -> list[str]:
        overfit_spot = pr.wf_spot.get("overfitting", {})
        overfit_fut = pr.wf_futures.get("overfitting", {})

        return [
            f"### {pr.period_label}（{pr.start_date} ~ {pr.end_date}）",
            "",
            f"数据量: {pr.spot_bars} 根 15m K线 | 回测组数: {len(pr.comparison_df)}",
            "",
            "#### 现货最佳",
            "",
            self._fmt._format_series(pr.spot_best),
            "",
            "#### 合约最佳",
            "",
            self._fmt._format_series(pr.futures_best),
            "",
            "#### Walk-Forward",
            "",
            f"- 现货样本外Sharpe: {self._fmt._num(pr.wf_spot.get('avg_oos_sharpe'))}, "
            f"过拟合风险: {overfit_spot.get('overfitting_risk', 'N/A')}",
            f"- 合约样本外Sharpe: {self._fmt._num(pr.wf_futures.get('avg_oos_sharpe'))}, "
            f"过拟合风险: {overfit_fut.get('overfitting_risk', 'N/A')}",
            "",
            "#### Top 5 配置",
            "",
            self._fmt._comparison_table(
                pr.comparison_df.nlargest(5, "total_return")
                if not pr.comparison_df.empty else pd.DataFrame()
            ),
            "",
            f"详细数据: `{pr.period_label}/comparison_results.csv`",
            "",
            "---",
            "",
        ]

    def _cross_period_conclusions(self, results: list[PeriodResult]) -> str:
        yearly = [r for r in results if r.period_label != "三年综合"]
        combined = next((r for r in results if r.period_label == "三年综合"), None)

        spot_returns = [r.spot_best.get("total_return", 0) for r in yearly]
        positive_years = sum(1 for r in spot_returns if r > 0)
        bh_returns = [r.buy_hold_return for r in yearly]
        beat_bh_count = sum(
            1 for r in yearly if r.spot_best.get("total_return", 0) > r.buy_hold_return
        )

        lines = [
            f"1. **年度稳定性**: {positive_years}/{len(yearly)} 个年度现货最佳配置盈利。",
            "",
            f"2. **vs 买入持有**: {beat_bh_count}/{len(yearly)} 个年度跑赢买入持有。",
            "",
        ]

        if combined:
            lines.extend([
                f"3. **三年综合**: 现货最佳 {self._fmt._pct(combined.spot_best.get('total_return'))}, "
                f"合约最佳 {self._fmt._pct(combined.futures_best.get('total_return'))}, "
                f"买入持有 {self._fmt._pct(combined.buy_hold_return)}。",
                "",
            ])

        # Parameter stability
        spot_params = [
            f"EMA{int(r.spot_best.get('short_ma',0))}/{int(r.spot_best.get('long_ma',0))}"
            for r in yearly if not r.spot_best.empty
        ]
        unique_params = len(set(spot_params))
        lines.extend([
            f"4. **参数稳定性**: 各年度现货最优均线为 {', '.join(spot_params)}，"
            f"{'参数一致，稳定性较好' if unique_params <= 2 else '参数差异较大，存在过拟合风险'}。",
            "",
            "5. **实盘建议**: 优先参考三年综合测试与多样本外验证结果；"
            "单年高收益不代表策略可持续，需结合跨年度中位表现综合判断。",
        ])
        return "\n".join(lines)
