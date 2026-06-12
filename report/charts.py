"""Chart generation for backtest reports."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns

from backtest.engine import BacktestResult


class ChartGenerator:
    """Generate all required backtest visualization charts."""

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        plt.style.use("seaborn-v0_8-darkgrid")

    def generate_all(
        self,
        result: BacktestResult,
        prefix: str = "best",
    ) -> dict[str, Path]:
        """Generate all 6 chart types."""
        paths = {}
        df = result.signals_df
        if df is None or df.empty:
            return paths

        paths["price_ma"] = self.plot_price_ma(result, f"{prefix}_price_ma")
        paths["signals"] = self.plot_signals(result, f"{prefix}_signals")
        paths["equity"] = self.plot_equity_curve(result, f"{prefix}_equity")
        paths["drawdown"] = self.plot_drawdown(result, f"{prefix}_drawdown")
        paths["pnl_dist"] = self.plot_pnl_distribution(result, f"{prefix}_pnl_dist")
        paths["monthly_heatmap"] = self.plot_monthly_heatmap(
            result, f"{prefix}_monthly_heatmap"
        )
        return paths

    def plot_price_ma(self, result: BacktestResult, name: str) -> Path:
        df = result.signals_df
        fig, ax = plt.subplots(figsize=(16, 8))
        ax.plot(df.index, df["close"], label="Close", linewidth=0.8, alpha=0.9)
        ax.plot(df.index, df["ma_short"], label=f"MA Short ({result.short_ma})", linewidth=1)
        ax.plot(df.index, df["ma_long"], label=f"MA Long ({result.long_ma})", linewidth=1)
        if "ema200" in df.columns:
            ax.plot(df.index, df["ema200"], label="EMA200", linewidth=0.8, alpha=0.6)
        ax.set_title(
            f"BEATUSDT Price & Moving Averages "
            f"({result.ma_type} {result.short_ma}/{result.long_ma})"
        )
        ax.legend()
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        plt.xticks(rotation=45)
        plt.tight_layout()
        path = self.output_dir / f"{name}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def plot_signals(self, result: BacktestResult, name: str) -> Path:
        df = result.signals_df
        fig, ax = plt.subplots(figsize=(16, 8))
        ax.plot(df.index, df["close"], color="gray", linewidth=0.6, alpha=0.7)

        long_entries = df[df["signal_long_entry"]]
        long_exits = df[df["signal_long_exit"]]
        ax.scatter(
            long_entries.index, long_entries["close"],
            marker="^", color="green", s=40, label="Long Entry", zorder=5,
        )
        ax.scatter(
            long_exits.index, long_exits["close"],
            marker="v", color="red", s=40, label="Long Exit", zorder=5,
        )

        if result.mode == "futures":
            short_entries = df[df["signal_short_entry"]]
            short_exits = df[df["signal_short_exit"]]
            ax.scatter(
                short_entries.index, short_entries["close"],
                marker="v", color="orange", s=40, label="Short Entry", zorder=5,
            )
            ax.scatter(
                short_exits.index, short_exits["close"],
                marker="^", color="blue", s=40, label="Short Exit", zorder=5,
            )

        ax.set_title("Trade Signals")
        ax.legend()
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        plt.xticks(rotation=45)
        plt.tight_layout()
        path = self.output_dir / f"{name}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def plot_equity_curve(self, result: BacktestResult, name: str) -> Path:
        eq = result.equity_curve
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=eq.index, y=eq.values, mode="lines",
            name="Equity", line=dict(color="#2196F3", width=2),
        ))
        fig.update_layout(
            title=f"Equity Curve ({result.mode}, {result.ma_type} "
                  f"{result.short_ma}/{result.long_ma})",
            xaxis_title="Date", yaxis_title="Equity (USDT)",
            template="plotly_dark", height=500,
        )
        path = self.output_dir / f"{name}.html"
        fig.write_html(str(path))
        # Also save PNG via matplotlib
        fig2, ax = plt.subplots(figsize=(14, 6))
        ax.plot(eq.index, eq.values, color="#2196F3")
        ax.set_title("Equity Curve")
        ax.set_ylabel("USDT")
        plt.tight_layout()
        png_path = self.output_dir / f"{name}.png"
        fig2.savefig(png_path, dpi=150)
        plt.close(fig2)
        return png_path

    def plot_drawdown(self, result: BacktestResult, name: str) -> Path:
        dd = result.drawdown_curve * 100
        fig, ax = plt.subplots(figsize=(14, 5))
        ax.fill_between(dd.index, dd.values, 0, color="red", alpha=0.4)
        ax.plot(dd.index, dd.values, color="darkred", linewidth=0.8)
        ax.set_title("Drawdown Curve")
        ax.set_ylabel("Drawdown (%)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        plt.xticks(rotation=45)
        plt.tight_layout()
        path = self.output_dir / f"{name}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def plot_pnl_distribution(self, result: BacktestResult, name: str) -> Path:
        pnls = [t.pnl for t in result.trades]
        if not pnls:
            return self.output_dir / f"{name}.png"

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].hist(pnls, bins=30, color="steelblue", edgecolor="white", alpha=0.8)
        axes[0].axvline(0, color="red", linestyle="--")
        axes[0].set_title("PnL Distribution")
        axes[0].set_xlabel("PnL (USDT)")

        cumulative = np.cumsum(pnls)
        axes[1].plot(range(len(cumulative)), cumulative, color="green")
        axes[1].set_title("Cumulative PnL")
        axes[1].set_xlabel("Trade #")

        plt.tight_layout()
        path = self.output_dir / f"{name}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def plot_monthly_heatmap(self, result: BacktestResult, name: str) -> Path:
        eq = result.equity_curve
        if len(eq) < 2:
            return self.output_dir / f"{name}.png"

        monthly = eq.resample("ME").last().pct_change().dropna()
        if monthly.empty:
            return self.output_dir / f"{name}.png"

        monthly_df = pd.DataFrame({
            "year": monthly.index.year,
            "month": monthly.index.month,
            "return": monthly.values * 100,
        })
        pivot = monthly_df.pivot(index="year", columns="month", values="return")
        pivot.columns = [
            "Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ][:len(pivot.columns)]

        fig, ax = plt.subplots(figsize=(12, 4))
        sns.heatmap(
            pivot, annot=True, fmt=".1f", cmap="RdYlGn", center=0,
            ax=ax, linewidths=0.5,
        )
        ax.set_title("Monthly Returns Heatmap (%)")
        plt.tight_layout()
        path = self.output_dir / f"{name}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def plot_comparison_bar(
        self, comparison_df: pd.DataFrame, metric: str, name: str, top_n: int = 15
    ) -> Path:
        """Bar chart comparing top configurations."""
        if comparison_df.empty:
            return self.output_dir / f"{name}.png"

        top = comparison_df.nlargest(top_n, metric)
        labels = [
            f"{r['ma_type']}{r['short_ma']}/{r['long_ma']} "
            f"{r['mode']} {r['risk_scheme']}"
            for _, r in top.iterrows()
        ]

        fig, ax = plt.subplots(figsize=(14, 6))
        ax.barh(labels, top[metric].values, color="steelblue")
        ax.set_xlabel(metric)
        ax.set_title(f"Top {top_n} by {metric}")
        ax.invert_yaxis()
        plt.tight_layout()
        path = self.output_dir / f"{name}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path
