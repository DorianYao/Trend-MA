"""Performance metrics computation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config import BARS_PER_YEAR, INITIAL_CAPITAL
from backtest.engine import BacktestResult


def compute_metrics(
    result: BacktestResult, bars_per_year: float | None = None
) -> dict:
    """Calculate all performance metrics for a backtest result."""
    bpy = bars_per_year or BARS_PER_YEAR
    eq = result.equity_curve
    trades = result.trades

    if len(eq) < 2:
        return _empty_metrics()

    returns = eq.pct_change().dropna()
    total_return = (eq.iloc[-1] / eq.iloc[0]) - 1
    n_bars = len(eq)
    years = n_bars / bpy
    annual_return = (1 + total_return) ** (1 / max(years, 1e-6)) - 1

    dd = result.drawdown_curve
    max_drawdown = abs(dd.min()) if len(dd) > 0 else 0

    # Risk-adjusted ratios on DAILY-resampled equity. Bar-level returns on a
    # strategy that is flat most of the time have tiny std and, scaled by
    # sqrt(bars_per_year) (up to ~17520 for 30m), produce wildly inflated Sharpe.
    # Daily resampling (annualized by sqrt(365)) gives a comparable, honest figure.
    daily_eq = eq.resample("1D").last().dropna()
    daily_ret = daily_eq.pct_change().dropna()
    sharpe = _annualized_ratio(daily_ret.mean(), daily_ret.std(), 365)
    daily_downside = daily_ret[daily_ret < 0]
    sortino = _annualized_ratio(
        daily_ret.mean(),
        daily_downside.std() if len(daily_downside) > 0 else np.nan,
        365,
    )

    # Legacy bar-level figures retained for reference / comparison.
    sharpe_bar = _annualized_ratio(returns.mean(), returns.std(), bpy)
    bar_downside = returns[returns < 0]
    sortino_bar = _annualized_ratio(
        returns.mean(), bar_downside.std() if len(bar_downside) > 0 else np.nan, bpy
    )
    calmar = annual_return / max_drawdown if max_drawdown > 0 else np.nan

    win_trades = [t for t in trades if t.pnl > 0]
    lose_trades = [t for t in trades if t.pnl <= 0]
    win_rate = len(win_trades) / len(trades) if trades else 0

    avg_win = np.mean([t.pnl for t in win_trades]) if win_trades else 0
    avg_loss = abs(np.mean([t.pnl for t in lose_trades])) if lose_trades else 1
    profit_factor = avg_win / avg_loss if avg_loss > 0 else np.nan

    hold_times = [
        (t.exit_time - t.entry_time).total_seconds() / 3600
        for t in trades
    ]
    avg_hold_hours = np.mean(hold_times) if hold_times else 0

    stagnation = compute_max_stagnation_period(eq, bars_per_year=bpy)

    return {
        "total_return": total_return,
        "annual_return": annual_return,
        "max_drawdown": max_drawdown,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "sharpe_ratio_bar": sharpe_bar,
        "sortino_ratio_bar": sortino_bar,
        "calmar_ratio": calmar,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "total_trades": len(trades),
        "avg_hold_hours": avg_hold_hours,
        "total_fees": result.total_fees,
        "total_funding": getattr(result, "total_funding", 0.0),
        "final_equity": eq.iloc[-1],
        "liquidated": getattr(result, "liquidated", False),
        "max_stagnation_days": stagnation["max_stagnation_days"],
        "max_stagnation_bars": stagnation["max_stagnation_bars"],
        "stagnation_episodes": stagnation["stagnation_episodes"],
    }


def _annualized_ratio(
    mean: float, std: float, bars_per_year: float = BARS_PER_YEAR
) -> float:
    if std == 0 or np.isnan(std):
        return np.nan
    return (mean / std) * np.sqrt(bars_per_year)


def _empty_metrics() -> dict:
    return {k: np.nan for k in [
        "total_return", "annual_return", "max_drawdown", "sharpe_ratio",
        "sortino_ratio", "sharpe_ratio_bar", "sortino_ratio_bar",
        "calmar_ratio", "win_rate", "profit_factor",
        "total_trades", "avg_hold_hours", "total_fees", "total_funding",
        "final_equity",
        "max_stagnation_days", "max_stagnation_bars", "stagnation_episodes",
    ]}


def compute_max_stagnation_period(
    equity: pd.Series,
    bars_per_year: float = BARS_PER_YEAR,
) -> dict:
    """
    Max time from an equity peak until a new high is reached.

    Trend strategies often hurt via long flat periods, not just drawdowns.
    """
    if len(equity) < 2:
        return {
            "max_stagnation_days": 0.0,
            "max_stagnation_bars": 0,
            "stagnation_episodes": 0,
        }

    bars_per_day = bars_per_year / 365.0
    running_max = equity.cummax()
    at_peak = equity >= running_max - 1e-9

    max_bars = 0
    episodes = 0
    trough_start: int | None = None

    for i in range(len(equity)):
        if at_peak.iloc[i]:
            if trough_start is not None:
                duration = i - trough_start
                max_bars = max(max_bars, duration)
                episodes += 1
                trough_start = None
        elif trough_start is None and i > 0 and at_peak.iloc[i - 1]:
            trough_start = i

    if trough_start is not None:
        duration = len(equity) - 1 - trough_start
        max_bars = max(max_bars, duration)
        episodes += 1

    return {
        "max_stagnation_days": max_bars / bars_per_day if bars_per_day > 0 else 0.0,
        "max_stagnation_bars": int(max_bars),
        "stagnation_episodes": episodes,
    }


def statistical_significance(
    strategy_returns: pd.Series, benchmark_returns: pd.Series, n_bootstrap: int = 1000
) -> dict:
    """Test if strategy outperforms benchmark with statistical significance."""
    aligned = pd.concat(
        [strategy_returns, benchmark_returns], axis=1, join="inner"
    ).dropna()
    if len(aligned) < 30:
        return {"t_stat": np.nan, "p_value": np.nan, "significant_95": False}

    diff = aligned.iloc[:, 0] - aligned.iloc[:, 1]
    t_stat, p_value = stats.ttest_1samp(diff, 0)

    # Bootstrap confidence interval for mean excess return
    means = []
    arr = diff.values
    rng = np.random.default_rng(42)
    for _ in range(n_bootstrap):
        sample = rng.choice(arr, size=len(arr), replace=True)
        means.append(sample.mean())
    ci_low, ci_high = np.percentile(means, [2.5, 97.5])

    return {
        "t_stat": float(t_stat),
        "p_value": float(p_value),
        "significant_95": p_value < 0.05,
        "excess_return_mean": float(diff.mean()),
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
    }


def overfitting_risk(in_sample_sharpe: float, out_sample_sharpe: float) -> dict:
    """Assess overfitting by comparing in-sample vs out-of-sample Sharpe."""
    degradation = (
        (in_sample_sharpe - out_sample_sharpe) / abs(in_sample_sharpe)
        if in_sample_sharpe != 0 else np.nan
    )
    risk_level = "low"
    if degradation > 0.5:
        risk_level = "high"
    elif degradation > 0.25:
        risk_level = "medium"

    return {
        "in_sample_sharpe": in_sample_sharpe,
        "out_sample_sharpe": out_sample_sharpe,
        "sharpe_degradation": degradation,
        "overfitting_risk": risk_level,
    }


def compute_period_metrics(
    result: BacktestResult,
    period_start: str,
    bars_per_year: float,
    initial_capital: float | None = None,
) -> dict:
    """Metrics restricted to a date range (e.g. 2026 YTD)."""
    start = pd.Timestamp(period_start)
    ic = initial_capital or INITIAL_CAPITAL
    eq = result.equity_curve
    eq = eq[eq.index >= start]
    if len(eq) < 2:
        return _empty_metrics()

    trades = [t for t in result.trades if t.exit_time >= start]
    rebased = eq / eq.iloc[0] * ic
    period_result = BacktestResult(
        mode=result.mode,
        short_ma=result.short_ma,
        long_ma=result.long_ma,
        ma_type=result.ma_type,
        risk_scheme=result.risk_scheme,
        filters=result.filters,
        leverage=result.leverage,
        equity_curve=rebased,
        drawdown_curve=(rebased - rebased.cummax()) / rebased.cummax(),
        trades=trades,
        total_fees=sum(t.fee for t in trades),
        liquidated=result.liquidated,
    )
    return compute_metrics(period_result, bars_per_year=bars_per_year)
