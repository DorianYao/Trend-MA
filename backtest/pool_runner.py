"""Multi-symbol classified pool backtest for Trend MA strategy."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import (
    SLIPPAGE_PCT,
    TREND_MA_POOL_GROUPS,
    TREND_MA_POOL_OUTPUT_DIR,
    TREND_MA_POOL_USE_SLIPPAGE,
    TREND_MA_LOWER_TF,
)
from backtest.heatmap import parameter_stability, plot_param_heatmap
from backtest.trend_ma_runner import (
    grid_search, load_data, load_funding, pick_best, run_best,
)
from backtest.trend_ma_types import PoolRunResult
from report.pool_report import generate_pool_report, plot_group_summary


def iter_pool_tasks() -> list[tuple[str, dict, str, str]]:
    """Yield (group_key, group_cfg, symbol, interval) for the full pool."""
    tasks: list[tuple[str, dict, str, str]] = []
    for group_key, group_cfg in TREND_MA_POOL_GROUPS.items():
        for symbol in group_cfg["symbols"]:
            for interval in group_cfg["intervals"]:
                tasks.append((group_key, group_cfg, symbol, interval))
    return tasks


def pool_symbol_count() -> int:
    symbols = set()
    for group_cfg in TREND_MA_POOL_GROUPS.values():
        symbols.update(group_cfg["symbols"])
    return len(symbols)


def run_pool_backtest(
    output_dir: Path | None = None,
    use_slippage: bool | None = None,
) -> list[PoolRunResult]:
    """Run grid search across the classified token pool."""
    out = output_dir or TREND_MA_POOL_OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    slippage = SLIPPAGE_PCT if (use_slippage if use_slippage is not None else TREND_MA_POOL_USE_SLIPPAGE) else 0.0

    results: list[PoolRunResult] = []
    all_grids: dict[str, pd.DataFrame] = {}

    print(f"\n{'=' * 60}")
    print(f"  分层代币池回测 — {pool_symbol_count()} 币种")
    print(f"  滑点: {slippage:.4%} | 手续费: 0.05%")
    print(f"{'=' * 60}")

    for group_key, group_cfg in TREND_MA_POOL_GROUPS.items():
        print(f"\n### {group_cfg['label']} ({group_key})")
        print(f"    {group_cfg['purpose']}")

        for symbol, start in group_cfg["symbols"].items():
            for interval in group_cfg["intervals"]:
                print(f"\n  [{symbol} {interval}] loading...", flush=True)
                try:
                    df = load_data(symbol, interval, start)
                except Exception as exc:
                    print(f"  [{symbol} {interval}] SKIP — data error: {exc}")
                    continue

                lower_df = None
                lower_interval = TREND_MA_LOWER_TF.get(interval)
                if lower_interval:
                    try:
                        lower_df = load_data(symbol, lower_interval, start)
                    except Exception:
                        pass

                funding = load_funding(symbol, interval, start)

                print(f"  [{symbol} {interval}] grid search ({len(df)} bars)...", flush=True)
                grid = grid_search(df, interval, lower_df, slippage_pct=slippage, funding=funding)
                key = f"{group_key}_{symbol}_{interval}"
                all_grids[key] = grid
                grid.to_csv(out / f"grid_{symbol}_{interval}.csv", index=False)

                if grid.empty:
                    print(f"  [{symbol} {interval}] no valid results")
                    continue

                best = pick_best(grid)
                run = run_best(symbol, interval, best, df, lower_df, slippage_pct=slippage, funding=funding)
                stability = parameter_stability(grid, best)

                heatmap_dir = out / "heatmaps" / group_key
                plot_param_heatmap(
                    grid,
                    heatmap_dir / f"{symbol}_{interval}_sharpe.png",
                    title=f"{symbol} {interval} — Sharpe heatmap",
                    best=best,
                    metric="sharpe_ratio",
                )
                plot_param_heatmap(
                    grid,
                    heatmap_dir / f"{symbol}_{interval}_return.png",
                    title=f"{symbol} {interval} — Return heatmap",
                    best=best,
                    metric="total_return",
                )

                pool_result = PoolRunResult(
                    group=group_key,
                    group_label=group_cfg["label"],
                    run=run,
                    stability=stability,
                    grid=grid,
                )
                results.append(pool_result)

                m = run.metrics
                print(
                    f"  [{symbol} {interval}] BEST: EMA{int(best['fast'])}/SMA{int(best['slow'])} "
                    f"{int(best['leverage'])}x ret={m['total_return']:.2%} "
                    f"sharpe={m['sharpe_ratio']:.2f} "
                    f"stagnation={m['max_stagnation_days']:.0f}d "
                    f"stability={stability['overfitting_risk']}"
                )

    if results:
        plot_group_summary(results, out / "pool_summary.png")
        generate_pool_report(results, all_grids, out / "pool_report.md", slippage_pct=slippage)
        _write_summary_csv(results, out / "pool_summary.csv")

    return results


def _write_summary_csv(results: list[PoolRunResult], path: Path) -> None:
    rows = []
    for pr in results:
        r, m, c = pr.run, pr.run.metrics, pr.run.cfg
        rows.append({
            "group": pr.group,
            "group_label": pr.group_label,
            "symbol": r.symbol,
            "interval": r.interval,
            "fast": c.fast_period,
            "slow": c.slow_period,
            "leverage": c.leverage,
            "confirm": r.confirm_mode,
            "return": m["total_return"],
            "buy_hold": r.buy_hold,
            "sharpe": m["sharpe_ratio"],
            "max_dd": m["max_drawdown"],
            "trades": m["total_trades"],
            "max_stagnation_days": m["max_stagnation_days"],
            "stagnation_episodes": m["stagnation_episodes"],
            "stability_ratio": pr.stability["stability_ratio"],
            "overfitting_risk": pr.stability["overfitting_risk"],
        })
    pd.DataFrame(rows).to_csv(path, index=False)
