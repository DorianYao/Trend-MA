"""2026 YTD retest for profitable pool tokens at fixed optimal params."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from config import (
    SLIPPAGE_PCT,
    TREND_MA_BARS_PER_YEAR,
    TREND_MA_LOWER_TF,
    TREND_MA_POOL_2026_OUTPUT_DIR,
    TREND_MA_POOL_2026_START,
    TREND_MA_POOL_GROUPS,
    TREND_MA_POOL_OUTPUT_DIR,
)
from backtest.metrics import compute_period_metrics
from backtest.trend_ma_engine import TrendMAEngine
from backtest.trend_ma_runner import grid_search, load_data, load_funding, pick_best
from strategy.trend_ma_strategy import TrendMAConfig


@dataclass
class Pool2026Result:
    group: str
    group_label: str
    symbol: str
    interval: str
    cfg: TrendMAConfig
    patched: bool
    metrics: dict
    buy_hold: float
    confirm_mode: str
    full_pool_return: float
    confirm_variant: str = "optimal"  # optimal | no_wait | baseline
    original_confirm: str = ""


def _symbol_starts() -> dict[str, str]:
    starts: dict[str, str] = {}
    for group in TREND_MA_POOL_GROUPS.values():
        starts.update(group["symbols"])
    return starts


def _parse_confirm(confirm: str) -> tuple[int, bool]:
    if confirm == "lower_tf":
        return 0, True
    if confirm.startswith("wait_"):
        return int(confirm.split("_")[1]), False
    return 0, False


def _row_to_cfg(
    row: pd.Series,
    patched: bool,
    *,
    no_wait: bool = False,
) -> tuple[TrendMAConfig, str]:
    """Build config; return (cfg, confirm_mode label)."""
    orig_confirm = str(row["confirm"])
    wait, lower = _parse_confirm(orig_confirm)
    if no_wait:
        if lower:
            confirm_mode = "lower_tf"
        else:
            wait, lower = 0, False
            confirm_mode = "immediate"
    else:
        confirm_mode = "lower_tf" if lower else f"wait_{wait}"
    cfg = TrendMAConfig(
        fast_period=int(row["fast"]),
        slow_period=int(row["slow"]),
        leverage=int(row["leverage"]),
        wait_bars=wait,
        confirm_lower_tf=lower,
        use_fast_slope_blend=patched,
        enable_daily_stop_halt=patched,
    )
    return cfg, confirm_mode


def load_profitable_configs() -> pd.DataFrame:
    """Load full-pool winners (return > 0) plus supplementary 1000* grids."""
    summary_path = TREND_MA_POOL_OUTPUT_DIR / "pool_summary.csv"
    rows: list[pd.Series] = []

    if summary_path.exists():
        summary = pd.read_csv(summary_path)
        for _, row in summary[summary["return"] > 0].iterrows():
            rows.append(row)

    seen = {(r["symbol"], r["interval"]) for r in rows}
    extras = ["1000PEPEUSDT", "1000BONKUSDT", "1000FLOKIUSDT"]
    for symbol in extras:
        for interval in ["30m", "1h"]:
            if (symbol, interval) in seen:
                continue
            grid_path = TREND_MA_POOL_OUTPUT_DIR / f"grid_{symbol}_{interval}.csv"
            if not grid_path.exists():
                continue
            grid = pd.read_csv(grid_path)
            if grid.empty:
                continue
            best = pick_best(grid)
            group = "small_cap"
            label = TREND_MA_POOL_GROUPS[group]["label"]
            rows.append(pd.Series({
                "group": group,
                "group_label": label,
                "symbol": symbol,
                "interval": interval,
                "fast": int(best["fast"]),
                "slow": int(best["slow"]),
                "leverage": int(best["leverage"]),
                "confirm": "lower_tf" if best.get("lower_tf_confirm") else f"wait_{int(best['wait'])}",
                "return": best["total_return"],
            }))

    if not rows:
        raise FileNotFoundError("No profitable pool configs found. Run pool backtest first.")
    return pd.DataFrame(rows)


def select_configs_pre_period(period_start: str) -> pd.DataFrame:
    """Re-select best params using ONLY data before ``period_start``.

    Avoids the look-ahead / selection bias of choosing parameters on the full
    history (which includes the very window we later "validate" on). Each pool
    symbol/interval is grid-searched on the pre-period slice; the validation run
    then applies those params to the out-of-sample period.
    """
    rows: list[pd.Series] = []
    cutoff = pd.Timestamp(period_start)

    for group_key, group_cfg in TREND_MA_POOL_GROUPS.items():
        for symbol, data_start in group_cfg["symbols"].items():
            for interval in group_cfg["intervals"]:
                try:
                    df = load_data(symbol, interval, data_start)
                except Exception as exc:
                    print(f"  [{symbol} {interval}] SKIP — data error: {exc}")
                    continue
                train_df = df[df.index < cutoff]
                if len(train_df) < max(200, TREND_MA_BARS_PER_YEAR.get(interval, 0) // 12):
                    continue

                lower_df = None
                lower_interval = TREND_MA_LOWER_TF.get(interval)
                if lower_interval:
                    try:
                        ldf = load_data(symbol, lower_interval, data_start)
                        lower_df = ldf[ldf.index < cutoff]
                    except Exception:
                        pass

                funding = load_funding(symbol, interval, data_start)
                print(f"  [pre-{period_start}] {symbol} {interval} grid ({len(train_df)} bars)...",
                      flush=True)
                grid = grid_search(train_df, interval, lower_df, slippage_pct=SLIPPAGE_PCT, funding=funding)
                if grid.empty:
                    continue
                best = pick_best(grid)
                rows.append(pd.Series({
                    "group": group_key,
                    "group_label": group_cfg["label"],
                    "symbol": symbol,
                    "interval": interval,
                    "fast": int(best["fast"]),
                    "slow": int(best["slow"]),
                    "leverage": int(best["leverage"]),
                    "confirm": "lower_tf" if best.get("lower_tf_confirm") else f"wait_{int(best['wait'])}",
                    "return": float(best["total_return"]),
                }))

    if not rows:
        raise RuntimeError("No pre-period configs selected (insufficient data).")
    return pd.DataFrame(rows)


def _buy_hold_period(df: pd.DataFrame, period_start: str) -> float:
    sub = df[df.index >= pd.Timestamp(period_start)]
    if len(sub) < 2:
        return float("nan")
    return sub["close"].iloc[-1] / sub["close"].iloc[0] - 1


def run_pool_2026_backtest(
    output_dir: Path | None = None,
    period_start: str | None = None,
    compare_baseline: bool = True,
    compare_no_wait: bool = True,
    reselect_pre_period: bool = True,
) -> list[Pool2026Result]:
    """Retest tokens on 2026 data with optional comparisons.

    When ``reselect_pre_period`` is True (default), parameters are chosen using
    only pre-period data, eliminating the selection bias of the old path that
    read full-history winners (which already "saw" the validation window).
    """
    out = output_dir or TREND_MA_POOL_2026_OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    start = period_start or TREND_MA_POOL_2026_START
    if reselect_pre_period:
        print(f"  Selecting params on data < {start} (out-of-sample validation)...",
              flush=True)
        configs = select_configs_pre_period(start)
    else:
        configs = load_profitable_configs()
    symbol_starts = _symbol_starts()
    results: list[Pool2026Result] = []

    runs: list[tuple[str, bool, bool]] = []
    if compare_baseline:
        runs.append(("baseline", False, False))
    runs.append(("optimal", True, False))
    if compare_no_wait:
        runs.append(("no_wait", True, True))

    print(f"\n{'=' * 60}")
    print(f"  2026 二次验证 — {len(configs)} 盈利币种 × {len(runs)} 模式")
    print(f"  区间: {start} ~ 今 | 滑点 {SLIPPAGE_PCT:.4%}")
    if compare_no_wait:
        print("  含: 禁用 wait_0/1/2（即时入场，lower_tf 保留）")
    print(f"{'=' * 60}")

    for _, row in configs.iterrows():
        symbol = row["symbol"]
        interval = row["interval"]
        data_start = symbol_starts.get(symbol, "2023-01-01")
        orig_confirm = str(row["confirm"])

        print(f"\n  [{symbol} {interval}] loading...", flush=True)
        df = load_data(symbol, interval, data_start)
        lower_df = None
        lower_interval = TREND_MA_LOWER_TF.get(interval)
        if lower_interval:
            try:
                lower_df = load_data(symbol, lower_interval, data_start)
            except Exception:
                pass

        funding = load_funding(symbol, interval, data_start)
        bh = _buy_hold_period(df, start)
        bpy = TREND_MA_BARS_PER_YEAR[interval]

        for variant, patched, no_wait in runs:
            cfg, confirm_mode = _row_to_cfg(row, patched=patched, no_wait=no_wait)
            res = TrendMAEngine(cfg, slippage_pct=SLIPPAGE_PCT).run(
                df, lower_df if cfg.confirm_lower_tf else None, funding=funding,
            )
            m = compute_period_metrics(res, start, bars_per_year=bpy)
            pr = Pool2026Result(
                group=row["group"],
                group_label=row["group_label"],
                symbol=symbol,
                interval=interval,
                cfg=cfg,
                patched=patched,
                metrics=m,
                buy_hold=bh,
                confirm_mode=confirm_mode,
                full_pool_return=float(row["return"]),
                confirm_variant=variant,
                original_confirm=orig_confirm,
            )
            results.append(pr)
            print(
                f"    [{variant:8s}] ret={m['total_return']:.2%} sharpe={m['sharpe_ratio']:.2f} "
                f"trades={m['total_trades']} dd={m['max_drawdown']:.2%} confirm={confirm_mode}",
                flush=True,
            )

    if results:
        from report.pool_2026_report import generate_pool_2026_report
        generate_pool_2026_report(results, out / "report_2026.md", period_start=start)
        _write_csv(results, out / "summary_2026.csv")

    return results


def _write_csv(results: list[Pool2026Result], path: Path) -> None:
    rows = []
    for r in results:
        m, c = r.metrics, r.cfg
        rows.append({
            "mode": "patched" if r.patched else "baseline",
            "confirm_variant": r.confirm_variant,
            "original_confirm": r.original_confirm,
            "group": r.group,
            "symbol": r.symbol,
            "interval": r.interval,
            "fast": c.fast_period,
            "slow": c.slow_period,
            "leverage": c.leverage,
            "confirm": r.confirm_mode,
            "full_pool_return": r.full_pool_return,
            "return_2026": m["total_return"],
            "buy_hold_2026": r.buy_hold,
            "sharpe": m["sharpe_ratio"],
            "max_dd": m["max_drawdown"],
            "trades": m["total_trades"],
            "fees": m["total_fees"],
            "max_stagnation_days": m["max_stagnation_days"],
            "slope_blend": c.use_fast_slope_blend,
            "daily_halt": c.enable_daily_stop_halt,
        })
    pd.DataFrame(rows).to_csv(path, index=False)
