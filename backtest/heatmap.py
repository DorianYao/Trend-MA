"""Parameter heatmap and neighborhood stability for grid search results."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import TREND_MA_FAST_PERIODS, TREND_MA_SLOW_PERIODS


def _best_slice(grid: pd.DataFrame, best: pd.Series) -> pd.DataFrame:
    """Filter grid to the best run's wait/leverage/confirm settings."""
    if grid.empty or best.empty:
        return grid
    mask = (
        (grid["wait"] == int(best["wait"]))
        & (grid["leverage"] == int(best["leverage"]))
        & (grid["lower_tf_confirm"] == bool(best.get("lower_tf_confirm", False)))
    )
    sliced = grid.loc[mask]
    return sliced if not sliced.empty else grid


def build_param_matrix(
    grid: pd.DataFrame,
    metric: str = "sharpe_ratio",
    best: pd.Series | None = None,
) -> pd.DataFrame:
    """Pivot fast x slow into a matrix for heatmap plotting."""
    data = _best_slice(grid, best) if best is not None and not best.empty else grid
    if data.empty:
        return pd.DataFrame()

    pivot = data.pivot_table(
        index="fast",
        columns="slow",
        values=metric,
        aggfunc="max",
    )
    fast_vals = [f for f in TREND_MA_FAST_PERIODS if f in pivot.index]
    slow_vals = [s for s in TREND_MA_SLOW_PERIODS if s in pivot.columns]
    return pivot.reindex(index=fast_vals, columns=slow_vals)


def parameter_stability(
    grid: pd.DataFrame,
    best: pd.Series,
    metric: str = "sharpe_ratio",
    min_metric: float = 0.0,
) -> dict:
    """
    Assess overfitting risk: do neighboring fast/slow params also work?

    Counts profitable neighbors within ±1 fast and ±5 slow of the best combo.
    """
    if grid.empty or best.empty:
        return {
            "neighbor_count": 0,
            "profitable_neighbors": 0,
            "stability_ratio": np.nan,
            "overfitting_risk": "unknown",
        }

    bf, bs = int(best["fast"]), int(best["slow"])
    wait = int(best["wait"])
    lev = int(best["leverage"])
    lower = bool(best.get("lower_tf_confirm", False))

    subset = grid[
        (grid["wait"] == wait)
        & (grid["leverage"] == lev)
        & (grid["lower_tf_confirm"] == lower)
    ]
    neighbors = subset[
        subset["fast"].between(bf - 1, bf + 1)
        & subset["slow"].between(bs - 5, bs + 5)
    ]
    profitable = neighbors[neighbors[metric] >= min_metric]
    ratio = len(profitable) / len(neighbors) if len(neighbors) else np.nan

    if np.isnan(ratio):
        risk = "unknown"
    elif ratio >= 0.7:
        risk = "low"
    elif ratio >= 0.4:
        risk = "medium"
    else:
        risk = "high"

    return {
        "neighbor_count": len(neighbors),
        "profitable_neighbors": len(profitable),
        "stability_ratio": ratio,
        "overfitting_risk": risk,
    }


def plot_param_heatmap(
    grid: pd.DataFrame,
    path: Path,
    title: str,
    best: pd.Series | None = None,
    metric: str = "sharpe_ratio",
) -> None:
    """Save fast/slow parameter heatmap (Sharpe by default)."""
    matrix = build_param_matrix(grid, metric=metric, best=best)
    if matrix.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        center=0,
        ax=ax,
        cbar_kws={"label": metric},
    )
    if best is not None and not best.empty:
        bf, bs = int(best["fast"]), int(best["slow"])
        if bf in matrix.index and bs in matrix.columns:
            fi = list(matrix.index).index(bf)
            si = list(matrix.columns).index(bs)
            ax.add_patch(plt.Rectangle((si, fi), 1, 1, fill=False, edgecolor="black", lw=2))
    ax.set_xlabel("Slow period (SMA)")
    ax.set_ylabel("Fast period (EMA)")
    ax.set_title(title)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
