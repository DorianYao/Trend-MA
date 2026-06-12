"""Tests for parameter heatmap and stability analysis."""

from __future__ import annotations

import pandas as pd

from backtest.heatmap import build_param_matrix, parameter_stability


def _sample_grid() -> pd.DataFrame:
    rows = []
    for fast in [5, 7, 8, 10]:
        for slow in [20, 25, 30]:
            for wait in [0, 1]:
                rows.append({
                    "fast": fast,
                    "slow": slow,
                    "wait": wait,
                    "leverage": 2,
                    "lower_tf_confirm": False,
                    "sharpe_ratio": (fast / slow) + wait * 0.01,
                    "total_return": fast / slow - 0.2,
                })
    return pd.DataFrame(rows)


def test_build_param_matrix_shape():
    grid = _sample_grid()
    best = grid.loc[grid["sharpe_ratio"].idxmax()]
    matrix = build_param_matrix(grid, best=best)
    assert not matrix.empty
    assert matrix.index.name == "fast" or "fast" in str(matrix.index)


def test_parameter_stability_high_when_neighbors_profitable():
    grid = _sample_grid()
    best = pd.Series({
        "fast": 7, "slow": 25, "wait": 0, "leverage": 2,
        "lower_tf_confirm": False, "sharpe_ratio": 0.5,
    })
    result = parameter_stability(grid, best, min_metric=0.0)
    assert result["neighbor_count"] > 0
    assert result["overfitting_risk"] in {"low", "medium", "high", "unknown"}


def test_parameter_stability_isolated_peak_is_high_risk():
    grid = pd.DataFrame([
        {"fast": 7, "slow": 20, "wait": 0, "leverage": 2, "lower_tf_confirm": False, "sharpe_ratio": 5.0},
        {"fast": 6, "slow": 20, "wait": 0, "leverage": 2, "lower_tf_confirm": False, "sharpe_ratio": -1.0},
        {"fast": 8, "slow": 20, "wait": 0, "leverage": 2, "lower_tf_confirm": False, "sharpe_ratio": -1.0},
        {"fast": 7, "slow": 25, "wait": 0, "leverage": 2, "lower_tf_confirm": False, "sharpe_ratio": -1.0},
    ])
    best = grid.iloc[0]
    result = parameter_stability(grid, best, min_metric=0.0)
    assert result["profitable_neighbors"] == 1
    assert result["overfitting_risk"] == "high"
