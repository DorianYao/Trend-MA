"""Tests for performance metrics including max stagnation period."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest.metrics import compute_max_stagnation_period


def test_max_stagnation_no_drawdown():
    idx = pd.date_range("2023-01-01", periods=100, freq="1h")
    equity = pd.Series(np.linspace(100, 200, 100), index=idx)
    result = compute_max_stagnation_period(equity, bars_per_year=24 * 365)
    assert result["max_stagnation_days"] == 0.0
    assert result["stagnation_episodes"] == 0


def test_max_stagnation_flat_after_peak():
    """Peak at 110, flat below peak for 49 bars, then new high."""
    values = list(range(100, 111)) + [105] * 49 + list(range(111, 130))
    idx = pd.date_range("2023-01-01", periods=len(values), freq="1h")
    equity = pd.Series(values, index=idx, dtype=float)
    result = compute_max_stagnation_period(equity, bars_per_year=24 * 365)
    assert result["max_stagnation_bars"] == 49
    assert result["max_stagnation_days"] == pytest.approx(49 / 24, rel=0.01)
    assert result["stagnation_episodes"] >= 1


def test_max_stagnation_multiple_episodes():
    idx = pd.date_range("2023-01-01", periods=200, freq="1h")
    equity = pd.Series(
        [100, 110, 105, 104, 115, 114, 120, 118, 125],
        index=idx[:9],
    )
    # pad to same length with final value
    full = pd.Series(np.nan, index=idx)
    full.iloc[:9] = equity.values
    full = full.ffill()
    result = compute_max_stagnation_period(full, bars_per_year=24 * 365)
    assert result["stagnation_episodes"] >= 2

