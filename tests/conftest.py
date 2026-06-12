"""Shared fixtures for Trend MA tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def trending_ohlcv() -> pd.DataFrame:
    """Synthetic uptrend with occasional pullbacks."""
    n = 600
    idx = pd.date_range("2023-01-01", periods=n, freq="1h")
    rng = np.random.default_rng(42)
    returns = rng.normal(0.001, 0.008, n)
    price = 100 * np.cumprod(1 + returns)
    high = price * (1 + rng.uniform(0.001, 0.01, n))
    low = price * (1 - rng.uniform(0.001, 0.01, n))
    open_ = np.roll(price, 1)
    open_[0] = price[0]
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": price, "volume": 1e6},
        index=idx,
    )


@pytest.fixture
def chop_ohlcv() -> pd.DataFrame:
    """Synthetic range-bound / chop market."""
    n = 600
    idx = pd.date_range("2023-01-01", periods=n, freq="1h")
    rng = np.random.default_rng(7)
    t = np.arange(n)
    price = 50 + 5 * np.sin(t / 15) + rng.normal(0, 0.3, n)
    high = price + rng.uniform(0.2, 1.0, n)
    low = price - rng.uniform(0.2, 1.0, n)
    open_ = np.roll(price, 1)
    open_[0] = price[0]
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": price, "volume": 1e6},
        index=idx,
    )
