"""Tests for classified token pool configuration."""

from __future__ import annotations

from config import TREND_MA_POOL_GROUPS
from backtest.pool_runner import iter_pool_tasks, pool_symbol_count


def test_pool_has_four_groups():
    assert set(TREND_MA_POOL_GROUPS.keys()) == {"anchor", "beta", "small_cap", "chop"}


def test_pool_symbol_count_in_range():
    count = pool_symbol_count()
    assert 14 <= count <= 20


def test_anchor_group_symbols():
    syms = set(TREND_MA_POOL_GROUPS["anchor"]["symbols"])
    assert syms == {"BTCUSDT", "ETHUSDT", "SOLUSDT"}


def test_beta_group_symbols():
    syms = set(TREND_MA_POOL_GROUPS["beta"]["symbols"])
    assert syms == {"ORDIUSDT", "FETUSDT", "WIFUSDT"}


def test_chop_group_symbols():
    syms = set(TREND_MA_POOL_GROUPS["chop"]["symbols"])
    assert syms == {"COMPUSDT", "CRVUSDT", "DOTUSDT"}


def test_small_cap_group_has_five_symbols():
    assert len(TREND_MA_POOL_GROUPS["small_cap"]["symbols"]) == 5


def test_anchor_uses_4h_and_1h():
    assert TREND_MA_POOL_GROUPS["anchor"]["intervals"] == ["4h", "1h"]


def test_no_duplicate_symbol_interval_within_group():
    for group_cfg in TREND_MA_POOL_GROUPS.values():
        seen = set()
        for symbol in group_cfg["symbols"]:
            for interval in group_cfg["intervals"]:
                key = (symbol, interval)
                assert key not in seen
                seen.add(key)


def test_task_count_matches_groups():
    tasks = iter_pool_tasks()
    expected = sum(
        len(g["symbols"]) * len(g["intervals"])
        for g in TREND_MA_POOL_GROUPS.values()
    )
    assert len(tasks) == expected
