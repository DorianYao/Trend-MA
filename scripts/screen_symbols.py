#!/usr/bin/env python3
"""Screen Binance USDT-M perpetuals for symbols worth trading with our strategy.

Composite score per symbol (percentile-ranked, weighted):
  - bt_sharpe : recent Trend MA backtest Sharpe (strategy fit)   -- weight 0.40
  - adx       : mean ADX (trendiness)                            -- weight 0.25
  - atr_pct   : median ATR/close (volatility / profit potential) -- weight 0.20
  - liquidity : 24h quote volume in USD                          -- weight 0.15

Writes the top-N to config/watchlist.json (human-editable: toggle "enabled",
edit notes, re-rank). Falls back to cached symbols when offline.

Run: python3 scripts/screen_symbols.py
"""

from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import requests

from config import (
    DATA_DIR, WATCHLIST_PATH, SCREENER_INTERVAL, SCREENER_LOOKBACK_BARS,
    SCREENER_MIN_QUOTE_VOL_USD, SCREENER_MIN_TRADES, SCREENER_TOP_N,
    SCREENER_WEIGHTS, SCREENER_MIN_SHARPE, SCREENER_MIN_RETURN,
    TREND_MA_BARS_PER_YEAR,
)
from data.binance_loader import BinanceDataLoader
from backtest.metrics import compute_metrics
from backtest.trend_ma_engine import TrendMAEngine
from strategy.indicators import compute_adx, compute_atr
from strategy.trend_ma_strategy import TrendMAConfig

EXCHANGE_INFO = "https://fapi.binance.com/fapi/v1/exchangeInfo"
TICKER_24H = "https://fapi.binance.com/fapi/v1/ticker/24hr"


def fetch_universe() -> tuple[list[str], dict[str, float]]:
    """Return (perp symbols, {symbol: 24h quote volume}). Empty on failure."""
    symbols: list[str] = []
    volumes: dict[str, float] = {}
    try:
        info = requests.get(EXCHANGE_INFO, timeout=20).json()
        symbols = [
            s["symbol"] for s in info["symbols"]
            if s.get("contractType") == "PERPETUAL"
            and s.get("quoteAsset") == "USDT"
            and s.get("status") == "TRADING"
        ]
        tick = requests.get(TICKER_24H, timeout=20).json()
        volumes = {d["symbol"]: float(d["quoteVolume"]) for d in tick}
    except (requests.RequestException, KeyError, ValueError) as exc:
        print(f"  Note: Binance API unavailable ({exc}); using cached symbols.")
    return symbols, volumes


def cached_symbols(interval: str) -> list[str]:
    suffix = f"_{interval}_futures.csv"
    return sorted(
        p.name[: -len(suffix)] for p in DATA_DIR.glob(f"*{suffix}")
    )


def _load_recent(symbol: str, interval: str) -> pd.DataFrame | None:
    start = (datetime.now(timezone.utc) - timedelta(days=400)).strftime("%Y-%m-%d")
    try:
        df = BinanceDataLoader(symbol=symbol, interval=interval).download(
            start_date=start, market="futures", force=False
        )
    except Exception:
        return None
    if df is None or len(df) < 300:
        return None
    return df.tail(SCREENER_LOOKBACK_BARS)


def _symbol_metrics(df: pd.DataFrame, interval: str, vol_usd: float) -> dict | None:
    bpy = TREND_MA_BARS_PER_YEAR.get(interval, 24 * 365)
    adx = compute_adx(df, 14)
    atr = compute_atr(df, 14)
    atr_pct = (atr / df["close"]).replace([np.inf, -np.inf], np.nan)

    cfg = TrendMAConfig(fast_period=7, slow_period=20, wait_bars=1, leverage=2,
                        sizing_mode="atr")
    res = TrendMAEngine(cfg, slippage_pct=0.0004).run(df)
    m = compute_metrics(res, bars_per_year=bpy)
    if m["total_trades"] < SCREENER_MIN_TRADES:
        return None
    if vol_usd <= 0:  # approximate 24h quote vol from last bars when ticker missing
        bars_per_day = bpy / 365.0
        recent = df.tail(int(max(bars_per_day, 1)))
        vol_usd = float((recent["close"] * recent["volume"]).sum())
    return {
        "liquidity": vol_usd,
        "atr_pct": float(atr_pct.tail(SCREENER_LOOKBACK_BARS).median()),
        "adx": float(adx.tail(SCREENER_LOOKBACK_BARS).mean()),
        "bt_sharpe": float(m["sharpe_ratio"]) if m["sharpe_ratio"] == m["sharpe_ratio"] else 0.0,
        "bt_return": float(m["total_return"]),
        "bt_trades": int(m["total_trades"]),
        "bt_max_dd": float(m["max_drawdown"]),
    }


def main() -> None:
    interval = SCREENER_INTERVAL
    universe, volumes = fetch_universe()
    if not universe:
        universe = cached_symbols(interval)
    online = bool(volumes)

    print("=" * 64)
    print(f"  币安合约筛选器 — {len(universe)} 候选 | 周期 {interval} | "
          f"{'在线' if online else '离线(缓存)'}")
    print("=" * 64)

    rows: list[dict] = []
    for i, sym in enumerate(universe):
        vol = volumes.get(sym, 0.0)
        if online and vol < SCREENER_MIN_QUOTE_VOL_USD:
            continue
        df = _load_recent(sym, interval)
        if df is None:
            continue
        met = _symbol_metrics(df, interval, vol)
        if met is None:
            continue
        # 硬门槛：策略在该币上回测亏损或风险调整收益太差 → 直接淘汰，
        # 不让高流动性/高波动率把它“买”进名单。
        if met["bt_sharpe"] < SCREENER_MIN_SHARPE or met["bt_return"] <= SCREENER_MIN_RETURN:
            print(f"  [{i+1}/{len(universe)}] {sym:14s} 淘汰 "
                  f"(S={met['bt_sharpe']:.2f} ret={met['bt_return']:+.1%})", flush=True)
            continue
        met["symbol"] = sym
        rows.append(met)
        print(f"  [{i+1}/{len(universe)}] {sym:14s} "
              f"liq=${met['liquidity']/1e6:.0f}M adx={met['adx']:.1f} "
              f"atr%={met['atr_pct']*100:.2f} S={met['bt_sharpe']:.2f} "
              f"ret={met['bt_return']:+.1%} t={met['bt_trades']}", flush=True)

    if not rows:
        print("No qualifying symbols (need data + >= min trades + 正收益/正Sharpe).")
        return

    df_m = pd.DataFrame(rows)
    for col in ("liquidity", "atr_pct", "adx", "bt_sharpe"):
        df_m[f"r_{col}"] = df_m[col].rank(pct=True)
    df_m["score"] = sum(
        SCREENER_WEIGHTS[col] * df_m[f"r_{col}"] for col in SCREENER_WEIGHTS
    )
    df_m.sort_values("score", ascending=False, inplace=True)

    selected = df_m.head(SCREENER_TOP_N)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "interval": interval,
        "online": online,
        "criteria": {
            "min_quote_vol_usd": SCREENER_MIN_QUOTE_VOL_USD,
            "min_trades": SCREENER_MIN_TRADES,
            "min_sharpe": SCREENER_MIN_SHARPE,
            "min_return": SCREENER_MIN_RETURN,
            "lookback_bars": SCREENER_LOOKBACK_BARS,
            "weights": SCREENER_WEIGHTS,
        },
        "note": "人工复查：编辑 enabled 开关或 notes；可手动增删 symbols。",
        "selected": [
            {
                "symbol": r["symbol"],
                "enabled": True,
                "score": round(float(r["score"]), 4),
                "liquidity_usd": round(float(r["liquidity"]), 0),
                "atr_pct": round(float(r["atr_pct"]), 5),
                "adx": round(float(r["adx"]), 2),
                "bt_sharpe": round(float(r["bt_sharpe"]), 3),
                "bt_return": round(float(r["bt_return"]), 4),
                "bt_trades": int(r["bt_trades"]),
                "bt_max_dd": round(float(r["bt_max_dd"]), 4),
                "notes": "",
            }
            for _, r in selected.iterrows()
        ],
        "candidates_ranked": [
            {"symbol": r["symbol"], "score": round(float(r["score"]), 4),
             "bt_sharpe": round(float(r["bt_sharpe"]), 3)}
            for _, r in df_m.iterrows()
        ],
    }

    WATCHLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    WATCHLIST_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 64)
    print(f"  入选 {len(selected)} / 评分 {len(df_m)} 个候选 → {WATCHLIST_PATH}")
    for _, r in selected.iterrows():
        print(f"  {r['symbol']:14s} score={r['score']:.3f} "
              f"S={r['bt_sharpe']:.2f} ret={r['bt_return']:+.1%} adx={r['adx']:.0f}")
    print("=" * 64)


if __name__ == "__main__":
    main()
