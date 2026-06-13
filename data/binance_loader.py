"""Binance K-line data downloader with gap filling and timestamp conversion."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import requests

from config import DATA_DIR, SYMBOL, INTERVAL, START_DATE


class BinanceDataLoader:
    """Download and preprocess historical OHLCV data from Binance."""

    SPOT_URL = "https://api.binance.com/api/v3/klines"
    FUTURES_URL = "https://fapi.binance.com/fapi/v1/klines"
    FUNDING_URL = "https://fapi.binance.com/fapi/v1/fundingRate"

    INTERVAL_MS = {
        "1m": 60_000,
        "5m": 300_000,
        "15m": 900_000,
        "30m": 1_800_000,
        "1h": 3_600_000,
        "4h": 14_400_000,
        "1d": 86_400_000,
    }

    def __init__(
        self,
        symbol: str = SYMBOL,
        interval: str = INTERVAL,
        data_dir: Path = DATA_DIR,
    ):
        self.symbol = symbol
        self.interval = interval
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.interval_ms = self.INTERVAL_MS[interval]

    def _fetch_klines(
        self,
        market: Literal["spot", "futures"],
        start_ms: int,
        end_ms: int | None = None,
        limit: int = 1000,
    ) -> list:
        url = self.SPOT_URL if market == "spot" else self.FUTURES_URL
        params = {
            "symbol": self.symbol,
            "interval": self.interval,
            "startTime": start_ms,
            "limit": limit,
        }
        if end_ms is not None:
            params["endTime"] = end_ms

        for attempt in range(5):
            try:
                resp = requests.get(url, params=params, timeout=30)
                resp.raise_for_status()
                return resp.json()
            except requests.RequestException as e:
                if attempt == 4:
                    raise RuntimeError(f"Failed to fetch klines: {e}") from e
                time.sleep(2 ** attempt)
        return []

    def _symbol_available(self, market: Literal["spot", "futures"]) -> bool:
        url = self.SPOT_URL if market == "spot" else self.FUTURES_URL
        try:
            resp = requests.get(
                url,
                params={"symbol": self.symbol, "interval": self.interval, "limit": 1},
                timeout=15,
            )
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def download(
        self,
        start_date: str = START_DATE,
        end_date: str | None = None,
        market: Literal["spot", "futures"] = "spot",
        force: bool = False,
    ) -> pd.DataFrame:
        """Download full history and save to CSV."""
        cache_file = self.data_dir / f"{self.symbol}_{self.interval}_{market}.csv"

        if cache_file.exists() and not force:
            df = pd.read_csv(cache_file, parse_dates=["datetime"])
            df.set_index("datetime", inplace=True)
            return df

        actual_market = market
        if market == "spot" and not self._symbol_available("spot"):
            if self._symbol_available("futures"):
                print(
                    f"  Note: {self.symbol} not listed on spot; "
                    f"using futures klines for spot simulation."
                )
                actual_market = "futures"
            else:
                raise RuntimeError(
                    f"{self.symbol} not available on spot or futures."
                )

        start_ms = int(
            datetime.strptime(start_date, "%Y-%m-%d")
            .replace(tzinfo=timezone.utc)
            .timestamp()
            * 1000
        )
        end_ms = (
            int(
                datetime.strptime(end_date, "%Y-%m-%d")
                .replace(tzinfo=timezone.utc)
                .timestamp()
                * 1000
            )
            if end_date
            else int(datetime.now(timezone.utc).timestamp() * 1000)
        )

        all_klines: list = []
        current_start = start_ms

        print(
            f"Downloading {self.symbol} {self.interval} ({market}"
            f"{f' via {actual_market}' if actual_market != market else ''}) "
            f"from {start_date}..."
        )

        while current_start < end_ms:
            batch = self._fetch_klines(actual_market, current_start, end_ms)
            if not batch:
                break
            all_klines.extend(batch)
            last_open_time = batch[-1][0]
            next_start = last_open_time + self.interval_ms
            if next_start <= current_start:
                break
            current_start = next_start
            time.sleep(0.1)

        if not all_klines:
            raise RuntimeError(
                f"No data returned for {self.symbol}. "
                "Verify the symbol exists on Binance."
            )

        df = self._klines_to_dataframe(all_klines)
        df = self._fill_gaps(df, start_ms, end_ms)
        df.to_csv(cache_file)
        print(f"Saved {len(df)} bars to {cache_file}")
        return df

    def download_funding(
        self,
        start_date: str = START_DATE,
        end_date: str | None = None,
        force: bool = False,
    ) -> pd.Series:
        """Download USDT-M perpetual funding-rate history (8h settlements).

        Returns a Series indexed by settlement timestamp with the funding rate
        applied to a *long* position (positive = long pays). Falls back to an
        empty Series on any network error so callers can use a constant rate.
        """
        cache_file = self.data_dir / f"{self.symbol}_funding.csv"
        if cache_file.exists() and not force:
            s = pd.read_csv(cache_file, parse_dates=["datetime"])
            return pd.Series(s["funding_rate"].values, index=s["datetime"])

        start_ms = int(
            datetime.strptime(start_date, "%Y-%m-%d")
            .replace(tzinfo=timezone.utc)
            .timestamp()
            * 1000
        )
        end_ms = (
            int(
                datetime.strptime(end_date, "%Y-%m-%d")
                .replace(tzinfo=timezone.utc)
                .timestamp()
                * 1000
            )
            if end_date
            else int(datetime.now(timezone.utc).timestamp() * 1000)
        )

        records: list = []
        current_start = start_ms
        try:
            while current_start < end_ms:
                params = {
                    "symbol": self.symbol,
                    "startTime": current_start,
                    "endTime": end_ms,
                    "limit": 1000,
                }
                resp = requests.get(self.FUNDING_URL, params=params, timeout=30)
                resp.raise_for_status()
                batch = resp.json()
                if not batch:
                    break
                records.extend(batch)
                last_t = batch[-1]["fundingTime"]
                next_start = last_t + 1
                if next_start <= current_start:
                    break
                current_start = next_start
                time.sleep(0.1)
        except (requests.RequestException, KeyError, ValueError) as exc:
            print(f"  Note: funding download failed for {self.symbol} ({exc}); "
                  "using constant fallback.")
            return pd.Series(dtype=float)

        if not records:
            return pd.Series(dtype=float)

        fdf = pd.DataFrame(records)
        fdf["datetime"] = pd.to_datetime(fdf["fundingTime"], unit="ms", utc=True)
        fdf["datetime"] = fdf["datetime"].dt.tz_localize(None)
        fdf["funding_rate"] = fdf["fundingRate"].astype(float)
        fdf = fdf[["datetime", "funding_rate"]].drop_duplicates("datetime")
        fdf.sort_values("datetime", inplace=True)
        fdf.to_csv(cache_file, index=False)
        print(f"Saved {len(fdf)} funding records to {cache_file}")
        return pd.Series(fdf["funding_rate"].values, index=fdf["datetime"])

    def _klines_to_dataframe(self, klines: list) -> pd.DataFrame:
        cols = [
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades",
            "taker_buy_base", "taker_buy_quote", "ignore",
        ]
        df = pd.DataFrame(klines, columns=cols)
        df["datetime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        df["datetime"] = df["datetime"].dt.tz_localize(None)
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)
        df.set_index("datetime", inplace=True)
        df = df[~df.index.duplicated(keep="last")]
        df.sort_index(inplace=True)
        return df[["open", "high", "low", "close", "volume"]]

    def _fill_gaps(
        self, df: pd.DataFrame, start_ms: int, end_ms: int
    ) -> pd.DataFrame:
        """Reindex to full 15m grid and forward-fill missing bars."""
        start_dt = pd.to_datetime(start_ms, unit="ms")
        end_dt = pd.to_datetime(end_ms, unit="ms")
        full_index = pd.date_range(
            start=start_dt.floor(f"{self.interval_ms // 60_000}min"),
            end=end_dt,
            freq=f"{self.interval_ms // 60_000}min",
        )
        df = df.reindex(full_index)
        missing_count = df["close"].isna().sum()
        if missing_count > 0:
            print(f"Filling {missing_count} missing bars via forward-fill")
            df["close"] = df["close"].ffill()
            df["open"] = df["open"].fillna(df["close"])
            df["high"] = df["high"].fillna(df["close"])
            df["low"] = df["low"].fillna(df["close"])
            df["volume"] = df["volume"].fillna(0)
        df.index.name = "datetime"
        df = df.dropna(subset=["close"])
        return df
