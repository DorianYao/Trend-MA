"""Project-wide settings. Main strategy: Trend MA."""

from pathlib import Path

# ── Paths ──
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "output"
SCRIPTS_DIR = ROOT_DIR / "scripts"
REPORT_DIR = ROOT_DIR / "report"

# ── Trading defaults ──
INITIAL_CAPITAL = 10_000.0
MAKER_FEE = 0.0002
TAKER_FEE = 0.0005
SLIPPAGE_PCT = 0.0004  # 0.04% — 多币种回测默认滑点（买贵/卖贱）
MAINTENANCE_MARGIN_RATE = 0.004

# ── Main strategy: Trend MA ──
TREND_MA_SYMBOLS = {
    "BEATUSDT": "2025-11-12",
    "SNXUSDT": "2020-07-09",
}
TREND_MA_INTERVALS = ["1d", "1h", "30m"]
TREND_MA_LOWER_TF = {"1d": "1h", "4h": "1h", "1h": "15m", "30m": "5m"}
TREND_MA_BARS_PER_YEAR = {
    "1d": 365,
    "4h": 6 * 365,
    "1h": 24 * 365,
    "30m": 48 * 365,
}

TREND_MA_FAST_PERIODS = [5, 7, 8, 10]
TREND_MA_SLOW_PERIODS = [20, 25, 30, 50]
TREND_MA_WAIT_BARS = [0, 1, 2]
TREND_MA_LEVERAGES = [2, 3]

# Default strategy parameters (best-known from backtests)
TREND_MA_DEFAULT = {
    "fast_period": 7,
    "slow_period": 20,
    "fast_type": "EMA",
    "slow_type": "SMA",
    "leverage": 2,
    "wait_bars": 2,
    "enable_filters": True,
    "use_fast_slope_blend": True,
    "enable_daily_stop_halt": True,
    "daily_stop_loss_limit": 3,
    "halt_hours": 48.0,
}

# ── Multi-symbol pool backtest (classified sampling) ──
# 15–20 tokens across 4 coin-type groups for strategy stress testing.
TREND_MA_POOL_START = "2023-01-01"  # common floor when symbol is newer

TREND_MA_POOL_GROUPS = {
    "anchor": {
        "label": "行业锚定组",
        "label_en": "anchor",
        "purpose": "大市值/高流动 — 检验主仓位交易系统（1h/4h）",
        "intervals": ["4h", "1h"],
        "symbols": {
            "BTCUSDT": "2020-01-01",
            "ETHUSDT": "2020-01-01",
            "SOLUSDT": "2022-01-01",
        },
    },
    "beta": {
        "label": "强Beta动能组",
        "label_en": "beta",
        "purpose": "高波动叙事龙头 — 检验 EMA 斜率止盈与盈亏比极限",
        "intervals": ["1h", "30m"],
        "symbols": {
            "ORDIUSDT": "2023-12-01",
            "FETUSDT": "2023-01-01",
            "WIFUSDT": "2024-03-01",
        },
    },
    "small_cap": {
        "label": "妖币/小盘组",
        "label_en": "small_cap",
        "purpose": "高成交/低市值 — 插针与 3%/5% 止损深度测试",
        "intervals": ["30m", "1h"],
        "symbols": {
            "1000PEPEUSDT": "2023-05-05",
            "1000BONKUSDT": "2023-12-15",
            "1000FLOKIUSDT": "2023-01-01",
            "NOTUSDT": "2024-05-16",
            "MEMEUSDT": "2023-11-03",
        },
    },
    "chop": {
        "label": "历史绞肉机组",
        "label_en": "chop",
        "purpose": "长期宽幅震荡 — ADX+布林带+慢线走平 三重过滤器高压测试",
        "intervals": ["1h", "30m"],
        "symbols": {
            "COMPUSDT": "2023-01-01",
            "CRVUSDT": "2023-01-01",
            "DOTUSDT": "2023-01-01",
        },
    },
}

# Pool backtest: enable slippage + output heatmaps per symbol/interval
TREND_MA_POOL_USE_SLIPPAGE = True
TREND_MA_POOL_OUTPUT_DIR = OUTPUT_DIR / "pool"
TREND_MA_POOL_2026_START = "2026-01-01"
TREND_MA_POOL_2026_OUTPUT_DIR = OUTPUT_DIR / "pool_2026"

# ── Legacy (15m dual-MA framework) ──
SYMBOL = "BEATUSDT"
INTERVAL = "15m"
START_DATE = "2025-11-18"
BARS_PER_YEAR = 96 * 365
