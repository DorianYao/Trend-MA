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
STOP_SLIPPAGE_PCT = 0.0010  # 止损额外滑点（跳空/触发后冲击），叠加在普通滑点上
MAINTENANCE_MARGIN_RATE = 0.004

# ── Funding (perpetual swap) ──
FUNDING_ENABLED = True
FUNDING_INTERVAL_HOURS = 8          # Binance USDT-M 永续每 8h 结算一次
DEFAULT_FUNDING_RATE = 0.0001       # 0.01% / 8h — 无真实数据时的常数兜底

# ── ATR risk-based position sizing ──
SIZING_MODE = "atr"                 # "atr" 风险定仓 | "full" 满仓×杠杆
RISK_PER_TRADE_PCT = 0.01           # 单笔风险占账户权益比例
ATR_STOP_MULT = 2.0                 # 止损距离 = atr_stop_mult * ATR
TP_R_MULTIPLE = 2.0                 # 止盈 = tp_r_multiple * 止损距离(R)

# ── Grid-search statistical robustness ──
MIN_TRADES_GRID = 20                # 网格结果入库的最低交易笔数
MIN_TRADES_PICK = 20                # pick_best 选最优的最低交易笔数
PARAM_STABILITY_MIN = 0.5           # 邻域盈利比例门槛（防孤岛参数）

# ── Volume confirmation filter (auxiliary) ──
USE_VOLUME_FILTER = False           # 默认关闭；入场要求成交量放大
VOLUME_MA_PERIOD = 20               # 成交量均线周期
VOLUME_MULT = 1.0                   # 入场要求 volume >= volume_ma * mult

# ── Aggressive preset: up to 10x + pyramiding + trailing stop ──
# 追求最快最大收益：满仓×高杠杆、分批金字塔加仓堆叠、ATR 移动止损让利润奔跑。
# 作为 TrendMAConfig 的字段覆盖使用（见 scripts/run_aggressive_2026.py）。
TREND_MA_AGGRESSIVE = {
    "fast_period": 7,
    "slow_period": 20,
    "wait_bars": 0,             # 不等待，最快入场
    "leverage": 10,             # 最高 10x
    "sizing_mode": "full",      # 满仓×杠杆（关闭 ATR 风险定仓）
    "enable_filters": True,     # 仍用震荡过滤，避免绞肉
    "allow_pyramiding": True,   # 趋势延续金字塔加仓
    "max_adds": 2,              # 初始 1 批 + 最多 2 批 ≈ 满杠杆
    "pyramid_fraction": 0.34,
    "pyramid_step_atr": 1.0,
    "use_trailing_stop": True,  # ATR 移动止损
    "trailing_atr_mult": 3.0,
    "use_fast_slope_blend": True,
    "enable_daily_stop_halt": True,
}

# ── Symbol screener (auto-build a tradable watchlist) ──
WATCHLIST_PATH = ROOT_DIR / "config" / "watchlist.json"
SCREENER_INTERVAL = "1h"            # 评分用周期
SCREENER_LOOKBACK_BARS = 4000       # 回看 bar 数（1h≈166天）
SCREENER_MIN_QUOTE_VOL_USD = 50e6   # 24h 成交额下限（流动性）
SCREENER_MIN_TRADES = 15            # 回测最少交易数才纳入打分
SCREENER_TOP_N = 15                 # 写入 watchlist 的入选数
# 硬门槛：回测明显亏损/负风险调整收益的币直接淘汰，不靠流动性/波动率“买分”混入
SCREENER_MIN_SHARPE = 0.3           # 回测 Sharpe 下限（< 此值淘汰）
SCREENER_MIN_RETURN = 0.0           # 回测收益下限（<= 此值淘汰）
SCREENER_WEIGHTS = {                # 综合评分权重（百分位排名加权）
    "bt_sharpe": 0.55,              # 策略适配度（近段回测 Sharpe）——主导项
    "adx": 0.18,                    # 趋势性
    "atr_pct": 0.14,                # 波动率（越大越有肉）
    "liquidity": 0.13,              # 流动性
}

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
