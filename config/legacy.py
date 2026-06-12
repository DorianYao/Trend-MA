"""Legacy dual-MA framework configuration (15m preset/grid search)."""

# Preset MA combinations: (short, long, ma_type)
PRESET_MA_COMBOS = [
    (5, 20, "EMA"),
    (8, 21, "EMA"),
    (10, 30, "EMA"),
    (20, 60, "EMA"),
    (34, 89, "EMA"),
    (5, 20, "SMA"),
    (10, 50, "SMA"),
]

GRID_SHORT_MA = [3, 5, 8, 10, 13, 21]
GRID_LONG_MA = [20, 30, 50, 60, 89, 120, 200]

RISK_SCHEMES = {
    "A": {"type": "none"},
    "B": {"type": "fixed", "stop_loss": 0.03, "take_profit": 0.06},
    "C": {"type": "fixed", "stop_loss": 0.05, "take_profit": 0.10},
    "D": {"type": "atr", "atr_period": 14, "sl_mult": 2.0, "tp_mult": 4.0},
}

FILTER_VOLUME = "volume"
FILTER_TREND = "trend"
FILTER_ADX = "adx"

VOLUME_LOOKBACK = 20
TREND_EMA_PERIOD = 200
ADX_PERIOD = 14
ADX_THRESHOLD = 25

LEVERAGE_LEVELS = [1, 2, 3, 5, 10]

WF_TRAIN_BARS = 2880
WF_TEST_BARS = 960
WF_STEP_BARS = 960

# 15m annualization
BARS_PER_YEAR_15M = 96 * 365
