# 实验脚本

历史策略与专项测试入口，非主策略流程。

| 脚本 | 说明 |
|------|------|
| `run_beat_15m.py` | 早期 BEATUSDT 15m 双均线全量扫描 |
| `run_snx_multiyear.py` | SNXUSDT 按年 + 三年综合回测 |
| `run_ma7_25.py` | MA7/MA25 简单策略 1h |
| `run_ma99_slope.py` | MA99 斜率制度策略 |
| `run_beat_1d.py` | BEATUSDT 日线专项 |
| `run_trend_ma_legacy.py` | 趋势均线策略旧入口（已合并至 `main.py`） |
| `run_pool_backtest.py` | 分层代币池回测（14 币 / 4 组 + 热力图） |

```bash
python3 scripts/run_snx_multiyear.py
python3 scripts/run_pool_backtest.py
```
