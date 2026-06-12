# 趋势均线量化回测框架

基于 Python 的加密货币合约回测系统，核心策略为 **趋势均线策略（Trend MA）**——综合多轮回测中 Sharpe 最高、回撤控制最好的方案。

自动从 Binance 下载数据、网格搜索最优均线参数、分层代币池压力测试、生成报告与参数热力图。

> **免责声明**：仅供研究学习，不构成投资建议。加密货币交易风险极高，历史收益不代表未来表现。

---

## 快速开始

```bash
pip install -r requirements.txt
python3 main.py                    # 默认 BEAT + SNX 网格搜索
python3 scripts/run_pool_backtest.py   # 14 币分层池全量回测
python3 scripts/run_pool_2026.py         # 盈利币种 2026 样本外验证
pytest tests/ -q                   # 单元测试
```

| 命令 | 输出目录 | 说明 |
|------|----------|------|
| `main.py` | `output/` | 默认币种网格搜索 + 报告 |
| `run_pool_backtest.py` | `output/pool/` | 分层池 + 热力图 + 停滞期 |
| `run_pool_2026.py` | `output/pool_2026/` | 固定最优参数，仅 2026 年 |

---

## 主策略：趋势均线（Trend MA）

### 设计思路

在多轮策略迭代（15m 双均线、MA7/25、MA99 斜率制度等）中，本策略综合表现最优：

- **BEAT 1h**：Sharpe **2.15**，回撤 **32%**
- **BEAT 30m**：Sharpe **2.56**，回撤 **27%**
- **SNX 熊市**：显著跑赢买入持有（+235% ~ +1546% vs -96%）

核心原则：**EMA 快线捕捉斜率变化，SMA 慢线锚定趋势方向**，配合震荡过滤与分批出场，2–3x 低杠杆运行。

**实盘周期建议**（见 `我的想法.md`）：人工看 K 线选定 **30m ~ 1h** 为主战场，全池回测亦指向 Beta/Meme 的 30m 表现最佳。

### 趋势判断

```
收盘价 > 慢线(SMA)  →  上行走势，只做多头相关操作
收盘价 < 慢线(SMA)  →  下行走势，只做空头相关操作
```

### 交易规则

**上行走势：**

| 事件 | 动作 |
|------|------|
| 快线(EMA)上穿慢线(SMA) | 做多（经确认后） |
| 快线斜率转负 | 减仓 50% |
| 快线斜率转正 | 回补 50% 仓位 |
| 价格跌破慢线 | 全部平仓 |

**下行走势：**

| 事件 | 动作 |
|------|------|
| 快线下穿慢线 | 做空（经确认后） |
| 快线斜率转正 | 减仓 50% |
| 快线斜率转负 | 回补 50% 仓位 |
| 价格突破慢线 | 全部平仓 |

### 震荡过滤（不开仓）

| 过滤器 | 条件 |
|--------|------|
| ADX | < 25，无趋势 |
| 布林带 | 宽度处于历史低 25% 分位（收口） |
| MA 慢线走平 | 过去 20 根 K 线斜率波动极低 |

### 交叉确认（防骗线）

- **等待确认**：金叉/死叉后等 0/1/2 根 K 线再入场
- **小周期确认**：大周期交叉后，在小周期检查价格是否站稳慢线（4h→1h，1h→15m，30m→5m）

### 风控

| 参数 | 值 |
|------|-----|
| 杠杆 | 2–3x（网格搜索） |
| 单笔止损 | 3% |
| 全仓止损 | 5% |
| 止盈 | 8% |
| 手续费 | Taker 0.05% |
| 滑点 | 0.04%（多币种/池回测默认） |
| 初始资金 | 10,000 USDT |

### 实盘 Bot 补丁（默认开启）

针对全池回测暴露的两类风险，已写入 `TrendMAConfig` 与 `TrendMAEngine`：

| 补丁 | 问题 | 实现 |
|------|------|------|
| **快线斜率平滑** | WIF/MEME 等最优参数 Stability=low，EMA7 是「孤岛」 | 斜率用 `(EMA[n-1]+EMA[n]+EMA[n+1])/3` 差分；金叉/死叉仍用单一 EMA |
| **单日止损熔断** | 30m 假信号频繁时手续费/滑点蚕食本金 | 同一自然日连续止损 ≥ 3 次 → 该币种暂停开新仓 **48 小时** |

配置项（`config/settings.py` → `TREND_MA_DEFAULT`）：

```python
use_fast_slope_blend=True
enable_daily_stop_halt=True
daily_stop_loss_limit=3
halt_hours=48.0
```

---

## 分层代币池回测

按**币性**（市值、波动率、赛道）分类抽样，非随机选币。覆盖 **14 币种 × 4 组**，含手续费 + 滑点高压测试。

| 分组 | 币种 | 周期 | 测试目的 |
|------|------|------|----------|
| 行业锚定 | BTC, ETH, SOL | 4h, 1h | 主仓位系统 |
| 强 Beta | ORDI, FET, WIF | 1h, 30m | 暴涨暴跌与斜率止盈 |
| 妖币/小盘 | 1000PEPE, 1000BONK, 1000FLOKI, NOT, MEME | 30m, 1h | 插针与止损深度 |
| 绞肉机 | COMP, CRV, DOT | 1h, 30m | ADX+BB+慢线走平 过滤器 |

> Binance 合约 Meme 符号为 `1000PEPEUSDT` 等（非 `PEPEUSDT`）。

### 池回测增强指标

- **参数热力图** — `output/pool/heatmaps/`，检验邻居参数是否同向盈利（防过拟合）
- **Max Stagnation Period** — 净值从峰值到再创新高的最长天数
- **Parameter Stability** — 最优参数 ±1 fast / ±5 slow 邻居盈利比例

### 全池主要结论

| 分组 | 结论 |
|------|------|
| 锚定 | BTC/ETH 长牛跑输持有，停滞期 1500+ 天，**不适合主仓位** |
| Beta | WIF/ORDI **30m** Sharpe 最高（~1.7–2.0），利润爆发区 |
| 小盘 | MEME 30m Sharpe **2.30**；30m 优于 1h |
| 绞肉机 | COMP 1h 交易少（~19 笔）；CRV 仍高频，过滤器需加强 |

---

## 2026 样本外验证

对全池历史**盈利**的 27 组配置，固定最优参数，仅回测 **2026-01-01 ~ 今**（含 Baseline vs Patched 对比）。

```bash
python3 scripts/run_pool_2026.py
```

| 指标 | Patched 模式结果 |
|------|------------------|
| 仍盈利 | **13 / 27** |
| Top 3 | MEME 30m +332%、WIF 30m +215%、ORDI 30m +201% |
| 锚定组 | **0 / 5** 盈利 |
| 补丁影响 | 2026 短样本内多数组与 Baseline 接近；熔断在极端绞肉日才会显著生效 |

报告：`output/pool_2026/report_2026.md`

---

## 默认测试配置

在 `config/settings.py` 中修改：

```python
# 主入口 main.py
TREND_MA_SYMBOLS = {
    "BEATUSDT": "2025-11-12",
    "SNXUSDT": "2020-07-09",
}
TREND_MA_INTERVALS = ["1d", "1h", "30m"]

# 分层池见 TREND_MA_POOL_GROUPS
# 2026 验证见 TREND_MA_POOL_2026_START = "2026-01-01"
```

---

## 项目结构

```
trade/
├── main.py
├── requirements.txt
├── tests/                          # pytest 单元测试
├── config/
│   ├── settings.py                 # 主策略 + 分层池 + 补丁默认项
│   └── legacy.py
├── data/
│   └── binance_loader.py
├── strategy/
│   └── trend_ma_strategy.py        # ★ 信号、指标、斜率平滑
├── backtest/
│   ├── trend_ma_engine.py          # ★ 引擎（滑点、熔断）
│   ├── trend_ma_runner.py          # 网格搜索
│   ├── pool_runner.py              # 分层池批量回测
│   ├── pool_2026_runner.py         # 2026 样本外验证
│   ├── heatmap.py                  # 参数热力图 + 稳定性
│   ├── metrics.py                  # Sharpe、停滞期等
│   └── trend_ma_types.py
├── report/
│   ├── trend_ma_report.py
│   ├── pool_report.py
│   └── pool_2026_report.py
├── scripts/
│   ├── run_pool_backtest.py
│   ├── run_pool_2026.py
│   └── ...                         # 见 scripts/README.md
└── output/
    ├── report.md                   # main.py 输出
    ├── pool/                       # 分层池
    └── pool_2026/                  # 2026 验证
```

---

## 实验脚本

历史策略与专项测试，见 [`scripts/README.md`](scripts/README.md)：

```bash
python3 scripts/run_snx_multiyear.py   # SNX 2023-2025 按年回测
python3 scripts/run_beat_1d.py         # BEAT 日线专项
python3 scripts/run_ma7_25.py          # MA7/MA25 简单 1h 策略
```

---

## 技术栈

Python 3.10+ · pandas · numpy · ta · matplotlib · plotly · scipy · seaborn · pytest

---

## 许可证

仅供学习与研究使用。
