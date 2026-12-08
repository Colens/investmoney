# A股外部信号预测实验室

> 用可复现的样本外实验，检验外部市场变量是否能改善 A 股未来 5 个交易日方向预测。研究工具，不构成投资建议，不连接券商、不自动交易。

## 实验问题

对同一只基准指数（默认沪深300，代码 000300），比较三组模型：

- **A：A股自身信息**：指数收益、波动率、均线偏离、成交量变化等。
- **B：外部市场信息**：标普500、纳斯达克、黄金、原油、美元指数、VIX 等（数据源可用时）。
- **C：A股 + 外部信息**：检验外部变量是否带来增量预测价值。

预测目标：从交易日 t 收盘价到 t+5 个 A 股交易日收盘价的收益率；默认以收益率大于 0 作为上涨。外部市场数据整体滞后一条观测再对齐，采取保守口径，减少时区导致的未来数据泄漏。

## 快速开始（Windows）

需要 Python 3.11+。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
Copy-Item config.example.yaml config.yaml
python -m a_share_lab run
```

首次运行会下载历史数据并缓存到 `data/raw/`。如果 yfinance 或 AKShare 数据源暂时不可用，程序会在报告中记录错误，不会伪造结果。也可单独执行：

```powershell
python -m a_share_lab run --start 2015-01-01 --end 2026-12-01
python -m a_share_lab report
python -m pytest
```

## 结果

每次实验写入一个带时间戳的目录：

- `reports/<run_id>/summary.md`：结论、数据覆盖、样本外指标和限制。
- `metrics.json`：Accuracy、Balanced Accuracy、AUC、非重叠区间策略收益、最大回撤。
- `predictions.csv`：每个模型逐日样本外预测。
- `equity_curves.csv`：每隔 5 个交易日取一个预测点的非重叠区间净值曲线。

只有当 C 在多个时间窗口、不同市场阶段、考虑交易成本后稳定优于 A，才有理由认为外部变量提供了增量信息。单次准确率高于 50% 不足以证明存在可交易优势。

## 重要研究约束

1. 按时间顺序训练和测试，不随机打乱。
2. 训练样本的 5 日前瞻标签不得跨越测试区间边界；代码采用 5 个交易日 purge。
3. 特征只使用 t 日及之前可用的数据；外部序列滞后一条观测。
4. 交易信号按 t 日收盘后生成，回测用每隔 5 个交易日抽取一个信号，避免把重叠的 5 日收益错误地连续复利；扣除往返成本假设。
5. 5 日标签存在重叠，因此方向指标不是独立同分布样本的简单显著性检验。
6. 本项目只做研究回测，不能保证数据源完整、预测有效或未来收益。

## 配置

编辑 `config.yaml`。默认指数为沪深300。可关闭外部源或更换标的。AKShare、Yahoo Finance 属于外部数据源，接口稳定性、可访问性及数据授权由使用者自行确认。

## 项目结构

```
config.example.yaml
src/a_share_lab/
  __main__.py cli.py config.py data.py features.py modeling.py backtest.py report.py
tests/
```

## License

MIT
