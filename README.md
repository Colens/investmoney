# A股外部信号预测实验室

> 用可复现的样本外实验，检验外部市场变量是否能改善 A 股未来 5 个交易日方向预测。研究工具，不构成投资建议，不连接券商、不自动交易。

## 实验问题

对沪深300（000300）比较三组模型：

- **A：A股自身信息**：指数收益、波动率、均线偏离、成交量变化。
- **B：外部市场信息**：标普500、纳斯达克、黄金、原油、美元指数、VIX、铜。
- **C：A股 + 外部信息**：检验外部变量是否带来增量预测价值。

预测目标是交易日 t 收盘后可获得的信息，对 t+5 个 A 股交易日收盘价的收益方向进行预测。

## 关键：时间戳对齐，避免未来数据泄漏

不能按日历日期直接 merge。A 股在北京时间 15:00 收盘，而美国同一日历日期的日线要到北京时间次日才完整。

当前实现采用保守的可用时间规则：

1. A 股每个样本的决策时点固定为交易日 15:10（Asia/Shanghai），给收盘数据发布和落库留出缓冲。
2. Yahoo Finance 的外部日线只有日期标签，没有可靠统一的发布时间，因此不假装它在当地收盘瞬间已可用。
3. 每根外部日线保守标记为该交易所本地日期 23:59:59 才可用；时区按配置转换，自动处理夏令时。
4. 所有决策时间和数据可用时间统一转换为 UTC，再使用 backward as-of 对齐；只允许决策时点之前已可用的最近一根外部日线。
5. 外部市场的 1 日、5 日收益率先在该市场自己的交易日序列上计算，再映射到 A 股决策日；不会先填充到 A 股日历后重复计算收益。
6. 外部观测超过 7 个自然日仍未更新时，视为缺失，不会无限期沿用旧价格。
7. 每次运行导出 external_alignment_audit.csv，记录 A 股决策时间、外部源日期、可用时间和数据年龄（小时），同时报告每个数据源的有效覆盖率。

这是一种有意偏保守的同步方式。它避免把美国当日收盘数据提前塞给中国当日预测，但可能牺牲一部分时效性。若将来接入带有真实发布时间的分钟/日线数据，应改用供应商时间戳替代这个保守假设。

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

如果你已经有旧版 config.yaml，建议补充 config.example.yaml 中的 external.source_timezones、external.max_staleness_days 和 experiment.decision_time 配置；代码对常见指数和期货有默认时区。

## 结果

每次实验写入 reports/<run_id>/：

- summary.md：样本外指标、数据源状态、时间对齐规则和覆盖率。
- metrics.json：Accuracy、Balanced Accuracy、AUC、非重叠区间策略收益、最大回撤。
- predictions.csv：逐日样本外预测。
- equity_curves.csv / equity_curves.png：非重叠区间净值曲线。
- external_alignment_audit.csv：每个 A 股决策日对应的外部源日期、可用时间及数据年龄。

## 研究约束

- 按时间顺序训练和测试，不随机打乱。
- 训练样本的 5 日前瞻标签不得跨越测试区间边界，采用 5 个交易日 purge。
- 外部收益在源市场交易日计算后再对齐。
- 超过最大陈旧时间的外部数据视为缺失。
- 回测用每隔 5 个交易日抽取一个预测点，避免把重叠的 5 日收益错误地连续复利。
- 仍未模拟停牌、涨跌停、指数成分变化、滑点和逐笔成交；不能直接据此实盘。

## 本地测试

```powershell
python -m pytest
```

GitHub Actions 会在每次 push / pull request 时自动执行测试。

## License

MIT
