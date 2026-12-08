from pathlib import Path
from datetime import datetime
import json
import pandas as pd
import matplotlib.pyplot as plt
from .backtest import save_equity_curves

def write_report(predictions, metrics, external_errors, output_root="reports",
                 cost_bps=20, threshold=0.52, horizon=5):
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(output_root) / run_id
    out.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(out / "predictions.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    equity = save_equity_curves(predictions, out / "equity_curves.csv", cost_bps, threshold, horizon)
    plt.figure(figsize=(11, 5))
    for name, group in equity.groupby("model"):
        plt.plot(pd.to_datetime(group["date"]), group["equity"], label=name)
    plt.title(f"Out-of-sample equity ({horizon}-day non-overlapping cohorts)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "equity_curves.png", dpi=150)
    plt.close()
    lines = ["# 样本外实验报告", "", f"- 实验编号：{run_id}",
             f"- 生成时间：{datetime.now().isoformat(timespec='seconds')}",
             f"- 预测目标：未来 {horizon} 个 A 股交易日收益方向",
             f"- 交易成本假设：单次往返 {cost_bps} bps",
             f"- 做多阈值：上涨概率 >= {threshold}",
             f"- 收益估算：每隔 {horizon} 个交易日取一个预测点，避免前瞻收益重叠", "",
             "## 样本外指标", "",
             "| 模型 | 样本数 | 准确率 | 平衡准确率 | AUC | 做多比例 | 策略累计收益 | 最大回撤 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m in metrics:
        def fmt(v):
            return "N/A" if v is None else f"{v:.4f}"
        lines.append(f"| {m['model']} | {m['samples']} | {fmt(m['accuracy'])} | {fmt(m['balanced_accuracy'])} | {fmt(m['auc'])} | {fmt(m['long_rate'])} | {fmt(m['strategy_total_return'])} | {fmt(m['strategy_max_drawdown'])} |")
    lines += ["", "## 外部数据源状态", ""]
    if external_errors:
        lines += [f"- {k}: {v}" for k, v in external_errors.items()]
    else:
        lines.append("- 本次配置的外部数据源均成功返回数据。")
    lines += ["", "## 如何解读", "",
        "- 重点比较 C_combined 与 A_ashare_only 的样本外表现，而不是只看单一准确率。",
        "- B_external_only 用来观察外部信息本身是否包含方向信号。",
        "- 只有跨多个测试年份、市场阶段、成本假设仍稳健，才值得进一步研究。",
        "- 这里是非重叠 5 日区间的简化回测；不模拟停牌、涨跌停、指数成分调整、滑点及逐笔成交，不能直接据此实盘。",
        "- AUC、准确率和收益都可能受样本分布、指数成分变化及数据源修订影响。",
        "", "## 重要限制", "",
        "本报告是历史样本外实验，不代表未来预测能力。若外部变量覆盖不足，B/C 模型可能不可用或结果不稳定。"]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return out
