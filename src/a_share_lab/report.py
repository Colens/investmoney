from pathlib import Path
from datetime import datetime
import json
import pandas as pd
import matplotlib.pyplot as plt
from .backtest import save_equity_curves


def write_report(predictions, metrics, external_errors, output_root="reports",
                 cost_bps=20, threshold=0.52, horizon=5, alignment_audit=None,
                 source_timezones=None, decision_time="15:10",
                 max_staleness_days=7):
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(output_root) / run_id
    out.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(out / "predictions.csv", index=False)
    (out / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    equity = save_equity_curves(
        predictions, out / "equity_curves.csv", cost_bps, threshold, horizon
    )
    plt.figure(figsize=(11, 5))
    for name, group in equity.groupby("model"):
        plt.plot(pd.to_datetime(group["date"]), group["equity"], label=name)
    plt.title(f"Out-of-sample equity ({horizon}-day non-overlapping cohorts)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "equity_curves.png", dpi=150)
    plt.close()

    if alignment_audit is not None and not alignment_audit.empty:
        alignment_audit.to_csv(out / "external_alignment_audit.csv", index_label="ashare_date")
        age_cols = [c for c in alignment_audit if c.endswith("_age_hours")]
        coverage = {
            col.removesuffix("_age_hours"): float(alignment_audit[col].notna().mean())
            for col in age_cols
        }
    else:
        coverage = {}

    lines = [
        "# 样本外实验报告", "",
        f"- 实验编号：{run_id}",
        f"- 生成时间：{datetime.now().isoformat(timespec='seconds')}",
        f"- 决策时点：A股交易日 {decision_time}（Asia/Shanghai，收盘后留出数据落库缓冲）",
        "- 外部日线可用时点：对应交易所本地日期 23:59:59（保守假设）",
        "- 对齐规则：统一转换为 UTC 时间戳，使用 backward as-of，只取决策时点之前已可用的最近一根外部日线",
        f"- 外部数据最大允许陈旧时间：{max_staleness_days} 个自然日，超过后视为缺失",
        f"- 预测目标：未来 {horizon} 个 A 股交易日收益方向",
        f"- 交易成本假设：单次往返 {cost_bps} bps",
        f"- 做多阈值：上涨概率 >= {threshold}",
        f"- 收益估算：每隔 {horizon} 个交易日取一个预测点，避免前瞻收益重叠",
        "", "## 外部市场时区假设", "",
    ]
    for name, timezone in (source_timezones or {}).items():
        lines.append(f"- {name}: {timezone}")

    lines += ["", "## 外部数据覆盖率", ""]
    if coverage:
        for name, ratio in coverage.items():
            lines.append(f"- {name}: {ratio:.1%}（在 A 股决策时点存在未超时外部观测的比例）")
    else:
        lines.append("- 无可用外部时间对齐审计数据。")

    lines += [
        "", "## 样本外指标", "",
        "| 模型 | 样本数 | 准确率 | 平衡准确率 | AUC | 做多比例 | 策略累计收益 | 最大回撤 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in metrics:
        def fmt(v):
            return "N/A" if v is None else f"{v:.4f}"
        lines.append(
            f"| {m['model']} | {m['samples']} | {fmt(m['accuracy'])} | "
            f"{fmt(m['balanced_accuracy'])} | {fmt(m['auc'])} | "
            f"{fmt(m['long_rate'])} | {fmt(m['strategy_total_return'])} | "
            f"{fmt(m['strategy_max_drawdown'])} |"
        )

    lines += ["", "## 外部数据源状态", ""]
    if external_errors:
        lines += [f"- {k}: {v}" for k, v in external_errors.items()]
    else:
        lines.append("- 本次配置的外部数据源均成功返回数据。")

    lines += [
        "", "## 时间对齐审计", "",
        "- 审计文件：external_alignment_audit.csv",
        "- 每个 A 股决策日记录外部源日期、保守可用时间和数据年龄（小时）。",
        "- 超过最大陈旧时间的数据不会继续向前填充；对应特征保持缺失。",
        "", "## 如何解读", "",
        "- 重点比较 C_combined 与 A_ashare_only 的样本外表现，而不是只看单一准确率。",
        "- B_external_only 用来观察外部信息本身是否包含方向信号。",
        "- 外部收益先在各自市场交易日序列上计算，再按可用时间对齐。",
        "- 只有跨多个测试年份、市场阶段、成本假设仍稳健，才值得进一步研究。",
        "- 这里是非重叠 5 日区间的简化回测；不模拟停牌、涨跌停、指数成分调整、滑点及逐笔成交，不能直接据此实盘。",
        "- AUC、准确率和收益都可能受样本分布、指数成分变化及数据源修订影响。",
        "", "## 重要限制", "",
        "外部日线数据本身不提供统一的实际发布时间。本实验把每根日线保守视为在交易所本地日历日 23:59:59 才可用；若供应商的日线定义或修订机制不同，仍需进一步核验。",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return out
