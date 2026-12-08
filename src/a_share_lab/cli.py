import argparse
import logging
import pandas as pd
from .config import load_config
from .data import load_benchmark, load_external
from .features import build_ashare_features, align_external_features, build_target
from .modeling import walk_forward, calculate_metrics
from .report import write_report


def run(args):
    cfg = load_config(args.config)
    d, e, x = cfg["data"], cfg["experiment"], cfg["external"]
    start = args.start or d["start"]
    end = args.end or d.get("end")
    decision_time = e.get("decision_time", "15:10")
    max_staleness_days = int(x.get("max_staleness_days", 7))

    print(f"下载 A 股基准指数 {d['benchmark_name']} ({d['benchmark_code']}) ...")
    ashare = load_benchmark(d["benchmark_code"], start, end, d["cache_dir"], d["refresh"])
    print(f"A股数据：{len(ashare)} 行，{ashare.index.min().date()} 至 {ashare.index.max().date()}")
    features = build_ashare_features(ashare)
    external, errors, used_timezones = pd.DataFrame(), {}, {}
    alignment_audit = pd.DataFrame(index=ashare.index)

    if x.get("enabled", True):
        print("下载外部市场数据，并按 UTC 可用时间戳对齐 ...")
        external, errors, used_timezones = load_external(
            x.get("tickers", {}), start, end, d["cache_dir"], d["refresh"],
            x.get("source_timezones", {}),
        )
        if not external.empty:
            ext_features, alignment_audit = align_external_features(
                ashare.index, external, used_timezones, decision_time, max_staleness_days
            )
            features = features.join(ext_features)
            age_cols = [c for c in alignment_audit if c.endswith("_age_hours")]
            for col in age_cols:
                print(f"外部数据覆盖率 {col}: {alignment_audit[col].notna().mean():.1%}")

    target = build_target(ashare, int(e["horizon"]))
    ext_cols = [c for c in features if c.startswith("ext_")]
    if ext_cols:
        # Compare A/B/C on the same dates where at least one external observation exists.
        features = features.dropna(subset=ext_cols, how="all")

    preds = walk_forward(
        features, target, int(e["horizon"]), int(e["train_min_years"]),
        int(e["test_years"]), int(e["random_state"]),
    )
    metrics = calculate_metrics(
        preds, float(e["transaction_cost_bps"]),
        float(e["probability_threshold"]), int(e["horizon"]),
    )
    out = write_report(
        preds, metrics, errors, cost_bps=float(e["transaction_cost_bps"]),
        threshold=float(e["probability_threshold"]), horizon=int(e["horizon"]),
        alignment_audit=alignment_audit, source_timezones=used_timezones,
        decision_time=decision_time, max_staleness_days=max_staleness_days,
    )
    print("\n实验完成。结果目录：", out)
    for metric in metrics:
        print(metric["model"], "accuracy=", round(metric["accuracy"], 4),
              "AUC=", None if metric["auc"] is None else round(metric["auc"], 4),
              "strategy_return=", round(metric["strategy_total_return"], 4))


def main():
    parser = argparse.ArgumentParser(description="A股外部信号预测实验室")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="下载数据并运行样本外实验")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--start")
    p.add_argument("--end")
    sub.add_parser("report", help="列出最近实验报告")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.command == "run":
        run(args)
    else:
        from pathlib import Path
        dirs = sorted(Path("reports").glob("*/summary.md"), reverse=True)
        if not dirs:
            print("还没有实验报告。先运行：python -m a_share_lab run")
        else:
            print(dirs[0].read_text(encoding="utf-8"))
