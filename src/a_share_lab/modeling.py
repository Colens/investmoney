import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

def make_model(seed=42):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(), LogisticRegression(C=0.15, max_iter=2000, class_weight="balanced",
                                             random_state=seed))

def walk_forward(features: pd.DataFrame, target: pd.DataFrame, horizon=5,
                 min_years=5, test_years=1, seed=42):
    data = features.join(target).dropna(subset=["forward_return", "target_up"])
    data = data.dropna(axis=0, how="all", subset=list(features.columns))
    data["target_up"] = data["target_up"].astype(int)
    years = sorted(data.index.year.unique())
    predictions = []
    if len(years) <= min_years:
        raise ValueError(f"有效年份只有 {len(years)} 年，至少需要超过 {min_years} 年")
    start_pos = min_years
    while start_pos < len(years):
        test_group = years[start_pos:start_pos + test_years]
        if not test_group:
            break
        test_start = pd.Timestamp(f"{test_group[0]}-01-01")
        test_end = pd.Timestamp(f"{test_group[-1]}-12-31")
        test = data.loc[(data.index >= test_start) & (data.index <= test_end)]
        # Purge training labels whose forward horizon overlaps the test start.
        train = data.loc[data.index < test_start].iloc[:-horizon]
        if len(train) < 300 or test.empty or train["target_up"].nunique() < 2:
            start_pos += test_years
            continue
        for name, cols in featuresets(features).items():
            cols = [c for c in cols if c in data.columns]
            if not cols:
                continue
            model = make_model(seed)
            model.fit(train[cols], train["target_up"])
            prob = model.predict_proba(test[cols])[:, 1]
            part = pd.DataFrame({"date": test.index, "model": name,
                "prob_up": prob, "pred_up": (prob >= 0.5).astype(int),
                "forward_return": test["forward_return"].values,
                "actual_up": test["target_up"].values})
            predictions.append(part)
        start_pos += test_years
    if not predictions:
        raise RuntimeError("没有生成样本外预测。请扩大数据区间或检查数据源。")
    return pd.concat(predictions, ignore_index=True)

def featuresets(features):
    a = [c for c in features.columns if c.startswith("a_")]
    b = [c for c in features.columns if c.startswith("ext_")]
    return {"A_ashare_only": a, "B_external_only": b, "C_combined": a + b}

def calculate_metrics(predictions: pd.DataFrame, cost_bps=20, threshold=0.52, horizon=5):
    rows = []
    for name, df in predictions.groupby("model"):
        df = df.sort_values("date").reset_index(drop=True)
        y, p = df["actual_up"].astype(int), df["prob_up"]
        pred = (p >= 0.5).astype(int)
        try:
            auc = float(roc_auc_score(y, p)) if y.nunique() > 1 else None
        except Exception:
            auc = None
        # Use non-overlapping horizon cohorts for portfolio-return estimates.
        cohort = df.iloc[::horizon].copy()
        signal = (cohort["prob_up"] >= threshold).astype(int)
        net = signal * cohort["forward_return"] - signal * (cost_bps / 10000.0)
        equity = (1 + net.fillna(0)).cumprod()
        drawdown = equity / equity.cummax() - 1
        rows.append({"model": name, "samples": int(len(df)),
            "accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "auc": auc, "mean_forward_return_when_long": float(cohort.loc[signal == 1, "forward_return"].mean()) if signal.sum() else None,
            "long_rate": float(signal.mean()), "strategy_total_return": float(equity.iloc[-1] - 1),
            "strategy_max_drawdown": float(drawdown.min()),
            "nonoverlap_buy_hold_total_return": float((1 + cohort["forward_return"]).prod() - 1),
            "strategy_cohorts": int(len(cohort))})
    return rows
