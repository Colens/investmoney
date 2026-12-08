import pandas as pd

def prediction_comparison(predictions: pd.DataFrame):
    pivot = predictions.pivot(index="date", columns="model", values="prob_up")
    return pivot.sort_index()

def save_equity_curves(predictions, output_path, cost_bps=20, threshold=0.52, horizon=5):
    frames = []
    for name, df in predictions.groupby("model"):
        df = df.sort_values("date").reset_index(drop=True).iloc[::horizon].copy()
        signal = (df["prob_up"] >= threshold).astype(int)
        df["net_return"] = signal * df["forward_return"] - signal * cost_bps / 10000
        df["equity"] = (1 + df["net_return"].fillna(0)).cumprod()
        frames.append(df[["date", "model", "equity", "net_return"]])
    result = pd.concat(frames, ignore_index=True)
    result.to_csv(output_path, index=False)
    return result
