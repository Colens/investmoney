from __future__ import annotations
from pathlib import Path
import logging
import pandas as pd

log = logging.getLogger(__name__)

def _read_cache(path):
    if path.exists():
        df = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
        return df
    return None

def load_benchmark(code: str, start: str, end: str | None, cache_dir="data/raw", refresh=False):
    cache = Path(cache_dir) / f"benchmark_{code}.csv"
    if not refresh:
        cached = _read_cache(cache)
        if cached is not None and len(cached) > 100:
            return cached
    import akshare as ak
    end_date = (end or pd.Timestamp.today().strftime("%Y-%m-%d")).replace("-", "")
    start_date = start.replace("-", "")
    last_error = None
    for fn_name in ("index_zh_a_hist", "index_zh_daily_sina"):
        try:
            fn = getattr(ak, fn_name)
            if fn_name == "index_zh_a_hist":
                raw = fn(symbol=code, period="daily", start_date=start_date, end_date=end_date)
                rename = {"日期": "date", "开盘": "open", "收盘": "close",
                          "最高": "high", "最低": "low", "成交量": "volume", "成交额": "amount"}
            else:
                raw = fn(symbol=code)
                rename = {"date": "date", "open": "open", "close": "close",
                          "high": "high", "low": "low", "volume": "volume"}
            raw = raw.rename(columns=rename)
            if "date" not in raw.columns or "close" not in raw.columns:
                raise ValueError(f"{fn_name} 返回字段不符合预期：{list(raw.columns)}")
            keep = [c for c in ("open", "high", "low", "close", "volume", "amount") if c in raw.columns]
            df = raw.assign(date=pd.to_datetime(raw["date"]))[["date"] + keep].set_index("date")
            for c in keep:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            df = df.loc[pd.to_datetime(start):]
            if end:
                df = df.loc[:pd.to_datetime(end)]
            df = df.dropna(subset=["close"]).sort_index()
            cache.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(cache, index_label="date")
            return df
        except Exception as exc:
            last_error = exc
            log.warning("AKShare %s 失败：%s", fn_name, exc)
    raise RuntimeError(f"无法获取 A 股指数 {code} 历史数据：{last_error}")

def load_external(tickers: dict, start: str, end: str | None, cache_dir="data/raw", refresh=False):
    """Download global-market daily closes. Return (wide dataframe, per-symbol errors)."""
    from pathlib import Path
    import yfinance as yf
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    frames, errors = [], {}
    for name, ticker in tickers.items():
        cache = root / f"external_{name}.csv"
        try:
            cached = None if refresh else _read_cache(cache)
            if cached is not None and "close" in cached and len(cached) > 50:
                s = cached["close"].rename(name)
            else:
                hist = yf.download(ticker, start=start, end=end, auto_adjust=True,
                                   progress=False, threads=False)
                if hist.empty:
                    raise RuntimeError("Yahoo Finance 返回空数据")
                close = hist["Close"]
                if isinstance(close, pd.DataFrame):
                    close = close.iloc[:, 0]
                s = pd.to_numeric(close, errors="coerce").dropna().rename(name)
                pd.DataFrame({"close": s}).to_csv(cache, index_label="date")
            s.index = pd.to_datetime(s.index).tz_localize(None)
            frames.append(s)
        except Exception as exc:
            errors[name] = str(exc)
            log.warning("外部数据 %s (%s) 不可用：%s", name, ticker, exc)
    if not frames:
        return pd.DataFrame(), errors
    return pd.concat(frames, axis=1).sort_index(), errors
