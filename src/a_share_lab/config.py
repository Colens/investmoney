from pathlib import Path
import yaml

DEFAULT_CONFIG = {
    "data": {"start": "2015-01-01", "end": None, "benchmark_name": "沪深300",
             "benchmark_code": "000300", "cache_dir": "data/raw", "refresh": False},
    "external": {
        "enabled": True,
        "tickers": {"SP500": "^GSPC", "NASDAQ": "^IXIC", "GOLD": "GC=F",
                    "OIL": "CL=F", "DXY": "DX-Y.NYB", "VIX": "^VIX", "COPPER": "HG=F"},
        "source_timezones": {
            "SP500": "America/New_York", "NASDAQ": "America/New_York",
            "GOLD": "America/Chicago", "OIL": "America/Chicago",
            "DXY": "America/New_York", "VIX": "America/New_York",
            "COPPER": "America/Chicago",
        },
        "max_staleness_days": 7,
    },
    "experiment": {"horizon": 5, "train_min_years": 5, "test_years": 1,
        "transaction_cost_bps": 20, "probability_threshold": 0.52,
        "random_state": 42, "decision_time": "15:10"},
}


def load_config(path="config.yaml"):
    p = Path(path)
    if not p.exists():
        p = Path("config.example.yaml")
    if not p.exists():
        return DEFAULT_CONFIG
    with p.open("r", encoding="utf-8") as f:
        user = yaml.safe_load(f) or {}
    return _merge(DEFAULT_CONFIG, user)


def _merge(base, override):
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out
