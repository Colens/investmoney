import numpy as np
import pandas as pd

CHINA_TZ = "Asia/Shanghai"
DECISION_TIME = "15:00"

def build_ashare_features(ashare: pd.DataFrame):
    close = ashare["close"].astype(float)
    out = pd.DataFrame(index=ashare.index)
    ret = close.pct_change()
    for lag in (1, 2, 3, 5, 10, 20):
        out[f"a_ret_{lag}"] = close.pct_change(lag)
    for window in (5, 10, 20):
        out[f"a_vol_{window}"] = ret.rolling(window).std()
        out[f"a_ma_gap_{window}"] = close / close.rolling(window).mean() - 1
    if "volume" in ashare:
        vol = pd.to_numeric(ashare["volume"], errors="coerce")
        out["a_volume_change"] = vol.pct_change()
        out["a_volume_z20"] = (vol - vol.rolling(20).mean()) / vol.rolling(20).std()
    return out.replace([np.inf, -np.inf], np.nan)

def align_external_features(ashare_index, external: pd.DataFrame,
                            source_timezones: dict | None = None,
                            decision_time: str = DECISION_TIME):
    """Align foreign daily features by their conservative availability timestamps.

    Each foreign daily bar is considered available at 23:59:59 on its exchange-local
    calendar date. A-share features are timestamped at 15:00 Asia/Shanghai.
    merge_asof(backward) guarantees no future bar enters an A-share decision row.
    """
    if external is None or external.empty:
        return pd.DataFrame(index=ashare_index), pd.DataFrame()
    source_timezones = source_timezones or {}
    decision_dates = pd.DatetimeIndex(pd.to_datetime(ashare_index))
    if decision_dates.tz is not None:
        decision_dates = decision_dates.tz_convert(CHINA_TZ).tz_localize(None)
    decision_at = (decision_dates.normalize() + pd.Timedelta(hours=int(decision_time[:2]),
                    minutes=int(decision_time[3:]))).tz_localize(CHINA_TZ).tz_convert("UTC")
    left = pd.DataFrame({"decision_at": decision_at, "_row": range(len(decision_at))}).sort_values("decision_at")
    feature_parts, audit_parts = [], []
    for col in external.columns:
        tz = source_timezones.get(col, "America/New_York")
        series = pd.to_numeric(external[col], errors="coerce").dropna().sort_index()
        source_dates = pd.DatetimeIndex(pd.to_datetime(series.index))
        if source_dates.tz is not None:
            source_dates = source_dates.tz_convert(tz).tz_localize(None)
        series.index = source_dates.normalize()
        series = series[~series.index.duplicated(keep="last")].sort_index()
        # Calculate returns on the source market's own sessions before alignment.
        right = pd.DataFrame({
            "source_date": series.index,
            "ret1": series.pct_change(1).to_numpy(),
            "ret5": series.pct_change(5).to_numpy(),
            "level": series.to_numpy(),
        })
        local_available = (right["source_date"] + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)).dt.tz_localize(tz)
        right["available_at"] = local_available.dt.tz_convert("UTC")
        right = right.sort_values("available_at")
        merged = pd.merge_asof(left, right, left_on="decision_at", right_on="available_at",
                               direction="backward", allow_exact_matches=True).sort_values("_row")
        prefix = f"ext_{col.lower()}"
        part = pd.DataFrame(index=ashare_index)
        part[f"{prefix}_ret1"] = merged["ret1"].to_numpy()
        part[f"{prefix}_ret5"] = merged["ret5"].to_numpy()
        if col.upper() == "VIX":
            part["ext_vix_level"] = merged["level"].to_numpy()
        feature_parts.append(part)
        audit_parts.append(pd.DataFrame({
            "decision_at_utc": merged["decision_at"].astype(str).to_numpy(),
            f"{col}_source_date": merged["source_date"].astype(str).to_numpy(),
            f"{col}_available_at_utc": merged["available_at"].astype(str).to_numpy(),
        }, index=ashare_index))
    features = pd.concat(feature_parts, axis=1) if feature_parts else pd.DataFrame(index=ashare_index)
    audit = pd.concat(audit_parts, axis=1) if audit_parts else pd.DataFrame(index=ashare_index)
    return features.replace([np.inf, -np.inf], np.nan), audit

def build_features(ashare: pd.DataFrame, external: pd.DataFrame | None = None,
                   source_timezones: dict | None = None):
    out = build_ashare_features(ashare)
    if external is not None and not external.empty:
        ext, _ = align_external_features(ashare.index, external, source_timezones)
        out = out.join(ext)
    return out.replace([np.inf, -np.inf], np.nan)

def build_target(ashare: pd.DataFrame, horizon=5):
    close = ashare["close"].astype(float)
    future_return = close.shift(-horizon) / close - 1
    return pd.DataFrame({"forward_return": future_return, "target_up": (future_return > 0).astype("float")})
