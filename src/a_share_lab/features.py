import numpy as np
import pandas as pd

CHINA_TZ = "Asia/Shanghai"
DECISION_TIME = "15:10"
DEFAULT_MAX_STALENESS_DAYS = 7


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


def _decision_timestamps(ashare_index, decision_time):
    dates = pd.DatetimeIndex(pd.to_datetime(ashare_index))
    if dates.tz is not None:
        dates = dates.tz_convert(CHINA_TZ).tz_localize(None)
    try:
        hour, minute = (int(x) for x in decision_time.split(":"))
    except Exception as exc:
        raise ValueError("decision_time 必须是 HH:MM 格式") from exc
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError("decision_time 必须是有效的 24 小时制时间")
    return (dates.normalize() + pd.Timedelta(hours=hour, minutes=minute)).tz_localize(CHINA_TZ).tz_convert("UTC")


def align_external_features(ashare_index, external: pd.DataFrame,
                            source_timezones: dict | None = None,
                            decision_time: str = DECISION_TIME,
                            max_staleness_days: int = DEFAULT_MAX_STALENESS_DAYS):
    """Align foreign daily bars to A-share decision instants without look-ahead.

    Vendor daily bars are date-labelled rather than reliably timestamped. To avoid
    assuming a bar was available at the exchange close, mark it available at
    23:59:59 on its exchange-local calendar date. A-share decisions occur after
    the China close. A backward as-of join in UTC then selects only information
    already available at that instant. Old observations beyond the staleness
    tolerance are rejected instead of being carried forward indefinitely.
    """
    if max_staleness_days < 1:
        raise ValueError("max_staleness_days 必须至少为 1 天")
    if external is None or external.empty:
        return pd.DataFrame(index=ashare_index), pd.DataFrame(index=ashare_index)

    source_timezones = source_timezones or {}
    decision_at = _decision_timestamps(ashare_index, decision_time)
    left = pd.DataFrame({
        "decision_at_utc": decision_at,
        "_row": np.arange(len(decision_at)),
    }).sort_values("decision_at_utc")

    feature_parts, audit_parts = [], []
    tolerance = pd.Timedelta(days=int(max_staleness_days))

    for col in external.columns:
        timezone = source_timezones.get(col, "UTC")
        series = pd.to_numeric(external[col], errors="coerce").dropna().sort_index()
        source_dates = pd.DatetimeIndex(pd.to_datetime(series.index))
        if source_dates.tz is not None:
            source_dates = source_dates.tz_convert(timezone).tz_localize(None)
        series.index = source_dates.normalize()
        series = series[~series.index.duplicated(keep="last")].sort_index()

        # Calculate returns on the source market's own sessions, before alignment.
        right = pd.DataFrame({
            "source_date": series.index,
            "ret1": series.pct_change(1).to_numpy(),
            "ret5": series.pct_change(5).to_numpy(),
            "level": series.to_numpy(),
        })
        local_available = (
            right["source_date"] + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        ).dt.tz_localize(timezone)
        right["available_at_utc"] = local_available.dt.tz_convert("UTC")
        right = right.sort_values("available_at_utc")

        merged = pd.merge_asof(
            left, right,
            left_on="decision_at_utc", right_on="available_at_utc",
            direction="backward", allow_exact_matches=True,
            tolerance=tolerance,
        ).sort_values("_row")

        prefix = f"ext_{col.lower()}"
        part = pd.DataFrame(index=ashare_index)
        part[f"{prefix}_ret1"] = merged["ret1"].to_numpy()
        part[f"{prefix}_ret5"] = merged["ret5"].to_numpy()
        if col.upper() == "VIX":
            part["ext_vix_level"] = merged["level"].to_numpy()
        feature_parts.append(part)

        age_hours = (
            merged["decision_at_utc"] - merged["available_at_utc"]
        ).dt.total_seconds() / 3600
        audit_parts.append(pd.DataFrame({
            "decision_at_utc": merged["decision_at_utc"].astype(str).to_numpy(),
            f"{col}_source_date": merged["source_date"].astype(str).to_numpy(),
            f"{col}_available_at_utc": merged["available_at_utc"].astype(str).to_numpy(),
            f"{col}_age_hours": age_hours.to_numpy(),
        }, index=ashare_index))

    features = pd.concat(feature_parts, axis=1) if feature_parts else pd.DataFrame(index=ashare_index)
    audit = pd.concat(audit_parts, axis=1) if audit_parts else pd.DataFrame(index=ashare_index)
    return features.replace([np.inf, -np.inf], np.nan), audit


def build_features(ashare: pd.DataFrame, external: pd.DataFrame | None = None,
                   source_timezones: dict | None = None,
                   decision_time: str = DECISION_TIME,
                   max_staleness_days: int = DEFAULT_MAX_STALENESS_DAYS):
    out = build_ashare_features(ashare)
    if external is not None and not external.empty:
        ext, _ = align_external_features(
            ashare.index, external, source_timezones, decision_time, max_staleness_days
        )
        out = out.join(ext)
    return out.replace([np.inf, -np.inf], np.nan)


def build_target(ashare: pd.DataFrame, horizon=5):
    close = ashare["close"].astype(float)
    future_return = close.shift(-horizon) / close - 1
    return pd.DataFrame({
        "forward_return": future_return,
        "target_up": (future_return > 0).astype("float"),
    })
