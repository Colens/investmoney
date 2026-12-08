import numpy as np
import pandas as pd

def build_features(ashare: pd.DataFrame, external: pd.DataFrame | None = None):
    """Features at date t use only data available no later than t."""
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
    if external is not None and not external.empty:
        # Lag each foreign-market observation by one trading observation before
        # as-of alignment. This is intentionally conservative across time zones.
        ext_ret = external.sort_index().pct_change().shift(1)
        ext_level = external.sort_index().shift(1)
        aligned_ret = ext_ret.reindex(out.index, method="ffill")
        aligned_level = ext_level.reindex(out.index, method="ffill")
        for col in external.columns:
            out[f"ext_{col.lower()}_ret1"] = aligned_ret[col]
            out[f"ext_{col.lower()}_ret5"] = aligned_ret[col].rolling(5).sum()
            if col.upper() == "VIX":
                out["ext_vix_level"] = aligned_level[col]
    return out.replace([np.inf, -np.inf], np.nan)

def build_target(ashare: pd.DataFrame, horizon=5):
    close = ashare["close"].astype(float)
    future_return = close.shift(-horizon) / close - 1
    return pd.DataFrame({"forward_return": future_return, "target_up": (future_return > 0).astype("float")})
