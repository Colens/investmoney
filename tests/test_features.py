import pandas as pd
import numpy as np
from a_share_lab.features import build_features, build_target, align_external_features

def test_target_is_forward_five_rows():
    idx = pd.bdate_range("2020-01-01", periods=10)
    df = pd.DataFrame({"close": np.arange(100, 110)}, index=idx)
    target = build_target(df, 5)
    assert target["forward_return"].iloc[0] == 105 / 100 - 1
    assert pd.isna(target["forward_return"].iloc[-1])

def test_external_bar_uses_latest_completed_exchange_local_date():
    # Jan 2 New York 23:59:59 is Jan 3 12:59:59 in Shanghai.
    # It is available for the Jan 3 15:00 China decision, but Jan 3 NY data
    # cannot be used until the Jan 4 China decision.
    ashare_dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    external = pd.DataFrame(
        {"SP500": [100.0, 101.0, 102.0]},
        index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))
    features, audit = align_external_features(
        ashare_dates, external, {"SP500": "America/New_York"})
    source_dates = pd.to_datetime(audit["SP500_source_date"])
    assert source_dates.iloc[0] == pd.Timestamp("2024-01-01")
    assert source_dates.iloc[1] == pd.Timestamp("2024-01-02")
    assert source_dates.iloc[2] == pd.Timestamp("2024-01-03")
    assert np.isclose(features["ext_sp500_ret1"].iloc[1], 0.01)

def test_external_return_is_computed_on_source_sessions_before_alignment():
    ashare_dates = pd.to_datetime(["2024-01-03", "2024-01-04", "2024-01-05"])
    external = pd.DataFrame(
        {"SP500": [100.0, 110.0, 121.0]},
        index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))
    features, _ = align_external_features(
        ashare_dates, external, {"SP500": "America/New_York"})
    assert np.isclose(features["ext_sp500_ret1"].iloc[0], 0.1)
    assert np.isclose(features["ext_sp500_ret1"].iloc[1], 0.1)

def test_build_features_keeps_ashare_and_external_columns():
    idx = pd.bdate_range("2020-01-01", periods=10)
    a = pd.DataFrame({"close": np.arange(100, 110)}, index=idx)
    ext = pd.DataFrame({"SP500": np.arange(200, 210)}, index=idx)
    f = build_features(a, ext, {"SP500": "America/New_York"})
    assert "a_ret_1" in f
    assert "ext_sp500_ret1" in f
