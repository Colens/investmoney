import numpy as np
import pandas as pd
from a_share_lab.features import build_features, build_target, align_external_features


def test_target_is_forward_five_rows():
    idx = pd.bdate_range("2020-01-01", periods=10)
    df = pd.DataFrame({"close": np.arange(100, 110)}, index=idx)
    target = build_target(df, 5)
    assert target["forward_return"].iloc[0] == 105 / 100 - 1
    assert pd.isna(target["forward_return"].iloc[-1])


def test_us_daily_bar_is_not_available_on_same_china_calendar_date():
    # NY Jan 2 23:59:59 is Jan 3 12:59:59 in Shanghai:
    # available to the Jan 3 15:10 decision, but not Jan 3 09:30.
    ashare_dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    external = pd.DataFrame(
        {"SP500": [100.0, 101.0, 102.0]},
        index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
    )
    features, audit = align_external_features(
        ashare_dates, external, {"SP500": "America/New_York"}, "15:10"
    )
    source_dates = pd.to_datetime(audit["SP500_source_date"])
    assert source_dates.iloc[0] == pd.Timestamp("2024-01-01")
    assert source_dates.iloc[1] == pd.Timestamp("2024-01-02")
    assert source_dates.iloc[2] == pd.Timestamp("2024-01-03")
    assert np.isclose(features["ext_sp500_ret1"].iloc[1], 0.01)


def test_external_return_is_computed_on_source_sessions_before_alignment():
    ashare_dates = pd.to_datetime(["2024-01-03", "2024-01-04", "2024-01-05"])
    external = pd.DataFrame(
        {"SP500": [100.0, 110.0, 121.0]},
        index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
    )
    features, _ = align_external_features(
        ashare_dates, external, {"SP500": "America/New_York"}
    )
    assert np.isclose(features["ext_sp500_ret1"].iloc[0], 0.1)
    assert np.isclose(features["ext_sp500_ret1"].iloc[1], 0.1)


def test_stale_external_data_is_not_carried_forward_forever():
    ashare_dates = pd.to_datetime(["2024-01-10", "2024-01-20"])
    external = pd.DataFrame(
        {"SP500": [100.0, 101.0]},
        index=pd.to_datetime(["2024-01-01", "2024-01-02"]),
    )
    features, audit = align_external_features(
        ashare_dates, external, {"SP500": "America/New_York"},
        max_staleness_days=3,
    )
    assert pd.isna(features["ext_sp500_ret1"].iloc[1])
    assert pd.isna(audit["SP500_source_date"].iloc[1])


def test_build_features_keeps_ashare_and_external_columns():
    idx = pd.bdate_range("2020-01-01", periods=10)
    a = pd.DataFrame({"close": np.arange(100, 110)}, index=idx)
    ext = pd.DataFrame({"SP500": np.arange(200, 210)}, index=idx)
    f = build_features(a, ext, {"SP500": "America/New_York"})
    assert "a_ret_1" in f
    assert "ext_sp500_ret1" in f
