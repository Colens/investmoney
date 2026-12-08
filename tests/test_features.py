import pandas as pd
import numpy as np
from a_share_lab.features import build_features, build_target

def test_target_is_forward_five_rows():
    idx = pd.bdate_range("2020-01-01", periods=10)
    df = pd.DataFrame({"close": np.arange(100, 110)}, index=idx)
    target = build_target(df, 5)
    assert target["forward_return"].iloc[0] == 105 / 100 - 1
    assert pd.isna(target["forward_return"].iloc[-1])

def test_external_features_are_lagged():
    idx = pd.bdate_range("2020-01-01", periods=10)
    a = pd.DataFrame({"close": np.arange(100, 110)}, index=idx)
    ext = pd.DataFrame({"SP500": np.arange(200, 210)}, index=idx)
    f = build_features(a, ext)
    assert pd.isna(f["ext_sp500_ret1"].iloc[0])
    assert f["ext_sp500_ret1"].iloc[2] == ext["SP500"].pct_change().iloc[1]
