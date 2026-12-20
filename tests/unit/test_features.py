from unittest.mock import Mock
import numpy as np
import pandas as pd
import pytest
from fintorch.deep.transform.feature._feature_transform import FeatureTransform
from fintorch.enum import TimeFrame


class IdentityFeature(FeatureTransform):
    def __init__(self):
        super().__init__("identity", "id", "TEST", TimeFrame.MIN1, 3, 5, ["close"])

    def transform_df(self, df):
        return df


def test_features_ignore_future_and_handle_short_history():
    feature = IdentityFeature()
    candles = pd.DataFrame(
        {"close": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=[0, 60, 120, 180, 240]
    )
    dc = Mock()
    dc.get_candles_df.return_value = candles
    before = feature._transform_dc_to_sf(dc, 180)
    candles.loc[180:, "close"] = 999
    np.testing.assert_array_equal(before, feature._transform_dc_to_sf(dc, 180))
    np.testing.assert_array_equal(before.ravel(), [0, 0.5, 1])
    short = feature._transform_dc_to_sf(dc, 60)
    assert short.shape == (3, 1) and np.isnan(short).all()
    dc.get_candles_df.return_value = candles.iloc[::-1]
    with pytest.raises(ValueError):
        feature._transform_dc_to_sf(dc, 180)


def test_empty_cached_features_have_declared_shape():
    feature = IdentityFeature()
    assert feature.load_sf([]).shape == (0, 3, 1)
