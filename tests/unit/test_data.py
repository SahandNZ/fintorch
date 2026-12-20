from datetime import datetime, timezone, timedelta
import pandas as pd
import pytest
from fintorch.enum import TimeFrame
from fintorch.utils.resample import resample_candles_df
from fintorch.utils.timestamp import to_timestamp, create_timestamp_chunks
from fintorch.api.binance._future.network.deserializer import candle_deserializer


def test_resampling_drops_partial_and_missing_buckets():
    frame = pd.DataFrame(
        {
            "open": [1, 2, 3, 4, 5, 6],
            "high": [2, 3, 4, 5, 6, 7],
            "low": [0, 1, 2, 3, 4, 5],
            "close": [2, 3, 4, 5, 6, 7],
            "volume": [1] * 6,
            "trade": [1] * 6,
        },
        index=[0, 60, 120, 180, 240, 300],
    )
    result = resample_candles_df(frame, TimeFrame.MIN1, TimeFrame.MIN5)
    assert result.index.tolist() == [0]
    assert result.iloc[0].tolist() == [1, 6, 0, 6, 5, 5]
    assert resample_candles_df(frame.drop(120), TimeFrame.MIN1, TimeFrame.MIN5).empty
    with pytest.raises(ValueError):
        resample_candles_df(frame.iloc[::-1], TimeFrame.MIN1, TimeFrame.MIN5)


def test_utc_and_exchange_timestamp():
    assert to_timestamp("1970-01-01") == 0
    assert (
        to_timestamp(datetime(1970, 1, 1, 1, tzinfo=timezone(timedelta(hours=1)))) == 0
    )
    assert create_timestamp_chunks("2024-01-01", "2024-01-01", TimeFrame.MIN1, 3) == []
    candle = candle_deserializer([60000, "1", "2", "0.5", "1.5", "8", 0, 0, 4])
    assert candle.to_list() == [60, 1, 2, 0.5, 1.5, 8, 4]
