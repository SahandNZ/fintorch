from datetime import datetime

import pandas as pd

from .timestamp import floor_timestamp, ceil_timestamp
from ..enum import TimeFrame


def first_item(items):
    return list(items)[0]


def last_item(items):
    return list(items)[-1]


def resample_candles_df(
    df: pd.DataFrame,
    source_timeframe: TimeFrame,
    destination_timeframe: TimeFrame,
    inplace: bool = False,
) -> pd.DataFrame:
    source, destination = int(source_timeframe), int(destination_timeframe)
    if source <= 0 or destination < source or destination % source:
        raise ValueError(
            "Destination interval must be a whole multiple of source interval"
        )
    if (
        not df.index.is_unique
        or not df.index.is_monotonic_increasing
        or (df.index % source != 0).any()
    ):
        raise ValueError("Candle timestamps must be unique, ordered and aligned")
    if df.empty:
        return df.copy()
    columns = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
        "trade": "sum",
    }
    bucket = df.index // destination * destination
    grouped = df.groupby(bucket)
    result = grouped.agg(columns)
    complete = grouped.size().eq(destination // source) & grouped[
        list(columns)
    ].count().eq(destination // source).all(axis=1)
    return result.loc[complete]


def resample_long_short_ratio_df(
    df: pd.DataFrame,
    source_timeframe: TimeFrame,
    destination_timeframe: TimeFrame,
    inplace: bool = False,
) -> pd.DataFrame:
    window_size = int(destination_timeframe) // int(source_timeframe)
    first_timestamp = ceil_timestamp(
        timestamp=df.index[0], time_frame=destination_timeframe
    )

    if not inplace:
        df = df.copy()

    df = df[first_timestamp <= df.index]
    indexer = pd.api.indexers.FixedForwardWindowIndexer(window_size=window_size)
    df["ratio"] = df.ratio.rolling(window=indexer, min_periods=1, step=window_size).agg(
        first_item
    )
    df["long"] = df.long.rolling(window=indexer, min_periods=1, step=window_size).agg(
        first_item
    )
    df["short"] = df.short.rolling(window=indexer, min_periods=1, step=window_size).agg(
        first_item
    )
    df = df.dropna()

    return df
