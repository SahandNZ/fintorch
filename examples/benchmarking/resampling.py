"""Measure candle resampling against a fixed synthetic workload."""

import platform
import time
import tracemalloc

import numpy as np
import pandas as pd

from fintorch.enum import TimeFrame
from fintorch.utils.resample import resample_candles_df


def run(rows=100_000):
    rng = np.random.default_rng(7)
    prices = 100 + rng.random(rows)
    frame = pd.DataFrame(
        {
            "open": prices,
            "high": prices + 1,
            "low": prices - 1,
            "close": prices,
            "volume": 1.0,
            "trade": 1,
        },
        index=np.arange(rows) * 60,
    )
    tracemalloc.start()
    start = time.perf_counter()
    result = resample_candles_df(frame, TimeFrame.MIN1, TimeFrame.MIN5)
    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(
        platform.platform(), platform.python_version(), np.__version__, pd.__version__
    )
    print(
        f"rows={rows} output={len(result)} seconds={elapsed:.6f} traced_peak_bytes={peak}"
    )


if __name__ == "__main__":
    run()
