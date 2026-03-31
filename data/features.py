"""Derived feature computation."""

import numpy as np
import pandas as pd


def compute_features(df: pd.DataFrame, lookbacks: list[int] | None = None) -> pd.DataFrame:
    """Compute derived features from cleaned OHLCV data.

    Args:
        df: Cleaned DataFrame with AdjClose, Open, High, Low, Close columns.
        lookbacks: List of lookback periods for cumulative returns.
                   Defaults to [21, 63, 252].

    Returns:
        DataFrame with additional feature columns.
    """
    if lookbacks is None:
        lookbacks = [21, 63, 252]

    data = df.copy()

    # Daily log returns from adjusted close
    data["log_return"] = np.log(data["AdjClose"] / data["AdjClose"].shift(1))

    # Simple daily returns
    data["simple_return"] = data["AdjClose"].pct_change()

    # Cumulative log returns at each lookback horizon
    for h in lookbacks:
        data[f"cum_logret_{h}"] = np.log(data["AdjClose"] / data["AdjClose"].shift(h))

    # OHLC-derived features for volatility estimators
    data["hl_log_ratio"] = np.log(data["High"] / data["Low"])
    data["co_log_ratio"] = np.log(data["Close"] / data["Open"])

    return data
