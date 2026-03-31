"""Data cleaning and validation."""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def clean_data(df: pd.DataFrame, max_gap_days: int = 5) -> pd.DataFrame:
    """Clean raw OHLCV data.

    - Use Adj Close for return calculations (renamed to 'AdjClose')
    - Forward-fill gaps up to max_gap_days
    - Drop rows with missing OHLC
    - Ensure chronological order
    - Validate no NaN/inf in price columns

    Args:
        df: Raw DataFrame with OHLCV + Adj Close columns.
        max_gap_days: Maximum consecutive NaN days to forward-fill.

    Returns:
        Cleaned DataFrame.
    """
    data = df.copy()
    data = data.sort_index()

    # Handle Adj Close
    if "Adj Close" in data.columns:
        data = data.rename(columns={"Adj Close": "AdjClose"})
    elif "AdjClose" not in data.columns:
        logger.warning("No Adj Close column found, using Close")
        data["AdjClose"] = data["Close"]

    # Forward-fill small gaps
    price_cols = ["Open", "High", "Low", "Close", "AdjClose"]
    data[price_cols] = data[price_cols].ffill(limit=max_gap_days)

    # Drop rows where any OHLC is still NaN
    before = len(data)
    data = data.dropna(subset=["Open", "High", "Low", "Close", "AdjClose"])
    dropped = before - len(data)
    if dropped > 0:
        logger.info("Dropped %d rows with missing OHLC data", dropped)

    # Validate no inf values
    for col in price_cols:
        if np.isinf(data[col]).any():
            inf_count = np.isinf(data[col]).sum()
            logger.warning("Found %d inf values in %s, replacing with NaN", inf_count, col)
            data[col] = data[col].replace([np.inf, -np.inf], np.nan)
            data = data.dropna(subset=price_cols)

    # Validate prices are positive
    for col in price_cols:
        if (data[col] <= 0).any():
            bad = (data[col] <= 0).sum()
            logger.warning("Found %d non-positive values in %s, dropping", bad, col)
            data = data[data[col] > 0]

    # Volume: fill NaN with 0
    if "Volume" in data.columns:
        data["Volume"] = data["Volume"].fillna(0).astype(np.int64)

    logger.info("Clean data: %d rows, %s to %s", len(data), data.index[0], data.index[-1])
    return data
