"""Tests for data pipeline."""

import numpy as np
import pandas as pd
import pytest

from data.clean import clean_data
from data.features import compute_features


def _make_sample_df(n: int = 100) -> pd.DataFrame:
    """Create sample OHLCV DataFrame."""
    dates = pd.bdate_range("2020-01-01", periods=n)
    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    close = np.abs(close)  # ensure positive
    return pd.DataFrame({
        "Open": close * (1 + np.random.randn(n) * 0.002),
        "High": close * (1 + np.abs(np.random.randn(n) * 0.01)),
        "Low": close * (1 - np.abs(np.random.randn(n) * 0.01)),
        "Close": close,
        "Adj Close": close * 0.99,
        "Volume": np.random.randint(1e6, 1e7, n),
    }, index=dates)


class TestCleanData:
    def test_renames_adj_close(self):
        df = _make_sample_df()
        cleaned = clean_data(df)
        assert "AdjClose" in cleaned.columns

    def test_no_nans_in_prices(self):
        df = _make_sample_df()
        cleaned = clean_data(df)
        assert not cleaned[["Open", "High", "Low", "Close", "AdjClose"]].isna().any().any()

    def test_forward_fill(self):
        df = _make_sample_df()
        df.iloc[5, df.columns.get_loc("Close")] = np.nan
        cleaned = clean_data(df, max_gap_days=5)
        assert not cleaned["Close"].isna().any()

    def test_sorted_index(self):
        df = _make_sample_df()
        df = df.iloc[::-1]  # reverse order
        cleaned = clean_data(df)
        assert cleaned.index.is_monotonic_increasing


class TestComputeFeatures:
    def test_log_return_column(self):
        df = _make_sample_df()
        df = df.rename(columns={"Adj Close": "AdjClose"})
        featured = compute_features(df)
        assert "log_return" in featured.columns

    def test_cumulative_returns(self):
        df = _make_sample_df(300)
        df = df.rename(columns={"Adj Close": "AdjClose"})
        featured = compute_features(df, lookbacks=[21, 63])
        assert "cum_logret_21" in featured.columns
        assert "cum_logret_63" in featured.columns

    def test_hl_ratio(self):
        df = _make_sample_df()
        df = df.rename(columns={"Adj Close": "AdjClose"})
        featured = compute_features(df)
        assert "hl_log_ratio" in featured.columns
        assert (featured["hl_log_ratio"].dropna() >= 0).all()
