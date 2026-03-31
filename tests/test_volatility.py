"""Tests for volatility estimators."""

import numpy as np
import pandas as pd
import pytest

from signals.volatility import (
    EWMAVolatility,
    ParkinsonVolatility,
    ExitTimeVolatility,
    CompositeVolatility,
    TRADING_DAYS_PER_YEAR,
)


def _make_gbm_ohlc(n: int = 500, annual_vol: float = 0.20, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic GBM OHLC data with known volatility."""
    rng = np.random.RandomState(seed)
    daily_vol = annual_vol / np.sqrt(TRADING_DAYS_PER_YEAR)
    log_rets = rng.normal(0, daily_vol, n)
    close = 100 * np.exp(np.cumsum(log_rets))

    # Simulate intraday range
    intraday_noise = rng.uniform(0.002, 0.015, n)
    high = close * (1 + intraday_noise)
    low = close * (1 - intraday_noise)
    open_ = close * (1 + rng.normal(0, 0.003, n))
    # Ensure open is between low and high
    open_ = np.clip(open_, low, high)

    dates = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({
        "Open": open_, "High": high, "Low": low, "Close": close,
        "AdjClose": close, "Volume": rng.randint(1e6, 1e7, n),
    }, index=dates)


class TestEWMAVolatility:
    def test_output_shape(self):
        df = _make_gbm_ohlc(200)
        log_rets = np.log(df["Close"] / df["Close"].shift(1))
        ewma = EWMAVolatility(halflife=60, min_history=60)
        vol = ewma.compute(log_rets)
        assert len(vol) == len(log_rets)

    def test_reasonable_magnitude(self):
        df = _make_gbm_ohlc(500, annual_vol=0.20)
        log_rets = np.log(df["Close"] / df["Close"].shift(1))
        ewma = EWMAVolatility(halflife=60, min_history=60)
        vol = ewma.compute(log_rets)
        median_vol = vol.dropna().median()
        assert 0.10 < median_vol < 0.40, f"EWMA vol {median_vol:.3f} outside expected range"

    def test_positive_values(self):
        df = _make_gbm_ohlc(200)
        log_rets = np.log(df["Close"] / df["Close"].shift(1))
        ewma = EWMAVolatility()
        vol = ewma.compute(log_rets)
        assert (vol.dropna() >= 0).all()


class TestParkinsonVolatility:
    def test_output_shape(self):
        df = _make_gbm_ohlc(100)
        park = ParkinsonVolatility(window=20)
        vol = park.compute(df["High"], df["Low"])
        assert len(vol) == len(df)

    def test_reasonable_magnitude(self):
        df = _make_gbm_ohlc(500, annual_vol=0.20)
        park = ParkinsonVolatility(window=20)
        vol = park.compute(df["High"], df["Low"])
        median_vol = vol.dropna().median()
        assert 0.05 < median_vol < 0.60, f"Parkinson vol {median_vol:.3f} outside expected range"


class TestExitTimeVolatility:
    def test_output_shape(self):
        df = _make_gbm_ohlc(300)
        log_rets = np.log(df["Close"] / df["Close"].shift(1))
        ewma = EWMAVolatility().compute(log_rets)
        fet = ExitTimeVolatility(delta=0.02, buffer_size=10)
        vol = fet.compute(df["Open"], df["High"], df["Low"], df["Close"], ewma_fallback=ewma)
        assert len(vol) == len(df)

    def test_has_valid_estimates(self):
        df = _make_gbm_ohlc(500)
        log_rets = np.log(df["Close"] / df["Close"].shift(1))
        ewma = EWMAVolatility().compute(log_rets)
        fet = ExitTimeVolatility(delta=0.015, buffer_size=10)
        vol = fet.compute(df["Open"], df["High"], df["Low"], df["Close"], ewma_fallback=ewma)
        valid = vol.dropna()
        assert len(valid) > 100, f"Only {len(valid)} valid FET estimates"

    def test_positive_values(self):
        df = _make_gbm_ohlc(500)
        log_rets = np.log(df["Close"] / df["Close"].shift(1))
        ewma = EWMAVolatility().compute(log_rets)
        fet = ExitTimeVolatility(delta=0.015, buffer_size=10)
        vol = fet.compute(df["Open"], df["High"], df["Low"], df["Close"], ewma_fallback=ewma)
        valid = vol.dropna()
        assert (valid > 0).all()


class TestCompositeVolatility:
    def test_blending(self):
        idx = pd.bdate_range("2020-01-01", periods=100)
        ewma = pd.Series(0.20, index=idx, name="ewma_vol")
        fet = pd.Series(0.20, index=idx, name="fet_vol")

        comp = CompositeVolatility()
        result = comp.compute(ewma, fet)
        # When FET == EWMA, composite should be close to both
        np.testing.assert_allclose(result.values, 0.20, atol=0.01)

    def test_fet_nan_fallback(self):
        idx = pd.bdate_range("2020-01-01", periods=100)
        ewma = pd.Series(0.20, index=idx)
        fet = pd.Series(np.nan, index=idx)

        comp = CompositeVolatility()
        result = comp.compute(ewma, fet)
        # Should fall back to EWMA
        np.testing.assert_allclose(result.values, 0.20, atol=1e-10)
