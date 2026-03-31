"""Tests for momentum signal generators."""

import numpy as np
import pandas as pd
import pytest

from signals.momentum import scurve, LinearMomentum, BinaryMomentum, NonlinearMomentum


class TestScurve:
    def test_symmetry(self):
        """f(-s) = -f(s) — odd symmetry."""
        s = np.array([-3, -2, -1, 0, 1, 2, 3], dtype=float)
        f = scurve(s)
        np.testing.assert_allclose(f[:3], -f[6:3:-1], atol=1e-10)

    def test_zero(self):
        """f(0) = 0."""
        assert scurve(np.array([0.0]))[0] == 0.0

    def test_bounded(self):
        """Output should be bounded."""
        s = np.linspace(-100, 100, 1000)
        f = scurve(s)
        assert np.all(np.abs(f) <= 0.394 / 2 + 0.01)

    def test_peak_at_one(self):
        """Peak should be at s = 1."""
        f1 = scurve(np.array([1.0]))[0]
        f0_5 = scurve(np.array([0.5]))[0]
        f2 = scurve(np.array([2.0]))[0]
        assert f1 > f0_5
        assert f1 > f2

    def test_approaches_zero(self):
        """f(s) -> 0 as |s| -> inf."""
        f_large = scurve(np.array([100.0]))[0]
        assert abs(f_large) < 0.01


class TestLinearMomentum:
    def test_output_columns(self):
        prices = pd.Series(np.cumsum(np.random.randn(300)) + 100,
                           index=pd.bdate_range("2020-01-01", periods=300))
        vol = pd.Series(0.20, index=prices.index)
        mom = LinearMomentum()
        result = mom.compute(prices, vol)
        assert "combined" in result.columns
        assert "signal_21" in result.columns

    def test_output_length(self):
        prices = pd.Series(np.cumsum(np.random.randn(300)) + 100,
                           index=pd.bdate_range("2020-01-01", periods=300))
        vol = pd.Series(0.20, index=prices.index)
        mom = LinearMomentum()
        result = mom.compute(prices, vol)
        assert len(result) == len(prices)


class TestNonlinearMomentum:
    def test_output_columns(self):
        prices = pd.Series(np.cumsum(np.random.randn(300)) + 100,
                           index=pd.bdate_range("2020-01-01", periods=300))
        vol = pd.Series(0.20, index=prices.index)
        mom = NonlinearMomentum()
        result = mom.compute(prices, vol)
        assert "combined" in result.columns
        assert "raw_21" in result.columns
        assert "signal_21" in result.columns

    def test_signal_cap(self):
        """Raw signals should be capped at signal_cap."""
        prices = pd.Series(np.cumsum(np.random.randn(300)) + 100,
                           index=pd.bdate_range("2020-01-01", periods=300))
        vol = pd.Series(0.01, index=prices.index)  # Very low vol to force large raw signals
        mom = NonlinearMomentum(signal_cap=5.0)
        result = mom.compute(prices, vol)
        for h in [21, 63, 252]:
            raw = result[f"raw_{h}"].dropna()
            assert raw.abs().max() <= 5.0 + 1e-10


class TestBinaryMomentum:
    def test_binary_values(self):
        prices = pd.Series(np.cumsum(np.random.randn(300)) + 100,
                           index=pd.bdate_range("2020-01-01", periods=300))
        vol = pd.Series(0.20, index=prices.index)
        mom = BinaryMomentum()
        result = mom.compute(prices, vol)
        for h in [21, 63, 252]:
            vals = result[f"signal_{h}"].dropna().unique()
            assert set(vals).issubset({-1.0, 0.0, 1.0})
