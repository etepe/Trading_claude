"""Tests for backtest engine and metrics."""

import numpy as np
import pandas as pd
import pytest

from backtest.engine import run_single_strategy, run_buy_and_hold
from backtest.metrics import compute_metrics
from portfolio.construction import PositionSizer
from portfolio.costs import TransactionCostModel


class TestRunBuyAndHold:
    def test_equity_tracks_price(self):
        """Buy-and-hold equity should track the price movement."""
        n = 100
        dates = pd.bdate_range("2020-01-01", periods=n)
        prices = pd.Series(100 * np.exp(np.cumsum(np.random.randn(n) * 0.01)), index=dates)
        log_rets = np.log(prices / prices.shift(1)).fillna(0)

        result = run_buy_and_hold(prices, log_rets)
        assert len(result) == n
        assert (result["position"] == 1.0).all()
        assert result["equity"].iloc[-1] > 0

    def test_no_costs(self):
        """Buy-and-hold should have zero costs."""
        n = 50
        dates = pd.bdate_range("2020-01-01", periods=n)
        prices = pd.Series(100 + np.arange(n, dtype=float), index=dates)
        log_rets = np.log(prices / prices.shift(1)).fillna(0)

        result = run_buy_and_hold(prices, log_rets)
        assert (result["costs"] == 0).all()


class TestRunSingleStrategy:
    def test_position_limits(self):
        """Positions should respect max leverage."""
        n = 100
        dates = pd.bdate_range("2020-01-01", periods=n)
        prices = pd.Series(100 + np.arange(n, dtype=float), index=dates)
        log_rets = np.log(prices / prices.shift(1)).fillna(0)
        signal = pd.Series(np.sin(np.linspace(0, 4 * np.pi, n)) * 5, index=dates)
        vol = pd.Series(0.20, index=dates)

        sizer = PositionSizer(target_vol=0.15, max_leverage=3.0)
        positions = sizer.compute(signal, vol)
        assert positions.abs().max() <= 3.0 + 1e-10

    def test_costs_positive(self):
        """Transaction costs should be non-negative."""
        n = 100
        dates = pd.bdate_range("2020-01-01", periods=n)
        prices = pd.Series(100 + np.arange(n, dtype=float), index=dates)
        log_rets = np.log(prices / prices.shift(1)).fillna(0)
        positions = pd.Series(np.sin(np.linspace(0, 4 * np.pi, n)), index=dates)

        result = run_single_strategy(prices, log_rets, positions, cost_bps=5.0)
        assert (result["costs"] >= 0).all()


class TestComputeMetrics:
    def test_basic_metrics(self):
        """Test that all expected metrics are computed."""
        n = 500
        rets = pd.Series(np.random.randn(n) * 0.01,
                         index=pd.bdate_range("2020-01-01", periods=n))
        m = compute_metrics(rets)
        assert "sharpe" in m
        assert "max_drawdown" in m
        assert "ann_return" in m
        assert "ann_vol" in m

    def test_positive_sharpe_for_uptrend(self):
        """Consistent positive returns should yield positive Sharpe."""
        n = 500
        rets = pd.Series(np.random.randn(n) * 0.005 + 0.001,
                         index=pd.bdate_range("2020-01-01", periods=n))
        m = compute_metrics(rets, risk_free_rate=0.0)
        assert m["sharpe"] > 0

    def test_max_drawdown_negative(self):
        """Max drawdown should be <= 0."""
        n = 500
        rets = pd.Series(np.random.randn(n) * 0.01,
                         index=pd.bdate_range("2020-01-01", periods=n))
        m = compute_metrics(rets)
        assert m["max_drawdown"] <= 0


class TestTransactionCostModel:
    def test_zero_change_zero_cost(self):
        """No position change should mean zero cost (after initial)."""
        pos = pd.Series([1.0, 1.0, 1.0, 1.0])
        model = TransactionCostModel(cost_bps=5.0)
        costs = model.compute(pos)
        assert costs.iloc[1:].sum() == 0.0

    def test_cost_proportional(self):
        """Costs should be proportional to position change."""
        pos = pd.Series([0.0, 1.0, 0.0])
        model = TransactionCostModel(cost_bps=100.0)  # 1%
        costs = model.compute(pos)
        assert abs(costs.iloc[1] - 0.01) < 1e-10
