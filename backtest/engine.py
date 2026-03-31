"""Core backtest engine."""

import logging
from typing import Any

import numpy as np
import pandas as pd

from config.loader import get_settings
from data.clean import clean_data
from data.features import compute_features
from signals.volatility import (
    CompositeVolatility,
    EWMAVolatility,
    ExitTimeVolatility,
    ParkinsonVolatility,
)
from signals.momentum import BinaryMomentum, LinearMomentum, NonlinearMomentum
from portfolio.construction import PositionSizer
from portfolio.costs import TransactionCostModel
from portfolio.rebalance import RebalanceScheduler

logger = logging.getLogger(__name__)


def run_single_strategy(
    prices: pd.Series,
    log_returns: pd.Series,
    positions: pd.Series,
    cost_bps: float = 5.0,
) -> pd.DataFrame:
    """Run backtest for a given position series.

    Args:
        prices: Adjusted close prices.
        log_returns: Daily log returns.
        positions: Pre-computed position series.
        cost_bps: Transaction cost in basis points.

    Returns:
        DataFrame with daily results: position, gross_return, costs, net_return, equity.
    """
    cost_model = TransactionCostModel(cost_bps)
    costs = cost_model.compute(positions)

    # Daily P&L: yesterday's position * today's return
    gross_return = positions.shift(1).fillna(0) * log_returns
    net_return = gross_return - costs

    equity = (1 + net_return).cumprod()

    result = pd.DataFrame({
        "position": positions,
        "gross_return": gross_return,
        "costs": costs,
        "net_return": net_return,
        "equity": equity,
    }, index=prices.index)
    return result


def run_buy_and_hold(prices: pd.Series, log_returns: pd.Series) -> pd.DataFrame:
    """Buy-and-hold benchmark (always position = 1).

    Args:
        prices: Adjusted close prices.
        log_returns: Daily log returns.

    Returns:
        DataFrame with backtest results.
    """
    positions = pd.Series(1.0, index=prices.index, name="position")
    gross_return = log_returns.copy()
    equity = (1 + gross_return).cumprod()

    return pd.DataFrame({
        "position": positions,
        "gross_return": gross_return,
        "costs": 0.0,
        "net_return": gross_return,
        "equity": equity,
    }, index=prices.index)


def run_full_backtest(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    corridor_delta: float | None = None,
) -> dict[str, pd.DataFrame]:
    """Run all four strategy variants on a single asset.

    Strategies:
    1. Buy-and-hold
    2. Linear TSMOM + EWMA vol
    3. Nonlinear TSMOM + EWMA vol
    4. Nonlinear TSMOM + Composite vol (FETM)

    Args:
        df: Cleaned DataFrame with AdjClose, Open, High, Low, Close, log_return.
        config: Settings dict; loaded from settings.yaml if None.
        corridor_delta: Override corridor width for FET estimator.

    Returns:
        Dict mapping strategy name -> backtest results DataFrame.
    """
    if config is None:
        config = get_settings()

    strat_cfg = config["strategy"]
    vol_cfg = config["volatility"]
    mom_cfg = config["momentum"]
    cost_bps = config["costs"]["equity_etf_bps"]

    prices = df["AdjClose"]
    log_rets = df["log_return"]

    # --- Volatility estimators ---
    ewma = EWMAVolatility(
        halflife=vol_cfg["ewma"]["halflife"],
        min_history=vol_cfg["ewma"]["min_history"],
    )
    ewma_vol = ewma.compute(log_rets)

    parkinson = ParkinsonVolatility(window=vol_cfg["parkinson"]["window"])
    park_vol = parkinson.compute(df["High"], df["Low"])

    delta = corridor_delta or vol_cfg["exit_time"]["corridor_width"]["equity_index"]
    fet = ExitTimeVolatility(
        delta=delta,
        buffer_size=vol_cfg["exit_time"]["buffer_size"],
        max_no_exit_days=vol_cfg["exit_time"]["max_no_exit_days"],
        bias_correction=vol_cfg["exit_time"]["bias_correction"],
    )
    fet_vol = fet.compute(
        df["Open"], df["High"], df["Low"], df["Close"],
        ewma_fallback=ewma_vol,
    )

    composite = CompositeVolatility(
        blend_steepness=vol_cfg["composite"]["blend_steepness"],
        max_fet_weight=vol_cfg["composite"]["max_fet_weight"],
    )
    composite_vol = composite.compute(ewma_vol, fet_vol)

    # --- Position sizer and rebalancer ---
    sizer = PositionSizer(
        target_vol=strat_cfg["target_vol"],
        max_leverage=strat_cfg["max_leverage"],
    )
    rebalancer = RebalanceScheduler(
        frequency=strat_cfg["rebalance_frequency"],
        vol_threshold=strat_cfg["rebalance_vol_threshold"],
        signal_threshold_mult=strat_cfg.get("rebalance_signal_threshold_multiplier", 1.5),
    )

    lookbacks = mom_cfg["lookback_days"]
    weights = mom_cfg["horizon_weights"]
    norm_window = mom_cfg["signal_normalization_window"]

    # --- Strategy 1: Buy-and-hold ---
    bnh = run_buy_and_hold(prices, log_rets)

    # --- Strategy 2: Linear TSMOM + EWMA vol ---
    linear_mom = LinearMomentum(lookbacks, weights, norm_window)
    linear_signals = linear_mom.compute(prices, ewma_vol)
    linear_pos_raw = sizer.compute(linear_signals["combined"], ewma_vol)
    linear_rebal = rebalancer.compute_rebalance_mask(ewma_vol, linear_signals["combined"])
    linear_pos = _apply_rebalance_mask(linear_pos_raw, linear_rebal)
    linear_bt = run_single_strategy(prices, log_rets, linear_pos, cost_bps)

    # --- Strategy 3: Nonlinear TSMOM + EWMA vol ---
    nl_mom = NonlinearMomentum(
        lookbacks, weights,
        scurve_lambda=mom_cfg["scurve_lambda"],
        signal_cap=mom_cfg.get("signal_cap", 5.0),
        normalization_window=norm_window,
    )
    nl_ewma_signals = nl_mom.compute(prices, ewma_vol)
    nl_ewma_pos_raw = sizer.compute(nl_ewma_signals["combined"], ewma_vol)
    nl_ewma_rebal = rebalancer.compute_rebalance_mask(ewma_vol, nl_ewma_signals["combined"])
    nl_ewma_pos = _apply_rebalance_mask(nl_ewma_pos_raw, nl_ewma_rebal)
    nl_ewma_bt = run_single_strategy(prices, log_rets, nl_ewma_pos, cost_bps)

    # --- Strategy 4: Nonlinear TSMOM + Composite vol (FETM) ---
    # Use composite vol for signal normalization, but fall back to EWMA where composite is too low
    min_vol = mom_cfg.get("min_vol_threshold", 0.02)
    signal_vol = composite_vol.where(composite_vol >= min_vol, ewma_vol)
    nl_comp_signals = nl_mom.compute(prices, signal_vol)
    nl_comp_pos_raw = sizer.compute(nl_comp_signals["combined"], composite_vol)
    nl_comp_rebal = rebalancer.compute_rebalance_mask(composite_vol, nl_comp_signals["combined"])
    nl_comp_pos = _apply_rebalance_mask(nl_comp_pos_raw, nl_comp_rebal)
    fetm_bt = run_single_strategy(prices, log_rets, nl_comp_pos, cost_bps)

    # Store volatility series for diagnostics
    vol_data = pd.DataFrame({
        "ewma_vol": ewma_vol,
        "parkinson_vol": park_vol,
        "fet_vol": fet_vol,
        "composite_vol": composite_vol,
    }, index=prices.index)

    return {
        "buy_and_hold": bnh,
        "linear_tsmom": linear_bt,
        "nl_tsmom_ewma": nl_ewma_bt,
        "fetm": fetm_bt,
        "volatility": vol_data,
        "signals": {
            "linear": linear_signals,
            "nl_ewma": nl_ewma_signals,
            "nl_composite": nl_comp_signals,
        },
    }


def _apply_rebalance_mask(positions: pd.Series, rebalance_mask: pd.Series) -> pd.Series:
    """Apply rebalance mask: hold previous position on non-rebalance days.

    Args:
        positions: Target position series.
        rebalance_mask: Boolean series — True on rebalance days.

    Returns:
        Position series with holding between rebalances.
    """
    result = positions.copy()
    # On non-rebalance days, carry forward the last rebalanced position
    result[~rebalance_mask] = np.nan
    result = result.ffill().fillna(0)
    return result
