"""Walk-forward validation and corridor width calibration."""

import logging
from typing import Any

import numpy as np
import pandas as pd

from backtest.engine import run_full_backtest
from backtest.metrics import compute_metrics

logger = logging.getLogger(__name__)


def calibrate_corridor_width(
    df: pd.DataFrame,
    delta_grid: list[float],
    config: dict[str, Any],
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict:
    """Find optimal corridor width by maximizing in-sample Sharpe.

    Args:
        df: Cleaned DataFrame with features.
        delta_grid: List of corridor widths to test.
        config: Settings dict.
        start_date: In-sample start date.
        end_date: In-sample end date.

    Returns:
        Dict with 'best_delta', 'sharpe_by_delta', 'results'.
    """
    sharpe_by_delta = {}
    filtered = df.copy()
    if start_date:
        filtered = filtered[filtered.index >= pd.Timestamp(start_date)]
    if end_date:
        filtered = filtered[filtered.index <= pd.Timestamp(end_date)]

    for delta in delta_grid:
        logger.info("Testing corridor width delta=%.4f", delta)
        results = run_full_backtest(filtered, config, corridor_delta=delta)
        fetm_rets = results["fetm"]["net_return"]
        m = compute_metrics(fetm_rets, config["backtest"]["risk_free_rate"])
        sharpe_by_delta[delta] = m.get("sharpe", 0.0)
        logger.info("  delta=%.4f -> Sharpe=%.4f", delta, sharpe_by_delta[delta])

    best_delta = max(sharpe_by_delta, key=sharpe_by_delta.get)
    logger.info("Best corridor width: delta=%.4f (Sharpe=%.4f)", best_delta, sharpe_by_delta[best_delta])

    return {
        "best_delta": best_delta,
        "sharpe_by_delta": sharpe_by_delta,
    }


def walk_forward_validation(
    df: pd.DataFrame,
    config: dict[str, Any],
    initial_window_years: int = 5,
    refit_years: int = 1,
) -> dict:
    """Run walk-forward validation with periodic recalibration.

    Only recalibrates: corridor width (delta) and horizon weights.
    S-curve functional form is fixed.

    Args:
        df: Full cleaned DataFrame with features.
        config: Settings dict.
        initial_window_years: Initial training window size.
        refit_years: Frequency of recalibration.

    Returns:
        Dict with 'oos_results', 'calibration_history'.
    """
    delta_grid = config["backtest"].get("corridor_width_grid",
                                         [0.005, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.03])

    dates = df.index
    start_year = dates[0].year
    end_year = dates[-1].year

    train_start_year = start_year
    train_end_year = train_start_year + initial_window_years - 1

    calibration_history = []
    oos_equity_parts = []

    while train_end_year < end_year:
        test_start_year = train_end_year + 1
        test_end_year = min(test_start_year + refit_years - 1, end_year)

        train_start = f"{train_start_year}-01-01"
        train_end = f"{train_end_year}-12-31"
        test_start = f"{test_start_year}-01-01"
        test_end = f"{test_end_year}-12-31"

        logger.info("Walk-forward: train %s-%s, test %s-%s",
                     train_start, train_end, test_start, test_end)

        # Calibrate on training window
        train_df = df[(df.index >= train_start) & (df.index <= train_end)]
        if len(train_df) < 252:
            logger.warning("Skipping: insufficient training data")
            train_end_year += refit_years
            continue

        cal = calibrate_corridor_width(train_df, delta_grid, config)
        best_delta = cal["best_delta"]

        calibration_history.append({
            "train_start": train_start,
            "train_end": train_end,
            "test_start": test_start,
            "test_end": test_end,
            "best_delta": best_delta,
            "is_sharpe": cal["sharpe_by_delta"][best_delta],
        })

        # Run on test period with calibrated delta
        test_df = df[(df.index >= train_start) & (df.index <= test_end)]
        if len(test_df) < 252:
            logger.warning("Skipping: insufficient test data")
            train_end_year += refit_years
            continue

        results = run_full_backtest(test_df, config, corridor_delta=best_delta)

        # Extract OOS portion
        for strat_name in ["buy_and_hold", "linear_tsmom", "nl_tsmom_ewma", "fetm"]:
            if strat_name in results:
                bt = results[strat_name]
                oos_rets = bt["net_return"][(bt.index >= test_start) & (bt.index <= test_end)]
                oos_equity_parts.append({
                    "strategy": strat_name,
                    "period": f"{test_start_year}-{test_end_year}",
                    "returns": oos_rets,
                    "delta": best_delta,
                })

        train_end_year += refit_years

    # Combine OOS returns
    oos_combined = {}
    for strat_name in ["buy_and_hold", "linear_tsmom", "nl_tsmom_ewma", "fetm"]:
        parts = [p["returns"] for p in oos_equity_parts if p["strategy"] == strat_name]
        if parts:
            oos_combined[strat_name] = pd.concat(parts).sort_index()

    # Compute OOS metrics
    oos_metrics = {}
    rf = config["backtest"]["risk_free_rate"]
    for name, rets in oos_combined.items():
        oos_metrics[name] = compute_metrics(rets, rf)

    return {
        "oos_returns": oos_combined,
        "oos_metrics": oos_metrics,
        "calibration_history": pd.DataFrame(calibration_history),
    }
