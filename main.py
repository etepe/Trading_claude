"""FETM Strategy — Main entry point.

Downloads data, runs backtests, generates reports and visualizations.
"""

import logging
import sys
from pathlib import Path

import pandas as pd

from config.loader import get_settings, get_instruments
from data.download import download_ticker, load_raw
from data.clean import clean_data
from data.features import compute_features
from backtest.engine import run_full_backtest
from backtest.report import generate_comparison_report
from backtest.walk_forward import calibrate_corridor_width, walk_forward_validation
from visualization.equity_curves import (
    plot_equity_curves,
    plot_drawdowns,
    plot_rolling_sharpe,
    plot_monthly_heatmap,
)
from visualization.volatility_comparison import plot_volatility_comparison
from visualization.signal_diagnostics import (
    plot_scurve_shape,
    plot_signal_scatter,
    plot_signal_timeseries,
)
from visualization.crisis_analysis import (
    plot_crisis_performance,
    plot_conditional_performance,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


def main(skip_download: bool = False, skip_walk_forward: bool = False):
    """Run the full FETM Phase 1 pipeline.

    Args:
        skip_download: If True, use cached data instead of downloading.
        skip_walk_forward: If True, skip walk-forward validation (faster).
    """
    config = get_settings()
    instruments = get_instruments("phase1")
    ticker = instruments[0]["ticker"]

    plots_dir = Path(config["output"]["plots_dir"])
    reports_dir = Path(config["output"]["reports_dir"])
    plots_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    style = config["output"].get("plot_style", "dark")

    # --- Step 1: Data ---
    logger.info("=" * 60)
    logger.info("STEP 1: Data Pipeline")
    logger.info("=" * 60)

    if skip_download:
        logger.info("Loading cached data for %s", ticker)
        raw = load_raw(ticker)
    else:
        logger.info("Downloading %s data", ticker)
        raw = download_ticker(ticker)

    cleaned = clean_data(raw)
    lookbacks = config["momentum"]["lookback_days"]
    df = compute_features(cleaned, lookbacks=lookbacks)
    logger.info("Data ready: %d rows, %s to %s", len(df), df.index[0].date(), df.index[-1].date())

    # --- Step 2: Filter to backtest period ---
    warmup = config["backtest"]["warmup_days"]
    start_date = config["backtest"]["start_date"]
    bt_df = df[df.index >= pd.Timestamp(start_date)]
    logger.info("Backtest period: %s to %s (%d rows)", bt_df.index[0].date(), bt_df.index[-1].date(), len(bt_df))

    # --- Step 3: Run full backtest ---
    logger.info("=" * 60)
    logger.info("STEP 2: Running Backtests")
    logger.info("=" * 60)

    results = run_full_backtest(df, config)

    # --- Step 4: Generate reports ---
    logger.info("=" * 60)
    logger.info("STEP 3: Generating Reports")
    logger.info("=" * 60)

    # Full period report
    report = generate_comparison_report(
        results,
        risk_free_rate=config["backtest"]["risk_free_rate"],
        crisis_periods=config.get("crisis_periods"),
        output_dir=reports_dir,
    )

    # Out-of-sample report
    oos_start = config["backtest"]["in_sample_end"]
    print("\n--- OUT-OF-SAMPLE RESULTS (post-2014) ---")
    oos_report = generate_comparison_report(
        results,
        risk_free_rate=config["backtest"]["risk_free_rate"],
        crisis_periods=config.get("crisis_periods"),
        output_dir=reports_dir / "oos",
        start_date=oos_start,
    )

    # --- Step 5: Visualizations ---
    logger.info("=" * 60)
    logger.info("STEP 4: Generating Visualizations")
    logger.info("=" * 60)

    plot_equity_curves(results, plots_dir / "equity_curves.png", style=style)
    plot_drawdowns(results, plots_dir / "drawdowns.png", style=style)
    plot_rolling_sharpe(results, output_path=plots_dir / "rolling_sharpe.png", style=style)

    # Monthly heatmap for FETM
    if "fetm" in results:
        plot_monthly_heatmap(
            results["fetm"]["net_return"],
            output_path=plots_dir / "monthly_heatmap.png",
            style=style,
        )

    # Volatility comparison
    if "volatility" in results:
        plot_volatility_comparison(results["volatility"], plots_dir / "volatility_comparison.png", style=style)

    # Signal diagnostics
    plot_scurve_shape(plots_dir / "scurve_shape.png", style=style)
    if "signals" in results and "nl_composite" in results["signals"]:
        plot_signal_scatter(results["signals"]["nl_composite"], plots_dir / "signal_scatter.png", style=style)
        if "fetm" in results:
            plot_signal_timeseries(
                results["signals"]["nl_composite"]["combined"],
                results["fetm"]["position"],
                output_path=plots_dir / "signal_timeseries.png",
                style=style,
            )

    # Crisis analysis
    if "crisis_table" in report:
        plot_crisis_performance(report["crisis_table"], plots_dir / "crisis_performance.png", style=style)

    # Conditional performance
    if "buy_and_hold" in results:
        spy_rets = results["buy_and_hold"]["net_return"]
        plot_conditional_performance(results, spy_rets, plots_dir / "conditional_performance.png", style=style)

    # --- Step 6: Corridor calibration ---
    if not skip_walk_forward:
        logger.info("=" * 60)
        logger.info("STEP 5: Corridor Width Calibration")
        logger.info("=" * 60)

        delta_grid = config["backtest"]["corridor_width_grid"]
        cal = calibrate_corridor_width(
            df, delta_grid, config,
            end_date=config["backtest"]["in_sample_end"],
        )
        print(f"\nBest corridor width: delta={cal['best_delta']:.4f}")
        print("Sharpe by delta:")
        for d, s in sorted(cal["sharpe_by_delta"].items()):
            print(f"  delta={d:.4f} -> Sharpe={s:.4f}")

        # --- Step 7: Walk-forward validation ---
        logger.info("=" * 60)
        logger.info("STEP 6: Walk-Forward Validation")
        logger.info("=" * 60)

        wf = walk_forward_validation(
            df, config,
            initial_window_years=config["backtest"]["walk_forward"]["initial_window_years"],
            refit_years=config["backtest"]["walk_forward"]["refit_frequency_years"],
        )

        print("\nWalk-Forward OOS Metrics:")
        for name, metrics in wf["oos_metrics"].items():
            print(f"  {name}: Sharpe={metrics.get('sharpe', 'N/A'):.4f}, "
                  f"MaxDD={metrics.get('max_drawdown', 'N/A'):.4f}")

        print("\nCalibration History:")
        print(wf["calibration_history"].to_string(index=False))

    logger.info("=" * 60)
    logger.info("DONE — All outputs saved to %s and %s", plots_dir, reports_dir)
    logger.info("=" * 60)


if __name__ == "__main__":
    skip_dl = "--skip-download" in sys.argv
    skip_wf = "--skip-walk-forward" in sys.argv
    main(skip_download=skip_dl, skip_walk_forward=skip_wf)
