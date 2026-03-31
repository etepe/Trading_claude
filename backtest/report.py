"""Report generation for backtest results."""

import logging
from pathlib import Path

import pandas as pd

from backtest.metrics import compute_metrics, compute_crisis_performance

logger = logging.getLogger(__name__)


def generate_comparison_report(
    results: dict[str, pd.DataFrame],
    risk_free_rate: float = 0.02,
    crisis_periods: dict | None = None,
    output_dir: str | Path | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict:
    """Generate a comparison report across all strategies.

    Args:
        results: Dict from run_full_backtest (strategy name -> DataFrame).
        risk_free_rate: Annualized risk-free rate.
        crisis_periods: Dict of crisis definitions for crisis analysis.
        output_dir: Directory to save report files.
        start_date: Filter results to start from this date.
        end_date: Filter results to end at this date.

    Returns:
        Dict with 'metrics_table' (DataFrame) and 'crisis_tables' (dict of DataFrames).
    """
    strategy_names = ["buy_and_hold", "linear_tsmom", "nl_tsmom_ewma", "fetm"]
    display_names = {
        "buy_and_hold": "Buy & Hold",
        "linear_tsmom": "Linear TSMOM",
        "nl_tsmom_ewma": "NL TSMOM (EWMA)",
        "fetm": "FETM",
    }

    metrics_list = []
    for name in strategy_names:
        if name not in results:
            continue
        bt = results[name]
        rets = bt["net_return"]
        pos = bt["position"]

        if start_date:
            rets = rets[rets.index >= pd.Timestamp(start_date)]
            pos = pos[pos.index >= pd.Timestamp(start_date)]
        if end_date:
            rets = rets[rets.index <= pd.Timestamp(end_date)]
            pos = pos[pos.index <= pd.Timestamp(end_date)]

        m = compute_metrics(rets, risk_free_rate, pos)
        m["strategy"] = display_names.get(name, name)
        metrics_list.append(m)

    metrics_df = pd.DataFrame(metrics_list).set_index("strategy")

    # Format for display
    report = {"metrics_table": metrics_df}

    # Crisis performance
    if crisis_periods:
        crisis_tables = {}
        for name in strategy_names:
            if name not in results:
                continue
            bt = results[name]
            ct = compute_crisis_performance(bt["net_return"], crisis_periods)
            ct["strategy"] = display_names.get(name, name)
            crisis_tables[name] = ct

        if crisis_tables:
            combined = pd.concat(crisis_tables.values(), ignore_index=True)
            report["crisis_table"] = combined

    # Save to disk
    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        metrics_df.to_csv(out / "strategy_comparison.csv", float_format="%.4f")
        logger.info("Saved metrics to %s", out / "strategy_comparison.csv")

        if "crisis_table" in report:
            report["crisis_table"].to_csv(out / "crisis_performance.csv", float_format="%.4f", index=False)
            logger.info("Saved crisis analysis to %s", out / "crisis_performance.csv")

    # Print summary
    print("\n" + "=" * 80)
    print("STRATEGY COMPARISON")
    print("=" * 80)
    fmt_cols = ["ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar"]
    available = [c for c in fmt_cols if c in metrics_df.columns]
    print(metrics_df[available].to_string(float_format="{:.4f}".format))
    print("=" * 80)

    return report
