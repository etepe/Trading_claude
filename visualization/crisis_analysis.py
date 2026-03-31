"""Crisis period analysis and conditional performance plots."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visualization.style import COLORS, DISPLAY_NAMES, apply_style


def plot_crisis_performance(
    crisis_table: pd.DataFrame,
    output_path: str | Path | None = None,
    style: str = "dark",
):
    """Bar chart of cumulative returns during crisis periods by strategy.

    Args:
        crisis_table: DataFrame with columns: period, strategy, cumulative_return.
        output_path: Path to save PNG.
        style: 'dark' or 'light'.
    """
    apply_style(style)

    periods = crisis_table["period"].unique()
    strategies = crisis_table["strategy"].unique()

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(periods))
    width = 0.8 / len(strategies)

    for i, strat in enumerate(strategies):
        strat_data = crisis_table[crisis_table["strategy"] == strat]
        returns = []
        for p in periods:
            row = strat_data[strat_data["period"] == p]
            returns.append(row["cumulative_return"].iloc[0] * 100 if len(row) > 0 else 0)
        # Find color key
        color_key = [k for k, v in DISPLAY_NAMES.items() if v == strat]
        color = COLORS.get(color_key[0] if color_key else "", None)
        ax.bar(x + i * width, returns, width, label=strat, color=color)

    ax.set_xticks(x + width * (len(strategies) - 1) / 2)
    ax.set_xticklabels(periods, rotation=45, ha="right", fontsize=9)
    ax.axhline(y=0, color="white", linewidth=0.5, alpha=0.5)
    ax.set_ylabel("Cumulative Return (%)")
    ax.set_title("Crisis Period Performance")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    if output_path:
        fig.savefig(output_path)
        plt.close(fig)
    else:
        plt.show()


def plot_conditional_performance(
    results: dict[str, pd.DataFrame],
    spy_returns: pd.Series,
    output_path: str | Path | None = None,
    style: str = "dark",
):
    """Sharpe ratio by SPY return tercile (matches NLTSMOM Table 8).

    Args:
        results: Dict from run_full_backtest.
        spy_returns: SPY daily returns for tercile classification.
        output_path: Path to save PNG.
        style: 'dark' or 'light'.
    """
    apply_style(style)

    # Monthly SPY returns for tercile classification
    spy_monthly = spy_returns.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    tercile_low = spy_monthly.quantile(1 / 3)
    tercile_high = spy_monthly.quantile(2 / 3)

    tercile_labels = {
        "Bottom": spy_monthly[spy_monthly <= tercile_low].index,
        "Middle": spy_monthly[(spy_monthly > tercile_low) & (spy_monthly <= tercile_high)].index,
        "Top": spy_monthly[spy_monthly > tercile_high].index,
    }

    strategy_names = ["buy_and_hold", "linear_tsmom", "nl_tsmom_ewma", "fetm"]
    rows = []

    for strat_name in strategy_names:
        if strat_name not in results:
            continue
        strat_rets = results[strat_name]["net_return"]
        strat_monthly = strat_rets.resample("ME").apply(lambda x: (1 + x).prod() - 1)

        for tercile_name, months in tercile_labels.items():
            matched = strat_monthly[strat_monthly.index.isin(months)]
            if len(matched) > 2:
                sharpe = matched.mean() / matched.std() * np.sqrt(12) if matched.std() > 0 else 0
                rows.append({
                    "strategy": DISPLAY_NAMES.get(strat_name, strat_name),
                    "tercile": tercile_name,
                    "sharpe": sharpe,
                    "mean_return": matched.mean() * 12,
                })

    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(10, 6))
    terciles = ["Bottom", "Middle", "Top"]
    strategies = df["strategy"].unique()
    x = np.arange(len(terciles))
    width = 0.8 / len(strategies)

    for i, strat in enumerate(strategies):
        strat_data = df[df["strategy"] == strat]
        sharpes = [strat_data[strat_data["tercile"] == t]["sharpe"].iloc[0]
                   if len(strat_data[strat_data["tercile"] == t]) > 0 else 0
                   for t in terciles]
        color_key = [k for k, v in DISPLAY_NAMES.items() if v == strat]
        color = COLORS.get(color_key[0] if color_key else "", None)
        ax.bar(x + i * width, sharpes, width, label=strat, color=color)

    ax.set_xticks(x + width * (len(strategies) - 1) / 2)
    ax.set_xticklabels(["Bottom Tercile\n(SPY down)", "Middle Tercile", "Top Tercile\n(SPY up)"])
    ax.axhline(y=0, color="white", linewidth=0.5)
    ax.set_ylabel("Annualized Sharpe Ratio")
    ax.set_title("Conditional Performance by SPY Return Tercile")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    if output_path:
        fig.savefig(output_path)
        plt.close(fig)
    else:
        plt.show()
