"""Equity curve and drawdown visualizations."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visualization.style import COLORS, DISPLAY_NAMES, apply_style


def plot_equity_curves(
    results: dict[str, pd.DataFrame],
    output_path: str | Path | None = None,
    style: str = "dark",
    title: str = "Strategy Equity Curves",
):
    """Plot log-scale equity curves for all strategies.

    Args:
        results: Dict from run_full_backtest (strategy -> DataFrame with 'equity').
        output_path: Path to save PNG.
        style: 'dark' or 'light'.
        title: Plot title.
    """
    apply_style(style)
    fig, ax = plt.subplots(figsize=(14, 7))

    strategy_names = ["buy_and_hold", "linear_tsmom", "nl_tsmom_ewma", "fetm"]
    for name in strategy_names:
        if name not in results:
            continue
        equity = results[name]["equity"].dropna()
        ax.plot(equity.index, equity, label=DISPLAY_NAMES.get(name, name),
                color=COLORS.get(name, None), linewidth=1.5)

    ax.set_yscale("log")
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Equity (log scale)")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)

    if output_path:
        fig.savefig(output_path)
        plt.close(fig)
    else:
        plt.show()


def plot_drawdowns(
    results: dict[str, pd.DataFrame],
    output_path: str | Path | None = None,
    style: str = "dark",
):
    """Plot underwater (drawdown) curves for all strategies.

    Args:
        results: Dict from run_full_backtest.
        output_path: Path to save PNG.
        style: 'dark' or 'light'.
    """
    apply_style(style)
    fig, ax = plt.subplots(figsize=(14, 5))

    strategy_names = ["buy_and_hold", "linear_tsmom", "nl_tsmom_ewma", "fetm"]
    for name in strategy_names:
        if name not in results:
            continue
        equity = results[name]["equity"].dropna()
        dd = equity / equity.cummax() - 1
        ax.fill_between(dd.index, dd, 0, alpha=0.15, color=COLORS.get(name))
        ax.plot(dd.index, dd, label=DISPLAY_NAMES.get(name, name),
                color=COLORS.get(name), linewidth=1.0)

    ax.set_title("Drawdowns")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3)

    if output_path:
        fig.savefig(output_path)
        plt.close(fig)
    else:
        plt.show()


def plot_rolling_sharpe(
    results: dict[str, pd.DataFrame],
    window: int = 252,
    output_path: str | Path | None = None,
    style: str = "dark",
):
    """Plot rolling 1-year Sharpe ratio for all strategies.

    Args:
        results: Dict from run_full_backtest.
        window: Rolling window in trading days.
        output_path: Path to save PNG.
        style: 'dark' or 'light'.
    """
    apply_style(style)
    fig, ax = plt.subplots(figsize=(14, 5))

    strategy_names = ["buy_and_hold", "linear_tsmom", "nl_tsmom_ewma", "fetm"]
    for name in strategy_names:
        if name not in results:
            continue
        rets = results[name]["net_return"].dropna()
        roll_mean = rets.rolling(window).mean() * 252
        roll_std = rets.rolling(window).std() * np.sqrt(252)
        roll_sharpe = roll_mean / roll_std.clip(lower=1e-6)
        ax.plot(roll_sharpe.index, roll_sharpe, label=DISPLAY_NAMES.get(name, name),
                color=COLORS.get(name), linewidth=1.0)

    ax.axhline(y=0, color="white", linewidth=0.5, alpha=0.5)
    ax.set_title(f"Rolling {window}-Day Sharpe Ratio")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sharpe Ratio")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)

    if output_path:
        fig.savefig(output_path)
        plt.close(fig)
    else:
        plt.show()


def plot_monthly_heatmap(
    returns: pd.Series,
    output_path: str | Path | None = None,
    style: str = "dark",
    title: str = "FETM Monthly Returns",
):
    """Plot monthly returns heatmap (year x month).

    Args:
        returns: Daily returns series.
        output_path: Path to save PNG.
        style: 'dark' or 'light'.
        title: Plot title.
    """
    apply_style(style)

    monthly = returns.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    monthly_df = pd.DataFrame({
        "year": monthly.index.year,
        "month": monthly.index.month,
        "return": monthly.values,
    })
    pivot = monthly_df.pivot(index="year", columns="month", values="return")
    pivot.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    fig, ax = plt.subplots(figsize=(14, max(6, len(pivot) * 0.35)))
    im = ax.imshow(pivot.values * 100, cmap="RdYlGn", aspect="auto",
                   vmin=-10, vmax=10)
    ax.set_xticks(range(12))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot)))
    ax.set_yticklabels(pivot.index)

    # Add text annotations
    for i in range(len(pivot)):
        for j in range(12):
            val = pivot.iloc[i, j]
            if not np.isnan(val):
                color = "black" if abs(val) < 0.05 else "white"
                ax.text(j, i, f"{val * 100:.1f}%", ha="center", va="center",
                        fontsize=7, color=color)

    plt.colorbar(im, ax=ax, label="Return (%)", shrink=0.8)
    ax.set_title(title)

    if output_path:
        fig.savefig(output_path)
        plt.close(fig)
    else:
        plt.show()
