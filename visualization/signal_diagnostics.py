"""Signal diagnostic plots."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from signals.momentum import scurve
from visualization.style import apply_style


def plot_scurve_shape(
    output_path: str | Path | None = None,
    style: str = "dark",
    lam: float = 0.394,
):
    """Plot the S-curve transformation function.

    Args:
        output_path: Path to save PNG.
        style: 'dark' or 'light'.
        lam: Lambda parameter.
    """
    apply_style(style)
    fig, ax = plt.subplots(figsize=(8, 6))

    s = np.linspace(-5, 5, 500)
    f = scurve(s, lam)

    ax.plot(s, f, color="#2ecc71", linewidth=2, label=f"f(s) = {lam}s / (s² + 1)")
    ax.plot(s, s * lam / np.sqrt(len(s)), color="#3498db", linewidth=1,
            linestyle="--", alpha=0.5, label="Linear (scaled)")
    ax.axhline(y=0, color="white", linewidth=0.5, alpha=0.3)
    ax.axvline(x=0, color="white", linewidth=0.5, alpha=0.3)

    ax.set_title("S-Curve Nonlinear Transformation")
    ax.set_xlabel("Normalized Signal (s)")
    ax.set_ylabel("Transformed Signal f(s)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    if output_path:
        fig.savefig(output_path)
        plt.close(fig)
    else:
        plt.show()


def plot_signal_scatter(
    signals_df: pd.DataFrame,
    output_path: str | Path | None = None,
    style: str = "dark",
):
    """Scatter plot of raw vs transformed signals, colored by horizon.

    Args:
        signals_df: DataFrame from NonlinearMomentum.compute() with raw_* and signal_* columns.
        output_path: Path to save PNG.
        style: 'dark' or 'light'.
    """
    apply_style(style)
    fig, ax = plt.subplots(figsize=(10, 7))

    colors = {"21": "#3498db", "63": "#e67e22", "252": "#2ecc71"}
    for h, color in colors.items():
        raw_col = f"raw_{h}"
        sig_col = f"signal_{h}"
        if raw_col in signals_df.columns and sig_col in signals_df.columns:
            raw = signals_df[raw_col].dropna()
            sig = signals_df[sig_col].dropna()
            common = raw.index.intersection(sig.index)
            ax.scatter(raw.loc[common].values[::5], sig.loc[common].values[::5],
                       alpha=0.2, s=5, color=color, label=f"{h}d horizon")

    ax.set_title("Raw vs Transformed Signal")
    ax.set_xlabel("Raw Normalized Signal (s)")
    ax.set_ylabel("S-Curve Transformed f(s)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    if output_path:
        fig.savefig(output_path)
        plt.close(fig)
    else:
        plt.show()


def plot_signal_timeseries(
    signal: pd.Series,
    position: pd.Series,
    output_path: str | Path | None = None,
    style: str = "dark",
    title: str = "FETM Signal and Position",
):
    """Time series of combined signal with position overlay.

    Args:
        signal: Combined signal series.
        position: Position series.
        output_path: Path to save PNG.
        style: 'dark' or 'light'.
        title: Plot title.
    """
    apply_style(style)
    fig, ax1 = plt.subplots(figsize=(14, 5))

    ax1.plot(signal.index, signal, color="#3498db", linewidth=0.8, alpha=0.7, label="Signal")
    ax1.set_ylabel("Signal", color="#3498db")
    ax1.set_xlabel("Date")

    ax2 = ax1.twinx()
    ax2.fill_between(position.index, position, 0, alpha=0.2, color="#2ecc71")
    ax2.plot(position.index, position, color="#2ecc71", linewidth=0.5, alpha=0.5, label="Position")
    ax2.set_ylabel("Position", color="#2ecc71")

    ax1.set_title(title)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    ax1.grid(True, alpha=0.3)

    if output_path:
        fig.savefig(output_path)
        plt.close(fig)
    else:
        plt.show()
