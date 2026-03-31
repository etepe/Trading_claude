"""Volatility estimator comparison plots."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visualization.style import COLORS, apply_style


def plot_volatility_comparison(
    vol_data: pd.DataFrame,
    output_path: str | Path | None = None,
    style: str = "dark",
):
    """Plot EWMA vs FET vs composite volatility with divergence highlighting.

    Args:
        vol_data: DataFrame with columns ewma_vol, fet_vol, composite_vol.
        output_path: Path to save PNG.
        style: 'dark' or 'light'.
    """
    apply_style(style)
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [3, 1]})

    ax = axes[0]
    for col, label in [("ewma_vol", "EWMA"), ("fet_vol", "FET"), ("composite_vol", "Composite")]:
        if col in vol_data.columns:
            series = vol_data[col].dropna()
            ax.plot(series.index, series, label=label,
                    color=COLORS.get(col), linewidth=1.0)

    ax.set_title("Volatility Estimator Comparison")
    ax.set_ylabel("Annualized Volatility")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    # Divergence panel
    ax2 = axes[1]
    if "ewma_vol" in vol_data.columns and "fet_vol" in vol_data.columns:
        ewma = vol_data["ewma_vol"].dropna()
        fet = vol_data["fet_vol"].dropna()
        common = ewma.index.intersection(fet.index)
        divergence = (fet.loc[common] - ewma.loc[common]) / ewma.loc[common].clip(lower=1e-6)
        ax2.fill_between(common, divergence, 0, alpha=0.3,
                         color="#e74c3c", where=divergence > 0, label="FET > EWMA")
        ax2.fill_between(common, divergence, 0, alpha=0.3,
                         color="#3498db", where=divergence < 0, label="FET < EWMA")
        ax2.axhline(y=0, color="white", linewidth=0.5, alpha=0.5)
        ax2.set_ylabel("Relative Divergence")
        ax2.set_xlabel("Date")
        ax2.legend(loc="upper right", fontsize=8)
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if output_path:
        fig.savefig(output_path)
        plt.close(fig)
    else:
        plt.show()
