"""Consistent plot styling for FETM strategy visualizations."""

import matplotlib.pyplot as plt
import matplotlib as mpl

# Color palette
COLORS = {
    "buy_and_hold": "#7f8c8d",
    "linear_tsmom": "#3498db",
    "nl_tsmom_ewma": "#e67e22",
    "fetm": "#2ecc71",
    "ewma_vol": "#3498db",
    "parkinson_vol": "#e67e22",
    "fet_vol": "#e74c3c",
    "composite_vol": "#2ecc71",
}

DISPLAY_NAMES = {
    "buy_and_hold": "Buy & Hold",
    "linear_tsmom": "Linear TSMOM",
    "nl_tsmom_ewma": "NL TSMOM (EWMA)",
    "fetm": "FETM",
}


def apply_style(style: str = "dark"):
    """Apply consistent plot styling.

    Args:
        style: 'dark' or 'light'.
    """
    if style == "dark":
        plt.style.use("dark_background")
        mpl.rcParams.update({
            "figure.facecolor": "#1e1e2e",
            "axes.facecolor": "#1e1e2e",
            "axes.edgecolor": "#555555",
            "axes.labelcolor": "#cccccc",
            "text.color": "#cccccc",
            "xtick.color": "#999999",
            "ytick.color": "#999999",
            "grid.color": "#333333",
            "grid.alpha": 0.5,
        })
    else:
        plt.style.use("seaborn-v0_8-whitegrid")

    mpl.rcParams.update({
        "figure.figsize": (14, 7),
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "legend.fontsize": 10,
        "figure.dpi": 100,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })
