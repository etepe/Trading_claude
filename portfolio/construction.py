"""Position sizing and portfolio construction."""

import numpy as np
import pandas as pd


class PositionSizer:
    """Volatility-targeted position sizing.

    Position = Signal * (TargetVol / σ), clipped to max leverage.

    Args:
        target_vol: Target annualized volatility.
        max_leverage: Maximum absolute position size.
    """

    def __init__(self, target_vol: float = 0.15, max_leverage: float = 3.0):
        self.target_vol = target_vol
        self.max_leverage = max_leverage

    def compute(self, signal: pd.Series, vol: pd.Series) -> pd.Series:
        """Compute position sizes.

        Args:
            signal: Combined momentum signal.
            vol: Annualized volatility estimate.

        Returns:
            Position series (positive = long, negative = short).
        """
        raw_position = signal * (self.target_vol / vol.clip(lower=1e-6))
        position = raw_position.clip(lower=-self.max_leverage, upper=self.max_leverage)
        position.name = "position"
        return position
