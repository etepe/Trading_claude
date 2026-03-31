"""Adaptive rebalancing logic."""

import numpy as np
import pandas as pd


class RebalanceScheduler:
    """Determines when to rebalance based on schedule and regime changes.

    Rebalances weekly by default, but forces daily rebalance when
    volatility spikes or the signal jumps significantly.

    Args:
        frequency: Regular rebalance frequency in trading days.
        vol_threshold: Relative vol change to trigger forced rebalance.
        signal_threshold_mult: Multiplier on signal std for forced rebalance.
    """

    def __init__(
        self,
        frequency: int = 5,
        vol_threshold: float = 0.20,
        signal_threshold_mult: float = 1.5,
    ):
        self.frequency = frequency
        self.vol_threshold = vol_threshold
        self.signal_threshold_mult = signal_threshold_mult

    def compute_rebalance_mask(
        self, vol: pd.Series, signal: pd.Series
    ) -> pd.Series:
        """Compute a boolean mask indicating rebalance days.

        Args:
            vol: Volatility series.
            signal: Combined momentum signal series.

        Returns:
            Boolean Series — True on rebalance days.
        """
        n = len(vol)
        mask = pd.Series(False, index=vol.index)

        # Regular schedule: every `frequency` days
        for i in range(0, n, self.frequency):
            mask.iloc[i] = True

        # Force rebalance on vol spikes
        vol_change = (vol / vol.shift(1) - 1).abs()
        vol_spike = vol_change > self.vol_threshold

        # Force rebalance on signal jumps
        signal_diff = signal.diff().abs()
        signal_std = signal_diff.rolling(window=63, min_periods=10).std()
        signal_jump = signal_diff > (self.signal_threshold_mult * signal_std)

        mask = mask | vol_spike.fillna(False) | signal_jump.fillna(False)

        # Always rebalance on first day
        mask.iloc[0] = True

        return mask
