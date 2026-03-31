"""Transaction cost models."""

import numpy as np
import pandas as pd


class TransactionCostModel:
    """Simple proportional transaction cost model.

    Args:
        cost_bps: Cost per unit of position change in basis points.
    """

    def __init__(self, cost_bps: float = 5.0):
        self.cost_rate = cost_bps / 10_000.0

    def compute(self, positions: pd.Series) -> pd.Series:
        """Compute transaction costs from position changes.

        Args:
            positions: Time series of positions.

        Returns:
            Series of transaction costs (always non-negative).
        """
        delta_pos = positions.diff().fillna(positions.iloc[0])
        costs = delta_pos.abs() * self.cost_rate
        costs.name = "transaction_costs"
        return costs
