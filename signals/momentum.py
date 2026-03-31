"""Momentum signal generators: Linear, Binary, and Nonlinear (S-curve)."""

import numpy as np
import pandas as pd


class LinearMomentum:
    """Volatility-normalized linear momentum signal.

    Computes normalized returns at multiple horizons and combines them
    with fixed weights.

    Args:
        lookbacks: Lookback periods in trading days.
        weights: Combination weights per horizon (must sum to ~1).
        normalization_window: Rolling window for final signal normalization.
    """

    def __init__(
        self,
        lookbacks: list[int] | None = None,
        weights: list[float] | None = None,
        normalization_window: int = 252,
    ):
        self.lookbacks = lookbacks or [21, 63, 252]
        self.weights = weights or [0.25, 0.40, 0.35]
        self.normalization_window = normalization_window

    def compute(self, prices: pd.Series, vol: pd.Series) -> pd.DataFrame:
        """Compute linear momentum signals.

        Args:
            prices: Adjusted close prices.
            vol: Annualized volatility series (same index).

        Returns:
            DataFrame with columns: signal_21, signal_63, signal_252, combined.
        """
        result = pd.DataFrame(index=prices.index)

        combined = pd.Series(0.0, index=prices.index)
        for h, w in zip(self.lookbacks, self.weights):
            log_ret = np.log(prices / prices.shift(h))
            # Normalize by annualized vol (convert to daily scale for proper normalization)
            normalized = log_ret / vol.clip(lower=1e-6)
            result[f"signal_{h}"] = normalized
            combined += w * normalized

        # Normalize combined signal by rolling std
        roll_std = combined.rolling(self.normalization_window, min_periods=60).std()
        combined = combined / roll_std.clip(lower=1e-6)

        result["combined"] = combined
        return result


class BinaryMomentum:
    """Binary (sign) momentum signal — Moskowitz (2012) baseline.

    Args:
        lookbacks: Lookback periods in trading days.
        weights: Combination weights per horizon.
        normalization_window: Rolling window for final signal normalization.
    """

    def __init__(
        self,
        lookbacks: list[int] | None = None,
        weights: list[float] | None = None,
        normalization_window: int = 252,
    ):
        self.lookbacks = lookbacks or [21, 63, 252]
        self.weights = weights or [0.25, 0.40, 0.35]
        self.normalization_window = normalization_window

    def compute(self, prices: pd.Series, vol: pd.Series) -> pd.DataFrame:
        """Compute binary momentum signals.

        Args:
            prices: Adjusted close prices.
            vol: Annualized volatility series (unused but kept for API consistency).

        Returns:
            DataFrame with signal columns and combined signal.
        """
        result = pd.DataFrame(index=prices.index)

        combined = pd.Series(0.0, index=prices.index)
        for h, w in zip(self.lookbacks, self.weights):
            log_ret = np.log(prices / prices.shift(h))
            binary_signal = np.sign(log_ret)
            result[f"signal_{h}"] = binary_signal
            combined += w * binary_signal

        roll_std = combined.rolling(self.normalization_window, min_periods=60).std()
        combined = combined / roll_std.clip(lower=1e-6)

        result["combined"] = combined
        return result


def scurve(s: np.ndarray | pd.Series, lam: float = 0.394) -> np.ndarray | pd.Series:
    """Apply the Ferson-Siegel S-curve transformation.

    f(s) = λ * s / (s² + 1)

    Properties:
    - Odd symmetry: f(-s) = -f(s)
    - f(0) = 0
    - Peaks at s = ±1 with value ±λ/2
    - Attenuates extreme signals (approaches 0 as |s| → ∞)

    Args:
        s: Input signal values.
        lam: Scaling parameter (default from Moskowitz et al. 2025).

    Returns:
        Transformed signal values.
    """
    return lam * s / (s ** 2 + 1)


class NonlinearMomentum:
    """Nonlinear (S-curve) momentum signal.

    Applies the Ferson-Siegel S-curve to volatility-normalized returns,
    attenuating extreme signals for improved risk-adjusted performance.

    Args:
        lookbacks: Lookback periods in trading days.
        weights: Combination weights per horizon.
        scurve_lambda: Lambda parameter for the S-curve function.
        signal_cap: Cap on |s| before S-curve to prevent numerical issues.
        normalization_window: Rolling window for final signal normalization.
    """

    def __init__(
        self,
        lookbacks: list[int] | None = None,
        weights: list[float] | None = None,
        scurve_lambda: float = 0.394,
        signal_cap: float = 5.0,
        normalization_window: int = 252,
    ):
        self.lookbacks = lookbacks or [21, 63, 252]
        self.weights = weights or [0.25, 0.40, 0.35]
        self.scurve_lambda = scurve_lambda
        self.signal_cap = signal_cap
        self.normalization_window = normalization_window

    def compute(self, prices: pd.Series, vol: pd.Series) -> pd.DataFrame:
        """Compute nonlinear S-curve momentum signals.

        Args:
            prices: Adjusted close prices.
            vol: Annualized volatility series.

        Returns:
            DataFrame with raw, transformed, and combined signal columns.
        """
        result = pd.DataFrame(index=prices.index)

        combined = pd.Series(0.0, index=prices.index)
        for h, w in zip(self.lookbacks, self.weights):
            log_ret = np.log(prices / prices.shift(h))
            # Vol-normalized signal
            s = log_ret / vol.clip(lower=1e-6)
            # Cap extreme values
            s = s.clip(lower=-self.signal_cap, upper=self.signal_cap)

            result[f"raw_{h}"] = s
            # Apply S-curve
            transformed = scurve(s, self.scurve_lambda)
            result[f"signal_{h}"] = transformed
            combined += w * transformed

        # Normalize combined signal by rolling std
        roll_std = combined.rolling(self.normalization_window, min_periods=60).std()
        combined = combined / roll_std.clip(lower=1e-6)

        result["combined"] = combined
        return result
