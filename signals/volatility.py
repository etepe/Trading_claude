"""Volatility estimators: EWMA, Parkinson, First Exit-Time, and Composite."""

import logging
from collections import deque

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252


class EWMAVolatility:
    """Exponentially Weighted Moving Average volatility estimator.

    Args:
        halflife: Half-life in days for the EWMA decay.
        min_history: Minimum days before producing an estimate;
                     uses expanding std for the initial period.
    """

    def __init__(self, halflife: int = 60, min_history: int = 60):
        self.halflife = halflife
        self.min_history = min_history
        self.lambda_ = np.exp(-1.0 / halflife)

    def compute(self, log_returns: pd.Series) -> pd.Series:
        """Compute annualized EWMA volatility series.

        Args:
            log_returns: Series of daily log returns.

        Returns:
            Annualized volatility series (same index as input).
        """
        squared = log_returns ** 2

        # Recursive EWMA of squared returns
        ewma_var = squared.ewm(halflife=self.halflife, min_periods=1).mean()

        # For the initial period, use expanding std instead
        expanding_var = log_returns.expanding(min_periods=2).var()
        mask = pd.Series(False, index=log_returns.index)
        mask.iloc[: self.min_history] = True
        ewma_var = ewma_var.where(~mask, expanding_var)

        vol = np.sqrt(ewma_var) * np.sqrt(TRADING_DAYS_PER_YEAR)
        vol.name = "ewma_vol"
        return vol


class ParkinsonVolatility:
    """Parkinson range-based volatility estimator.

    Uses the high-low range of daily prices for a more efficient
    volatility estimate than close-to-close returns.

    Args:
        window: Rolling window size in trading days.
    """

    def __init__(self, window: int = 20):
        self.window = window

    def compute(self, high: pd.Series, low: pd.Series) -> pd.Series:
        """Compute annualized Parkinson volatility.

        Args:
            high: Daily high prices.
            low: Daily low prices.

        Returns:
            Annualized volatility series.
        """
        hl_log_sq = np.log(high / low) ** 2
        factor = 1.0 / (4.0 * np.log(2.0))
        park_var = hl_log_sq.rolling(window=self.window, min_periods=self.window).mean() * factor
        vol = np.sqrt(park_var) * np.sqrt(TRADING_DAYS_PER_YEAR)
        vol.name = "parkinson_vol"
        return vol


class ExitTimeVolatility:
    """First Exit-Time volatility estimator.

    Estimates volatility from the time it takes price to exit a
    symmetric log-price corridor around a reference price.

    Args:
        delta: Corridor half-width in log-price units.
        buffer_size: Number of recent exit times to average.
        max_no_exit_days: Force corridor reset after this many days without exit.
        bias_correction: Apply Jensen bias correction.
    """

    def __init__(
        self,
        delta: float = 0.012,
        buffer_size: int = 30,
        max_no_exit_days: int = 60,
        bias_correction: bool = True,
    ):
        self.delta = delta
        self.buffer_size = buffer_size
        self.max_no_exit_days = max_no_exit_days
        self.bias_correction = bias_correction

    def compute(
        self,
        open_prices: pd.Series,
        high_prices: pd.Series,
        low_prices: pd.Series,
        close_prices: pd.Series,
        ewma_fallback: pd.Series | None = None,
    ) -> pd.Series:
        """Compute annualized FET volatility from daily OHLC.

        Args:
            open_prices: Daily open prices.
            high_prices: Daily high prices.
            low_prices: Daily low prices.
            close_prices: Daily close prices.
            ewma_fallback: EWMA vol series to use before buffer is full.

        Returns:
            Annualized volatility series.
        """
        n = len(close_prices)
        vol = np.full(n, np.nan)
        exit_times: deque[float] = deque(maxlen=self.buffer_size)

        ref_price = close_prices.iloc[0]
        delta = self.delta
        upper = ref_price * np.exp(delta)
        lower = ref_price * np.exp(-delta)
        t_last_reset = 0

        for t in range(1, n):
            h = high_prices.iloc[t]
            l = low_prices.iloc[t]
            o = open_prices.iloc[t]
            c = close_prices.iloc[t]

            days_elapsed = t - t_last_reset

            hit_upper = h >= upper
            hit_lower = l <= lower

            if hit_upper or hit_lower:
                # Compute intra-day exit time approximation
                if hit_upper and hit_lower:
                    tau_intraday = 0.5 / TRADING_DAYS_PER_YEAR
                elif hit_upper:
                    denom = h - o
                    if denom > 1e-10:
                        penetration = (h - upper) / denom
                        penetration = min(penetration, 1.0)
                    else:
                        penetration = 0.5
                    tau_intraday = (1.0 - penetration * 0.5) / TRADING_DAYS_PER_YEAR
                else:  # hit_lower
                    denom = o - l
                    if denom > 1e-10:
                        penetration = (lower - l) / denom
                        penetration = min(penetration, 1.0)
                    else:
                        penetration = 0.5
                    tau_intraday = (1.0 - penetration * 0.5) / TRADING_DAYS_PER_YEAR

                # Total exit time: replace the last full day with intra-day estimate
                tau = max((days_elapsed - 1), 0) / TRADING_DAYS_PER_YEAR + tau_intraday
                tau = max(tau, 1e-6)  # safety floor

                exit_times.append(tau)

                # Reset corridor around current close
                ref_price = c
                delta = self.delta  # reset to original width
                upper = ref_price * np.exp(delta)
                lower = ref_price * np.exp(-delta)
                t_last_reset = t

            elif days_elapsed >= self.max_no_exit_days:
                # Force reset with temporarily wider corridor
                ref_price = c
                delta = self.delta * 1.5
                upper = ref_price * np.exp(delta)
                lower = ref_price * np.exp(-delta)
                t_last_reset = t
                logger.debug("Forced corridor reset at index %d (no exit for %d days)", t, days_elapsed)

            # Compute volatility estimate
            if len(exit_times) >= 3:
                mean_tau = np.mean(exit_times)
                sigma = self.delta / np.sqrt(mean_tau)

                if self.bias_correction:
                    n_exits = len(exit_times)
                    sigma *= n_exits / (n_exits + 0.25)

                vol[t] = sigma
            elif ewma_fallback is not None:
                vol[t] = ewma_fallback.iloc[t]

        result = pd.Series(vol, index=close_prices.index, name="fet_vol")
        return result


class CompositeVolatility:
    """Blended FET/EWMA volatility using sigmoid weighting.

    When FET and EWMA agree, leans on EWMA (smoother).
    When they diverge (regime transition), leans on FET (faster).

    Args:
        blend_steepness: Steepness parameter k for the sigmoid.
        max_fet_weight: Maximum weight on FET (capped at this value).
    """

    def __init__(self, blend_steepness: float = 5.0, max_fet_weight: float = 0.8):
        self.blend_steepness = blend_steepness
        self.max_fet_weight = max_fet_weight

    def compute(self, ewma_vol: pd.Series, fet_vol: pd.Series) -> pd.Series:
        """Compute blended composite volatility.

        Args:
            ewma_vol: EWMA volatility series.
            fet_vol: FET volatility series.

        Returns:
            Composite volatility series.
        """
        # Relative divergence between estimators
        divergence = np.abs(fet_vol - ewma_vol) / ewma_vol.clip(lower=1e-6)

        # Sigmoid weight: 0.8 / (1 + exp(-k*divergence + 2))
        x = self.blend_steepness * divergence
        w = self.max_fet_weight / (1.0 + np.exp(-x + 2.0))

        composite = w * fet_vol + (1.0 - w) * ewma_vol

        # Where FET is NaN, fall back to EWMA
        composite = composite.fillna(ewma_vol)
        composite.name = "composite_vol"
        return composite
