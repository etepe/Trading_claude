"""Data download module using yfinance (with synthetic fallback)."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

RAW_DIR = Path(__file__).parent / "raw"


def download_ticker(
    ticker: str,
    start_date: str = "1993-01-01",
    end_date: str | None = None,
    output_dir: Path | None = None,
) -> pd.DataFrame:
    """Download OHLCV data for a ticker and save as parquet.

    Attempts yfinance first; falls back to synthetic data if download fails.

    Args:
        ticker: Yahoo Finance ticker symbol (e.g. 'SPY').
        start_date: Start date string in YYYY-MM-DD format.
        end_date: End date string, or None for latest available.
        output_dir: Directory to save parquet file, defaults to data/raw/.

    Returns:
        DataFrame with OHLCV data indexed by Date.
    """
    output_dir = output_dir or RAW_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    data = pd.DataFrame()

    # Try yfinance first
    try:
        import yfinance as yf
        logger.info("Downloading %s from %s via yfinance", ticker, start_date)
        kwargs: dict = {"start": start_date, "auto_adjust": False}
        if end_date:
            kwargs["end"] = end_date
        data = yf.download(ticker, progress=False, **kwargs)
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
    except Exception as e:
        logger.warning("yfinance download failed: %s", e)

    if data.empty:
        logger.warning("Falling back to synthetic data for %s", ticker)
        data = generate_synthetic_spy(start_date, end_date)

    # Ensure we have required columns
    required = {"Open", "High", "Low", "Close", "Volume"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns for {ticker}: {missing}")

    data.index.name = "Date"

    output_path = output_dir / f"{ticker}.parquet"
    data.to_parquet(output_path)
    logger.info("Saved %s: %d rows to %s", ticker, len(data), output_path)

    return data


def generate_synthetic_spy(
    start_date: str = "1993-01-29",
    end_date: str | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic SPY-like data with realistic properties.

    Uses a regime-switching GBM model to produce data with:
    - ~10% annual return, ~16% annual vol in normal regime
    - ~-20% annual return, ~40% annual vol in crisis regime
    - Realistic OHLC relationships
    - Volume patterns

    Args:
        start_date: Start date.
        end_date: End date (defaults to 2026-03-28).
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with OHLCV + Adj Close columns.
    """
    if end_date is None:
        end_date = "2026-03-28"

    dates = pd.bdate_range(start_date, end_date)
    n = len(dates)
    rng = np.random.RandomState(seed)

    # Regime-switching model
    # State 0: normal (mu=0.10/252, sigma=0.16/sqrt(252))
    # State 1: crisis (mu=-0.20/252, sigma=0.40/sqrt(252))
    regime = np.zeros(n, dtype=int)
    p_normal_to_crisis = 0.002
    p_crisis_to_normal = 0.02

    for t in range(1, n):
        if regime[t - 1] == 0:
            regime[t] = 1 if rng.rand() < p_normal_to_crisis else 0
        else:
            regime[t] = 0 if rng.rand() < p_crisis_to_normal else 1

    mu = np.where(regime == 0, 0.10 / 252, -0.20 / 252)
    sigma = np.where(regime == 0, 0.16 / np.sqrt(252), 0.40 / np.sqrt(252))

    log_returns = mu + sigma * rng.randn(n)
    log_prices = np.cumsum(log_returns)
    close = 44.0 * np.exp(log_prices)  # SPY started ~44 in Jan 1993

    # Generate realistic OHLC from close
    intraday_vol = sigma * 0.6
    open_noise = rng.normal(0, intraday_vol)
    open_prices = close * np.exp(open_noise)

    high_extra = np.abs(rng.normal(0, intraday_vol * 1.2))
    low_extra = np.abs(rng.normal(0, intraday_vol * 1.2))
    high = np.maximum(open_prices, close) * np.exp(high_extra)
    low = np.minimum(open_prices, close) * np.exp(-low_extra)

    # Volume: higher in crisis
    base_vol = rng.lognormal(mean=17.5, sigma=0.5, size=n)
    volume = base_vol * np.where(regime == 1, 2.0, 1.0)
    volume = volume.astype(np.int64)

    # Adj Close equals Close (no dividends in synthetic data)
    data = pd.DataFrame({
        "Open": open_prices,
        "High": high,
        "Low": low,
        "Close": close,
        "Adj Close": close,
        "Volume": volume,
    }, index=dates)

    logger.info("Generated synthetic SPY data: %d rows, %s to %s",
                len(data), dates[0].date(), dates[-1].date())
    return data


def load_raw(ticker: str, raw_dir: Path | None = None) -> pd.DataFrame:
    """Load previously downloaded raw data from parquet.

    Args:
        ticker: Ticker symbol.
        raw_dir: Directory containing parquet files.

    Returns:
        DataFrame with OHLCV data.
    """
    raw_dir = raw_dir or RAW_DIR
    path = raw_dir / f"{ticker}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"No raw data for {ticker} at {path}")
    return pd.read_parquet(path)
