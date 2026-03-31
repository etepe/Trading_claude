"""Performance metrics computation."""

import numpy as np
import pandas as pd


def compute_metrics(
    returns: pd.Series,
    risk_free_rate: float = 0.02,
    positions: pd.Series | None = None,
) -> dict:
    """Compute comprehensive performance metrics for a return series.

    Args:
        returns: Daily returns series (not cumulative).
        risk_free_rate: Annualized risk-free rate.
        positions: Position series for turnover calculations.

    Returns:
        Dict of metric name -> value.
    """
    trading_days = 252
    daily_rf = risk_free_rate / trading_days

    # Clean
    rets = returns.dropna()
    if len(rets) < 20:
        return {"error": "insufficient data"}

    # Basic return stats
    ann_return = rets.mean() * trading_days
    ann_vol = rets.std() * np.sqrt(trading_days)
    excess = rets - daily_rf

    sharpe = excess.mean() / rets.std() * np.sqrt(trading_days) if rets.std() > 0 else 0.0

    # Sortino
    downside = rets[rets < 0]
    downside_std = downside.std() * np.sqrt(trading_days) if len(downside) > 0 else 1e-6
    sortino = (ann_return - risk_free_rate) / downside_std

    # Drawdown
    cum = (1 + rets).cumprod()
    running_max = cum.cummax()
    drawdown = cum / running_max - 1
    max_dd = drawdown.min()

    # Max drawdown duration
    dd_duration = _max_drawdown_duration(drawdown)

    calmar = ann_return / abs(max_dd) if abs(max_dd) > 1e-10 else 0.0

    # VaR and CVaR
    var_95 = np.percentile(rets, 5)
    var_99 = np.percentile(rets, 1)
    cvar_95 = rets[rets <= var_95].mean() if (rets <= var_95).any() else var_95

    # Monthly/quarterly worst
    monthly = rets.resample("ME").sum() if hasattr(rets.index, "freq") or True else rets
    try:
        monthly_rets = rets.resample("ME").apply(lambda x: (1 + x).prod() - 1)
        quarterly_rets = rets.resample("QE").apply(lambda x: (1 + x).prod() - 1)
        worst_month = monthly_rets.min()
        worst_quarter = quarterly_rets.min()
    except Exception:
        worst_month = np.nan
        worst_quarter = np.nan

    # Win rate
    win_rate = (rets > 0).mean()

    # Profit factor
    gross_gains = rets[rets > 0].sum()
    gross_losses = abs(rets[rets < 0].sum())
    profit_factor = gross_gains / gross_losses if gross_losses > 0 else np.inf

    # Turnover
    turnover = np.nan
    avg_holding = np.nan
    pct_long = np.nan
    pct_short = np.nan
    pct_flat = np.nan
    if positions is not None:
        pos = positions.dropna()
        if len(pos) > 1:
            turnover = pos.diff().abs().sum() / (2 * len(pos)) * trading_days
            pct_long = (pos > 0.01).mean()
            pct_short = (pos < -0.01).mean()
            pct_flat = 1.0 - pct_long - pct_short
            # Avg holding: inverse of turnover
            avg_holding = trading_days / (turnover + 1e-6) if turnover > 0 else np.nan

    metrics = {
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "max_dd_duration_days": dd_duration,
        "calmar": calmar,
        "var_95": var_95,
        "var_99": var_99,
        "cvar_95": cvar_95,
        "skewness": rets.skew(),
        "kurtosis": rets.kurtosis(),
        "worst_month": worst_month,
        "worst_quarter": worst_quarter,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "annual_turnover": turnover,
        "avg_holding_days": avg_holding,
        "pct_long": pct_long,
        "pct_short": pct_short,
        "pct_flat": pct_flat,
    }
    return metrics


def _max_drawdown_duration(drawdown: pd.Series) -> int:
    """Compute the longest drawdown duration in trading days."""
    in_dd = drawdown < 0
    if not in_dd.any():
        return 0
    groups = (~in_dd).cumsum()
    dd_lengths = in_dd.groupby(groups).sum()
    return int(dd_lengths.max())


def compute_crisis_performance(
    returns: pd.Series,
    crisis_periods: dict[str, dict],
) -> pd.DataFrame:
    """Compute return metrics during crisis periods.

    Args:
        returns: Daily returns series.
        crisis_periods: Dict of crisis name -> {start, end, label}.

    Returns:
        DataFrame with crisis performance summary.
    """
    rows = []
    for name, period in crisis_periods.items():
        start = pd.Timestamp(period["start"])
        end = pd.Timestamp(period["end"])
        mask = (returns.index >= start) & (returns.index <= end)
        crisis_rets = returns[mask]
        if len(crisis_rets) == 0:
            continue
        cum_ret = (1 + crisis_rets).prod() - 1
        ann_vol = crisis_rets.std() * np.sqrt(252)
        rows.append({
            "period": period.get("label", name),
            "start": start.strftime("%Y-%m-%d"),
            "end": end.strftime("%Y-%m-%d"),
            "cumulative_return": cum_ret,
            "ann_vol": ann_vol,
            "max_drawdown": ((1 + crisis_rets).cumprod() / (1 + crisis_rets).cumprod().cummax() - 1).min(),
            "trading_days": len(crisis_rets),
        })
    return pd.DataFrame(rows)
