"""
Utility functions used across modules.
"""

import pandas as pd
import numpy as np

from src.config import RISK_FREE_RATE, TRADING_DAYS_PER_YEAR


def annualized_return(returns_series, periods_per_year=TRADING_DAYS_PER_YEAR):
    """Compute annualized return from daily returns."""
    compounded_return = (1 + returns_series).prod()
    n_years = len(returns_series) / periods_per_year
    if compounded_return <= 0 or n_years <= 0:
        return 0
    return compounded_return ** (1 / n_years) - 1


def annualized_volatility(returns_series, periods_per_year=TRADING_DAYS_PER_YEAR):
    """Compute annualized volatility from daily returns."""
    return returns_series.std() * np.sqrt(periods_per_year)


def sharpe_ratio(returns_series, risk_free_rate=RISK_FREE_RATE, periods_per_year=TRADING_DAYS_PER_YEAR):
    """Compute Sharpe ratio."""
    ann_ret = annualized_return(returns_series, periods_per_year)
    ann_vol = annualized_volatility(returns_series, periods_per_year)
    if ann_vol == 0:
        return 0
    return (ann_ret - risk_free_rate) / ann_vol


def max_drawdown(returns_series):
    """Compute maximum drawdown from daily returns."""
    cumulative = (1 + returns_series).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    return drawdown.min()
