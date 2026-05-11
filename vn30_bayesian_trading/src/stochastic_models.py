"""Simple stochastic baselines: random walk, ARIMA on returns, rolling vol / GARCH.

These are baselines and risk estimators, not the main decision model. They give
us reference numbers to compare the Bayesian classifier against and to supply a
volatility forecast used by the decision layer.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .utils import TRADING_DAYS_PER_YEAR, get_logger

log = get_logger("stochastic")


def random_walk_forecast(returns: pd.Series, horizon: int = 5) -> dict:
    """Random-walk-with-drift baseline.

    Expected H-day return = H * mean(daily return).
    Returns a small dict so the backtester can compare baselines uniformly.
    """
    mu = returns.dropna().mean()
    sigma = returns.dropna().std()
    return {
        "expected_return": mu * horizon,
        "expected_vol": sigma * np.sqrt(horizon),
        "model": "random_walk",
    }


def arima_forecast(returns: pd.Series, horizon: int = 5,
                   order: tuple[int, int, int] = (1, 0, 1)) -> dict:
    """ARIMA on daily returns. Daily equity returns are usually close to white
    noise so this is genuinely a baseline -- if it does not beat random walk
    in backtests we flag that clearly.
    """
    try:
        from statsmodels.tsa.arima.model import ARIMA
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = returns.dropna()
            if len(r) < 60:
                return random_walk_forecast(returns, horizon) | {"model": "random_walk_fallback"}
            model = ARIMA(r, order=order).fit()
            fc = model.forecast(steps=horizon)
            return {
                "expected_return": float(fc.sum()),
                "expected_vol": float(r.std() * np.sqrt(horizon)),
                "model": f"arima{order}",
            }
    except Exception as e:
        log.warning(f"ARIMA failed, falling back to random walk: {e}")
        return random_walk_forecast(returns, horizon)


def rolling_vol_forecast(returns: pd.Series, window: int = 20,
                         horizon: int = 5) -> float:
    """Simple historical-vol forecast: scaled rolling std of daily returns."""
    s = returns.dropna().rolling(window).std().iloc[-1]
    if np.isnan(s):
        s = returns.dropna().std()
    return float(s * np.sqrt(horizon))


def garch_vol_forecast(returns: pd.Series, horizon: int = 5) -> float:
    """GARCH(1,1) volatility forecast. Falls back to rolling vol on failure."""
    try:
        from arch import arch_model
        r = returns.dropna() * 100  # arch prefers % returns for numerical stability
        if len(r) < 250:
            return rolling_vol_forecast(returns, horizon=horizon)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            am = arch_model(r, vol="GARCH", p=1, q=1, mean="Zero", dist="normal")
            res = am.fit(disp="off")
            f = res.forecast(horizon=horizon, reindex=False)
            var = f.variance.values[-1]
            daily_vol = np.sqrt(var) / 100.0
            return float(np.sqrt(np.sum(daily_vol ** 2)))
    except Exception as e:
        log.warning(f"GARCH failed, falling back to rolling vol: {e}")
        return rolling_vol_forecast(returns, horizon=horizon)


def annualised_vol(returns: pd.Series, window: int = 20) -> float:
    s = returns.dropna().rolling(window).std().iloc[-1]
    if np.isnan(s):
        s = returns.dropna().std()
    return float(s * np.sqrt(TRADING_DAYS_PER_YEAR))
