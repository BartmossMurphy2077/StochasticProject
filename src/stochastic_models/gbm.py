"""Exact geometric Brownian motion for option-pricing experiments."""

import numpy as np
from numpy.typing import ArrayLike


def gbm_from_brownian(
    spot: float,
    drift: float,
    volatility: float,
    time: ArrayLike,
    brownian: ArrayLike,
) -> np.ndarray:
    """Evaluate GBM at times with corresponding Brownian values starting at zero.

    A scalar time and a vector of Brownian values give terminal prices across
    paths. A vector of times broadcasts against a (paths, times) matrix.
    Draw Brownian values with an explicit NumPy Generator. Use drift equal to
    the risk-free rate for risk-neutral pricing of a stock without dividends.
    """
    if not np.all(np.isfinite([spot, drift, volatility])) or spot <= 0 or volatility < 0:
        raise ValueError("Use a positive spot, nonnegative volatility and finite parameters")
    times = np.asarray(time, dtype=float)
    values = np.asarray(brownian, dtype=float)
    if not np.all(np.isfinite(times)) or np.any(times < 0):
        raise ValueError("Times must be finite and nonnegative")
    if not np.all(np.isfinite(values)):
        raise ValueError("Brownian values must be finite")
    log_growth = (drift - 0.5 * volatility**2) * times + volatility * values
    return np.asarray(spot * np.exp(log_growth))
