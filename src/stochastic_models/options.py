"""European call payoffs and Monte Carlo pricing helpers."""

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class MonteCarloEstimate:
    price: float
    standard_error: float
    ci95: tuple[float, float]


def european_call_payoff(terminal_prices: ArrayLike, strike: float) -> np.ndarray:
    """Return the undiscounted call payoff for each terminal stock price."""
    prices = np.asarray(terminal_prices, dtype=float)
    if not math.isfinite(strike) or strike <= 0:
        raise ValueError("Strike must be finite and positive")
    if not np.all(np.isfinite(prices)) or np.any(prices < 0):
        raise ValueError("Stock prices must be finite and nonnegative")
    return np.maximum(prices - strike, 0.0)


def summarize_discounted_payoffs(discounted_payoffs: ArrayLike) -> MonteCarloEstimate:
    """Estimate price, standard error and a normal-approximation 95% interval.

    Each entry is the already-discounted contribution from one independent path.
    """
    values = np.asarray(discounted_payoffs, dtype=float)
    if values.ndim != 1 or values.size < 2 or not np.all(np.isfinite(values)):
        raise ValueError("Provide at least two finite path contributions as a vector")
    price = float(values.mean())
    standard_error = float(values.std(ddof=1) / math.sqrt(values.size))
    half_width = 1.96 * standard_error
    return MonteCarloEstimate(price, standard_error, (price - half_width, price + half_width))


def black_scholes_call(
    spot: float, strike: float, rate: float, volatility: float, maturity: float
) -> float:
    """Value a European call on a stock without dividends under Black–Scholes."""
    if not np.all(np.isfinite([spot, strike, rate, volatility, maturity])):
        raise ValueError("Black–Scholes inputs must be finite")
    if min(spot, strike) <= 0 or min(volatility, maturity) < 0:
        raise ValueError("Prices must be positive and time and volatility nonnegative")
    if maturity == 0:
        return max(spot - strike, 0.0)
    discounted_strike = strike * math.exp(-rate * maturity)
    if volatility == 0:
        return max(spot - discounted_strike, 0.0)

    total_volatility = volatility * math.sqrt(maturity)
    d1 = (
        math.log(spot) - math.log(strike) + rate * maturity + 0.5 * total_volatility**2
    ) / total_volatility
    d2 = d1 - total_volatility

    def normal_cdf(x: float) -> float:
        return 0.5 * math.erfc(-x / math.sqrt(2))

    return spot * normal_cdf(d1) - discounted_strike * normal_cdf(d2)
