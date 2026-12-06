"""Vanilla and up-and-out call payoffs and pricing helpers."""

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import log_ndtr

from .gbm import gbm_from_brownian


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


def up_and_out_call_payoff(prices: ArrayLike, strike: float, barrier: float) -> np.ndarray:
    """Undiscounted payoff using only supplied observations, including maturity."""
    paths = np.asarray(prices, dtype=float)
    if paths.ndim != 2 or paths.shape[1] < 1:
        raise ValueError("Provide a matrix of paths by observation times")
    if not math.isfinite(barrier) or barrier <= 0:
        raise ValueError("Barrier must be finite and positive")
    if not np.all(np.isfinite(paths)) or np.any(paths <= 0):
        raise ValueError("Observed prices must be finite and positive")
    return european_call_payoff(paths[:, -1], strike) * np.all(paths < barrier, axis=1)


def bridge_survival(prices: ArrayLike, barrier: float, volatility: float, dt: float) -> np.ndarray:
    """GBM survival over all intervals conditional on equally spaced prices.

    Touching the barrier knocks out. If volatility is zero, the log path is
    linear between endpoints and the observations determine survival.
    """
    paths = np.asarray(prices, dtype=float)
    if paths.ndim != 2 or paths.shape[1] < 2:
        raise ValueError("Provide a matrix of paths with at least two observations")
    if not np.all(np.isfinite(paths)) or np.any(paths <= 0):
        raise ValueError("Observed prices must be finite and positive")
    if not all(map(math.isfinite, (barrier, volatility, dt))) or min(barrier, dt) <= 0 or volatility < 0:
        raise ValueError("Use a positive barrier and step and nonnegative volatility")

    below = paths < barrier
    if volatility == 0:
        return below.all(axis=1).astype(float)
    gaps = np.maximum(math.log(barrier) - np.log(paths), 0.0)
    # expm1 retains precision when an endpoint is very near the barrier.
    interval_survival = -np.expm1(-2 * gaps[:, :-1] * gaps[:, 1:] / (volatility**2 * dt))
    interval_survival *= below[:, :-1] & below[:, 1:]
    return np.prod(interval_survival, axis=1)


def _log_difference(log_a: float, log_b: float) -> float:
    """Compute log(exp(log_a) - exp(log_b)) for nonnegative differences."""
    if log_b >= log_a:
        return -math.inf
    return float(log_a + np.log(-np.expm1(log_b - log_a)))


def _log_normal_interval(lower: float, upper: float) -> float:
    """Log probability of a standard normal lying between the endpoints."""
    if lower > 0:
        lower, upper = -upper, -lower
    return _log_difference(log_ndtr(upper), log_ndtr(lower))


def continuous_up_and_out_call(
    spot: float, strike: float, rate: float, volatility: float, maturity: float, barrier: float
) -> float:
    """Analytical no-dividend, no-rebate call with a continuous upper barrier.

    Integrate the payoff against the absorbing GBM log-price density. Each
    term is a truncated normal moment. Work in logs so the reflection factor
    can be combined safely with a small normal tail probability.
    """
    if not all(map(math.isfinite, (spot, strike, rate, volatility, maturity, barrier))):
        raise ValueError("Inputs must be finite")
    if min(spot, strike, barrier) <= 0 or min(maturity, volatility) < 0:
        raise ValueError("Prices must be positive and time and volatility nonnegative")
    if spot >= barrier or strike >= barrier:
        return 0.0
    if maturity == 0:
        return max(spot - strike, 0.0)
    if volatility == 0:
        terminal = spot * math.exp(rate * maturity)
        return black_scholes_call(spot, strike, rate, volatility, maturity) if terminal < barrier else 0.0

    variance = volatility**2 * maturity
    sd = math.sqrt(variance)
    drift = rate - 0.5 * volatility**2
    lower = math.log(strike / spot)
    upper = math.log(barrier / spot)

    def log_truncated_call(mean: float) -> float:
        log_stock_term = math.log(spot) + mean + 0.5 * variance + _log_normal_interval(
            (lower - mean - variance) / sd, (upper - mean - variance) / sd
        )
        log_strike_term = math.log(strike) + _log_normal_interval(
            (lower - mean) / sd, (upper - mean) / sd
        )
        return _log_difference(log_stock_term, log_strike_term)

    mean = drift * maturity
    reflected = 2 * drift * upper / volatility**2 + log_truncated_call(mean + 2 * upper)
    return math.exp(_log_difference(log_truncated_call(mean), reflected) - rate * maturity)


@dataclass(frozen=True)
class BarrierContributions:
    """Discounted values per simulated path, keyed by observation interval count."""

    european: np.ndarray
    discrete: dict[int, np.ndarray]
    bridge: dict[int, np.ndarray]


def simulate_barrier_payoffs(
    spot: float,
    strike: float,
    rate: float,
    volatility: float,
    maturity: float,
    barrier: float,
    *,
    path_count: int,
    observation_steps: tuple[int, ...],
    rng: np.random.Generator,
    batch_size: int = 5_000,
) -> BarrierContributions:
    """Compare plain and bridge monitoring on shared exact GBM paths.

    The largest interval count sets the simulation grid. Every requested
    count must divide it. All grids include inception and maturity. Batching
    bounds the path matrix size while retaining contributions for paired SEs.
    """
    if not isinstance(path_count, int) or path_count < 2:
        raise ValueError("path_count must be an integer of at least two")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not observation_steps or any(type(n) is not int or n < 1 for n in observation_steps):
        raise ValueError("observation_steps must contain positive integers")
    counts = sorted(set(observation_steps))
    fine_steps = counts[-1]
    if any(fine_steps % n for n in counts):
        raise ValueError("Every observation count must divide the finest grid")
    if not all(map(math.isfinite, (spot, strike, rate, volatility, maturity, barrier))):
        raise ValueError("Inputs must be finite")
    if min(spot, strike, maturity, barrier) <= 0 or volatility < 0:
        raise ValueError("Use positive prices and maturity and nonnegative volatility")

    times = np.linspace(0.0, maturity, fine_steps + 1)
    sqrt_dt = math.sqrt(maturity / fine_steps)
    discount = math.exp(-rate * maturity)
    european = np.empty(path_count)
    discrete = {n: np.empty(path_count) for n in counts}
    bridge = {n: np.empty(path_count) for n in counts}

    for start in range(0, path_count, batch_size):
        stop = min(start + batch_size, path_count)
        brownian = np.zeros((stop - start, fine_steps + 1))
        increments = brownian[:, 1:]
        increments[:] = sqrt_dt * rng.standard_normal(increments.shape)
        np.cumsum(increments, axis=1, out=increments)
        prices = gbm_from_brownian(spot, rate, volatility, times, brownian)
        discounted_call = discount * european_call_payoff(prices[:, -1], strike)
        european[start:stop] = discounted_call
        for n in counts:
            observed = prices[:, ::fine_steps // n]
            discrete[n][start:stop] = discount * up_and_out_call_payoff(observed, strike, barrier)
            bridge[n][start:stop] = discounted_call * bridge_survival(
                observed, barrier, volatility, maturity / n
            )

    return BarrierContributions(european, discrete, bridge)
