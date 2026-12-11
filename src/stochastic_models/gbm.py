"""One-dimensional geometric Brownian motion (GBM) simulation.

GBM solves the stochastic differential equation

    dS_t = mu * S_t dt + sigma * S_t dW_t,    S_0 > 0,

whose unique solution (by Ito's formula applied to log S_t) is

    S_t = S_0 * exp((mu - sigma**2 / 2) * t + sigma * W_t).

Three Monte Carlo algorithms are provided:

* :func:`simulate_gbm_terminal` - exact one-step sampling of ``S_T``.
* :func:`simulate_gbm` - exact transitions on an equally spaced grid.
* :func:`simulate_gbm_euler` - the Euler-Maruyama approximation.

:func:`gbm_moments` and :func:`euler_gbm_moments` give the exact mean and
variance of the true process and of the Euler scheme, which the Task 3
notebook uses as theoretical benchmarks.

Every simulator takes an explicit ``numpy.random.Generator`` so results are
reproducible. The two path simulators draw the standard normals in the same
order (one ``(n_paths, n_steps)`` block), so the same seed drives both with
the same Brownian increments; this is what allows a strong-error comparison.
"""

from numbers import Integral, Real

import numpy as np


def _validate_inputs(
    s0: float,
    mu: float,
    sigma: float,
    maturity: float,
    n_steps: int,
    n_paths: int,
    rng: np.random.Generator,
) -> tuple[float, float, float, float]:
    """Check the model and simulation inputs and return them as floats."""
    # The four model parameters must be ordinary finite numbers (no NaN/inf, no strings).
    values = {"s0": s0, "mu": mu, "sigma": sigma, "maturity": maturity}
    for name, value in values.items():
        # bool is a subclass of int, so reject it explicitly.
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite real number")
    # GBM lives on (0, inf): a zero or negative start would stay there forever.
    if s0 <= 0:
        raise ValueError("s0 must be positive")
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    if maturity <= 0:
        raise ValueError("maturity must be positive")
    # Grid size and number of paths are counts, so they must be integers >= 1.
    for name, value in (("n_steps", n_steps), ("n_paths", n_paths)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    # Require an explicit Generator so every simulation is reproducible from its seed.
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    return float(s0), float(mu), float(sigma), float(maturity)


def simulate_gbm(
    s0: float,
    mu: float,
    sigma: float,
    maturity: float,
    n_steps: int,
    n_paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate exact GBM transitions on an equally spaced time grid.

    The returned array has shape ``(n_paths, n_steps + 1)``; its first column
    contains ``s0``. Each subsequent value uses the exact conditional
    lognormal transition, so the grid values have no time-discretization bias.
    """
    s0, mu, sigma, maturity = _validate_inputs(
        s0, mu, sigma, maturity, n_steps, n_paths, rng
    )
    dt = maturity / n_steps  # equal step length on the grid 0, dt, 2 dt, ..., maturity

    # Exact transition over one step of length dt:
    #   log S_{t+dt} - log S_t = (mu - sigma^2/2) dt + sigma * sqrt(dt) * Z,
    # with Z ~ N(0, 1) independent across steps and paths.
    normal_increments = rng.standard_normal((n_paths, n_steps))
    log_increments = (
        (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * normal_increments
    )

    # Summing the log-increments along each row gives log(S_t / S_0) at every
    # grid point; exponentiating keeps every value strictly positive.
    paths = np.empty((n_paths, n_steps + 1), dtype=float)
    paths[:, 0] = s0
    paths[:, 1:] = s0 * np.exp(np.cumsum(log_increments, axis=1))
    return paths


def simulate_gbm_terminal(
    s0: float,
    mu: float,
    sigma: float,
    maturity: float,
    n_paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample ``S_T`` directly from its exact lognormal distribution.

    Returns a one-dimensional array of ``n_paths`` terminal values. This is the
    cheapest exact algorithm when only the terminal value is needed, for
    example for path-independent payoffs.
    """
    # n_steps = 1: there is no time grid here, only the jump from 0 to maturity.
    s0, mu, sigma, maturity = _validate_inputs(s0, mu, sigma, maturity, 1, n_paths, rng)
    # W_T ~ N(0, T), so one standard normal per path is enough.
    normals = rng.standard_normal(n_paths)
    # S_T = s0 * exp((mu - sigma^2/2) T + sigma * sqrt(T) * Z), vectorised over all paths.
    return s0 * np.exp((mu - 0.5 * sigma**2) * maturity + sigma * np.sqrt(maturity) * normals)


def gbm_moments(s0: float, mu: float, sigma: float, t: float) -> tuple[float, float]:
    """Return the exact mean and variance of ``S_t`` for GBM.

    ``E[S_t] = s0 * exp(mu t)`` and
    ``Var(S_t) = s0^2 * exp(2 mu t) * (exp(sigma^2 t) - 1)``.
    """
    # E[S_t] = s0 e^{mu t}: the sigma terms cancel because E[exp(sigma W_t)] = exp(sigma^2 t / 2).
    mean = s0 * np.exp(mu * t)
    # expm1 keeps exp(x) - 1 accurate when sigma^2 t is small.
    variance = s0**2 * np.exp(2 * mu * t) * np.expm1(sigma**2 * t)
    return float(mean), float(variance)


def euler_gbm_moments(
    s0: float, mu: float, sigma: float, maturity: float, n_steps: int
) -> tuple[float, float]:
    """Return the exact mean and variance of the Euler-Maruyama value at ``maturity``.

    One Euler step multiplies the state by ``1 + mu*dt + sigma*sqrt(dt)*Z``.
    These factors are i.i.d. with mean ``m = 1 + mu*dt`` and second moment
    ``m^2 + sigma^2*dt``, so after ``n`` steps

    ``E[S_T] = s0 * m^n`` and ``E[S_T^2] = s0^2 * (m^2 + sigma^2*dt)^n``.

    Comparing these with :func:`gbm_moments` isolates the discretization bias
    of the scheme with no Monte Carlo noise.
    """
    if isinstance(n_steps, bool) or not isinstance(n_steps, Integral) or n_steps < 1:
        raise ValueError("n_steps must be a positive integer")
    dt = maturity / n_steps
    factor_mean = 1.0 + mu * dt  # E[1 + mu dt + sigma sqrt(dt) Z], since E[Z] = 0
    # E[(m + sigma sqrt(dt) Z)^2] = m^2 + sigma^2 dt, since E[Z^2] = 1 and the cross term has mean 0.
    factor_second_moment = factor_mean**2 + sigma**2 * dt
    # The n factors are independent, so the moments of their product are products of moments.
    mean = s0 * factor_mean**n_steps
    variance = s0**2 * factor_second_moment**n_steps - mean**2  # Var = E[X^2] - (E[X])^2
    return float(mean), float(variance)


def simulate_gbm_euler(
    s0: float,
    mu: float,
    sigma: float,
    maturity: float,
    n_steps: int,
    n_paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate GBM with the Euler-Maruyama time discretization.

    The returned array has shape ``(n_paths, n_steps + 1)``; its first column
    contains ``s0``. Unlike :func:`simulate_gbm`, this approximation can
    produce negative values for coarse time steps.
    """
    s0, mu, sigma, maturity = _validate_inputs(
        s0, mu, sigma, maturity, n_steps, n_paths, rng
    )
    dt = maturity / n_steps  # equal step length, as in simulate_gbm
    # Same draws, in the same order, as simulate_gbm: W_{t+dt} - W_t = sqrt(dt) Z.
    normal_increments = rng.standard_normal((n_paths, n_steps))
    brownian_increments = np.sqrt(dt) * normal_increments

    # Fill the paths one time column at a time: each step depends on the previous
    # value, so (unlike simulate_gbm) the loop over time cannot be replaced by a cumsum.
    # The loop still works on all paths at once (one vectorised operation per step).
    paths = np.empty((n_paths, n_steps + 1), dtype=float)
    paths[:, 0] = s0
    # Freeze the coefficients at the start of each step:
    #   S_{t+dt} = S_t + mu S_t dt + sigma S_t dW = S_t (1 + mu dt + sigma dW).
    # The bracket is negative when dW < -(1 + mu dt) / sigma, which is how the
    # scheme can leave the positive half-line.
    for step in range(n_steps):
        paths[:, step + 1] = paths[:, step] * (
            1.0 + mu * dt + sigma * brownian_increments[:, step]
        )
    return paths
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
