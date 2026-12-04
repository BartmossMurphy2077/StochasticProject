"""One-dimensional geometric Brownian motion simulation."""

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
    values = {"s0": s0, "mu": mu, "sigma": sigma, "maturity": maturity}
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite real number")
    if s0 <= 0:
        raise ValueError("s0 must be positive")
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    if maturity <= 0:
        raise ValueError("maturity must be positive")
    for name, value in (("n_steps", n_steps), ("n_paths", n_paths)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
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
    dt = maturity / n_steps
    normal_increments = rng.standard_normal((n_paths, n_steps))
    log_increments = (
        (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * normal_increments
    )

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
    s0, mu, sigma, maturity = _validate_inputs(s0, mu, sigma, maturity, 1, n_paths, rng)
    normals = rng.standard_normal(n_paths)
    return s0 * np.exp((mu - 0.5 * sigma**2) * maturity + sigma * np.sqrt(maturity) * normals)


def gbm_moments(s0: float, mu: float, sigma: float, t: float) -> tuple[float, float]:
    """Return the exact mean and variance of ``S_t`` for GBM."""
    mean = s0 * np.exp(mu * t)
    variance = s0**2 * np.exp(2 * mu * t) * np.expm1(sigma**2 * t)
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
    dt = maturity / n_steps
    normal_increments = rng.standard_normal((n_paths, n_steps))
    brownian_increments = np.sqrt(dt) * normal_increments

    paths = np.empty((n_paths, n_steps + 1), dtype=float)
    paths[:, 0] = s0
    for step in range(n_steps):
        paths[:, step + 1] = paths[:, step] * (
            1.0 + mu * dt + sigma * brownian_increments[:, step]
        )
    return paths
