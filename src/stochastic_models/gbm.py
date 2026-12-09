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
    values = {"s0": s0, "mu": mu, "sigma": sigma, "maturity": maturity}
    for name, value in values.items():
        # bool is a subclass of int, so reject it explicitly.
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
    s0, mu, sigma, maturity = _validate_inputs(s0, mu, sigma, maturity, 1, n_paths, rng)
    # W_T ~ N(0, T), so one standard normal per path is enough.
    normals = rng.standard_normal(n_paths)
    return s0 * np.exp((mu - 0.5 * sigma**2) * maturity + sigma * np.sqrt(maturity) * normals)


def gbm_moments(s0: float, mu: float, sigma: float, t: float) -> tuple[float, float]:
    """Return the exact mean and variance of ``S_t`` for GBM.

    ``E[S_t] = s0 * exp(mu t)`` and
    ``Var(S_t) = s0^2 * exp(2 mu t) * (exp(sigma^2 t) - 1)``.
    """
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
    factor_mean = 1.0 + mu * dt
    factor_second_moment = factor_mean**2 + sigma**2 * dt
    mean = s0 * factor_mean**n_steps
    variance = s0**2 * factor_second_moment**n_steps - mean**2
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
    # Same draws, in the same order, as simulate_gbm: W_{t+dt} - W_t = sqrt(dt) Z.
    normal_increments = rng.standard_normal((n_paths, n_steps))
    brownian_increments = np.sqrt(dt) * normal_increments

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
