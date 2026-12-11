"""Shared helpers for notebooks and simulation modules.

Implemented:

- :func:`monte_carlo_estimate`, a sample-mean estimator with its standard
  error and a normal-approximation confidence interval.

Planned contents:

- A helper that builds a NumPy random generator with ``numpy.random.default_rng``
  and an explicit seed.
- Helpers that resolve paths under ``results/figures`` and ``results/tables``
  from the project root, without hardcoded absolute paths.
"""

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np


@dataclass(frozen=True)
class MonteCarloEstimate:
    """Result of a Monte Carlo sample-mean estimate."""

    estimate: float   # sample mean, the estimate of E[X]
    std_error: float  # standard error of the sample mean, s / sqrt(n)
    ci_low: float     # lower end of the confidence interval
    ci_high: float    # upper end of the confidence interval
    n_samples: int    # number of samples n used


def monte_carlo_estimate(samples, confidence: float = 0.95) -> MonteCarloEstimate:
    """Estimate ``E[X]`` from i.i.d. samples of ``X``.

    The standard error is ``s / sqrt(n)`` with the unbiased sample standard
    deviation ``s``. The interval uses the central limit theorem:
    ``estimate +/- z * std_error`` with ``z`` the normal quantile for
    ``confidence``.
    """
    # Accept any array-like (list, column of paths, ...) and flatten it to 1-D floats.
    values = np.asarray(samples, dtype=float).ravel()
    # Input checks: the sample standard deviation needs n >= 2, and a single NaN/inf
    # would silently poison the mean.
    if values.size < 2:
        raise ValueError("at least two samples are required")
    if not np.all(np.isfinite(values)):
        raise ValueError("samples must be finite")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between 0 and 1")

    estimate = float(values.mean())
    # ddof=1 gives the unbiased sample variance (divide by n - 1); dividing by sqrt(n)
    # turns the spread of one sample into the spread of the mean of n samples.
    std_error = float(values.std(ddof=1) / np.sqrt(values.size))
    # Two-sided normal quantile: for 95% this is Phi^{-1}(0.975) = 1.96.
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    return MonteCarloEstimate(
        estimate=estimate,
        std_error=std_error,
        ci_low=estimate - z * std_error,
        ci_high=estimate + z * std_error,
        n_samples=int(values.size),
    )
