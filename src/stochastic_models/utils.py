"""Shared inputs for the Amazon option experiments."""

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
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AmazonCallCase:
    spot: float
    strike: float
    volatility: float
    rate: float = 0.03
    maturity: float = 1.0

    @property
    def barrier(self) -> float:
        return round(1.30 * self.spot, 2)


def amazon_call_case(start: Path) -> tuple[Path, pd.DataFrame, AmazonCallCase]:
    """Find the checkout from a notebook's cwd and calibrate the common case."""
    relative_data = Path("notebooks", "data", "amzn_2024_closes.csv")
    start = start.resolve()
    for root in (start, *start.parents):
        if (root / relative_data).is_file():
            break
    else:
        raise FileNotFoundError("Start from the checkout containing the bundled Amazon closes")

    history = pd.read_csv(root / relative_data, parse_dates=["date"])
    closes = history["close_usd"].to_numpy(dtype=float)
    if closes.size < 3 or not np.all(np.isfinite(closes)) or np.any(closes <= 0):
        raise ValueError("Historical closes must contain at least three finite positive prices")
    dates = history["date"]
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError("Historical dates must be valid and strictly increasing")

    log_returns = np.diff(np.log(closes))
    volatility = float(log_returns.std(ddof=1) * np.sqrt(252))
    # Three selected student-ID digits, divided by 2.5.
    case = AmazonCallCase(spot=float(closes[-1]), strike=250 / 2.5, volatility=volatility)
    return root, history, case
