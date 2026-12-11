"""Homogeneous Poisson process simulation.

Every routine builds the process from independent exponential inter-arrival
times with mean ``1 / rate``. Counts are never drawn from a Poisson
distribution directly, so comparing them with the Poisson law is a genuine
check of the simulation.

- :func:`simulate_poisson_arrivals` returns the event times of one path.
- :func:`simulate_poisson_counts` returns ``N(T)`` for many paths at once.
- :func:`counting_process_on_grid` evaluates ``N(t)`` of one path on a grid.
"""

from numbers import Integral, Real

import numpy as np


def _validate(rate: float, horizon: float, rng: np.random.Generator) -> tuple[float, float]:
    for name, value in (("rate", rate), ("horizon", horizon)):
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite real number")
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    return float(rate), float(horizon)


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _gaps_per_draw(rate: float, horizon: float) -> int:
    """Number of gaps drawn at a time: the mean count plus six standard deviations."""
    mean = rate * horizon
    return int(np.ceil(mean + 6.0 * np.sqrt(mean))) + 5


def simulate_poisson_arrivals(rate: float, horizon: float, rng: np.random.Generator) -> np.ndarray:
    """Return the event times in ``(0, horizon]`` of one Poisson path.

    The times are cumulative sums of exponential inter-arrival times with mean
    ``1 / rate``. The result is sorted and may be empty.
    """
    rate, horizon = _validate(rate, horizon, rng)
    width = _gaps_per_draw(rate, horizon)
    pieces = []
    clock = 0.0
    while True:
        times = clock + np.cumsum(rng.exponential(1.0 / rate, size=width))
        pieces.append(times[times <= horizon])
        if times[-1] > horizon:
            return np.concatenate(pieces)
        clock = float(times[-1])


def simulate_poisson_counts(
    rate: float,
    horizon: float,
    n_paths: int,
    rng: np.random.Generator,
    batch_size: int = 100_000,
) -> np.ndarray:
    """Return ``N(horizon)`` for ``n_paths`` independent Poisson paths.

    Each path is built from exponential inter-arrival times, as in
    :func:`simulate_poisson_arrivals`, but all paths in a batch are simulated
    together. The draws depend on ``batch_size``, so keep it fixed when
    reproducing a result.
    """
    rate, horizon = _validate(rate, horizon, rng)
    n_paths = _positive_int("n_paths", n_paths)
    batch_size = _positive_int("batch_size", batch_size)
    width = _gaps_per_draw(rate, horizon)

    counts = np.zeros(n_paths, dtype=np.int64)
    for start in range(0, n_paths, batch_size):
        size = min(batch_size, n_paths - start)
        batch = np.zeros(size, dtype=np.int64)
        clock = np.zeros(size)
        active = np.arange(size)
        while active.size:
            gaps = rng.exponential(1.0 / rate, size=(active.size, width))
            times = clock[active, None] + np.cumsum(gaps, axis=1)
            batch[active] += (times <= horizon).sum(axis=1)
            clock[active] = times[:, -1]
            active = active[clock[active] <= horizon]
        counts[start : start + size] = batch
    return counts


def counting_process_on_grid(arrivals, grid) -> np.ndarray:
    """Evaluate the counting process ``N(t)`` of one path at each time in ``grid``.

    ``N(t)`` is the number of event times less than or equal to ``t``, so the
    path is right-continuous.
    """
    arrivals = np.asarray(arrivals, dtype=float)
    if arrivals.ndim != 1 or np.any(np.diff(arrivals) < 0):
        raise ValueError("arrivals must be a sorted one-dimensional array")
    return np.searchsorted(arrivals, np.asarray(grid, dtype=float), side="right")
