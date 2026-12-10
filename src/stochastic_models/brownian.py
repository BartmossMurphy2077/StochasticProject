"""Standard Brownian motion simulation.

Paths are built from independent Gaussian increments with variance ``dt`` on
an equally spaced grid, so their values at the grid times have the exact
Brownian joint distribution. Anything that happens between grid times, such
as a barrier crossing, is not observed.

- :func:`simulate_brownian` returns paths on a grid.
- :func:`scaled_random_walk` returns the Donsker approximation by a +/-1 walk.
- :func:`first_passage_times` finds the first grid time a path reaches a level.
- :func:`maxima_on_nested_grids` returns path maxima on coarser and finer
  grids of the same simulated paths.
"""

from numbers import Integral, Real

import numpy as np


def _horizon(horizon: float) -> float:
    if isinstance(horizon, bool) or not isinstance(horizon, Real) or not np.isfinite(horizon):
        raise ValueError("horizon must be a finite real number")
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    return float(horizon)


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _generator(rng: np.random.Generator) -> np.random.Generator:
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    return rng


def simulate_brownian(
    horizon: float,
    n_steps: int,
    n_paths: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate standard Brownian motion on ``[0, horizon]``.

    Returns ``(times, paths)``. ``times`` has length ``n_steps + 1`` and
    ``paths`` has shape ``(n_paths, n_steps + 1)`` with a first column of zeros.
    """
    horizon = _horizon(horizon)
    n_steps = _positive_int("n_steps", n_steps)
    n_paths = _positive_int("n_paths", n_paths)
    rng = _generator(rng)

    dt = horizon / n_steps
    paths = np.zeros((n_paths, n_steps + 1))
    paths[:, 1:] = np.cumsum(rng.normal(0.0, np.sqrt(dt), size=(n_paths, n_steps)), axis=1)
    return np.linspace(0.0, horizon, n_steps + 1), paths


def scaled_random_walk(
    n_steps: int,
    n_paths: int,
    rng: np.random.Generator,
    horizon: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a symmetric +/-1 random walk rescaled to ``[0, horizon]``.

    Each of the ``n_steps`` steps is +1 or -1 with probability one half, and
    the walk is multiplied by ``sqrt(horizon / n_steps)``. Its value at grid
    time ``t`` then has mean zero and variance ``t``, and by Donsker's theorem
    the whole path converges in distribution to Brownian motion. Returns
    ``(times, paths)`` with the same shapes as :func:`simulate_brownian`.
    """
    horizon = _horizon(horizon)
    n_steps = _positive_int("n_steps", n_steps)
    n_paths = _positive_int("n_paths", n_paths)
    rng = _generator(rng)

    steps = rng.choice(np.array([-1.0, 1.0]), size=(n_paths, n_steps))
    paths = np.zeros((n_paths, n_steps + 1))
    paths[:, 1:] = np.sqrt(horizon / n_steps) * np.cumsum(steps, axis=1)
    return np.linspace(0.0, horizon, n_steps + 1), paths


def first_passage_times(times, paths, level: float) -> np.ndarray:
    """Return the first grid time at which each path is at or above ``level``.

    Paths that never reach the level on the grid get ``inf``. The result can
    only be later than the true first-passage time, because a crossing between
    grid points is missed.
    """
    times = np.asarray(times, dtype=float)
    paths = np.atleast_2d(np.asarray(paths, dtype=float))
    if paths.shape[1] != times.size:
        raise ValueError("paths must have one column per grid time")
    reached = paths >= level
    first = reached.argmax(axis=1)
    return np.where(reached.any(axis=1), times[first], np.inf)


def maxima_on_nested_grids(
    horizon: float,
    grid_steps,
    n_paths: int,
    rng: np.random.Generator,
    batch_size: int = 1_000,
) -> np.ndarray:
    """Return path maxima of the same Brownian paths observed on nested grids.

    Paths are simulated on the finest grid, ``max(grid_steps)`` steps, and each
    coarser grid uses every k-th point of it, so every grid size must divide the
    finest one. Because the grids share paths, a finer grid can only raise a
    path's maximum, and differences between grids are free of independent
    sampling noise. Returns an array of shape ``(len(grid_steps), n_paths)``.
    The draws depend on ``batch_size``, so keep it fixed when reproducing a
    result.
    """
    horizon = _horizon(horizon)
    steps = [_positive_int("grid_steps", m) for m in grid_steps]
    if not steps:
        raise ValueError("grid_steps must not be empty")
    n_paths = _positive_int("n_paths", n_paths)
    batch_size = _positive_int("batch_size", batch_size)
    rng = _generator(rng)

    finest = max(steps)
    if any(finest % m for m in steps):
        raise ValueError("every grid size must divide the finest grid size")

    maxima = np.empty((len(steps), n_paths))
    for start in range(0, n_paths, batch_size):
        size = min(batch_size, n_paths - start)
        _, paths = simulate_brownian(horizon, finest, size, rng)
        for row, m in enumerate(steps):
            maxima[row, start : start + size] = paths[:, :: finest // m].max(axis=1)
    return maxima
