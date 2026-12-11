"""Distribution calculations for discrete policy-rate changes in basis points."""

from math import log

import numpy as np
from numpy.typing import ArrayLike

OUTCOMES = ("Cut >25 bp", "Cut 25 bp", "Hold", "Hike 25 bp", "Hike >25 bp")


def _probability_vector(probabilities: ArrayLike) -> np.ndarray:
    masses = np.asarray(probabilities, dtype=float)
    if (masses.ndim != 1 or not np.isfinite(masses).all() or (masses < 0).any()
            or not np.isclose(masses.sum(), 1, rtol=0, atol=1e-10)):
        raise ValueError("Probability masses must be finite, nonnegative and sum to one")
    return masses


def _outcome_index(changes: np.ndarray) -> np.ndarray:
    if not np.isfinite(changes).all() or np.any(changes % 25):
        raise ValueError("Rate changes must be finite multiples of 25 bp")
    return np.select(
        [changes < -25, changes == -25, changes == 0, changes == 25],
        [0, 1, 2, 3],
        default=4,
    )


def outcome_probabilities(changes_bp: ArrayLike, probabilities: ArrayLike) -> np.ndarray:
    """Aggregate probability mass on a 25 bp lattice."""
    changes = np.asarray(changes_bp)
    masses = _probability_vector(probabilities)
    if changes.shape != masses.shape:
        raise ValueError("Expected aligned vectors of policy changes and probabilities")
    return np.bincount(_outcome_index(changes), weights=masses, minlength=len(OUTCOMES))


def forecast_scores(probabilities: ArrayLike, realized_bp: int) -> dict[str, float]:
    """Score the probability vector against one realized policy decision."""
    masses = _probability_vector(probabilities)
    if masses.size != len(OUTCOMES):
        raise ValueError("Expected five outcome probabilities")
    outcome = int(_outcome_index(np.asarray(realized_bp)))
    observed = np.zeros(len(OUTCOMES))
    observed[outcome] = 1.0
    realized_probability = float(masses[outcome])
    return {
        "realized_probability": realized_probability,
        "brier": float(np.sum((masses - observed) ** 2)),
        "log_loss": -log(realized_probability) if realized_probability > 0 else np.inf,
    }


def iid_terminal_pmf(
    changes_bp: ArrayLike, probabilities: ArrayLike, meetings: int
) -> tuple[np.ndarray, np.ndarray]:
    """Convolve one-meeting masses to obtain cumulative rate-change probabilities."""
    changes = np.asarray(changes_bp)
    masses = _probability_vector(probabilities)
    if (masses.shape != changes.shape or not np.isfinite(changes).all()
            or np.any(changes % 25) or len(np.unique(changes)) != len(changes)):
        raise ValueError("Expected a nonempty vector of distinct multiples of 25 bp")
    if not isinstance(meetings, int) or meetings < 0:
        raise ValueError("Meetings must be a nonnegative integer")

    steps = changes.astype(int) // 25
    lower, upper = steps.min(), steps.max()
    single_meeting = np.zeros(upper - lower + 1)
    single_meeting[steps - lower] = masses
    terminal = np.array([1.0])
    for _ in range(meetings):
        terminal = np.convolve(terminal, single_meeting)
    support = 25 * np.arange(meetings * lower, meetings * upper + 1)
    return support, terminal
