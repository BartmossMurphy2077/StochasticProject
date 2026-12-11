"""Regression checks for the meeting categories, forecast scores and convolution."""

from itertools import product
import unittest

import numpy as np

from stochastic_models.monetary_policy import (
    forecast_scores,
    iid_terminal_pmf,
    outcome_probabilities,
)


class MonetaryPolicyTest(unittest.TestCase):
    def test_aggregate_tail_categories(self):
        changes = [-75, -50, -25, 0, 25, 50, 75]
        np.testing.assert_allclose(
            outcome_probabilities(changes, [.05, .10, .20, .20, .30, .10, .05]),
            [.15, .20, .20, .30, .15],
        )

    def test_perfect_and_zero_probability_scores(self):
        probabilities = [0, 0, 0, 1, 0]
        perfect = forecast_scores(probabilities, 25)
        self.assertEqual(perfect, {"realized_probability": 1, "brier": 0, "log_loss": 0})
        wrong = forecast_scores(probabilities, 50)
        self.assertEqual(wrong["brier"], 2)
        self.assertEqual(wrong["log_loss"], np.inf)

    def test_convolution_matches_enumeration_with_gaps(self):
        moves = [-25, 0, 50]
        masses = [.2, .3, .5]
        support, terminal = iid_terminal_pmf(moves, masses, 3)
        expected = {point: 0.0 for point in support}
        for triple in product(range(len(moves)), repeat=3):
            total = sum(moves[i] for i in triple)
            expected[total] += np.prod([masses[i] for i in triple])
        np.testing.assert_allclose(terminal, list(expected.values()))
        self.assertAlmostEqual(terminal.sum(), 1.0)

    def test_zero_meetings_and_invalid_inputs(self):
        points, masses = iid_terminal_pmf([25], [1], 0)
        np.testing.assert_array_equal(points, [0])
        np.testing.assert_array_equal(masses, [1])
        with self.assertRaises(ValueError):
            iid_terminal_pmf([25, 25], [.5, .5], 2)
        with self.assertRaises(ValueError):
            forecast_scores([0, 0, 0, .5, 0], 25)

    def test_reject_invalid_lattice_or_masses(self):
        for changes in ([-27, 0], [0, np.inf]):
            with self.assertRaises(ValueError):
                outcome_probabilities(changes, [.5, .5])
        with self.assertRaises(ValueError):
            outcome_probabilities([0, 25], [-.2, 1.2])
