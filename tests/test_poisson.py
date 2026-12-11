import unittest
from unittest import mock

import numpy as np

from stochastic_models.poisson import (
    counting_process_on_grid,
    simulate_poisson_arrivals,
    simulate_poisson_counts,
)


class PoissonProcessTests(unittest.TestCase):
    def test_arrivals_are_sorted_inside_horizon_and_reproducible(self):
        first = simulate_poisson_arrivals(2.0, 10.0, np.random.default_rng(1))
        second = simulate_poisson_arrivals(2.0, 10.0, np.random.default_rng(1))
        np.testing.assert_array_equal(first, second)
        self.assertTrue(np.all(np.diff(first) > 0))
        self.assertTrue(np.all((first > 0) & (first <= 10.0)))

    def test_refill_loop_when_one_draw_of_gaps_is_too_short(self):
        # Force two gaps per draw so nearly every path needs the refill loop.
        rate, horizon, n = 3.0, 4.0, 40_000
        with mock.patch("stochastic_models.poisson._gaps_per_draw", return_value=2):
            arrivals = simulate_poisson_arrivals(rate, horizon, np.random.default_rng(2))
            counts = simulate_poisson_counts(rate, horizon, n, np.random.default_rng(6), batch_size=7_000)
        self.assertGreater(arrivals.size, 2)
        self.assertTrue(np.all(np.diff(arrivals) > 0) and arrivals[-1] <= horizon)
        self.assertLess(abs(counts.mean() - rate * horizon), 5 * np.sqrt(rate * horizon / n))

    def test_counts_have_poisson_mean_and_variance(self):
        rate, horizon, n = 2.0, 10.0, 200_000
        counts = simulate_poisson_counts(rate, horizon, n, np.random.default_rng(3))
        self.assertEqual(counts.shape, (n,))
        mean_se = np.sqrt(rate * horizon / n)
        self.assertLess(abs(counts.mean() - rate * horizon), 5 * mean_se)
        self.assertLess(abs(counts.var(ddof=1) - rate * horizon), 0.05 * rate * horizon)

    def test_counts_match_single_path_simulator_in_distribution(self):
        rng = np.random.default_rng(4)
        loop = np.array([simulate_poisson_arrivals(1.5, 4.0, rng).size for _ in range(20_000)])
        batch = simulate_poisson_counts(1.5, 4.0, 20_000, np.random.default_rng(5), batch_size=3_000)
        se = np.sqrt(2 * 6.0 / 20_000)
        self.assertLess(abs(loop.mean() - batch.mean()), 5 * se)

    def test_counting_process_is_right_continuous(self):
        arrivals = np.array([0.5, 1.0, 2.5])
        grid = np.array([0.0, 0.5, 0.99, 1.0, 2.0, 3.0])
        np.testing.assert_array_equal(counting_process_on_grid(arrivals, grid), [0, 1, 1, 2, 2, 3])

    def test_invalid_inputs_are_rejected(self):
        rng = np.random.default_rng(0)
        for rate, horizon in ((0.0, 1.0), (-1.0, 1.0), (1.0, 0.0), (np.nan, 1.0), (True, 1.0)):
            with self.assertRaises(ValueError):
                simulate_poisson_arrivals(rate, horizon, rng)
        with self.assertRaises(ValueError):
            simulate_poisson_counts(1.0, 1.0, 0, rng)
        with self.assertRaises(TypeError):
            simulate_poisson_counts(1.0, 1.0, 10, 42)
        with self.assertRaises(ValueError):
            counting_process_on_grid([2.0, 1.0], [0.0])


if __name__ == "__main__":
    unittest.main()
