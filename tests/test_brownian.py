import unittest

import numpy as np

from stochastic_models.brownian import (
    first_passage_times,
    maxima_on_nested_grids,
    scaled_random_walk,
    simulate_brownian,
)


class BrownianMotionTests(unittest.TestCase):
    def test_shape_start_and_reproducibility(self):
        times, paths = simulate_brownian(2.0, 50, 7, np.random.default_rng(1))
        _, again = simulate_brownian(2.0, 50, 7, np.random.default_rng(1))
        self.assertEqual(paths.shape, (7, 51))
        np.testing.assert_allclose(times, np.linspace(0.0, 2.0, 51))
        np.testing.assert_array_equal(paths[:, 0], 0.0)
        np.testing.assert_array_equal(paths, again)

    def test_increment_variance_matches_time_step(self):
        horizon, n_steps = 2.0, 20
        _, paths = simulate_brownian(horizon, n_steps, 50_000, np.random.default_rng(2))
        increments = np.diff(paths, axis=1)
        self.assertAlmostEqual(increments.var(), horizon / n_steps, delta=0.002)
        self.assertAlmostEqual(paths[:, -1].var(), horizon, delta=0.05)

    def test_random_walk_has_brownian_variance_at_grid_times(self):
        times, paths = scaled_random_walk(100, 40_000, np.random.default_rng(3), horizon=2.0)
        self.assertEqual(paths.shape, (40_000, 101))
        np.testing.assert_array_equal(paths[:, 0], 0.0)
        for index in (25, 50, 100):
            self.assertAlmostEqual(paths[:, index].var(), times[index], delta=0.05)

    def test_first_passage_times(self):
        times = np.array([0.0, 0.5, 1.0, 1.5])
        paths = np.array([[0.0, 0.4, 1.2, 0.2], [0.0, -0.1, -0.2, 0.9], [0.0, 1.0, 0.0, 0.0]])
        np.testing.assert_array_equal(first_passage_times(times, paths, 1.0), [1.0, np.inf, 0.5])
        with self.assertRaises(ValueError):
            first_passage_times(times[:-1], paths, 1.0)

    def test_nested_grid_maxima_are_monotone_and_reuse_paths(self):
        maxima = maxima_on_nested_grids(1.0, [4, 20, 100], 500, np.random.default_rng(4), batch_size=128)
        self.assertEqual(maxima.shape, (3, 500))
        self.assertTrue(np.all(maxima >= 0.0))
        self.assertTrue(np.all(np.diff(maxima, axis=0) >= 0.0))

        _, paths = simulate_brownian(1.0, 100, 500, np.random.default_rng(4))
        single = maxima_on_nested_grids(1.0, [4, 20, 100], 500, np.random.default_rng(4), batch_size=500)
        np.testing.assert_allclose(single[2], paths.max(axis=1))
        np.testing.assert_allclose(single[0], paths[:, ::25].max(axis=1))

    def test_invalid_inputs_are_rejected(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            simulate_brownian(0.0, 10, 1, rng)
        with self.assertRaises(ValueError):
            simulate_brownian(1.0, 0, 1, rng)
        with self.assertRaises(TypeError):
            simulate_brownian(1.0, 10, 1, 42)
        with self.assertRaises(ValueError):
            maxima_on_nested_grids(1.0, [3, 10], 10, rng)


if __name__ == "__main__":
    unittest.main()
