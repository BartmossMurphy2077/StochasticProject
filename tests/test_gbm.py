import unittest

import numpy as np

from stochastic_models.gbm import (
    euler_gbm_moments,
    gbm_moments,
    simulate_gbm,
    simulate_gbm_euler,
    simulate_gbm_terminal,
)
from stochastic_models.utils import monte_carlo_estimate


class GeometricBrownianMotionTests(unittest.TestCase):
    def test_exact_simulation_shape_initial_value_and_reproducibility(self):
        # Two runs with the same seed: 8 paths, 12 steps over one year.
        first = simulate_gbm(100, 0.04, 0.2, 1, 12, 8, np.random.default_rng(42))
        second = simulate_gbm(100, 0.04, 0.2, 1, 12, 8, np.random.default_rng(42))

        self.assertEqual(first.shape, (8, 13))  # n_steps + 1 columns, including t = 0
        np.testing.assert_array_equal(first[:, 0], np.full(8, 100.0))  # every path starts at s0
        np.testing.assert_array_equal(first, second)  # same seed -> identical paths
        self.assertTrue(np.all(first > 0))  # the exact scheme can never go negative

    def test_zero_volatility_gives_deterministic_exact_path(self):
        # With sigma = 0 the SDE is an ODE: S_t = s0 e^{mu t}, whatever the random draws.
        paths = simulate_gbm(50, 0.1, 0, 1, 4, 2, np.random.default_rng(1))
        expected = 50 * np.exp(0.1 * np.linspace(0, 1, 5))

        np.testing.assert_allclose(paths, np.tile(expected, (2, 1)))

    def test_zero_volatility_gives_euler_path(self):
        # With sigma = 0 each Euler step just multiplies by (1 + mu dt): compound growth.
        paths = simulate_gbm_euler(50, 0.1, 0, 1, 4, 2, np.random.default_rng(1))
        expected = 50 * (1 + 0.1 / 4) ** np.arange(5)

        np.testing.assert_allclose(paths, np.tile(expected, (2, 1)))

    def test_terminal_sampler_matches_exact_moments(self):
        # Algorithm A: with 200,000 samples the estimated mean and variance of S_T
        # must agree with the closed-form GBM moments.
        s0, mu, sigma, maturity = 100, 0.05, 0.2, 1
        samples = simulate_gbm_terminal(
            s0, mu, sigma, maturity, 200_000, np.random.default_rng(7)
        )
        mean, variance = gbm_moments(s0, mu, sigma, maturity)
        result = monte_carlo_estimate(samples)

        self.assertEqual(samples.shape, (200_000,))  # one value per path, no time axis
        self.assertTrue(np.all(samples > 0))
        # 4 standard errors: a false failure has probability of about 6 in 100,000.
        self.assertLess(abs(result.estimate - mean), 4 * result.std_error)
        self.assertAlmostEqual(samples.var(ddof=1) / variance, 1, delta=0.03)  # within 3%

    def test_log_terminal_value_has_exact_normal_moments(self):
        # log(S_T / s0) ~ N((mu - sigma^2/2) T, sigma^2 T); here mu = 0.05, sigma^2 = 0.09, T = 2.
        paths = simulate_gbm(100, 0.05, 0.3, 2, 50, 50_000, np.random.default_rng(3))
        log_returns = np.log(paths[:, -1] / 100)

        self.assertAlmostEqual(log_returns.mean(), (0.05 - 0.5 * 0.09) * 2, delta=0.01)
        self.assertAlmostEqual(log_returns.var(ddof=1), 0.09 * 2, delta=0.005)

    def test_exact_and_euler_use_same_draws_for_same_seed(self):
        # One step over T = 1: both simulators must consume the same normals Z as
        # a fresh generator with seed 11, which is what makes the strong-error
        # comparison in the notebook valid.
        exact = simulate_gbm(100, 0.05, 0.2, 1, 1, 5, np.random.default_rng(11))
        euler = simulate_gbm_euler(100, 0.05, 0.2, 1, 1, 5, np.random.default_rng(11))
        normals = np.random.default_rng(11).standard_normal((5, 1))[:, 0]

        # Exact: s0 exp((mu - sigma^2/2) + sigma Z), with 0.05 - 0.02 = 0.03.
        np.testing.assert_allclose(exact[:, 1], 100 * np.exp(0.03 + 0.2 * normals))
        # Euler: s0 (1 + mu + sigma Z).
        np.testing.assert_allclose(euler[:, 1], 100 * (1 + 0.05 + 0.2 * normals))

    def test_euler_moments_match_simulation_and_converge(self):
        # Coarse grid (4 steps) and high volatility, so the Euler bias is large and
        # the closed-form Euler moments are clearly different from the GBM ones.
        s0, mu, sigma, maturity, steps = 100, 0.05, 0.4, 1, 4
        mean, variance = euler_gbm_moments(s0, mu, sigma, maturity, steps)
        paths = simulate_gbm_euler(
            s0, mu, sigma, maturity, steps, 400_000, np.random.default_rng(5)
        )
        result = monte_carlo_estimate(paths[:, -1])

        self.assertLess(abs(result.estimate - mean), 4 * result.std_error)
        self.assertAlmostEqual(paths[:, -1].var(ddof=1) / variance, 1, delta=0.03)
        # One step: S_T = s0 (1 + mu T + sigma sqrt(T) Z).
        np.testing.assert_allclose(euler_gbm_moments(s0, mu, sigma, 1, 1), (105.0, 1600.0))
        # With 10,000 steps the Euler moments must converge to the exact GBM moments.
        exact_mean, exact_variance = gbm_moments(s0, mu, sigma, maturity)
        fine_mean, fine_variance = euler_gbm_moments(s0, mu, sigma, maturity, 10_000)
        self.assertAlmostEqual(fine_mean, exact_mean, places=2)
        self.assertAlmostEqual(fine_variance / exact_variance, 1, places=3)

    def test_monte_carlo_estimate_interval(self):
        # Small hand-checkable sample: mean 2.5, CI half-width = 1.96 * s.e.
        result = monte_carlo_estimate([1.0, 2.0, 3.0, 4.0], confidence=0.95)

        self.assertEqual(result.estimate, 2.5)
        self.assertAlmostEqual(result.std_error, np.std([1, 2, 3, 4], ddof=1) / 2)
        self.assertAlmostEqual(result.ci_high - result.estimate, 1.959964 * result.std_error, places=5)
        # A single sample has no sample standard deviation, so it must be rejected.
        with self.assertRaises(ValueError):
            monte_carlo_estimate([1.0])

    def test_invalid_parameters_are_rejected(self):
        # Input validation: a non-positive start price and a zero step count.
        with self.assertRaisesRegex(ValueError, "s0 must be positive"):
            simulate_gbm(0, 0.04, 0.2, 1, 10, 5, np.random.default_rng(1))
        with self.assertRaisesRegex(ValueError, "n_steps must be a positive integer"):
            simulate_gbm(100, 0.04, 0.2, 1, 0, 5, np.random.default_rng(1))


if __name__ == "__main__":
    unittest.main()
