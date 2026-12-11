"""Contract boundaries and numerical comparisons for the barrier study."""

import math
from pathlib import Path
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

from stochastic_models.options import (
    black_scholes_call,
    bridge_survival,
    continuous_up_and_out_call,
    simulate_barrier_payoffs,
    summarize_discounted_payoffs,
    up_and_out_call_payoff,
)

from stochastic_models.utils import amazon_call_case


class BarrierOptionsTest(unittest.TestCase):
    def test_bundled_amazon_calibration(self):
        root = Path(__file__).resolve().parents[1]
        found_root, history, case = amazon_call_case(root / "notebooks")
        self.assertEqual(found_root, root)
        self.assertEqual(len(history), 252)
        self.assertEqual(case.strike, 100)
        self.assertEqual(case.barrier, 285.21)
        self.assertAlmostEqual(case.volatility, 0.2811613845985283, places=12)

    def test_touch_knocks_out_even_if_the_stock_finishes_below_the_barrier(self):
        paths = [[100, 125, 110], [100, 130, 120], [100, 135, 120], [100, 115, 95]]
        np.testing.assert_array_equal(up_and_out_call_payoff(paths, 100, 130), [10, 0, 0, 0])
        self.assertEqual(bridge_survival(paths, 130, 0.2, 0.5)[1], 0)

    def test_one_interval_bridge_at_the_amazon_baseline(self):
        weights = bridge_survival([[280, 282], [280, 285.21]], 285.21, 0.2811613845985283, 1 / 252)
        np.testing.assert_allclose(weights, [0.7356308748363694, 0.0], atol=1e-12)

    def test_analytical_price_matches_independent_terminal_integration(self):
        # Preserve the dataset close at full precision when checking the saved price.
        spot, strike, rate, sigma, maturity, barrier = (
            219.38999938964844, 100, 0.03, 0.2811613845985283, 1, 285.21
        )
        exact = continuous_up_and_out_call(spot, strike, rate, sigma, maturity, barrier)
        self.assertAlmostEqual(exact, 59.89282575687193, places=9)
        a, b = math.log(strike / spot), math.log(barrier / spot)
        variance = sigma**2 * maturity
        mean = (rate - 0.5 * sigma**2) * maturity

        def integrand(x):
            survival = -math.expm1(-2 * b * (b - x) / variance)
            return (spot * math.exp(x) - strike) * survival * norm.pdf(x, loc=mean, scale=math.sqrt(variance))

        numerical, _ = quad(integrand, a, b)
        self.assertAlmostEqual(exact, math.exp(-rate * maturity) * numerical, places=9)

    def test_analytical_boundaries_and_small_volatility(self):
        self.assertEqual(continuous_up_and_out_call(100, 95, 0.03, 0.2, 1, 100), 0)
        self.assertEqual(continuous_up_and_out_call(100, 130, 0.03, 0.2, 1, 130), 0)
        self.assertEqual(continuous_up_and_out_call(100, 95, 0.03, 0.2, 0, 130), 5)
        self.assertAlmostEqual(
            continuous_up_and_out_call(100, 95, 0.03, 1e-5, 1, 130),
            black_scholes_call(100, 95, 0.03, 0, 1), places=9,
        )

    def test_nested_monitoring_and_bridge_benchmark(self):
        inputs = (100, 100, 0.03, 0.25, 1, 130)
        grids = (1, 4, 12, 252)
        result = simulate_barrier_payoffs(
            *inputs, path_count=20_000, observation_steps=grids, rng=np.random.default_rng(82)
        )
        exact = continuous_up_and_out_call(*inputs)
        previous = result.european
        for n in grids:
            self.assertTrue(np.all(result.discrete[n] <= previous))
            self.assertTrue(np.all(result.bridge[n] <= result.discrete[n]))
            estimate = summarize_discounted_payoffs(result.bridge[n])
            self.assertLess(abs(estimate.price - exact), 5 * estimate.standard_error)
            previous = result.discrete[n]

    def test_reject_grid_that_does_not_divide_finest_grid(self):
        with self.assertRaisesRegex(ValueError, "must divide"):
            simulate_barrier_payoffs(
                100, 100, 0.03, 0.25, 1, 130, path_count=10,
                observation_steps=(5, 12), rng=np.random.default_rng(82),
            )
