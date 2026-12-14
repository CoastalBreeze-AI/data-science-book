"""Tests for Chapter 9: estimation and uncertainty (tinyds.infer).

Run it from the folder that contains tests/ and tinyds/:
    python -m unittest tests.test_ch09
"""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyds.data import make_company  # noqa: E402
from tinyds.infer import (Coverage, Interval, bootstrap,  # noqa: E402
                          bootstrap_replicates, coverage, mean_diff_interval,
                          proportion_interval, proportion_se, standard_error,
                          t_critical, t_interval, z_critical)
from tinyds.prob import binom_pmf  # noqa: E402


class TestInterval(unittest.TestCase):
    def test_fields_width_and_covers(self):
        iv = Interval(5.0, 4.0, 7.0)
        self.assertEqual(iv.level, 0.95)
        self.assertEqual(iv.width, 3.0)
        self.assertTrue(iv.covers(4.0) and iv.covers(7.0))
        self.assertFalse(iv.covers(7.5))
        self.assertEqual(str(iv), "5 [4, 7]")
        estimate, low, high, level = iv  # unpacks like a tuple
        self.assertEqual((low, high), (4.0, 7.0))

    def test_array_interval(self):
        iv = proportion_interval(np.array([1, 5]), np.array([10, 10]))
        np.testing.assert_array_equal(iv.covers(np.array([0.1, 0.9])), [True, False])
        self.assertTrue(str(iv).startswith("Interval("))


class TestStandardErrors(unittest.TestCase):
    def test_standard_error(self):
        x = np.arange(1.0, 11.0)
        self.assertAlmostEqual(standard_error(x), np.std(x, ddof=1) / math.sqrt(10))
        self.assertAlmostEqual(standard_error(np.append(x, np.nan)), standard_error(x))
        with self.assertRaises(ValueError):
            standard_error([1.0])

    def test_proportion_se(self):
        self.assertAlmostEqual(proportion_se(25, 100), math.sqrt(0.25 * 0.75 / 100))
        np.testing.assert_allclose(proportion_se([0, 50], [100, 100]), [0.0, 0.05])

    def test_critical_values(self):
        self.assertAlmostEqual(z_critical(0.95), 1.959963985, places=8)
        self.assertAlmostEqual(t_critical(0.95, 9), 2.262157163, places=8)
        self.assertAlmostEqual(t_critical(0.99, 4), 4.604094871, places=7)


class TestMeanIntervals(unittest.TestCase):
    def test_t_interval_known_answer(self):
        iv = t_interval(np.arange(1.0, 11.0))
        self.assertAlmostEqual(iv.estimate, 5.5)
        self.assertAlmostEqual(iv.low, 3.334149, places=5)
        self.assertAlmostEqual(iv.high, 7.665851, places=5)
        wider = t_interval(np.arange(1.0, 11.0), level=0.99)
        self.assertGreater(wider.width, iv.width)

    def test_welch_interval(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0])
        iv = mean_diff_interval(x, y)
        vx, vy = 2.5 / 5, 14.0 / 6
        df = (vx + vy) ** 2 / (vx ** 2 / 4 + vy ** 2 / 5)
        half = t_critical(0.95, round(df, 6)) * math.sqrt(vx + vy)
        self.assertAlmostEqual(iv.estimate, -4.0)
        self.assertAlmostEqual(iv.high - iv.estimate, half)
        self.assertAlmostEqual(df, 6.97226, places=4)


class TestProportionIntervals(unittest.TestCase):
    def test_known_values(self):
        wald = proportion_interval(5, 10, method="wald")
        self.assertAlmostEqual(wald.low, 0.5 - 1.959964 * math.sqrt(0.025), places=5)
        wilson = proportion_interval(0, 10)
        self.assertEqual(wilson.low, 0.0)
        self.assertAlmostEqual(wilson.high, 0.27753, places=4)
        ac = proportion_interval(0, 10, method="agresti-coull")
        self.assertAlmostEqual(ac.high, 0.32089, places=4)
        self.assertEqual(proportion_interval(10, 10).high, 1.0)
        with self.assertRaises(ValueError):
            proportion_interval(1, 10, method="exact")

    def test_wald_collapses_at_zero(self):
        self.assertEqual(proportion_interval(0, 30, method="wald").width, 0.0)
        self.assertGreater(proportion_interval(0, 30).width, 0.1)

    def test_exact_coverage(self):
        n, k = 50, np.arange(51)
        grid = np.linspace(0.1, 0.9, 81)
        cov = {}
        for method in ("wald", "wilson", "agresti-coull"):
            iv = proportion_interval(k, n, method=method)
            hit = (iv.low <= grid[:, None]) & (grid[:, None] <= iv.high)
            cov[method] = (binom_pmf(k, n, grid[:, None]) * hit).sum(axis=1)
        self.assertGreater(cov["wilson"].min(), 0.92)
        self.assertGreater(cov["agresti-coull"].min(), 0.93)
        self.assertLess(cov["wald"].min(), 0.90)
        self.assertAlmostEqual(cov["wilson"].mean(), 0.95, delta=0.01)


class TestBootstrap(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(0).normal(10, 2, 200)

    def test_replicates_reproducible(self):
        a = bootstrap_replicates(self.x, np.mean, 500, seed=3)
        b = bootstrap_replicates(self.x, np.mean, 500, seed=3)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape, (500,))
        self.assertAlmostEqual(a.std(), standard_error(self.x), delta=0.02)

    def test_percentile_and_bca_match_t_for_a_mean(self):
        t = t_interval(self.x)
        for method in ("percentile", "bca"):
            iv = bootstrap(self.x, np.mean, 4000, method=method)
            self.assertAlmostEqual(iv.estimate, t.estimate)
            self.assertAlmostEqual(iv.low, t.low, delta=0.05)
            self.assertAlmostEqual(iv.high, t.high, delta=0.05)

    def test_bca_moves_right_for_skewed_data(self):
        y = np.random.default_rng(1).exponential(1.0, 60)
        pct = bootstrap(y, np.mean, 4000)
        bca = bootstrap(y, np.mean, 4000, method="bca")
        self.assertGreater(bca.high, pct.high)
        self.assertGreater(bca.high - bca.estimate, bca.estimate - bca.low)

    def test_two_groups_and_rows(self):
        a, b = self.x[:100], self.x[100:] + 1
        iv = bootstrap((a, b), lambda u, v: v.mean() - u.mean(), 2000)
        self.assertAlmostEqual(iv.estimate, b.mean() - a.mean())
        self.assertTrue(iv.low < iv.estimate < iv.high)
        with self.assertRaises(ValueError):
            bootstrap((a, b), lambda u, v: v.mean() - u.mean(), method="bca")
        pairs = np.column_stack([self.x, 2 * self.x])  # rows stay together
        reps = bootstrap_replicates(pairs, lambda r: r[:, 1].sum() / r[:, 0].sum(), 50)
        np.testing.assert_allclose(reps, 2.0)
        with self.assertRaises(ValueError):
            bootstrap(self.x, np.mean, method="basic")

    def test_bootstrap_of_the_maximum(self):
        serials = np.random.default_rng(2).choice(300, 20, replace=False) + 1
        reps = bootstrap_replicates(serials, np.max, 20_000, seed=0)
        share = np.mean(reps == serials.max())
        self.assertAlmostEqual(share, 1 - (1 - 1 / 20) ** 20, delta=0.01)
        self.assertLessEqual(reps.max(), serials.max())


class TestCoverage(unittest.TestCase):
    def test_t_interval_on_normal_data(self):
        c = coverage(lambda rng: rng.normal(0, 1, 15), t_interval, 0.0, 2000, seed=1)
        self.assertIsInstance(c, Coverage)
        self.assertEqual(c.low.shape, (2000,))
        self.assertAlmostEqual(c.rate, 0.95, delta=3 * c.se + 0.002)

    def test_detects_undercoverage(self):
        # Wald intervals for a rare event cover far less than 95 percent.
        c = coverage(lambda rng: rng.random(30) < 0.03,
                     lambda s: proportion_interval(s.sum(), s.size, method="wald"),
                     0.03, 2000, seed=2)
        self.assertLess(c.rate, 0.75)


class TestOnTheCompany(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        company = make_company()
        cls.charge = company["subscriptions"]["monthly_charge"]
        subs = company["subscriptions"]
        cutoff, horizon = np.datetime64("2024-12-31"), np.datetime64("2025-07-01")
        start, end = subs["start_date"], subs["end_date"]
        at_risk = subs.where((start <= cutoff) & (np.isnat(end) | (end > cutoff)))
        cls.churned = (at_risk["end_date"] < horizon).astype(float)

    def test_population_values(self):
        self.assertAlmostEqual(self.charge.mean(), 59.28, delta=0.01)
        self.assertEqual(self.churned.size, 4926)
        self.assertAlmostEqual(self.churned.mean(), 0.2436, delta=0.0005)

    def test_t_interval_covers_mean_charge(self):
        c = coverage(lambda rng: rng.choice(self.charge, 40, replace=False),
                     t_interval, self.charge.mean(), 2000, seed=3)
        self.assertAlmostEqual(c.rate, 0.95, delta=0.015)

    def test_wilson_covers_churn_rate(self):
        p = self.churned.mean()
        c = coverage(lambda rng: rng.choice(self.churned, 100, replace=False),
                     lambda s: proportion_interval(s.sum(), s.size), p, 2000, seed=4)
        self.assertAlmostEqual(c.rate, 0.95, delta=0.015)


if __name__ == "__main__":
    unittest.main()
