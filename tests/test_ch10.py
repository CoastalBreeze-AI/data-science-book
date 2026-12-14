"""Tests for Chapter 10: hypothesis testing and multiple comparisons
(tinyds.hypothesis).

Run it from the folder that contains tests/ and tinyds/:
    python -m unittest tests.test_ch10

Reference values marked "SciPy" were computed once with SciPy 1.18
(scipy.stats.ttest_ind, ttest_1samp, ttest_rel, chi2_contingency, chisquare,
false_discovery_control, permutation_test); SciPy is not needed to run them.
"""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyds.hypothesis import (Power, TestResult, adjust_pvalues,  # noqa: E402
                               chi2_goodness_of_fit, chi2_independence,
                               cohens_d, expected_counts, mean_difference,
                               paired_t_test, permutation_distribution,
                               permutation_test, power_by_simulation,
                               proportion_test, risk_ratio, t_test,
                               welch_t_test)
from tinyds.infer import mean_diff_interval  # noqa: E402

X = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
Y = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0])


class TestTTests(unittest.TestCase):
    def test_welch_matches_scipy(self):
        r = welch_t_test(X, Y)
        self.assertIsInstance(r, TestResult)
        self.assertAlmostEqual(r.statistic, -2.3763541031440183, places=10)
        self.assertAlmostEqual(r.df, 6.972255729794934, places=10)
        self.assertAlmostEqual(r.pvalue, 0.04928433820673053, places=8)
        self.assertAlmostEqual(r.estimate, -4.0)
        greater = welch_t_test(X, Y, alternative="greater")
        self.assertAlmostEqual(greater.pvalue, 0.9753578308966347, places=8)
        less = welch_t_test(X, Y, alternative="less")
        self.assertAlmostEqual(less.pvalue + greater.pvalue, 1.0, places=10)

    def test_welch_interval_duality(self):
        # The test rejects at 5 percent exactly when the interval excludes 0.
        rng = np.random.default_rng(1)
        for _ in range(50):
            a, b = rng.normal(0, 1, 15), rng.normal(0.6, 2, 25)
            r = welch_t_test(a, b)
            iv = mean_diff_interval(a, b)
            self.assertEqual(r.pvalue < 0.05, not iv.covers(0.0))
            self.assertEqual(r.interval, iv)

    def test_one_sample_and_paired(self):
        r = t_test(X, mu=2.0)
        self.assertAlmostEqual(r.statistic, 1.414213562373095, places=10)
        self.assertAlmostEqual(r.pvalue, 0.2301996410804989, places=8)
        self.assertEqual(r.df, 4.0)
        p = paired_t_test(X, Y[:5])
        self.assertAlmostEqual(p.statistic, -4.242640687119285, places=10)
        self.assertAlmostEqual(p.pvalue, 0.01323559956368269, places=8)
        self.assertEqual(p.method, "paired t")
        # A pair with a missing value is dropped from both sides.
        q = paired_t_test(np.append(X, np.nan), np.append(Y[:5], 3.0))
        self.assertAlmostEqual(q.pvalue, p.pvalue)

    def test_bad_alternative(self):
        with self.assertRaises(ValueError):
            welch_t_test(X, Y, alternative="bigger")

    def test_str(self):
        self.assertIn("Welch t: statistic -2.376, df 6.972, p = 0.0493", str(welch_t_test(X, Y)))


class TestPermutation(unittest.TestCase):
    def test_close_to_exact(self):
        # SciPy's exact two-sided p-value over all 462 splits is 0.06926.
        r = permutation_test(X, Y, n_perm=20000, seed=1)
        self.assertAlmostEqual(r.pvalue, 0.06926406926406926, delta=0.008)
        self.assertEqual(r.statistic, -4.0)

    def test_p_never_zero_and_valid(self):
        big, small = np.arange(20.0) + 100, np.arange(20.0)
        r = permutation_test(big, small, n_perm=999, alternative="greater")
        self.assertAlmostEqual(r.pvalue, 1 / 1000)  # only the data itself counts
        # Under H0, P(p <= alpha) <= alpha.
        rng = np.random.default_rng(2)
        ps = [permutation_test(rng.normal(size=10), rng.normal(size=12), n_perm=199,
                               seed=i).pvalue for i in range(300)]
        self.assertLess(np.mean(np.array(ps) <= 0.05), 0.05 + 3 * math.sqrt(0.05 * 0.95 / 300))

    def test_reproducible_and_custom_statistic(self):
        a = permutation_distribution(X, Y, n_perm=100, seed=5)
        b = permutation_distribution(X, Y, n_perm=100, seed=5)
        np.testing.assert_array_equal(a, b)
        r = permutation_test(X, Y, statistic=lambda u, v: np.median(u) - np.median(v),
                             n_perm=500)
        self.assertEqual(r.statistic, -4.0)
        self.assertEqual(mean_difference(X, Y), -4.0)

    def test_paired(self):
        rng = np.random.default_rng(3)
        base = rng.normal(50, 20, 30)
        after = base + rng.normal(3, 2, 30)
        r = permutation_test(after, base, paired=True, n_perm=1999)
        self.assertAlmostEqual(r.pvalue, 2 / 2000)  # every flip is less extreme
        self.assertEqual(r.method, "paired permutation")
        with self.assertRaises(ValueError):
            permutation_distribution(X, Y, paired=True)


class TestCounts(unittest.TestCase):
    def test_chi2_independence_matches_scipy(self):
        r = chi2_independence([[10, 20], [30, 25]])
        self.assertAlmostEqual(r.statistic, 3.505892255892255, places=10)
        self.assertAlmostEqual(r.pvalue, 0.06115089757606777, places=8)
        self.assertEqual(r.df, 1.0)
        self.assertAlmostEqual(r.estimate, math.sqrt(3.505892255892255 / 85))
        r3 = chi2_independence([[12, 5, 9], [7, 14, 10], [3, 8, 15]])
        self.assertAlmostEqual(r3.statistic, 11.728797363996605, places=9)
        self.assertAlmostEqual(r3.pvalue, 0.019486171117475432, places=8)
        self.assertEqual(r3.df, 4.0)

    def test_expected_counts_and_errors(self):
        e = expected_counts([[10, 20], [30, 40]])
        np.testing.assert_allclose(e, [[12, 18], [28, 42]])
        with self.assertRaises(ValueError):
            chi2_independence([1, 2, 3])
        with self.assertRaises(ValueError):
            chi2_independence([[0, 0], [3, 4]])

    def test_goodness_of_fit(self):
        r = chi2_goodness_of_fit([18, 22, 30, 30], [1, 1, 1, 1])
        self.assertAlmostEqual(r.statistic, 4.32)
        self.assertAlmostEqual(r.pvalue, 0.22891886433610517, places=8)
        self.assertEqual(chi2_goodness_of_fit([18, 22, 30, 30], [1, 1, 1, 1], ddof=1).df, 2)

    def test_proportions_equal_chi_square(self):
        z = proportion_test(10, 30, 30, 55)
        chi = chi2_independence([[10, 20], [30, 25]])
        self.assertAlmostEqual(z.statistic ** 2, chi.statistic)
        self.assertAlmostEqual(z.pvalue, chi.pvalue, places=10)
        self.assertAlmostEqual(z.estimate, 10 / 30 - 30 / 55)
        self.assertTrue(z.interval.low < z.estimate < z.interval.high)

    def test_effect_sizes(self):
        rr = risk_ratio(30, 100, 20, 100)
        self.assertAlmostEqual(rr.estimate, 1.5)
        se = math.sqrt(1 / 30 - 1 / 100 + 1 / 20 - 1 / 100)
        self.assertAlmostEqual(rr.high, 1.5 * math.exp(1.959963985 * se), places=6)
        self.assertAlmostEqual(cohens_d(X, Y), -4.0 / math.sqrt((4 * 2.5 + 5 * 14) / 9))


class TestPower(unittest.TestCase):
    def test_type_one_error_and_power(self):
        def null(rng):
            return rng.normal(0, 1, 20), rng.normal(0, 3, 10)
        size = power_by_simulation(null, welch_t_test, n_sims=2000, seed=4)
        self.assertIsInstance(size, Power)
        self.assertAlmostEqual(size.power, 0.05, delta=3 * size.se + 0.005)
        self.assertEqual(size.pvalues.shape, (2000,))

        # Normal approximation to the power of a two-sided test for d = 0.8,
        # n = 25 per group: Phi(d sqrt(n/2) - 1.96) is about 0.81 (t: 0.79).
        def alt(rng):
            return rng.normal(0.8, 1, 25), rng.normal(0, 1, 25)
        power = power_by_simulation(alt, welch_t_test, n_sims=2000, seed=5)
        self.assertAlmostEqual(power.power, 0.79, delta=0.04)


class TestAdjust(unittest.TestCase):
    P = [0.01, 0.04, 0.03, 0.005, 0.2, 0.0001]

    def test_bonferroni_and_holm(self):
        np.testing.assert_allclose(adjust_pvalues(self.P, "bonferroni"),
                                   [0.06, 0.24, 0.18, 0.03, 1.0, 0.0006])
        np.testing.assert_allclose(adjust_pvalues(self.P, "holm"),
                                   [0.04, 0.09, 0.09, 0.025, 0.2, 0.0006])

    def test_bh_and_by_match_scipy(self):
        np.testing.assert_allclose(adjust_pvalues(self.P, "bh"),
                                   [0.02, 0.048, 0.045, 0.015, 0.2, 0.0006])
        np.testing.assert_allclose(adjust_pvalues(self.P, "by"),
                                   [0.049, 0.1176, 0.11025, 0.03675, 0.49, 0.00147])
        with self.assertRaises(ValueError):
            adjust_pvalues(self.P, "sidak")

    def test_ordering(self):
        p = np.random.default_rng(6).random(50)
        for method in ("bonferroni", "holm", "bh", "by"):
            adj = adjust_pvalues(p, method)
            self.assertTrue(np.all(adj >= p - 1e-15))
            self.assertTrue(np.all(adj <= 1.0))
            order = np.argsort(p)
            self.assertTrue(np.all(np.diff(adj[order]) >= -1e-15))
        # Holm rejects everything Bonferroni does, and BH everything Holm does.
        b, h, bh = (adjust_pvalues(p * 0.02, m) <= 0.05 for m in ("bonferroni", "holm", "bh"))
        self.assertTrue(np.all(h >= b) and np.all(bh >= h))

    def test_fdr_control_by_simulation(self):
        # 80 true nulls and 20 real effects, independent: BH at q = 0.1 keeps
        # the average false discovery proportion at or below 0.1 * 80/100.
        from tinyds.prob import norm_sf
        rng = np.random.default_rng(7)
        real = np.arange(100) < 20
        fdp = []
        for _ in range(500):
            z = rng.normal(size=100) + 3.0 * real
            reject = adjust_pvalues(norm_sf(z), "bh") <= 0.1
            fdp.append(np.sum(reject & ~real) / max(1, reject.sum()))
        self.assertLess(np.mean(fdp), 0.08 + 0.015)
        self.assertGreater(np.mean(fdp), 0.08 - 0.03)


class TestCompany(unittest.TestCase):
    """Known answers about the company's data (seed 0)."""

    @classmethod
    def setUpClass(cls):
        from tinyds.data import make_company
        company = make_company()
        subs = company["subscriptions"].join(
            company["customers"].select("customer_id", "region"), on="customer_id")
        cutoff, horizon = np.datetime64("2024-12-31"), np.datetime64("2025-07-01")
        start, end = subs["start_date"], subs["end_date"]
        at_risk = subs.where((start <= cutoff) & (np.isnat(end) | (end > cutoff)))
        cls.at_risk = at_risk.with_column("churned", (at_risk["end_date"] < horizon) * 1.0)

    def _counts(self, column):
        g = self.at_risk.group(column, n=("churned", "size"), k=("churned", "sum"))
        return np.column_stack([g["k"], g["n"] - g["k"]])

    def test_region_is_not_detected(self):
        # Region has no effect on churn before July 2025 except a tiny one via
        # southern tickets, so the test shouldn't reject.
        r = chi2_independence(self._counts("region"))
        self.assertEqual(self.at_risk.num_rows, 4926)
        self.assertGreater(r.pvalue, 0.05)

    def test_payment_method_is_detected(self):
        # Electronic payment adds 0.5 to the monthly log-odds of cancelling.
        r = chi2_independence(self._counts("payment_method"))
        self.assertLess(r.pvalue, 1e-5)
        self.assertEqual(r.df, 3.0)


if __name__ == "__main__":
    unittest.main()
