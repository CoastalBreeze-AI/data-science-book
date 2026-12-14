"""Tests for Chapter 3: probability distributions and Monte Carlo helpers.

Run it from the folder that contains tests/ and tinyds/:
    python -m unittest tests.test_ch03

The reference values were computed once with SciPy 1.18 and are written
out here, so the tests need only NumPy.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyds.prob import (  # noqa: E402
                         betainc, binom_cdf, binom_pmf, chi2_cdf, chi2_pdf,
                         chi2_ppf, chi2_sf, ecdf, ecdf_function, expon_cdf,
                         expon_pdf, expon_ppf, gammainc, gammaincc, monte_carlo,
                         monte_carlo_se, norm_cdf, norm_pdf, norm_ppf, norm_sf,
                         poisson_cdf, poisson_pmf, t_cdf, t_pdf, t_ppf, t_sf)

REFERENCE = [
    (norm_pdf, (0.5,), 0.3520653267642995),
    (norm_pdf, (3.0, 1.0, 2.0), 0.12098536225957168),
    (norm_cdf, (1.96,), 0.9750021048517795),
    (norm_cdf, (-7.5,), 3.1908916729108844e-14),
    (norm_cdf, (110.0, 100.0, 15.0), 0.7475074624530771),
    (norm_sf, (6.0,), 9.865876450376946e-10),
    (norm_ppf, (0.975,), 1.959963984540054),
    (norm_ppf, (0.01,), -2.3263478740408408),
    (norm_ppf, (1e-10,), -6.361340902404056),
    (norm_ppf, (0.6,), 0.2533471031357997),
    (t_cdf, (2.0, 5), 0.9490302605850708),
    (t_cdf, (-1.3, 12), 0.10900858554175705),
    (t_cdf, (0.7, 2.5), 0.728297528405226),
    (t_sf, (4.5, 30), 4.759679696056222e-05),
    (t_pdf, (1.0, 3), 0.206748335783172),
    (t_ppf, (0.975, 10), 2.2281388519862744),
    (t_ppf, (0.05, 3), -2.353363434801824),
    (t_ppf, (0.995, 1), 63.656741162871526),
    (t_ppf, (0.9, 200), 1.2857987939948012),
    (chi2_cdf, (3.84, 1), 0.9499564787512949),
    (chi2_cdf, (10.0, 4), 0.9595723180054873),
    (chi2_sf, (40.0, 5), 1.493367900050393e-07),
    (chi2_sf, (2.5, 7.5), 0.9468368469877012),
    (chi2_pdf, (2.0, 3), 0.2075537487102974),
    (chi2_ppf, (0.95, 1), 3.841458820694124),
    (chi2_ppf, (0.95, 10), 18.307038053275146),
    (chi2_ppf, (0.01, 2), 0.020100671707002873),
    (betainc, (2.0, 3.0, 0.4), 0.5247999999999999),
    (betainc, (0.5, 0.5, 0.9), 0.7951672353008665),
    (betainc, (50.0, 70.0, 0.45), 0.7717610017525626),
    (gammainc, (3.0, 2.0), 0.32332358381693654),
    (gammainc, (0.5, 4.0), 0.9953222650189527),
    (gammaincc, (10.0, 30.0), 7.121750862815593e-06),
    (binom_pmf, (3, 10, 0.3), 0.2668279319999998),
    (binom_pmf, (480, 1000, 0.5), 0.011340982371187667),
    (binom_cdf, (3, 10, 0.3), 0.6496107184000002),
    (binom_cdf, (480, 1000, 0.5), 0.10872414660207082),
    (poisson_pmf, (2, 4.5), 0.11247858994970336),
    (poisson_pmf, (30, 12.0), 5.498491064973747e-06),
    (poisson_cdf, (2, 4.5), 0.17357807091003602),
    (poisson_cdf, (20, 12.0), 0.9884022627851925),
    (expon_pdf, (0.5, 2.0), 0.7357588823428847),
    (expon_cdf, (0.5, 2.0), 0.6321205588285577),
    (expon_cdf, (1e-10, 1.0), 9.999999999500001e-11),
]


class TestAgainstReference(unittest.TestCase):
    def test_reference_values(self):
        for func, args, expected in REFERENCE:
            with self.subTest(func=func.__name__, args=args):
                self.assertLess(abs(func(*args) - expected), 1e-9 * abs(expected))


class TestNormal(unittest.TestCase):
    def test_vectorized_and_scalar(self):
        x = np.array([-1.0, 0.0, 1.0])
        self.assertEqual(norm_cdf(x).shape, (3,))
        self.assertEqual(np.ndim(norm_cdf(0.0)), 0)
        np.testing.assert_allclose(norm_cdf(x) + norm_sf(x), 1.0, rtol=1e-14)

    def test_ppf_inverts_cdf(self):
        p = np.linspace(0.001, 0.999, 101)
        np.testing.assert_allclose(norm_cdf(norm_ppf(p)), p, rtol=1e-12)
        np.testing.assert_allclose(norm_ppf(0.975, mu=10, sigma=2),
                                   10 + 2 * 1.959963984540054, rtol=1e-12)

    def test_ppf_edges(self):
        np.testing.assert_array_equal(norm_ppf([0.0, 1.0]), [-np.inf, np.inf])
        self.assertTrue(np.isnan(norm_ppf(1.5)))
        self.assertEqual(norm_ppf(0.5), 0.0)


class TestTAndChiSquare(unittest.TestCase):
    def test_t_symmetry_and_inverse(self):
        x = np.array([-3.0, -0.5, 0.0, 0.5, 3.0])
        np.testing.assert_allclose(t_cdf(x, 7) + t_cdf(-x, 7), 1.0, rtol=1e-13)
        p = np.array([0.01, 0.2, 0.5, 0.8, 0.99])
        np.testing.assert_allclose(t_cdf(t_ppf(p, 4), 4), p, rtol=1e-10)

    def test_t_approaches_normal(self):
        self.assertAlmostEqual(t_cdf(1.5, 1e5), norm_cdf(1.5), places=5)

    def test_chi2(self):
        x = np.array([0.5, 2.0, 9.0])
        np.testing.assert_allclose(chi2_cdf(x, 3) + chi2_sf(x, 3), 1.0, rtol=1e-13)
        np.testing.assert_allclose(chi2_cdf(chi2_ppf([0.1, 0.9], 6), 6), [0.1, 0.9],
                                   rtol=1e-10)
        # With df = 2, the chi-square is exponential with rate 1/2.
        np.testing.assert_allclose(chi2_cdf(x, 2), expon_cdf(x, 0.5), rtol=1e-12)
        self.assertEqual(chi2_cdf(0.0, 4), 0.0)
        self.assertEqual(chi2_ppf(0.0, 4), 0.0)


class TestDiscrete(unittest.TestCase):
    def test_pmfs_sum_to_one(self):
        self.assertAlmostEqual(binom_pmf(np.arange(21), 20, 0.37).sum(), 1.0, places=12)
        self.assertAlmostEqual(poisson_pmf(np.arange(60), 7.5).sum(), 1.0, places=12)

    def test_outside_support(self):
        np.testing.assert_array_equal(binom_pmf([-1, 2.5, 11], 10, 0.3), 0.0)
        self.assertEqual(binom_cdf(-1, 10, 0.3), 0.0)
        self.assertEqual(binom_cdf(10, 10, 0.3), 1.0)
        self.assertEqual(poisson_pmf(-2, 3.0), 0.0)
        self.assertEqual(binom_pmf(0, 5, 0.0), 1.0)

    def test_cdf_matches_cumulative_sum(self):
        k = np.arange(21)
        np.testing.assert_allclose(binom_cdf(k, 20, 0.37),
                                   np.cumsum(binom_pmf(k, 20, 0.37)), rtol=1e-11)
        np.testing.assert_allclose(poisson_cdf(k, 6.0),
                                   np.cumsum(poisson_pmf(k, 6.0)), rtol=1e-11)
        # A cdf is a step function, so a non-integer k counts whole values below it.
        self.assertAlmostEqual(binom_cdf(3.7, 20, 0.37), binom_cdf(3, 20, 0.37))


class TestExponential(unittest.TestCase):
    def test_ppf_and_negative_x(self):
        np.testing.assert_allclose(expon_cdf(expon_ppf([0.1, 0.5, 0.9], 3.0), 3.0),
                                   [0.1, 0.5, 0.9], rtol=1e-13)
        self.assertEqual(expon_pdf(-1.0), 0.0)
        self.assertEqual(expon_cdf(-1.0), 0.0)


class TestEmpiricalAndMonteCarlo(unittest.TestCase):
    def test_ecdf(self):
        x, F = ecdf([3.0, 1.0, np.nan, 2.0, 2.0])
        np.testing.assert_array_equal(x, [1.0, 2.0, 2.0, 3.0])
        np.testing.assert_array_equal(F, [0.25, 0.5, 0.75, 1.0])
        G = ecdf_function([3.0, 1.0, 2.0, 2.0])
        np.testing.assert_array_equal(G([0.5, 1.0, 2.0, 2.5, 9.0]),
                                      [0.0, 0.25, 0.75, 0.75, 1.0])

    def test_monte_carlo_is_reproducible_and_accurate(self):
        def mean_of_ten(rng):
            return rng.normal(5.0, 2.0, 10).mean()
        a = monte_carlo(mean_of_ten, 2000, seed=3)
        b = monte_carlo(mean_of_ten, 2000, seed=3)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape, (2000,))
        # The sample mean of 10 draws has sd 2 / sqrt(10); its mean is 5.
        self.assertLess(abs(a.mean() - 5.0), 4 * monte_carlo_se(a))
        self.assertAlmostEqual(a.std(ddof=1), 2 / np.sqrt(10), delta=0.05)
        self.assertAlmostEqual(monte_carlo_se(a), a.std(ddof=1) / np.sqrt(2000))

    def test_different_seeds_differ(self):
        a = monte_carlo(lambda rng: rng.random(), 50, seed=1)
        b = monte_carlo(lambda rng: rng.random(), 50, seed=2)
        self.assertFalse(np.array_equal(a, b))

    def test_birthday_problem(self):
        # Section 3.5: exact 0.5073 for 23 people; the simulation agrees.
        exact = 1 - np.prod((365 - np.arange(23)) / 365)
        self.assertAlmostEqual(exact, 0.5073, places=4)
        results = monte_carlo(lambda rng: float(len(np.unique(rng.integers(0, 365, 23)))
                                                < 23), 5000, seed=4)
        self.assertLess(abs(results.mean() - exact), 4 * monte_carlo_se(results))

    def test_ecdf_function_matches_ecdf(self):
        values = np.random.default_rng(0).exponential(1.0, 200)
        x, F = ecdf(values)
        np.testing.assert_allclose(ecdf_function(values)(x), F)


class TestMomentsAndApproximations(unittest.TestCase):
    """Facts from Sections 3.2, 3.3, and 3.6, checked against the module."""

    def test_binomial_and_poisson_moments(self):
        k = np.arange(31)
        pmf = binom_pmf(k, 30, 0.2)
        mean = np.sum(k * pmf)
        self.assertAlmostEqual(mean, 6.0, places=10)
        self.assertAlmostEqual(np.sum((k - mean) ** 2 * pmf), 30 * 0.2 * 0.8, places=10)
        k = np.arange(80)
        pmf = poisson_pmf(k, 9.5)
        self.assertAlmostEqual(np.sum(k * pmf), 9.5, places=10)
        self.assertAlmostEqual(np.sum((k - 9.5) ** 2 * pmf), 9.5, places=9)

    def test_normal_rule_of_thumb(self):
        inside = [norm_cdf(k) - norm_cdf(-k) for k in (1, 2, 3)]
        np.testing.assert_allclose(inside, [0.682689, 0.954500, 0.997300], atol=1e-6)

    def test_inverse_transform_sampling(self):
        u = np.random.default_rng(2).random(100_000)
        waits = expon_ppf(u, 8.0)
        se = waits.std() / np.sqrt(len(waits))
        self.assertAlmostEqual(waits.mean(), 1 / 8, delta=4 * se)
        self.assertAlmostEqual(np.median(waits), np.log(2) / 8, delta=0.002)

    def test_normal_approximation_to_binomial(self):
        # Listing 3.11: with the continuity correction, within 0.001 at n = 1000.
        mean, sd = 250, np.sqrt(1000 * 0.25 * 0.75)
        for k in (230, 270):
            self.assertLess(abs(binom_cdf(k, 1000, 0.25) - norm_cdf(k + 0.5, mean, sd)),
                            0.001)
        # Rare events: the Poisson approximation is close, the normal is not.
        self.assertLess(abs(binom_cdf(1, 2000, 0.002) - poisson_cdf(1, 4.0)), 0.001)
        self.assertGreater(abs(binom_cdf(0, 20, 0.05) - norm_cdf(0, 1, np.sqrt(0.95))),
                           0.15)

    def test_t_approaches_normal_quantile(self):
        self.assertAlmostEqual(t_ppf(0.975, 5), 2.5706, places=4)
        self.assertAlmostEqual(t_ppf(0.975, 1e6), norm_ppf(0.975), places=5)
        self.assertGreater(t_ppf(0.975, 5), t_ppf(0.975, 30))

    def test_sum_of_squared_normals_is_chi_square(self):
        z = np.random.default_rng(6).standard_normal((50_000, 4))
        F = ecdf_function((z ** 2).sum(axis=1))
        for x in chi2_ppf([0.1, 0.5, 0.9], 4):
            self.assertAlmostEqual(F(x), chi2_cdf(x, 4), delta=0.01)


class TestConcentration(unittest.TestCase):
    """The Advanced section: every bound holds for the exact binomial tail."""

    def test_bounds_hold(self):
        n, p = 100, 0.3
        for eps in (0.05, 0.10, 0.15, 0.20):
            lo = int(np.floor(n * (p - eps) + 1e-9))
            hi = int(np.ceil(n * (p + eps) - 1e-9))
            exact = binom_cdf(lo, n, p) + 1 - binom_cdf(hi - 1, n, p)
            self.assertLessEqual(exact, p * (1 - p) / (n * eps ** 2))  # Chebyshev
            self.assertLessEqual(exact, 2 * np.exp(-2 * n * eps ** 2))  # Hoeffding

    def test_markov(self):
        x = np.random.default_rng(0).lognormal(1.0, 1.0, 10_000)
        for a in (1.0, 5.0, 20.0):
            self.assertLessEqual(np.mean(x >= a), x.mean() / a)


class TestBayes(unittest.TestCase):
    def test_medical_test_posterior(self):
        # Section 3.4: prevalence 0.001, sensitivity 0.99, false positives 0.05.
        posterior = 0.99 * 0.001 / (0.99 * 0.001 + 0.05 * 0.999)
        self.assertAlmostEqual(posterior, 0.0194, places=4)


class TestCompany(unittest.TestCase):
    """The lab's findings about the company's data (Listing 3.18)."""

    @classmethod
    def setUpClass(cls):
        from tinyds.data import make_company, signup_rate
        cls.daily = make_company()["daily"]
        cls.rate = signup_rate(cls.daily["date"])

    def test_signups_are_poisson_given_the_rate(self):
        y = self.daily["signups"].astype(float)
        self.assertGreater(y.var(ddof=1) / y.mean(), 2.0)  # overdispersed overall
        z = (y - self.rate) / np.sqrt(self.rate)
        self.assertAlmostEqual(z.mean(), 0.0, delta=0.1)
        self.assertAlmostEqual(z.var(), 1.0, delta=0.1)

    def test_per_day_poisson_predicts_quiet_days(self):
        y = self.daily["signups"]
        expected = np.sum(poisson_cdf(2, self.rate))
        self.assertLess(abs(np.sum(y <= 2) - expected), 4 * np.sqrt(expected))
        # A single Poisson with the overall mean predicts far too few.
        self.assertLess(len(y) * poisson_cdf(2, y.mean()), np.sum(y <= 2) / 3)


if __name__ == "__main__":
    unittest.main()
