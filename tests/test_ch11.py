"""Tests for Chapter 11: regression for explanation.

Run it from the folder that contains tests/ and tinyds/:
    python -m unittest tests.test_ch11
"""
import os
import sys
import unittest
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyds.regress import (OLS, Logit, add_constant, design_matrix,  # noqa: E402
                            sigmoid, vif)
from tinyds.table import Table  # noqa: E402


def small():
    return Table(plan=["basic", "standard", "premium", "standard", "basic", "premium"],
                 x=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                 flag=[True, False, True, False, False, True])


class TestDesignMatrix(unittest.TestCase):
    def test_dummies_and_reference(self):
        A, names = design_matrix(small(), ["plan", "x"])
        self.assertEqual(names, ["intercept", "plan=premium", "plan=standard", "x"])
        np.testing.assert_array_equal(A[:, 1], [0, 0, 1, 0, 0, 1])
        np.testing.assert_array_equal(A[:, 0], np.ones(6))
        A, names = design_matrix(small(), ["plan"], reference={"plan": "standard"})
        self.assertEqual(names, ["intercept", "plan=basic", "plan=premium"])

    def test_interactions_and_bool(self):
        A, names = design_matrix(small(), ["plan:x", "flag"], intercept=False)
        self.assertEqual(names, ["plan=premium:x", "plan=standard:x", "flag"])
        np.testing.assert_array_equal(A[:, 0], [0, 0, 3, 0, 0, 6])
        np.testing.assert_array_equal(A[:, 2], [1, 0, 1, 0, 0, 1])

    def test_levels_fix_columns(self):
        t = small().where(small()["plan"] != "premium")
        A, names = design_matrix(t, ["plan"],
                                 levels={"plan": ["basic", "premium", "standard"]})
        self.assertEqual(names, ["intercept", "plan=premium", "plan=standard"])
        np.testing.assert_array_equal(A[:, 1], np.zeros(4))
        with self.assertRaises(ValueError):
            design_matrix(small(), ["plan"], levels={"plan": ["basic", "standard"]})

    def test_missing_values_raise(self):
        t = small().with_column("x", [1.0, np.nan, 3, 4, 5, 6])
        with self.assertRaises(ValueError):
            design_matrix(t, ["x"])


class TestOLS(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.n = 200
        self.x = rng.normal(size=(self.n, 2))
        self.A = add_constant(self.x)
        self.y = 1 + 2 * self.x[:, 0] - self.x[:, 1] + rng.normal(0, 1 + np.abs(
            self.x[:, 0]), self.n)
        self.fit = OLS().fit(self.A, self.y)

    def test_matches_lstsq_and_formulas(self):
        coef = np.linalg.lstsq(self.A, self.y, rcond=None)[0]
        np.testing.assert_allclose(self.fit.coef_, coef, rtol=1e-10)
        e = self.y - self.A @ coef
        s2 = e @ e / (self.n - 3)
        cov = s2 * np.linalg.inv(self.A.T @ self.A)
        np.testing.assert_allclose(self.fit.cov_, cov, rtol=1e-8)
        self.assertAlmostEqual(self.fit.r2_, 1 - e @ e / np.sum((self.y - self.y.mean())
                                                               ** 2), places=10)
        self.assertAlmostEqual(abs(self.fit.resid_.sum()), 0.0, places=8)

    def test_simple_regression_slope(self):
        x, y = self.x[:, 0], self.y
        fit = OLS().fit(add_constant(x), y)
        r = np.corrcoef(x, y)[0, 1]
        self.assertAlmostEqual(fit.coef_[1], r * y.std() / x.std(), places=10)
        self.assertAlmostEqual(fit.r2_, r ** 2, places=10)
        se = fit.sigma_ / np.sqrt(np.sum((x - x.mean()) ** 2))
        self.assertAlmostEqual(fit.se_[1], se, places=10)

    def test_summary_interval_uses_t(self):
        s = self.fit.summary(level=0.9)
        # The t quantile with 197 df at 0.95; SciPy gives 1.6526252192655.
        np.testing.assert_allclose((s["hi"] - s["coef"]) / s["se"], 1.6526252193,
                                   rtol=1e-8)
        np.testing.assert_allclose(s["p"], self.fit.p_)

    def test_robust_covariances(self):
        A, e, h = self.A, self.fit.resid_, self.fit.leverage_
        bread = np.linalg.inv(A.T @ A)
        hc0 = bread @ (A.T * e ** 2) @ A @ bread
        hc3 = bread @ (A.T * (e / (1 - h)) ** 2) @ A @ bread
        np.testing.assert_allclose(self.fit.cov("HC0"), hc0, rtol=1e-8)
        np.testing.assert_allclose(self.fit.cov("HC1"), hc0 * self.n / (self.n - 3),
                                   rtol=1e-8)
        np.testing.assert_allclose(self.fit.cov("HC3"), hc3, rtol=1e-8)
        H = A @ bread @ A.T
        np.testing.assert_allclose(h, np.diag(H), rtol=1e-8)
        self.assertAlmostEqual(h.sum(), 3.0, places=8)

    def test_cooks_distance_by_deletion(self):
        D = self.fit.influence()["cooks"]
        k, s2 = 3, self.fit.sigma_ ** 2
        for i in [0, int(np.argmax(D))]:
            keep = np.arange(self.n) != i
            refit = OLS().fit(self.A[keep], self.y[keep])
            change = self.fit.fitted_ - self.A @ refit.coef_
            self.assertAlmostEqual(D[i], change @ change / (k * s2), places=8)

    def test_collinear_columns_raise(self):
        A = np.column_stack([self.A, self.A[:, 1] + self.A[:, 2]])
        with self.assertRaises(ValueError):
            OLS().fit(A, self.y)

    def test_vif(self):
        rng = np.random.default_rng(2)
        z = rng.normal(size=5000)
        x2 = 0.8 * z + 0.6 * rng.normal(size=5000)  # correlation 0.8 with z
        v = vif(add_constant(np.column_stack([z, x2])), ["c", "z", "x2"])
        self.assertTrue(np.isnan(v["vif"][0]))
        np.testing.assert_allclose(v["vif"][1:], 1 / (1 - 0.64), rtol=0.05)

    def test_coverage_of_classical_intervals(self):
        rng = np.random.default_rng(3)
        x = rng.uniform(0, 1, 30)
        A = add_constant(x)
        hits = 0
        for _ in range(1000):
            s = OLS().fit(A, 2 - x + rng.normal(0, 0.5, 30)).summary()
            hits += s["lo"][1] <= -1 <= s["hi"][1]
        self.assertTrue(0.93 <= hits / 1000 <= 0.97, hits)


class TestLogit(unittest.TestCase):
    def test_two_by_two_table(self):
        # With one 0/1 predictor, the MLE is the log odds ratio of the table.
        a, b, c, d = 30, 70, 45, 55  # exposed: 30 of 100; unexposed: 45 of 100
        x = np.r_[np.zeros(100), np.ones(100)]
        y = np.r_[np.ones(c), np.zeros(d), np.ones(a), np.zeros(b)]
        m = Logit().fit(add_constant(x), y)
        self.assertTrue(m.converged_)
        self.assertAlmostEqual(m.coef_[0], np.log(c / d), places=8)
        self.assertAlmostEqual(m.coef_[1], np.log(a * d / (b * c)), places=8)
        self.assertAlmostEqual(m.se_[1], np.sqrt(1 / a + 1 / b + 1 / c + 1 / d),
                               places=6)
        ame = m.marginal_effects(add_constant(x))["ame"]
        self.assertAlmostEqual(ame[1], 0.30 - 0.45, places=8)
        self.assertAlmostEqual(m.null_loglik_, 75 * np.log(75 / 200)
                               + 125 * np.log(125 / 200), places=8)

    def test_recovers_truth_and_score_is_zero(self):
        rng = np.random.default_rng(4)
        X = add_constant(rng.normal(size=(20000, 2)))
        w = np.array([-1.0, 0.8, -0.5])
        y = (rng.random(20000) < sigmoid(X @ w)).astype(float)
        m = Logit().fit(X, y, ["c", "a", "b"])
        np.testing.assert_allclose(m.coef_, w, atol=4 * m.se_.max())
        np.testing.assert_allclose(X.T @ (y - m.fitted_), 0, atol=1e-6)
        self.assertLess(m.n_iter_, 10)
        p = m.predict_proba(X)
        np.testing.assert_allclose(p.sum(axis=1), 1.0)
        np.testing.assert_allclose(p[:, 1], m.fitted_)
        np.testing.assert_array_equal(m.predict(X), (m.fitted_ >= 0.5).astype(int))
        s = m.summary()
        np.testing.assert_allclose(s["odds_ratio"], np.exp(w), rtol=0.1)
        self.assertEqual(list(s["term"]), ["c", "a", "b"])

    def test_separation_warns(self):
        x = np.arange(10.0)
        y = (x >= 5).astype(float)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            Logit().fit(add_constant(x), y)
        self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in caught))

    def test_rejects_bad_labels(self):
        with self.assertRaises(ValueError):
            Logit().fit(add_constant(np.arange(4.0)), [0, 1, 2, 1])


class TestCompany(unittest.TestCase):
    """Checks estimates against the truth in tinyds.data."""

    @classmethod
    def setUpClass(cls):
        from tinyds.data import make_company
        company = make_company(seed=0)
        subs = company["subscriptions"]
        jan = np.datetime64("2025-01-01")
        keep = subs.where(np.isnat(subs["end_date"]) & (subs["start_date"] < jan))
        usage = company["usage"].where(company["usage"]["month"] >= jan)
        hours = usage.group("customer_id", hours=("hours", "mean"))
        cls.year = keep.join(hours, on="customer_id")

    def test_log_hours_by_plan(self):
        # Plan multiplies typical hours by 0.8 (basic) or 1.25 (premium).
        A, names = design_matrix(self.year, ["plan"], reference={"plan": "standard"})
        m = OLS().fit(A, np.log(self.year["hours"]), names)
        self.assertEqual(self.year.num_rows, 3012)
        for j, truth in [(1, np.log(0.8)), (2, np.log(1.25))]:
            lo, hi = m.summary(kind="HC3")["lo"][j], m.summary(kind="HC3")["hi"][j]
            self.assertTrue(lo <= truth <= hi, (j, lo, hi))


if __name__ == "__main__":
    unittest.main()
