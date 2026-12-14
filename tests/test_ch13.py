"""Tests for Chapter 13: causal inference from observational data.

Run it from the folder that contains tests/ and tinyds/:
    python -m unittest tests.test_ch13
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyds.causal import (balance_table, bootstrap, diff_in_diff,  # noqa: E402
                           e_value, effective_sample_size, ipw_effect, ipw_weights,
                           match, naive_effect, propensity_scores, regression_effect,
                           stratified_effect)
from tinyds.data import PROPENSITY, make_company, make_retention_study  # noqa: E402
from tinyds.regress import OLS, add_constant  # noqa: E402
from tinyds.table import Table  # noqa: E402

CONFOUNDERS = ["contract", "support_calls", "tenure_months", "electronic"]


def small():
    """Two strata: in "a" the effect is +0.5, in "b" it is 0, and "c" has no
    untreated units."""
    return Table(g=["a", "a", "a", "a", "b", "b", "b", "b", "c", "c"],
                 t=[1, 1, 0, 0, 1, 0, 0, 0, 1, 1],
                 y=[1.0, 1.0, 0.5, 0.5, 2.0, 2.0, 2.0, 2.0, 0.0, 1.0])


def retention(n=6000, seed=0):
    study, truth = make_retention_study(n=n, seed=seed)
    electronic = (study["payment_method"] == "electronic").astype(float)
    return study.with_column("electronic", electronic), truth


class TestStratification(unittest.TestCase):
    def test_naive(self):
        t = small()
        expected = np.mean([1, 1, 2, 1, 0, 1]) - np.mean([0.5, 0.5, 2, 2, 2])
        self.assertAlmostEqual(naive_effect(t["y"], t["t"]), expected)
        with self.assertRaises(ValueError):
            naive_effect([1.0, 2.0], [0, 2])

    def test_strata_and_weights(self):
        ate, table = stratified_effect(small(), "t", "y", ["g"])
        self.assertEqual(list(table["g"]), ["a", "b", "c"])
        np.testing.assert_allclose(table["effect"][:2], [0.5, 0.0])
        self.assertTrue(np.isnan(table["effect"][2]))  # no overlap in "c"
        self.assertAlmostEqual(ate, (4 * 0.5 + 4 * 0.0) / 8)
        att, _ = stratified_effect(small(), "t", "y", ["g"], estimand="att")
        self.assertAlmostEqual(att, (2 * 0.5 + 1 * 0.0) / 3)

    def test_single_stratum_is_naive(self):
        t = small().with_column("one", np.zeros(10))
        estimate, table = stratified_effect(t, "t", "y", ["one"])
        self.assertEqual(table.num_rows, 1)
        self.assertAlmostEqual(estimate, naive_effect(t["y"], t["t"]))

    def test_regression_effect_linear(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=200)
        t = (rng.random(200) < 0.5).astype(float)
        table = Table(x=x, t=t, y=2 + 3 * t + x)  # no noise: the effect is 3
        estimate, model = regression_effect(table, "t", "y", ["x"])
        self.assertAlmostEqual(estimate, 3.0)
        self.assertIsInstance(model, OLS)
        # An interaction makes the effect depend on x: 3 + 2x on average.
        table = table.with_column("y", 2 + 3 * t + x + 2 * t * x)
        att, _ = regression_effect(table, "t", "y", ["x", "t:x"], estimand="att")
        self.assertAlmostEqual(att, 3 + 2 * x[t == 1].mean())


class TestRetentionStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study, cls.truth = retention()
        cls.e, cls.model = propensity_scores(cls.study, "offer", CONFOUNDERS)

    def test_naive_has_the_wrong_sign(self):
        naive = naive_effect(self.study["churned_90d"], self.study["offer"])
        self.assertAlmostEqual(naive, 0.0699, places=3)
        self.assertLess(self.truth["ate"], 0)

    def test_propensity_model(self):
        coef = dict(zip(self.model.names_, self.model.coef_))
        # The model uses month-to-month as the reference level.
        self.assertAlmostEqual(coef["intercept"],
                               PROPENSITY["intercept"] + PROPENSITY["month_to_month"],
                               delta=0.25)
        self.assertAlmostEqual(coef["support_calls"], PROPENSITY["support_calls"],
                               delta=0.1)
        self.assertAlmostEqual(coef["tenure_months"], PROPENSITY["tenure"], delta=0.01)
        self.assertEqual(self.e.shape, (6000,))
        self.assertTrue(np.all((self.e > 0) & (self.e < 1)))

    def test_adjusted_estimates_recover_truth(self):
        y, t = self.study["churned_90d"], self.study["offer"]
        ate, att = self.truth["ate"], self.truth["att"]
        self.assertAlmostEqual(ipw_effect(y, t, self.e), ate, delta=0.02)
        self.assertAlmostEqual(ipw_effect(y, t, self.e, "att"), att, delta=0.02)
        reg, _ = regression_effect(self.study, "offer", "churned_90d", CONFOUNDERS)
        self.assertAlmostEqual(reg, ate, delta=0.01)
        tr, co = match(t, self.e)
        self.assertEqual(len(tr), int(t.sum()))
        self.assertAlmostEqual(np.mean(y[tr] - y[co]), att, delta=0.03)

    def test_balance_improves(self):
        columns = ["contract", "support_calls", "tenure_months", "payment_method"]
        before = balance_table(self.study, "offer", columns)
        after = balance_table(self.study, "offer", columns,
                              weights=ipw_weights(self.study["offer"], self.e))
        self.assertEqual(before["column"][0], "contract=month-to-month")
        self.assertGreater(np.abs(before["smd"]).max(), 1.0)
        confounder_rows = [0, 1, 2, 3, 4, 7]  # contracts, calls, tenure, electronic
        self.assertLess(np.abs(after["smd"][confounder_rows]).max(), 0.1)


class TestWeights(unittest.TestCase):
    def test_weight_formulas(self):
        t = np.array([1, 0, 1, 0])
        e = np.array([0.5, 0.5, 0.25, 0.75])
        np.testing.assert_allclose(ipw_weights(t, e), [2, 2, 4, 4])
        np.testing.assert_allclose(ipw_weights(t, e, "att"), [1, 1, 1, 3])
        np.testing.assert_allclose(ipw_weights(t, e, stabilized=True), [1, 1, 2, 2])
        with self.assertRaises(ValueError):
            ipw_weights(t, [0.0, 0.5, 0.5, 0.5])

    def test_horvitz_thompson_and_hajek(self):
        y = np.array([1.0, 0.0, 1.0, 1.0])
        t = np.array([1, 0, 1, 0])
        e = np.array([0.5, 0.5, 0.25, 0.75])
        ht = (1 / 0.5 + 1 / 0.25) / 4 - (0 + 1 / 0.25) / 4
        self.assertAlmostEqual(ipw_effect(y, t, e, normalized=False), ht)
        hajek = (2 + 4) / 6 - (0 + 4) / 6
        self.assertAlmostEqual(ipw_effect(y, t, e), hajek)
        self.assertAlmostEqual(ipw_effect(y, t, e, trim=0.3),
                               ipw_effect(y[:2], t[:2], e[:2]))

    def test_effective_sample_size(self):
        self.assertAlmostEqual(effective_sample_size(np.ones(10)), 10)
        self.assertAlmostEqual(effective_sample_size([1, 1, 1, 1, 0]), 4)
        self.assertLess(effective_sample_size([1, 1, 1, 10]), 4)


class TestMatching(unittest.TestCase):
    def test_nearest_on_the_logit(self):
        t = np.array([1, 1, 0, 0, 0])
        e = np.array([0.5, 0.9, 0.45, 0.6, 0.1])
        tr, co = match(t, e)
        np.testing.assert_array_equal(tr, [0, 1])
        np.testing.assert_array_equal(co, [2, 3])  # 0.9 is nearest 0.6
        tr, co = match(t, e, caliper=0.2)
        np.testing.assert_array_equal(tr, [0])
        np.testing.assert_array_equal(co, [2])


class TestDiffInDiff(unittest.TestCase):
    def test_two_by_two(self):
        table = Table(y=[1.0, 2.0, 3.0, 7.0, 1.0, 2.0, 3.0, 7.0],
                      g=[0, 0, 1, 1, 0, 0, 1, 1], p=[0, 1, 0, 1, 0, 1, 0, 1])
        estimate, means = diff_in_diff(table, "y", "g", "p")
        self.assertAlmostEqual(estimate, (7 - 3) - (2 - 1))
        np.testing.assert_allclose(means["change"], [1, 4])
        A = add_constant(np.column_stack([table["g"], table["p"],
                                          table["g"] * table["p"]]))
        self.assertAlmostEqual(OLS().fit(A, table["y"]).coef_[3], estimate)

    def test_price_change(self):
        company, truth = make_company(seed=0, return_truth=True)
        customers = company["customers"].join(
            company["subscriptions"].select("customer_id", "end_date"),
            on="customer_id")
        signup = customers["signup_date"].astype("datetime64[M]")
        end = customers["end_date"].astype("datetime64[M]")
        pieces = []
        for month in np.arange(np.datetime64("2025-01"), np.datetime64("2026-01")):
            rows = np.flatnonzero((signup < month) & (np.isnat(end) | (end >= month)))
            pieces.append(np.column_stack([
                customers["region"][rows] == "west",
                np.full(len(rows), month >= np.datetime64("2025-07")),
                end[rows] == month]).astype(float))
        data = np.vstack(pieces)
        panel = Table(west=data[:, 0], post=data[:, 1], cancel=data[:, 2])
        estimate, _ = diff_in_diff(panel, "cancel", "west", "post")
        self.assertAlmostEqual(estimate, 0.0214, places=3)
        self.assertAlmostEqual(estimate, truth["price_change_att"], delta=0.015)


class TestBootstrapAndEValue(unittest.TestCase):
    def test_bootstrap_mean(self):
        rng = np.random.default_rng(0)
        table = Table(x=rng.normal(size=400))
        se, lo, hi = bootstrap(lambda s: s["x"].mean(), table, n_boot=400, seed=1)
        self.assertAlmostEqual(se, table["x"].std(ddof=1) / 20, delta=0.01)
        self.assertLess(lo, table["x"].mean())
        self.assertGreater(hi, table["x"].mean())
        again = bootstrap(lambda s: s["x"].mean(), table, n_boot=400, seed=1)
        self.assertEqual((se, lo, hi), again)

    def test_cluster_bootstrap_keeps_clusters_whole(self):
        table = Table(c=np.repeat(np.arange(50), 3), x=np.repeat(np.arange(50.0), 3))

        def whole(s):
            # Every resampled cluster appears in blocks of three equal values.
            blocks = s["x"].reshape(-1, 3)
            return float(np.all(np.ptp(blocks, axis=1) == 0))

        se, lo, hi = bootstrap(whole, table, n_boot=50, cluster="c")
        self.assertEqual((lo, hi), (1.0, 1.0))

    def test_e_value(self):
        self.assertAlmostEqual(e_value(2.0), 2 + np.sqrt(2))
        self.assertAlmostEqual(e_value(0.5), 2 + np.sqrt(2))
        point, limit = e_value(0.5, 0.8)
        self.assertAlmostEqual(limit, 1.25 + np.sqrt(1.25 * 0.25))
        self.assertEqual(e_value(0.9, 1.1)[1], 1.0)


if __name__ == "__main__":
    unittest.main()
