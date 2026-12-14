"""Tests for Chapter 7: exploratory data analysis.

Run it from the folder that contains tests/ and tinyds/:
    python -m unittest tests.test_ch07
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyds import data  # noqa: E402
from tinyds.explore import (  # noqa: E402
    bin_edges, correlation, correlation_matrix, crosstab, describe, ecdf_table,
    iqr, kde, lscv_bandwidth, lscv_score, mad, profile, quantile, rank,
    robust_z, silverman_bandwidth, skewness, standardized_difference,
    stratified_rates, text_boxplot, text_histogram)
from tinyds.table import Table  # noqa: E402


def berkeley():
    """The six largest Berkeley departments in 1973 (Bickel et al. 1975)."""
    applied = {"men": [825, 560, 325, 417, 191, 373],
               "women": [108, 25, 593, 375, 393, 341]}
    admitted = {"men": [512, 353, 120, 138, 53, 22],
                "women": [89, 17, 202, 131, 94, 24]}
    rows = []
    for sex in ["men", "women"]:
        for d, n, k in zip("ABCDEF", applied[sex], admitted[sex]):
            rows += [(d, sex, 1.0)] * k + [(d, sex, 0.0)] * (n - k)
    return Table.from_rows(rows, columns=["dept", "sex", "admitted"])


class TestQuantilesAndRobust(unittest.TestCase):
    def test_quantile_matches_numpy(self):
        rng = np.random.default_rng(0)
        for n in [1, 2, 5, 100, 1001]:
            x = rng.normal(size=n)
            qs = [0, 0.1, 0.25, 0.5, 0.77, 1]
            np.testing.assert_allclose(quantile(x, qs), np.quantile(x, qs))
        self.assertEqual(quantile([3.0, np.nan, 1.0, 2.0], 0.5), 2.0)
        self.assertTrue(np.isnan(quantile([np.nan], 0.5)))
        self.assertIsInstance(quantile([1.0, 2.0], 0.5), float)

    def test_iqr_mad_skewness(self):
        self.assertEqual(iqr([1, 2, 3, 4, 5]), 2.0)
        self.assertEqual(mad([1, 2, 3, 4, 100], normal=False), 1.0)
        rng = np.random.default_rng(1)
        z = rng.normal(5, 2, 200_000)
        self.assertAlmostEqual(mad(z), 2.0, delta=0.02)
        self.assertAlmostEqual(skewness(z), 0.0, delta=0.02)
        self.assertAlmostEqual(skewness(rng.exponential(size=200_000)), 2.0,
                               delta=0.1)
        self.assertAlmostEqual(skewness([1, 2, 3, np.nan]), 0.0)

    def test_robust_z(self):
        z = robust_z([1.0, 2.0, 3.0, 4.0, 100.0])
        self.assertEqual(z[2], 0.0)
        self.assertGreater(z[4], 50)


class TestTableSummaries(unittest.TestCase):
    def setUp(self):
        self.t = Table(x=[1.0, 2.0, np.nan, 4.0], s=["a", "b", "a", ""],
                       d=np.array(["2024-01-01", "2024-01-03", "NaT", "2024-01-05"],
                                  dtype="datetime64[D]"),
                       k=[1, 1, 2, 3])

    def test_describe(self):
        r = describe(self.t)
        self.assertEqual(r["column"].tolist(), ["x", "k"])
        self.assertEqual(r["count"].tolist(), [3, 4])
        self.assertAlmostEqual(r["missing"][0], 0.25)
        self.assertAlmostEqual(r["median"][0], 2.0)
        self.assertAlmostEqual(r["std"][0], np.std([1, 2, 4], ddof=1))

    def test_profile(self):
        r = profile(self.t)
        self.assertEqual(r["type"].tolist(), ["float", "str", "date", "int"])
        self.assertEqual(r["distinct"].tolist(), [3, 2, 3, 3])
        self.assertAlmostEqual(r["missing"][1], 0.25)
        self.assertEqual(r["median"][2], "2024-01-03")
        self.assertEqual(r["top"][1], "a (67%), b (33%)")
        self.assertEqual(r["min"][1], "")


class TestDistributions(unittest.TestCase):
    def test_bin_rules(self):
        x = np.arange(1000.0)
        self.assertEqual(len(bin_edges(x, "sturges")) - 1, 11)
        self.assertEqual(len(bin_edges(x, 4)), 5)
        self.assertEqual(bin_edges(x, [0, 10])[1], 10)
        width = 2 * iqr(x) * 1000 ** (-1 / 3)
        edges = bin_edges(x, "fd")
        self.assertLessEqual(edges[1] - edges[0], width + 1e-9)
        with self.assertRaises(ValueError):
            bin_edges(x, "nope")

    def test_text_histogram_counts(self):
        x = np.r_[np.zeros(10), np.ones(5), np.nan]
        lines = text_histogram(x, bins=2, width=10).splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].endswith("#" * 10 + " 10"))
        self.assertTrue(lines[1].endswith("#" * 5 + " 5"))

    def test_text_boxplot(self):
        out = text_boxplot({"a": np.r_[np.arange(1.0, 10.0), 100.0]}, width=50)
        line = out.splitlines()[0]
        self.assertIn("|", line)
        self.assertIn("=", line)
        self.assertTrue(line.endswith("o"))  # 100 is beyond the fence

    def test_ecdf_table(self):
        e = ecdf_table([1.0, 2.0, 2.0, 3.0], [0, 2, 5])
        self.assertEqual(e["share_at_or_below"].tolist(), [0.0, 0.75, 1.0])


class TestRelationships(unittest.TestCase):
    def test_rank_ties_and_missing(self):
        r = rank([10.0, 30.0, 20.0, 20.0, np.nan])
        self.assertEqual(r[:4].tolist(), [1.0, 4.0, 2.5, 2.5])
        self.assertTrue(np.isnan(r[4]))

    def test_correlation(self):
        x = np.arange(1.0, 21.0)
        self.assertAlmostEqual(correlation(x, x ** 3, "spearman"), 1.0)
        self.assertLess(correlation(x, x ** 3), 1.0)
        self.assertAlmostEqual(correlation(x, -2 * x + 1), -1.0)
        rng = np.random.default_rng(2)
        a, b = rng.normal(size=500), rng.normal(size=500)
        self.assertAlmostEqual(correlation(a, b), np.corrcoef(a, b)[0, 1])
        a[3] = np.nan
        self.assertFalse(np.isnan(correlation(a, b)))
        with self.assertRaises(ValueError):
            correlation(a, b, "kendall")
        m = correlation_matrix(Table(a=a, b=b), ["a", "b"])
        self.assertAlmostEqual(m["a"][0], 1.0)
        self.assertAlmostEqual(m["a"][1], m["b"][0])

    def test_crosstab(self):
        t = Table(r=["x", "x", "y", "y", "y", ""], c=["p", "q", "p", "p", "q", "p"])
        counts = crosstab(t, "r", "c")
        self.assertEqual(counts["r"].tolist(), ["x", "y"])
        self.assertEqual(counts["p"].tolist(), [1, 2])
        self.assertEqual(counts["total"].tolist(), [2, 3])
        rows = crosstab(t, "r", "c", normalize="row")
        np.testing.assert_allclose(rows["p"], [0.5, 2 / 3])
        cols = crosstab(t, "r", "c", normalize="col")
        np.testing.assert_allclose(cols["p"], [1 / 3, 2 / 3])
        self.assertAlmostEqual(crosstab(t, "r", "c", normalize="all")["q"].sum(), 0.4)


class TestGroups(unittest.TestCase):
    def test_berkeley_reversal(self):
        r = stratified_rates(berkeley(), "admitted", by="sex", within="dept")
        self.assertEqual(r["dept"].tolist(), ["(all)", "A", "B", "C", "D", "E", "F"])
        self.assertEqual(r["n_men"][0], 2691)
        self.assertEqual(r["n_women"][0], 1835)
        self.assertAlmostEqual(r["men"][0], 1198 / 2691)
        self.assertAlmostEqual(r["women"][0], 557 / 1835)
        self.assertGreater(r["men"][0], r["women"][0])
        self.assertEqual(int(np.sum(r["women"][1:] > r["men"][1:])), 4)

    def test_standardized_difference(self):
        self.assertAlmostEqual(standardized_difference([1, 2, 3], [1, 2, 3]), 0.0)
        rng = np.random.default_rng(3)
        d = standardized_difference(rng.normal(1, 2, 50_000), rng.normal(0, 2, 50_000))
        self.assertAlmostEqual(d, 0.5, delta=0.02)


class TestDensity(unittest.TestCase):
    def test_kde_integrates_to_one(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=2000)
        grid = np.linspace(-6, 6, 2401)
        f = kde(x, grid)
        self.assertAlmostEqual(np.sum(f) * (grid[1] - grid[0]), 1.0, places=3)
        truth = np.exp(-grid ** 2 / 2) / np.sqrt(2 * np.pi)
        self.assertLess(np.max(np.abs(f - truth)), 0.03)
        self.assertAlmostEqual(silverman_bandwidth(x),
                               0.9 * min(x.std(ddof=1), iqr(x) / 1.34) * 2000 ** -0.2)

    def test_reflection(self):
        rng = np.random.default_rng(5)
        x = rng.exponential(size=3000)
        grid = np.linspace(-1, 12, 2601)
        step = grid[1] - grid[0]
        plain, mirrored = kde(x, grid, 0.2), kde(x, grid, 0.2, lower=0.0)
        self.assertGreater(np.sum(plain[grid < 0]) * step, 0.02)
        self.assertEqual(np.sum(mirrored[grid < 0]), 0.0)
        self.assertAlmostEqual(np.sum(mirrored) * step, 1.0, places=2)
        # The true density at 0 is 1; reflection gets much closer than plain.
        at0 = np.argmin(np.abs(grid))
        self.assertLess(abs(mirrored[at0] - 1), abs(plain[at0] - 1))

    def test_lscv(self):
        rng = np.random.default_rng(6)
        x = rng.normal(size=400)
        h = 1.06 * 400 ** -0.2  # the optimal bandwidth for normal data
        candidates = np.linspace(0.1, 1.5, 29)
        best, scores = lscv_bandwidth(x, candidates)
        self.assertEqual(len(scores), 29)
        self.assertLess(abs(best - h), 0.2)
        # Grid rounding barely changes the score.
        self.assertAlmostEqual(lscv_score(x, 0.4, step=0.001), lscv_score(x, 0.4),
                               places=4)


class TestCompany(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        company = data.make_company(seed=0)
        cls.customers = company["customers"].join(company["subscriptions"],
                                                  on="customer_id")
        cls.tickets = company["tickets"]

    def test_charge_has_three_modes(self):
        charge = self.customers["monthly_charge"]
        counts, _ = np.histogram(charge, bin_edges(charge, "sturges"))
        peaks = [i for i in range(1, len(counts) - 1)
                 if counts[i] > counts[i - 1] and counts[i] >= counts[i + 1]]
        self.assertEqual(len(peaks) + int(counts[0] > counts[1]), 3)

    def test_log_resolution_hours_is_symmetric(self):
        hours = self.tickets["hours_to_resolve"]
        self.assertGreater(skewness(hours), 3)
        self.assertLess(abs(skewness(np.log(hours))), 0.2)
        medians = self.tickets.group("category", m=("hours_to_resolve", "median"))
        truth = dict(zip(data.TICKET_CATEGORIES, data.RESOLVE_HOURS))
        for cat, m in zip(medians["category"], medians["m"]):
            self.assertLess(abs(np.log(m / truth[cat])), 0.1)

    def test_no_payment_reversal_within_contract(self):
        c = self.customers
        watched = c["signup_date"] <= np.datetime64("2024-12-31")
        left = ~np.isnat(c["end_date"]) & (
            (c["end_date"] - c["signup_date"]).astype(int) <= 365)
        t = c.with_columns(
            churn_1y=np.where(watched, left, np.nan),
            electronic=np.where(c["payment_method"] == "electronic", "e", "o"))
        r = stratified_rates(t, "churn_1y", by="electronic", within="contract")
        self.assertTrue(np.all(r["e"] > r["o"]))  # overall and in every stratum

    def test_lscv_beats_silverman_on_charges(self):
        charge = self.customers["monthly_charge"]
        grid = np.arange(20, 130, 0.1)
        u = grid[:, None] - data.PLAN_PRICE[None, :]
        truth = np.where(u > 0, u * np.exp(-u / 4) / 16, 0.0) @ np.array(data.PLAN_P)
        h_cv, _ = lscv_bandwidth(charge, [0.3, 0.5, 0.8, 1.2, 2.0], step=0.05)
        ise = [np.sum((kde(charge, grid, h) - truth) ** 2) * 0.1
               for h in (h_cv, silverman_bandwidth(charge))]
        self.assertLess(ise[0], ise[1] / 3)


if __name__ == "__main__":
    unittest.main()
