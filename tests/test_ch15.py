"""Tests for Chapter 15: from data to prediction.

Run it from the folder that contains tests/ and tinyds/:
    python -m unittest tests.test_ch15
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyds.data import make_company  # noqa: E402
from tinyds.predict import (KNNClassifier, MajorityBaseline,  # noqa: E402
                            bootstrap_interval, calibration_table, churn_table,
                            confusion_matrix, count_by_customer, encode,
                            precision_recall, roc_auc, roc_curve, standardize,
                            train_test_split, wilson_interval, window_end)
from tinyds.table import Table  # noqa: E402

COLUMNS = ["tenure_months", "monthly_charges", "total_charges", "contract",
           "support_calls", "payment_method", "region", "age", "churned"]
_COMPANY, _TABLE = None, None


def company():
    """The company's tables, generated once for the whole module."""
    global _COMPANY
    if _COMPANY is None:
        _COMPANY = make_company()
    return _COMPANY


def table():
    """The default churn table (keeping customer_id), built once."""
    global _TABLE
    if _TABLE is None:
        _TABLE = churn_table(company(), keep_id=True)
    return _TABLE


class TestDates(unittest.TestCase):
    def test_window_end(self):
        self.assertEqual(window_end("2024-12-31", 6), np.datetime64("2025-06-30"))
        self.assertEqual(window_end("2024-12-31", 0), np.datetime64("2024-12-31"))
        self.assertEqual(window_end("2024-12-31", -6), np.datetime64("2024-06-30"))
        self.assertEqual(window_end("2024-01-15", 1), np.datetime64("2024-02-29"))

    def test_count_by_customer(self):
        events = Table(customer_id=["a", "a", "b", "a"],
                       when=np.array(["2024-01-01", "2024-02-01", "2024-02-15",
                                      "2024-03-01"], dtype="datetime64[D]"))
        counts = count_by_customer(events, np.array(["c", "a", "b"]), "when",
                                   "2024-01-15", "2024-03-01")
        np.testing.assert_array_equal(counts, [0.0, 2.0, 1.0])


class TestChurnTable(unittest.TestCase):
    def test_columns_and_types_match_make_churn(self):
        t = churn_table(company())
        self.assertEqual(t.columns, COLUMNS)
        for name in ["tenure_months", "monthly_charges", "total_charges",
                     "support_calls", "age"]:
            self.assertEqual(t[name].dtype, np.float64)
        for name in ["contract", "payment_method", "region"]:
            self.assertEqual(t[name].dtype.kind, "U")
        self.assertEqual(set(t["contract"]), {"month-to-month", "one-year", "two-year"})
        self.assertEqual(set(t["payment_method"]),
                         {"electronic", "mailed_check", "bank_transfer", "credit_card"})
        self.assertEqual(set(t["region"]), {"north", "south", "east", "west"})

    def test_population_and_rate(self):
        t = table()
        self.assertEqual(t.num_rows, 4926)
        self.assertAlmostEqual(t["churned"].mean(), 0.2436, places=3)
        subs = company()["subscriptions"].join(Table(customer_id=t["customer_id"]),
                                                on="customer_id")
        cutoff = np.datetime64("2024-12-31")
        self.assertTrue((subs["start_date"] <= cutoff).all())
        end = subs["end_date"]
        self.assertTrue((np.isnat(end) | (end > cutoff)).all())
        churned = ~np.isnat(end) & (end < np.datetime64("2025-07-01"))
        np.testing.assert_array_equal(t["churned"], churned.astype(int))

    def test_point_in_time_totals(self):
        t = table()
        missing = np.isnan(t["total_charges"])
        np.testing.assert_array_equal(missing, t["tenure_months"] == 0)
        present = ~missing
        # Billing day <= 28 and no price change before July 2025: one invoice
        # per month after the signup month, at the list price.
        np.testing.assert_allclose(
            t["total_charges"][present],
            (t["monthly_charges"] * t["tenure_months"])[present], atol=0.02)

    def test_ages_and_calls(self):
        t = table()
        self.assertGreaterEqual(t["age"].min(), 18)
        self.assertTrue(np.array_equal(t["age"], np.round(t["age"])))
        self.assertAlmostEqual(t["support_calls"].mean(), 0.71, places=2)

    def test_horizon_and_cutoff(self):
        short = churn_table(company(), horizon_months=3)
        self.assertEqual(short.num_rows, 4926)
        self.assertLess(short["churned"].mean(), table()["churned"].mean())
        self.assertTrue((short["churned"] <= table()["churned"]).all())
        later = churn_table(company(), cutoff="2025-06-30")
        self.assertEqual(later.num_rows, 5368)


class TestSplitAndEncode(unittest.TestCase):
    def test_stratified_split(self):
        t = table()
        train, test = train_test_split(t, test_size=0.2, seed=0, stratify="churned")
        self.assertEqual(train.num_rows + test.num_rows, t.num_rows)
        self.assertEqual(len(set(train["customer_id"]) & set(test["customer_id"])), 0)
        self.assertAlmostEqual(train["churned"].mean(), test["churned"].mean(),
                               places=2)
        again, _ = train_test_split(t, test_size=0.2, seed=0, stratify="churned")
        self.assertTrue(again.equals(train))

    def test_encode_uses_training_categories(self):
        small = Table(x=[1.0, 2.0, 3.0], c=["a", "b", "a"])
        X, names, cats = encode(small, ["x"], ["c"])
        self.assertEqual(names, ["x", "c=a", "c=b"])
        new = Table(x=[4.0], c=["z"])
        Y, _, _ = encode(new, ["x"], ["c"], cats)
        np.testing.assert_array_equal(Y, [[4.0, 0.0, 0.0]])

    def test_standardize_uses_training_statistics(self):
        A = np.array([[1.0, 5.0], [3.0, 5.0]])
        B = np.array([[5.0, 6.0]])
        Za, Zb = standardize(A, B)
        np.testing.assert_allclose(Za, [[-1.0, 0.0], [1.0, 0.0]])
        np.testing.assert_allclose(Zb, [[3.0, 1.0]])


class TestModels(unittest.TestCase):
    def test_majority(self):
        m = MajorityBaseline().fit(np.zeros((4, 1)), [0, 1, 1, 1])
        np.testing.assert_array_equal(m.predict(np.zeros((2, 1))), [1, 1])
        np.testing.assert_allclose(m.predict_proba(np.zeros((1, 1))), [[0.25, 0.75]])

    def test_knn_conventions_and_votes(self):
        model = KNNClassifier(k=3)
        self.assertFalse(hasattr(model, "X_"))
        X = np.array([[0.0], [0.1], [0.2], [5.0], [5.1], [5.2]])
        y = np.array([0, 0, 0, 1, 1, 1])
        self.assertIs(model.fit(X, y), model)
        np.testing.assert_array_equal(model.predict([[0.05], [5.05]]), [0, 1])
        np.testing.assert_allclose(KNNClassifier(k=6).fit(X, y).predict_proba([[0.0]]),
                                   [[0.5, 0.5]])
        one = KNNClassifier(k=1, batch_size=2).fit(X, y)
        np.testing.assert_array_equal(one.neighbors(X).ravel(), np.arange(6))

    def test_knn_matches_brute_force(self):
        rng = np.random.default_rng(0)
        X, Q = rng.normal(size=(200, 3)), rng.normal(size=(30, 3))
        found = KNNClassifier(k=5, batch_size=7).fit(X, np.zeros(200)).neighbors(Q)
        D = ((Q[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)
        expect = np.argsort(D, axis=1)[:, :5]
        np.testing.assert_array_equal(np.sort(found, axis=1), np.sort(expect, axis=1))


class TestMetrics(unittest.TestCase):
    def test_confusion_and_precision_recall(self):
        y = [0, 0, 1, 1, 1]
        p = [0, 1, 1, 1, 0]
        np.testing.assert_array_equal(confusion_matrix(y, p), [[1, 1], [1, 2]])
        precision, recall = precision_recall(y, p)
        self.assertAlmostEqual(precision, 2 / 3)
        self.assertAlmostEqual(recall, 2 / 3)
        self.assertTrue(np.isnan(precision_recall([0, 1], [0, 0])[0]))

    def test_auc_is_pairwise_probability(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, 300)
        score = np.round(y + rng.normal(size=300), 1)  # rounding makes ties
        pos, neg = score[y == 1], score[y == 0]
        pairs = (pos[:, None] > neg[None, :]).mean() + 0.5 * (
            pos[:, None] == neg[None, :]).mean()
        self.assertAlmostEqual(roc_auc(y, score), pairs, places=12)
        fpr, tpr, _ = roc_curve(y, score)
        self.assertEqual((fpr[0], tpr[0], fpr[-1], tpr[-1]), (0.0, 0.0, 1.0, 1.0))
        self.assertAlmostEqual(roc_auc(y, -score), 1 - pairs, places=12)

    def test_calibration_table(self):
        cal = calibration_table([0, 1, 1, 0], [0.05, 0.15, 0.95, 1.0], bins=10)
        np.testing.assert_array_equal(cal["bin"], [0, 1, 9])
        np.testing.assert_array_equal(cal["n"], [1, 1, 2])
        np.testing.assert_allclose(cal["observed"], [0.0, 1.0, 0.5])

    def test_wilson_interval(self):
        lo, hi = wilson_interval(81, 263)  # Agresti and Coull's style of check
        self.assertLess(lo, 81 / 263)
        self.assertGreater(hi, 81 / 263)
        lo, hi = wilson_interval(0, 10)
        self.assertAlmostEqual(lo, 0.0, places=12)
        self.assertAlmostEqual(hi, 0.2775, places=4)

    def test_bootstrap_interval_covers(self):
        rng = np.random.default_rng(2)
        y = rng.integers(0, 2, 400)
        score = y + rng.normal(size=400)
        lo, hi = bootstrap_interval(roc_auc, y, score, n_boot=300, seed=0)
        self.assertLess(lo, roc_auc(y, score))
        self.assertGreater(hi, roc_auc(y, score))
        diff = lambda yy, a, b: roc_auc(yy, a) - roc_auc(yy, b)  # noqa: E731
        lo, hi = bootstrap_interval(diff, y, score, score, n_boot=50)
        self.assertEqual((lo, hi), (0.0, 0.0))


class TestHandOff(unittest.TestCase):
    def test_models_beat_the_majority_baseline(self):
        t = table().drop("customer_id")
        train, test = train_test_split(t, 0.2, 0, "churned")
        numeric = ["tenure_months", "monthly_charges", "support_calls", "age"]
        categorical = ["contract", "payment_method", "region"]
        X, _, cats = encode(train, numeric, categorical)
        Xt, _, _ = encode(test, numeric, categorical, cats)
        Z, Zt = standardize(X, Xt)
        y, yt = train["churned"], test["churned"]
        base = np.mean(MajorityBaseline().fit(Z, y).predict(Zt) == yt)
        knn = KNNClassifier(k=25).fit(Z, y)
        self.assertGreater(np.mean(knn.predict(Zt) == yt), base)
        self.assertGreater(roc_auc(yt, knn.predict_proba(Zt)[:, 1]), 0.75)


if __name__ == "__main__":
    unittest.main()
