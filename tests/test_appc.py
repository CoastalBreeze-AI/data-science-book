"""Tests for Appendix C: the company simulator and the other generators.

Run it from the folder that contains tests/ and tinyds/:
    python -m unittest tests.test_appc
"""
import csv
import json
import os
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyds import data  # noqa: E402
from tinyds.table import Table  # noqa: E402

COLUMNS = {
    "customers": ["customer_id", "name", "email", "signup_date", "region", "zip",
                  "birth_date", "channel"],
    "subscriptions": ["customer_id", "plan", "contract", "monthly_charge",
                      "payment_method", "start_date", "end_date"],
    "invoices": ["invoice_id", "customer_id", "invoice_date", "amount", "paid_date"],
    "tickets": ["ticket_id", "customer_id", "opened", "category", "hours_to_resolve",
                "text"],
    "usage": ["customer_id", "month", "hours"],
    "daily": ["date", "signups", "cancellations", "active", "hours_streamed"],
}


def month_index(dates):
    return (dates.astype("datetime64[M]") - np.datetime64("2020-01", "M")).astype(int)


class TestCompany(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        start = time.perf_counter()
        cls.company, cls.truth = data.make_company(seed=0, return_truth=True)
        cls.seconds = time.perf_counter() - start
        c = cls.company
        cls.people = c["customers"].join(c["subscriptions"], on="customer_id")

    def test_tables_and_columns(self):
        self.assertEqual(list(self.company), list(COLUMNS))
        for name, columns in COLUMNS.items():
            table = self.company[name]
            self.assertIsInstance(table, Table)
            self.assertEqual(table.columns, columns, name)
        self.assertGreater(self.company["customers"].num_rows, 12000)
        self.assertLess(self.company["customers"].num_rows, 20000)
        self.assertEqual(self.company["daily"].num_rows, 2192)

    def test_runs_fast(self):
        # About one second on an idle laptop. The limit is generous so that
        # a busy machine (other jobs, a slow CI runner) doesn't fail the test;
        # it exists to catch an accidental slowdown of ten times or more.
        self.assertLess(self.seconds, 60.0)

    def test_deterministic(self):
        again = data.make_company(seed=0)
        for name in COLUMNS:
            self.assertTrue(again[name].equals(self.company[name]), name)
        other = data.make_company(seed=1)
        self.assertFalse(other["customers"].equals(self.company["customers"]))

    def test_keys(self):
        c = self.company
        ids = c["customers"]["customer_id"]
        self.assertEqual(len(np.unique(ids)), len(ids))
        np.testing.assert_array_equal(c["subscriptions"]["customer_id"], ids)
        for name in ("invoices", "tickets", "usage"):
            self.assertTrue(np.isin(c[name]["customer_id"], ids).all(), name)
        for name, key in (("invoices", "invoice_id"), ("tickets", "ticket_id")):
            self.assertEqual(len(np.unique(c[name][key])), c[name].num_rows)

    def test_customer_attributes(self):
        p = self.people
        age = (p["signup_date"] - p["birth_date"]).astype(int) / 365.25
        self.assertTrue(((age >= 18) & (age < 91)).all())
        self.assertAlmostEqual(age.mean(), 45.5, delta=1.5)
        self.assertTrue(np.isin(p["region"], data.REGIONS).all())
        self.assertAlmostEqual((p["region"] == "north").mean(), 0.30, delta=0.02)
        self.assertTrue(all(len(z) == 5 for z in p["zip"]))
        self.assertTrue((p["start_date"] == p["signup_date"]).all())
        self.assertEqual(len(np.unique(p["email"])), p.num_rows)

    def test_end_dates(self):
        p = self.people
        ended = ~np.isnat(p["end_date"])
        self.assertTrue((p["end_date"][ended] > p["signup_date"][ended]).all())
        self.assertTrue((p["end_date"][ended] <= data.END).all())
        # Nobody cancels in the month they sign up.
        self.assertTrue((month_index(p["end_date"][ended])
                         > month_index(p["signup_date"][ended])).all())

    def test_invoices_only_in_active_months(self):
        inv = self.company["invoices"].join(self.people, on="customer_id")
        self.assertTrue((month_index(inv["invoice_date"])
                         > month_index(inv["signup_date"])).all())  # free trial
        open_ = np.isnat(inv["end_date"])
        self.assertTrue((inv["invoice_date"][~open_] < inv["end_date"][~open_]).all())
        self.assertTrue((inv["invoice_date"] <= data.END).all())
        per_month = inv.with_column("m", month_index(inv["invoice_date"])).group(
            ["customer_id", "m"], n=("invoice_id", "size"))
        self.assertEqual(per_month["n"].max(), 1)
        paid = ~np.isnat(inv["paid_date"])
        self.assertTrue((inv["paid_date"][paid] >= inv["invoice_date"][paid]).all())
        self.assertTrue((inv["paid_date"][paid] <= data.END).all())

    def test_price_change(self):
        inv = self.company["invoices"].join(self.people, on="customer_id")
        raised = ((inv["region"] == data.PRICE_CHANGE_REGION)
                  & (inv["invoice_date"] >= data.PRICE_CHANGE_DATE))
        extra = inv["amount"] - inv["monthly_charge"]
        np.testing.assert_allclose(extra[raised], data.PRICE_CHANGE_AMOUNT, atol=1e-9)
        np.testing.assert_allclose(extra[~raised], 0.0, atol=1e-9)
        self.assertGreater(self.truth["price_change_att"], 0.01)
        self.assertGreater(self.truth["price_change_customer_months"], 3000)

    def test_price_change_raises_west_churn(self):
        p = self.people

        def monthly_rate(west, months):
            rates = []
            for m in months:
                month = np.datetime64(m, "M")
                start = month.astype("datetime64[D]")
                stop = (month + np.timedelta64(1, "M")).astype("datetime64[D]")
                in_group = (p["region"] == "west") == west
                at_risk = (in_group & (p["signup_date"] < start)
                           & (np.isnat(p["end_date"]) | (p["end_date"] >= start)))
                quit = at_risk & (p["end_date"] < stop)
                rates.append(quit.sum() / at_risk.sum())
            return np.mean(rates)

        before = [f"2025-{m:02d}" for m in range(1, 7)]
        after = [f"2025-{m:02d}" for m in range(7, 13)]
        did = ((monthly_rate(True, after) - monthly_rate(True, before))
               - (monthly_rate(False, after) - monthly_rate(False, before)))
        self.assertAlmostEqual(did, self.truth["price_change_att"], delta=0.015)

    def test_cancel_probability(self):
        args = dict(tenure=np.array([5]), charge=np.array([60.0]),
                    recent_tickets=np.array([0]), payment=np.array(["credit_card"]),
                    age=np.array([45.0]))
        m2m = data.cancel_probability(np.array(["month-to-month"]), **args)
        locked = data.cancel_probability(np.array(["one-year"]), **args)
        self.assertGreater(m2m[0], 5 * locked[0])
        raised = data.cancel_probability(np.array(["month-to-month"]), **args,
                                         price_increase=True)
        logit = lambda q: np.log(q / (1 - q))  # noqa: E731
        self.assertAlmostEqual(logit(raised[0]) - logit(m2m[0]),
                               data.PRICE_CHANGE_LOGIT)

    def test_tickets(self):
        tk = self.company["tickets"].join(self.people, on="customer_id")
        self.assertTrue((tk["opened"] >= tk["signup_date"]).all())
        ended = ~np.isnat(tk["end_date"])
        self.assertTrue((tk["opened"][ended] < tk["end_date"][ended]).all())
        self.assertTrue(np.isin(tk["category"], data.TICKET_CATEGORIES).all())
        self.assertTrue((tk["hours_to_resolve"] > 0).all())
        self.assertTrue((np.char.str_len(tk["text"]) > 5).all())
        # Cancellation tickets cluster in the two weeks before churn.
        cancel = tk.where((tk["category"] == "cancellation") & ended)
        gap = (cancel["end_date"] - cancel["opened"]).astype(int)
        self.assertGreater((gap <= 14).mean(), 0.9)

    def test_usage(self):
        u = self.company["usage"].join(self.people, on="customer_id")
        m = month_index(u["month"])
        self.assertTrue((m >= month_index(u["signup_date"])).all())
        ended = ~np.isnat(u["end_date"])
        self.assertTrue((m[ended] <= month_index(u["end_date"][ended])).all())
        self.assertTrue((u["hours"] >= 0).all())
        per_month = u.group(["customer_id", "month"], n=("hours", "size"))
        self.assertEqual(per_month["n"].max(), 1)
        # Viewing falls in the month before a cancellation.
        before = ended & (month_index(u["end_date"]) - m == 1)
        steady = ~ended
        self.assertLess(u["hours"][before].mean(), 0.8 * u["hours"][steady].mean())

    def test_daily_matches_customer_tables(self):
        c, d = self.company, self.company["daily"]
        days = (d["date"] - data.START).astype(int)
        np.testing.assert_array_equal(days, np.arange(2192))
        signups = np.bincount((c["customers"]["signup_date"] - data.START).astype(int),
                              minlength=2192)
        np.testing.assert_array_equal(d["signups"], signups)
        end = c["subscriptions"]["end_date"]
        quits = np.bincount((end[~np.isnat(end)] - data.START).astype(int),
                            minlength=2192)
        np.testing.assert_array_equal(d["cancellations"], quits)
        np.testing.assert_array_equal(d["active"], np.cumsum(signups - quits))
        self.assertEqual(d["active"][-1], np.isnat(end).sum())
        monthly = np.bincount(month_index(d["date"]), weights=d["hours_streamed"])
        usage = np.bincount(month_index(c["usage"]["month"]),
                            weights=c["usage"]["hours"])
        np.testing.assert_allclose(monthly, usage, atol=1.0)

    def test_daily_patterns(self):
        d = self.company["daily"]
        weekday = (d["date"].astype(int) + 3) % 7
        hours = d["hours_streamed"]
        self.assertGreater(hours[weekday == 5].mean(), hours[weekday == 1].mean() * 1.2)
        self.assertGreater(d["signups"][weekday >= 5].mean(),
                           d["signups"][weekday < 5].mean())
        i = int(np.flatnonzero(d["date"] == data.OUTAGE_DATE)[0])
        self.assertLess(hours[i], 0.5 * min(hours[i - 7], hours[i + 7]))
        promo = ((d["date"] >= data.PROMO_START)
                 & (d["date"] < data.PROMO_START + data.PROMO_DAYS))
        month = d["date"].astype("datetime64[M]") == data.PROMO_START.astype(
            "datetime64[M]")
        self.assertGreater(d["signups"][promo].mean(),
                           2 * d["signups"][month & ~promo].mean())
        year = d["date"].astype("datetime64[Y]").astype(int) + 1970
        self.assertGreater(d["signups"][year == 2025].sum(),
                           2 * d["signups"][year == 2020].sum())

    def test_contract_predicts_churn(self):
        p = self.people
        churned = ~np.isnat(p["end_date"])
        rate = {k: churned[p["contract"] == k].mean() for k in data.CONTRACTS}
        self.assertGreater(rate["month-to-month"], rate["one-year"])
        self.assertGreater(rate["one-year"], rate["two-year"])


class TestExperiment(unittest.TestCase):
    def test_shape_and_determinism(self):
        e = data.make_experiment(n=1000, seed=5)
        self.assertEqual(e.num_rows, 1000)
        self.assertEqual(e.columns, ["user_id", "variant", "region", "device",
                                     "pre_hours", "hours_week1", "hours_week2",
                                     "hours_week3", "hours_week4", "upgraded"])
        self.assertTrue(e.equals(data.make_experiment(n=1000, seed=5)))
        self.assertTrue(set(np.unique(e["upgraded"])) <= {0, 1})

    def test_true_effects_recovered_at_large_n(self):
        e = data.make_experiment(n=400000, seed=1)
        t = e["variant"] == "treatment"
        self.assertAlmostEqual(t.mean(), 0.5, delta=0.005)
        for week, lift in enumerate(data.EXPERIMENT_HOURS_LIFT, start=1):
            hours = e[f"hours_week{week}"]
            self.assertAlmostEqual(hours[t].mean() / hours[~t].mean() - 1, lift,
                                   delta=0.012)
        up = e["upgraded"]
        self.assertAlmostEqual(up[t].mean() - up[~t].mean(),
                               data.EXPERIMENT_UPGRADE_LIFT, delta=0.003)
        self.assertGreater(np.corrcoef(e["pre_hours"], e["hours_week1"])[0, 1], 0.7)

    def test_sample_ratio_mismatch(self):
        fair = data.make_experiment(seed=0)
        broken = data.make_experiment(seed=0, srm=True)
        self.assertLess(broken.num_rows, fair.num_rows)
        self.assertLess((broken["variant"] == "treatment").mean(), 0.485)
        self.assertTrue(np.isin(broken["user_id"], fair["user_id"]).all())


class TestRetentionStudy(unittest.TestCase):
    def test_confounding_reverses_the_sign(self):
        table, truth = data.make_retention_study(seed=0)
        y, offer = table["churned_90d"], table["offer"] == 1
        naive = y[offer].mean() - y[~offer].mean()
        self.assertGreater(naive, 0.03)
        self.assertLess(truth["ate"], -0.05)
        self.assertLess(truth["att"], truth["ate"])  # offers go where they help most
        # Weighting by the true propensity score removes the confounding.
        e = truth["propensity"]
        ipw = np.mean(offer * y / e) - np.mean(~offer * y / (1 - e))
        self.assertAlmostEqual(ipw, truth["ate"], delta=0.03)

    def test_potential_outcomes(self):
        table, truth = data.make_retention_study(n=2000, seed=3)
        y1, y0 = truth["churned_if_offered"], truth["churned_if_not_offered"]
        np.testing.assert_array_equal(table["churned_90d"],
                                      np.where(table["offer"] == 1, y1, y0))
        self.assertTrue((y1 <= y0).all())
        self.assertAlmostEqual(truth["ate_sample"], np.mean(y1 - y0))
        self.assertEqual(truth["propensity_coef"], data.PROPENSITY)
        self.assertEqual(table.columns, ["customer_id", "tenure_months",
                                         "monthly_charges", "contract", "support_calls",
                                         "payment_method", "age", "region", "offer",
                                         "churned_90d"])


class TestRawExportsAndApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.company = data.make_company(seed=0)
        cls.folder = tempfile.TemporaryDirectory()
        cls.info = data.write_raw_exports(cls.folder.name, company=cls.company)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_customers_export(self):
        with open(self.info["files"]["customers"], encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), self.info["rows"]["customers"])
        ids = [r["customer_id"] for r in rows]
        for original, copy in self.info["true_duplicates"]:
            self.assertIn(original, ids)
            self.assertIn(copy, ids)
        for record in self.info["exact_duplicates"]:
            self.assertEqual(ids.count(record), 2)
        dates = [r["signup_date"] for r in rows]
        self.assertTrue(any("/" in s for s in dates))
        self.assertTrue(any(s[:4].isdigit() and "-" in s for s in dates))
        self.assertTrue(any(s.split()[-1].isdigit() and " " in s for s in dates))
        self.assertTrue(any(r["region"] in ("N", " north", "NORTH") for r in rows))
        self.assertTrue(any(r["total_paid"].startswith("$") and "," in r["total_paid"]
                            for r in rows))
        self.assertTrue(any(len(r["zip"]) == 4 for r in rows))  # lost a leading zero

    def test_partner_file_is_latin1(self):
        with open(self.info["files"]["partner"], "rb") as f:
            raw = f.read()
        with self.assertRaises(UnicodeDecodeError):
            raw.decode("utf-8")
        text = raw.decode("latin-1")
        self.assertTrue(any(ch in text for ch in "éëñüóí"))
        self.assertEqual(len(text.splitlines()), self.info["rows"]["partner"] + 1)

    def test_tickets_jsonl_and_plans(self):
        with open(self.info["files"]["tickets"], encoding="utf-8") as f:
            records = [json.loads(line) for line in f]
        self.assertEqual(len(records), self.info["rows"]["tickets"])
        self.assertTrue(all("id" in r["customer"] for r in records))
        self.assertTrue(any("tags" not in r for r in records))
        self.assertTrue(any(r["resolution"] is None for r in records))
        with open(self.info["files"]["plans"], encoding="utf-8") as f:
            plans = json.load(f)
        self.assertEqual([p["name"] for p in plans["plans"]], list(data.PLANS))

    def test_api_pages_and_errors(self):
        server, base = data.serve_company_api(self.company, retry_after=0)
        try:
            rows, statuses, page = [], [], 1
            while page is not None:
                try:
                    url = f"{base}/customers?page={page}&per_page=500"
                    with urllib.request.urlopen(url) as response:
                        body = json.load(response)
                    rows += body["data"]
                    page = body["next_page"]
                except urllib.error.HTTPError as err:
                    statuses.append(err.code)
                    if err.code == 429:
                        self.assertEqual(err.headers["Retry-After"], "0")
            self.assertEqual(len(rows), self.company["customers"].num_rows)
            self.assertEqual(rows[0]["customer_id"], "C000001")
            self.assertIsInstance(rows[0]["signup_date"], str)
            self.assertIn(429, statuses)
            self.assertIn(503, statuses)

            def get(path):
                for _ in range(5):  # retry past the simulated failures
                    try:
                        with urllib.request.urlopen(base + path) as response:
                            return 200, json.load(response)
                    except urllib.error.HTTPError as err:
                        if err.code not in (429, 503):
                            return err.code, None
                raise AssertionError("too many failures")

            status, body = get("/tickets?since=2025-12-01&per_page=50")
            self.assertEqual(status, 200)
            self.assertTrue(all(r["opened"] >= "2025-12-01" for r in body["data"]))
            opened = self.company["tickets"]["opened"]
            since = np.datetime64("2025-12-01")
            self.assertEqual(body["total"], (opened >= since).sum())
            self.assertEqual(get("/nothing")[0], 404)
            self.assertEqual(get("/customers?per_page=0")[0], 400)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
