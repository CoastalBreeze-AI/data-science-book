"""Tests for Chapter 6: cleaning and transforming data.

Run it from the folder that contains tests/ and tinyds/:
    python -m unittest tests.test_ch06
"""
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyds.clean import (CleaningLog, ValidationError, between,  # noqa: E402
                          candidate_pairs, duplicated, find_duplicates,
                          keyword_category, levenshtein, lump_rare, map_categories,
                          matches, melt, normalize_text, not_missing, one_of,
                          pair_quality, parse_date, parse_number, parse_timestamp,
                          pivot, require, similarity, tokenize, unique, validate)
from tinyds.data import make_company, write_raw_exports  # noqa: E402
from tinyds.io import NA_VALUES, read_csv  # noqa: E402
from tinyds.table import Table  # noqa: E402

COMPANY = None
FOLDER = None
RAW = None
REGIONS = {"n": "north", "s": "south", "e": "east", "w": "west"}


def setUpModule():
    global COMPANY, FOLDER, RAW
    COMPANY = make_company(seed=0)
    FOLDER = tempfile.mkdtemp(prefix="tinyds_ch06_")
    RAW = write_raw_exports(os.path.join(FOLDER, "raw"), company=COMPANY)


def tearDownModule():
    shutil.rmtree(FOLDER, ignore_errors=True)


def read_export():
    return read_csv(RAW["files"]["customers"], na_values=NA_VALUES + ("unknown", "-"))


class TestParseNumber(unittest.TestCase):
    def test_spellings(self):
        x = parse_number(["$1,234.50", "1234.50", "(12.00)", "-$3", " 7 ", "", "+.5"])
        np.testing.assert_array_equal(x[:5], [1234.5, 1234.5, -12.0, -3.0, 7.0])
        self.assertTrue(np.isnan(x[5]))
        self.assertEqual(x[6], 0.5)
        self.assertEqual(parse_number(["1.234,50"], thousands=".", decimal=",")[0],
                         1234.5)

    def test_refuses_what_it_cannot_read(self):
        for text in ["12,50", "1,2345", "$12.3.4", "about 5", "--3"]:
            with self.assertRaisesRegex(ValueError, "cannot read"):
                parse_number([text])
        x = parse_number(["12,50", "8"], errors="missing")
        self.assertTrue(np.isnan(x[0]))
        self.assertEqual(x[1], 8.0)
        with self.assertRaises(ValueError):
            parse_number(["x"], errors="ignore")


class TestDates(unittest.TestCase):
    def test_formats_and_missing(self):
        t = parse_date(["2024-03-05", "03/05/2024", "5 Mar 2024", ""])
        expected = np.array(["2024-03-05"] * 3 + ["NaT"], dtype="datetime64[D]")
        np.testing.assert_array_equal(t["date"], expected)
        self.assertEqual(list(t["format"]), ["%Y-%m-%d", "%m/%d/%Y", "%d %b %Y", ""])
        self.assertFalse(t["ambiguous"].any())
        self.assertEqual(t["date"].dtype, np.dtype("datetime64[D]"))

    def test_ambiguity(self):
        t = parse_date(["03/05/2024", "03/25/2024", "25/03/2024", "05/05/2024"],
                       formats=("%m/%d/%Y", "%d/%m/%Y"))
        self.assertEqual(list(t["ambiguous"]), [True, False, False, False])
        self.assertEqual(list(t["format"]), ["%m/%d/%Y", "%m/%d/%Y", "%d/%m/%Y",
                                             "%m/%d/%Y"])

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, "2024-02-30"):
            parse_date(["2024-02-30"])
        self.assertTrue(np.isnat(parse_date(["soon"], errors="missing")["date"][0]))

    def test_timestamps(self):
        ts = parse_timestamp(["2024-03-10T01:30:00-05:00", "2024-03-10T12:00:00+05:30",
                              "2020-01-19T11:13:19Z", ""])
        self.assertEqual(ts.dtype, np.dtype("datetime64[s]"))
        self.assertEqual(str(ts[0]), "2024-03-10T06:30:00")
        self.assertEqual(str(ts[1]), "2024-03-10T06:30:00")
        self.assertEqual(str(ts[2]), "2020-01-19T11:13:19")
        self.assertTrue(np.isnat(ts[3]))
        with self.assertRaisesRegex(ValueError, "time zone"):
            parse_timestamp(["2024-03-10 01:30:00"])
        self.assertEqual(str(parse_timestamp(["2024-03-10 01:30"], default_offset=-8)[0]),
                         "2024-03-10T09:30:00")
        with self.assertRaises(ValueError):
            parse_timestamp(["yesterday"])


class TestStringsAndCategories(unittest.TestCase):
    def test_normalize_text(self):
        decomposed = "Zoë"
        self.assertEqual(normalize_text([decomposed], case=None)[0], "Zoë")
        out = normalize_text(["  Zoë   MILLER ", "Gómez, Thomas", "Østergaard", "STRASSE"],
                             accents=False, punctuation=False)
        self.assertEqual(list(out), ["zoe miller", "gomez thomas", "østergaard",
                                     "strasse"])
        self.assertEqual(normalize_text(["straße"])[0], "strasse")  # casefold
        self.assertEqual(normalize_text(["A_B"], punctuation=False, case="lower")[0],
                         "a b")

    def test_map_categories(self):
        out = map_categories([" North", "NORTH", "east.", "W", "", "south "], REGIONS)
        self.assertEqual(list(out), ["north", "north", "east", "west", "", "south"])
        with self.assertRaisesRegex(ValueError, "Nrth.*middle"):
            map_categories(["north", "Nrth", "middle"], REGIONS)
        self.assertEqual(list(map_categories(["Nrth"], REGIONS, default="other")),
                         ["other"])

    def test_lump_rare(self):
        out = lump_rare(["a", "a", "b", "", "c", "a"], 2)
        self.assertEqual(list(out), ["a", "a", "other", "", "other", "a"])


class TestReshape(unittest.TestCase):
    def setUp(self):
        self.long = Table(month=["m1", "m1", "m1", "m2"], tag=["x", "x", "y", "y"],
                          n=[1.0, 2.0, 5.0, 4.0])

    def test_pivot_aggregates_and_fills(self):
        wide = pivot(self.long, "month", "tag", "n", fill=0.0)
        self.assertEqual(wide.columns, ["month", "x", "y"])
        np.testing.assert_array_equal(wide["x"], [3.0, 0.0])
        np.testing.assert_array_equal(wide["y"], [5.0, 4.0])
        mean = pivot(self.long, "month", "tag", "n", how="mean")
        self.assertEqual(mean["x"][0], 1.5)
        self.assertTrue(np.isnan(mean["x"][1]))

    def test_melt_inverts_pivot(self):
        wide = pivot(self.long, "month", "tag", "n", fill=0.0)
        back = melt(wide, "month", var_name="tag", value_name="n")
        self.assertEqual(back.num_rows, 4)
        self.assertEqual(list(back["month"]), ["m1", "m1", "m2", "m2"])
        self.assertEqual(list(back["tag"]), ["x", "y", "x", "y"])
        np.testing.assert_array_equal(back["n"], [3.0, 5.0, 0.0, 4.0])

    def test_name_clash(self):
        t = Table(month=["m1"], tag=["month"], n=[1.0])
        with self.assertRaises(ValueError):
            pivot(t, "month", "tag", "n")


class TestEditDistance(unittest.TestCase):
    def test_levenshtein(self):
        cases = [("kitten", "sitting", 3), ("", "abc", 3), ("abc", "abc", 0),
                 ("taylor", "talyor", 2), ("flaw", "lawn", 2), ("a", "", 1)]
        for a, b, d in cases:
            self.assertEqual(levenshtein(a, b), d)
            self.assertEqual(levenshtein(b, a), d)

    def test_similarity(self):
        self.assertEqual(similarity("", ""), 1.0)
        self.assertEqual(similarity("abc", "abc"), 1.0)
        self.assertEqual(similarity("abc", "xyz"), 0.0)
        self.assertAlmostEqual(similarity("kitten", "sitting"), 4 / 7)

    def test_duplicated(self):
        t = Table(a=["x", "y", "x", "x"], b=[1.0, np.nan, 1.0, 2.0])
        self.assertEqual(list(duplicated(t)), [False, False, True, False])
        self.assertEqual(list(duplicated(t, ["a"])), [False, False, True, True])
        t = Table(b=[np.nan, np.nan])
        self.assertEqual(list(duplicated(t)), [False, True])  # NaN equals NaN here


class TestMatching(unittest.TestCase):
    def setUp(self):
        self.t = Table(id=["A", "B", "C", "D", "E"],
                       name=["ann lee", "anne lee", "bob ray", "ann lee", "zed"],
                       day=["1", "1", "1", "2", ""])

    def test_candidate_pairs(self):
        self.assertEqual(len(candidate_pairs(self.t)), 10)
        pairs = candidate_pairs(self.t, "day")
        self.assertEqual(sorted(map(tuple, pairs.tolist())), [(0, 1), (0, 2), (1, 2)])
        self.assertEqual(candidate_pairs(self.t.where(self.t["day"] == "2"),
                                         "day").shape, (0, 2))

    def test_find_duplicates(self):
        found = find_duplicates(self.t, {"name": 1}, block="day", threshold=0.8,
                                id_column="id")
        self.assertEqual(list(found["left"]), ["A"])
        self.assertEqual(list(found["right"]), ["B"])
        self.assertAlmostEqual(found["score"][0], 1 - 1 / 8)
        everything = find_duplicates(self.t, {"name": 1}, threshold=0.8)
        self.assertEqual(everything.num_rows, 3)  # A-D exact, A-B, B-D
        self.assertEqual(everything["score"][0], 1.0)
        none = find_duplicates(self.t, {"name": 1}, block="day", threshold=1.01)
        self.assertEqual(none.num_rows, 0)

    def test_missing_fields_are_skipped(self):
        t = Table(id=["A", "B"], name=["ann", "ann"], email=["a@x.org", ""])
        found = find_duplicates(t, {"name": 1, "email": 1}, threshold=0.9)
        self.assertEqual(found["score"][0], 1.0)

    def test_pair_quality(self):
        q = pair_quality([("A", "B"), ("C", "D")], [("B", "A"), ("E", "F")])
        self.assertEqual((q["tp"], q["fp"], q["fn"]), (1, 1, 1))
        self.assertEqual((q["precision"], q["recall"]), (0.5, 0.5))
        self.assertTrue(np.isnan(pair_quality([], [("A", "B")])["precision"]))


class TestValidation(unittest.TestCase):
    def setUp(self):
        self.t = Table(id=["C000001", "C000002", "C000002", "X"],
                       region=["north", "", "mars", "east"],
                       x=[1.0, np.nan, 5.0, -1.0])
        self.rules = {"id format": matches("id", r"C\d{6}"), "id unique": unique("id"),
                      "region known": one_of("region", ["north", "east"]),
                      "region present": not_missing("region"),
                      "x in range": between("x", 0, 10)}

    def test_report(self):
        report = validate(self.t, self.rules, id_column="id")
        self.assertEqual(report.columns, ["rule", "failed", "share", "examples"])
        self.assertEqual(list(report["failed"]), [1, 2, 1, 1, 1])
        self.assertEqual(report["examples"][1], "C000002 C000002")
        self.assertEqual(report["share"][0], 0.25)

    def test_require(self):
        with self.assertRaises(ValidationError) as caught:
            require(self.t, self.rules)
        self.assertIn("id unique", str(caught.exception))
        self.assertIsInstance(caught.exception, ValueError)
        good = self.t.take([0])
        self.assertIs(require(good, self.rules), good)

    def test_bad_rule(self):
        with self.assertRaises(ValueError):
            validate(self.t, {"wrong length": lambda t: np.array([True])})
        with self.assertRaises(ValueError):
            validate(self.t, {"not bool": lambda t: np.ones(t.num_rows)})

    def test_dates(self):
        t = Table(d=np.array(["2019-12-31", "2020-06-01", "NaT"], dtype="datetime64[D]"))
        rule = between("d", np.datetime64("2020-01-01"), np.datetime64("2025-12-31"))
        self.assertEqual(list(rule(t)), [False, True, True])


class TestTextAndLog(unittest.TestCase):
    def test_tokenize(self):
        self.assertEqual(tokenize("Why did my BILL go up?? pls_help"),
                         ["why", "did", "my", "bill", "go", "up", "pls", "help"])
        self.assertEqual(tokenize("Can't log in on my ＴＶ!!"),
                         ["can't", "log", "in", "on", "my", "tv"])
        self.assertEqual(tokenize(""), [])

    def test_keyword_category(self):
        kw = {"cancellation": {"cancel"}, "account": {"account"}}
        out = keyword_category(["please cancel my account", "my account",
                                "hello", "canecl my account"], kw, default="?")
        self.assertEqual(list(out), ["cancellation", "account", "?", "account"])

    def test_cleaning_log(self):
        log = CleaningLog()
        after = log.changed("map", "region", ["N", "north", ""], ["north", "north", ""])
        self.assertEqual(list(after), ["north", "north", ""])
        log.record("drop", "*", np.int64(8), "twice")
        t = log.table()
        self.assertEqual(t.columns, ["step", "column", "rows", "note"])
        self.assertEqual(list(t["rows"]), [1, 8])


class TestRawExports(unittest.TestCase):
    """The chapter's results on write_raw_exports, checked against its truth."""

    @classmethod
    def setUpClass(cls):
        cls.t = read_export()

    def test_dates(self):
        signup = parse_date(self.t["signup_date"])
        self.assertFalse(np.isnat(signup["date"]).any())
        self.assertEqual(set(signup["format"]), set(RAW["date_formats"]))
        slash = parse_date(self.t["signup_date"], formats=("%m/%d/%Y", "%d/%m/%Y"),
                           errors="missing")
        self.assertEqual(int((slash["format"] == "%d/%m/%Y").sum()), 0)
        self.assertGreater(int(slash["ambiguous"].sum()), 0)
        birth = parse_date(self.t["birth_date"])
        self.assertEqual(int(np.isnat(birth["date"]).sum()),
                         int((self.t["birth_date"] == "").sum()))

    def test_money_and_categories(self):
        charge = parse_number(self.t["monthly_charge"])
        self.assertFalse(np.isnan(charge).any())
        paid = parse_number(self.t["total_paid"])
        self.assertEqual(int(np.isnan(paid).sum()), int((self.t["total_paid"] == "").sum()))
        region = map_categories(self.t["region"], REGIONS)
        self.assertEqual(set(region) - {""}, {"north", "south", "east", "west"})
        self.assertEqual(set(normalize_text(self.t["plan"])),
                         {"basic", "standard", "premium"})

    def test_duplicates_against_truth(self):
        repeat = duplicated(self.t)
        self.assertEqual(sorted(self.t["customer_id"][repeat].tolist()),
                         RAW["exact_duplicates"])
        work = self.t.where(~repeat)
        keys = normalize_text(work["name"], accents=False, punctuation=False)
        work = work.with_columns(
            key=np.array([" ".join(sorted(k.split())) for k in keys]),
            email=normalize_text(work["email"]),
            signup=parse_date(work["signup_date"])["date"])
        found = find_duplicates(work, {"key": 1, "email": 1}, block="signup",
                                threshold=0.8, id_column="customer_id")
        q = pair_quality(zip(found["left"], found["right"]), RAW["true_duplicates"])
        self.assertEqual((q["precision"], q["recall"]), (1.0, 1.0))
        names = find_duplicates(work, {"key": 1}, block="signup", threshold=0.8,
                                id_column="customer_id")
        q = pair_quality(zip(names["left"], names["right"]), RAW["true_duplicates"])
        self.assertEqual(q["fn"], 1)  # Patricia entered as Pat
        # The originals have the lower ids, so they are on the left.
        self.assertEqual(sorted(found["left"].tolist()),
                         sorted(a for a, _ in RAW["true_duplicates"]))

    def test_cleaned_values_match_the_company(self):
        t = self.t.where(~duplicated(self.t))
        t = t.where(~np.isin(t["customer_id"], [b for _, b in RAW["true_duplicates"]]))
        self.assertEqual(t.num_rows, 500)
        truth = COMPANY["customers"].join(COMPANY["subscriptions"], on="customer_id")
        both = Table(customer_id=t["customer_id"],
                     signup=parse_date(t["signup_date"])["date"],
                     charge=parse_number(t["monthly_charge"]),
                     region=map_categories(t["region"], REGIONS),
                     zip=np.array([z.zfill(5) if len(z) == 4 else z for z in t["zip"]]))
        both = both.join(truth, on="customer_id")
        self.assertEqual(both.num_rows, 500)
        np.testing.assert_array_equal(both["signup"], both["signup_date"])
        np.testing.assert_allclose(both["charge"], both["monthly_charge"], atol=0.005)
        known = both["region"] != ""
        self.assertTrue((both["region"][known] == both["region_right"][known]).all())
        has_zip = both["zip"] != ""
        self.assertTrue((both["zip"][has_zip] == both["zip_right"][has_zip]).all())


if __name__ == "__main__":
    unittest.main()
