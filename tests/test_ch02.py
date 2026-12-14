"""Tests for Chapter 2: the Table class.

Run it from the folder that contains tests/ and tinyds/:
    python -m unittest tests.test_ch02
"""
import datetime
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyds.table import Table, is_missing  # noqa: E402



def sample():
    """A small table with every kind of column and some missing values."""
    return Table(
        name=["ann", "bob", "cy", "dee", "eve", "fay"],
        region=["north", "south", "north", "", "south", "north"],
        spend=[10.0, np.nan, 30.0, 5.0, 20.0, np.nan],
        visits=[1, 2, 3, 4, 5, 6],
        joined=np.array(["2024-01-05", "2023-06-01", "NaT", "2024-02-01",
                         "2022-12-31", "2023-06-01"], dtype="datetime64[D]"),
        active=[True, False, True, True, False, True],
    )


class TestConstruction(unittest.TestCase):
    def test_columns_and_rows(self):
        t = sample()
        self.assertIsInstance(t, dict)
        self.assertEqual(t.columns, ["name", "region", "spend", "visits", "joined",
                                     "active"])
        self.assertEqual(t.num_rows, 6)
        self.assertEqual(len(t), 6)  # dict semantics: the number of columns
        self.assertEqual(Table(a=[1, 2, 3]).num_rows, 3)
        self.assertEqual(len(Table(a=[1, 2, 3])), 1)
        self.assertEqual(Table().num_rows, 0)
        self.assertEqual(t["name"].dtype.kind, "U")
        self.assertEqual(t["visits"].dtype, np.int64)

    def test_dict_and_keywords_combine(self):
        t = Table({"a": [1, 2]}, b=["x", "y"])
        self.assertEqual(t.columns, ["a", "b"])
        self.assertEqual([k for k, _ in t.items()], ["a", "b"])

    def test_bad_shapes_raise(self):
        with self.assertRaises(ValueError):
            Table(a=[1, 2, 3], b=[1, 2])
        with self.assertRaises(ValueError):
            Table(a=np.zeros((2, 2)))
        t = Table(a=[1, 2])
        with self.assertRaises(ValueError):
            t["b"] = [1, 2, 3]

    def test_none_becomes_missing(self):
        t = Table(x=[1.5, None, 3.0], s=["a", None, "c"])
        self.assertTrue(np.isnan(t["x"][1]))
        self.assertEqual(t["s"].tolist(), ["a", "", "c"])

    def test_from_rows_dicts(self):
        day = datetime.date
        rows = [{"id": 1, "city": "Oslo", "temp": 3.5, "day": day(2024, 1, 2)},
                {"id": 2, "city": None, "temp": None, "day": None},
                {"id": 3, "city": "Rome", "day": day(2024, 1, 4)}]
        t = Table.from_rows(rows)
        self.assertEqual(t.columns, ["id", "city", "temp", "day"])
        self.assertEqual(t["id"].dtype, np.int64)
        self.assertEqual(t["city"].tolist(), ["Oslo", "", "Rome"])
        self.assertEqual(t["temp"].dtype, np.float64)
        self.assertTrue(np.isnan(t["temp"][1]) and np.isnan(t["temp"][2]))
        self.assertEqual(t["day"].dtype, np.dtype("datetime64[D]"))
        self.assertTrue(np.isnat(t["day"][1]))

    def test_from_rows_tuples(self):
        t = Table.from_rows([(1, "a", True), (2, "b", False)],
                            columns=["n", "s", "flag"])
        self.assertEqual(t["n"].tolist(), [1, 2])
        self.assertEqual(t["flag"].dtype, bool)
        with self.assertRaises(ValueError):
            Table.from_rows([(1, 2)])
        with self.assertRaises(ValueError):
            Table.from_rows([(1, 2), (3,)], columns=["a", "b"])

    def test_is_missing(self):
        t = sample()
        self.assertEqual(is_missing(t["spend"]).tolist(),
                         [False, True, False, False, False, True])
        self.assertEqual(is_missing(t["region"]).sum(), 1)
        self.assertEqual(is_missing(t["joined"]).sum(), 1)
        self.assertEqual(is_missing(t["visits"]).sum(), 0)


class TestColumnsAndRows(unittest.TestCase):
    def test_select_drop_rename(self):
        t = sample()
        self.assertEqual(t.select("spend", "name").columns, ["spend", "name"])
        self.assertEqual(t.select(["spend", "name"]).columns, ["spend", "name"])
        self.assertEqual(t.drop("spend", "active").columns,
                         ["name", "region", "visits", "joined"])
        self.assertEqual(t.rename({"spend": "amount"}).columns[2], "amount")
        with self.assertRaises(KeyError):
            t.drop("nope")
        with self.assertRaises(KeyError):
            t.rename({"nope": "x"})
        self.assertIn("spend", t)  # the original is unchanged

    def test_with_column(self):
        t = sample()
        u = t.with_column("double", t["visits"] * 2).with_column("flag", 0)
        self.assertEqual(u["double"].tolist(), [2, 4, 6, 8, 10, 12])
        self.assertEqual(u["flag"].tolist(), [0] * 6)
        self.assertNotIn("double", t)
        v = t.with_columns(a="x", b=np.arange(6))
        self.assertEqual(v["a"].tolist(), ["x"] * 6)
        self.assertEqual(v.columns[-2:], ["a", "b"])
        with self.assertRaises(ValueError):
            t.with_column("bad", [1, 2])

    def test_where_and_take(self):
        t = sample()
        north = t.where(t["region"] == "north")
        self.assertEqual(north["name"].tolist(), ["ann", "cy", "fay"])
        self.assertEqual(t.take([5, 0])["name"].tolist(), ["fay", "ann"])
        with self.assertRaises(ValueError):
            t.where(np.array([1, 0, 1, 0, 1, 0]))
        with self.assertRaises(ValueError):
            t.where(np.array([True, False]))

    def test_row_rows_head(self):
        t = sample()
        row = t.row(2)
        self.assertEqual(row["name"], "cy")
        self.assertIsInstance(row["visits"], int)
        self.assertIsNone(row["joined"])  # NaT becomes None
        self.assertEqual(t.row(0)["joined"], datetime.date(2024, 1, 5))
        self.assertEqual(len(list(t.rows())), 6)
        self.assertEqual(t.head(2).num_rows, 2)
        self.assertEqual(Table.from_rows(list(t.rows())).columns, t.columns)

    def test_copy_and_equals(self):
        t = sample()
        c = t.copy()
        self.assertIsInstance(c, Table)
        self.assertTrue(c.equals(t))  # NaN, "", and NaT compare as equal here
        c["spend"][0] = 99.0
        self.assertEqual(t["spend"][0], 10.0)
        self.assertFalse(c.equals(t))
        self.assertFalse(t.equals(t.select("name")))

    def test_to_matrix(self):
        X = sample().to_matrix(["spend", "visits", "active"])
        self.assertEqual(X.shape, (6, 3))
        self.assertEqual(X.dtype, np.float64)
        self.assertEqual(X[0].tolist(), [10.0, 1.0, 1.0])


class TestSort(unittest.TestCase):
    def test_numeric_missing_last(self):
        t = sample()
        self.assertEqual(t.sort("spend")["name"].tolist(),
                         ["dee", "ann", "eve", "cy", "bob", "fay"])
        self.assertEqual(t.sort("spend", descending=True)["name"].tolist(),
                         ["cy", "eve", "ann", "dee", "bob", "fay"])

    def test_strings_dates_and_stability(self):
        t = sample()
        # "" is missing, so dee goes last; ties keep their original order.
        self.assertEqual(t.sort("region")["name"].tolist(),
                         ["ann", "cy", "fay", "bob", "eve", "dee"])
        self.assertEqual(t.sort("region", descending=True)["name"].tolist(),
                         ["bob", "eve", "ann", "cy", "fay", "dee"])
        self.assertEqual(t.sort("joined")["name"].tolist(),
                         ["eve", "bob", "fay", "ann", "dee", "cy"])

    def test_several_keys(self):
        t = sample()
        out = t.sort(["region", "visits"], descending=[False, True])
        self.assertEqual(out["name"].tolist(),
                         ["fay", "cy", "ann", "eve", "bob", "dee"])


class TestGroup(unittest.TestCase):
    def test_aggregates_skip_missing(self):
        g = sample().group("region", n=("name", "size"), spent=("spend", "count"),
                           total=("spend", "sum"), mean=("spend", "mean"),
                           visits=("visits", "sum"))
        self.assertEqual(g["region"].tolist(), ["", "north", "south"])
        self.assertEqual(g["n"].tolist(), [1, 3, 2])
        self.assertEqual(g["spent"].tolist(), [1, 2, 1])
        self.assertEqual(g["total"].tolist(), [5.0, 40.0, 20.0])
        self.assertEqual(g["mean"].tolist(), [5.0, 20.0, 20.0])
        self.assertEqual(g["visits"].tolist(), [4.0, 10.0, 7.0])

    def test_all_missing_group(self):
        t = Table(k=["a", "a", "b"], x=[np.nan, np.nan, 2.0])
        g = t.group("k", mean=("x", "mean"), total=("x", "sum"), med=("x", "median"),
                    lo=("x", "min"), sd=("x", "std"))
        self.assertTrue(np.isnan(g["mean"][0]) and np.isnan(g["med"][0]))
        self.assertEqual(g["total"].tolist(), [0.0, 2.0])
        self.assertTrue(np.isnan(g["lo"][0]))
        self.assertTrue(np.isnan(g["sd"][1]))  # one value: no sample sd

    def test_other_aggregates(self):
        t = sample()
        g = t.group("region", med=("spend", "median"), lo=("name", "min"),
                    hi=("joined", "max"), sd=("visits", "std"),
                    kinds=("active", "nunique"), first=("name", "first"),
                    span=("visits", lambda v: v.max() - v.min()))
        north = g.row(1)
        self.assertEqual(north["med"], 20.0)
        self.assertEqual(north["lo"], "ann")
        self.assertEqual(north["hi"], datetime.date(2024, 1, 5))
        self.assertAlmostEqual(north["sd"], np.std([1, 3, 6], ddof=1))
        self.assertEqual(north["kinds"], 1)
        self.assertEqual(north["first"], "ann")
        self.assertEqual(north["span"], 5)
        with self.assertRaises(ValueError):
            t.group("region", x=("spend", "mode"))

    def test_several_keys_sorted(self):
        t = Table(a=["y", "x", "y", "x", "x"], b=[2, 1, 1, 1, 2], v=[1.0, 2, 3, 4, 5])
        g = t.group(["a", "b"], total=("v", "sum"))
        self.assertEqual(list(zip(g["a"], g["b"])),
                         [("x", 1), ("x", 2), ("y", 1), ("y", 2)])
        self.assertEqual(g["total"].tolist(), [6.0, 5.0, 3.0, 1.0])

    def test_empty(self):
        g = Table(k=np.array([], dtype=str), v=np.array([])).group("k", s=("v", "sum"))
        self.assertEqual(g.num_rows, 0)


class TestJoin(unittest.TestCase):
    def setUp(self):
        self.orders = Table(order=[1, 2, 3, 4, 5], cust=["a", "b", "a", "z", ""],
                            amount=[5.0, 7.0, 9.0, 1.0, 2.0])
        self.people = Table(cust=["a", "b", "c"], age=[30, 40, 50],
                            city=["Oslo", "Rome", "Lima"],
                            since=np.array(["2020-01-01", "2021-01-01", "2022-01-01"],
                                           dtype="datetime64[D]"))

    def test_inner_many_to_one(self):
        j = self.orders.join(self.people, on="cust")
        self.assertEqual(j["order"].tolist(), [1, 2, 3])
        self.assertEqual(j["age"].tolist(), [30, 40, 30])
        self.assertEqual(j["age"].dtype, np.int64)  # nothing missing, so still int

    def test_left_fills_missing(self):
        j = self.orders.join(self.people, on="cust", how="left")
        self.assertEqual(j["order"].tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(j["age"].dtype, np.float64)
        self.assertTrue(np.isnan(j["age"][3]) and np.isnan(j["age"][4]))
        self.assertEqual(j["city"].tolist(), ["Oslo", "Rome", "Oslo", "", ""])
        self.assertTrue(np.isnat(j["since"][3]))
        self.assertEqual(j["since"].dtype, np.dtype("datetime64[D]"))

    def test_missing_keys_never_match(self):
        left = Table(k=[1.0, np.nan], v=[1, 2])
        right = Table(k=[np.nan, 1.0], w=[10, 20])
        self.assertEqual(left.join(right, on="k")["w"].tolist(), [20])
        self.assertEqual(self.orders.join(Table(cust=[""], x=[1]), on="cust").num_rows,
                         0)

    def test_many_to_many_and_suffix(self):
        left = Table(k=["a", "a", "b"], v=[1, 2, 3])
        right = Table(k=["a", "a", "b", "c"], v=[10, 20, 30, 40])
        j = left.join(right, on="k")
        self.assertEqual(j.columns, ["k", "v", "v_right"])
        self.assertEqual(list(zip(j["v"], j["v_right"])),
                         [(1, 10), (1, 20), (2, 10), (2, 20), (3, 30)])
        self.assertIn("v_r", left.join(right, on="k", suffix="_r"))

    def test_several_keys_and_bad_how(self):
        left = Table(a=["x", "x", "y"], b=[1, 2, 1], v=[1, 2, 3])
        right = Table(a=["x", "y"], b=[2, 1], w=["p", "q"])
        j = left.join(right, on=["a", "b"], how="left")
        self.assertEqual(j["w"].tolist(), ["", "p", "q"])
        with self.assertRaises(ValueError):
            left.join(right, on="a", how="outer")

    def test_empty_right_side(self):
        empty = Table(cust=np.array([], dtype=str), age=np.array([], dtype=int))
        j = self.orders.join(empty, on="cust", how="left")
        self.assertEqual(j.num_rows, 5)
        self.assertTrue(np.isnan(j["age"]).all())


class TestDisplay(unittest.TestCase):
    def test_repr_is_short(self):
        text = repr(Table(x=np.arange(100000.0), s=np.full(100000, "a")))
        self.assertTrue(text.startswith("Table: 100,000 rows x 2 columns"))
        self.assertIn("x  float64", text)
        self.assertIn("s  str", text)
        self.assertLess(len(text), 200)

    def test_format(self):
        text = sample().format(3)
        lines = text.splitlines()
        self.assertEqual(len(lines), 6)
        self.assertTrue(lines[0].startswith("name  region  spend"))
        self.assertEqual(set(lines[1].replace(" ", "")), {"-"})
        self.assertIn("NaN", lines[3])
        self.assertEqual(lines[-1], "... (3 more rows)")
        self.assertNotIn("more rows", sample().format(10))
        # Numbers are right-aligned under their headers.
        self.assertEqual(lines[2].index("10") + 2, lines[0].index("spend") + 5)


class TestEquals(unittest.TestCase):

    def test_string_width_does_not_matter(self):
        # A subset of a table keeps its string dtype width (<U5), while a
        # round trip through a file may produce a narrower one (<U3).
        narrow = Table(region=np.array(["n", "sth"]), x=[1.0, np.nan])
        wide = Table(region=np.array(["n", "sth"], dtype="<U9"), x=[1.0, np.nan])
        self.assertTrue(narrow.equals(wide))
        self.assertTrue(sample().equals(sample()))

    def test_differences_are_detected(self):
        a = Table(region=np.array(["n", "s"]), x=[1.0, 2.0])
        self.assertFalse(a.equals(Table(region=np.array(["n", "w"]), x=[1.0, 2.0])))
        self.assertFalse(a.equals(Table(region=np.array(["n", "s"]), x=[1, 2])))
        self.assertFalse(a.equals(Table(x=[1.0, 2.0], region=np.array(["n", "s"]))))


if __name__ == "__main__":
    unittest.main()
