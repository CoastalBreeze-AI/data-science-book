"""Tests for Chapter 5: moving Tables in and out of SQLite.

Run it from the folder that contains tests/ and tinyds/:
    python -m unittest tests.test_ch05
"""
import os
import sqlite3
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyds.data import make_company  # noqa: E402
from tinyds.sql import (COMPANY_FOREIGN_KEYS, COMPANY_KEYS,  # noqa: E402
                        company_database, describe_schema, explain, query,
                        sqlite_type, to_sqlite)
from tinyds.table import Table  # noqa: E402


def sample():
    """A small table with every kind of column and some missing values."""
    return Table(
        name=["ann", "bob", "cy", "dee"],
        region=["north", "", "north", "south"],
        spend=[10.0, np.nan, 30.5, 5.0],
        visits=[1, 2, 3, 4],
        joined=np.array(["2024-01-05", "NaT", "2023-06-01", "2022-12-31"],
                        dtype="datetime64[D]"),
        active=[True, False, True, True],
        zip=["01701", "02134", "", "94087"],
    )


class TestTypes(unittest.TestCase):
    def test_declared_types(self):
        t = sample()
        self.assertEqual(sqlite_type(t["spend"]), "REAL")
        self.assertEqual(sqlite_type(t["visits"]), "INTEGER")
        self.assertEqual(sqlite_type(t["active"]), "INTEGER")
        self.assertEqual(sqlite_type(t["name"]), "TEXT")
        self.assertEqual(sqlite_type(t["joined"]), "DATE")

    def test_missing_values_become_null(self):
        conn = to_sqlite({"t": sample()})
        self.addCleanup(conn.close)
        row = conn.execute("SELECT region, spend, joined, zip FROM t "
                           "WHERE name = 'bob'").fetchone()
        self.assertEqual(row, (None, None, None, "02134"))
        self.assertEqual(conn.execute("SELECT typeof(joined) FROM t "
                                      "WHERE name = 'ann'").fetchone()[0], "text")
        self.assertEqual(conn.execute("SELECT joined FROM t WHERE name = 'ann'")
                         .fetchone()[0], "2024-01-05")

    def test_round_trip(self):
        t = sample()
        conn = to_sqlite({"t": t})
        self.addCleanup(conn.close)
        back = query(conn, "SELECT * FROM t")
        self.assertTrue(back.drop("active").equals(t.drop("active")))
        # SQLite has no boolean type, so booleans come back as 0 and 1.
        self.assertEqual(back["active"].dtype, np.int64)
        self.assertEqual(back["active"].tolist(), [1, 0, 1, 1])
        self.assertEqual(back["zip"].tolist(), ["01701", "02134", "", "94087"])

    def test_result_types(self):
        conn = sqlite3.connect(":memory:")
        self.addCleanup(conn.close)
        r = query(conn, "SELECT 1 AS i, 1.5 AS f, 'x' AS s, '2024-02-29' AS d, "
                        "NULL AS n, date('2024-01-31', '+1 day') AS d2")
        self.assertEqual(r["i"].dtype, np.int64)
        self.assertEqual(r["f"].dtype, np.float64)
        self.assertEqual(r["s"].dtype.kind, "U")
        self.assertEqual(r["d"].dtype, np.dtype("datetime64[D]"))
        self.assertEqual(r["d2"][0], np.datetime64("2024-02-01"))
        self.assertTrue(np.isnan(r["n"][0]))
        kept = query(conn, "SELECT '2024-02-29' AS d", parse_dates=False)
        self.assertEqual(kept["d"].dtype.kind, "U")

    def test_nulls_in_results(self):
        conn = to_sqlite({"t": sample()})
        self.addCleanup(conn.close)
        r = query(conn, "SELECT visits, CASE WHEN visits > 2 THEN visits END AS big, "
                        "region, joined FROM t ORDER BY visits")
        self.assertEqual(r["visits"].dtype, np.int64)
        self.assertEqual(r["big"].dtype, np.float64)
        self.assertTrue(np.isnan(r["big"][:2]).all())
        self.assertEqual(r["region"].tolist(), ["north", "", "north", "south"])
        self.assertTrue(np.isnat(r["joined"][1]))

    def test_mixed_and_non_date_text(self):
        conn = sqlite3.connect(":memory:")
        self.addCleanup(conn.close)
        conn.execute("CREATE TABLE m (v)")
        conn.executemany("INSERT INTO m VALUES (?)", [(1,), ("a",), (None,)])
        self.assertEqual(query(conn, "SELECT v FROM m")["v"].tolist(), ["1", "a", ""])
        r = query(conn, "SELECT '2024-03' AS month, '2024-03-05x' AS odd")
        self.assertEqual(r["month"].dtype.kind, "U")
        self.assertEqual(r["odd"].dtype.kind, "U")


class TestQuery(unittest.TestCase):
    def setUp(self):
        self.conn = to_sqlite({"t": sample()})
        self.addCleanup(self.conn.close)

    def test_parameters(self):
        r = query(self.conn, "SELECT name FROM t WHERE visits >= ? AND region = ?",
                  (2, "north"))
        self.assertEqual(r["name"].tolist(), ["cy"])
        # A parameter is data, never SQL.
        r = query(self.conn, "SELECT name FROM t WHERE name = ?", ("x' OR '1'='1",))
        self.assertEqual(r.num_rows, 0)

    def test_empty_result_keeps_columns(self):
        r = query(self.conn, "SELECT name, spend FROM t WHERE visits > 99")
        self.assertEqual(r.columns, ["name", "spend"])
        self.assertEqual(r.num_rows, 0)

    def test_statement_without_rows(self):
        r = query(self.conn, "CREATE TABLE u (x INTEGER)")
        self.assertEqual(r.columns, [])

    def test_repeated_names_raise(self):
        with self.assertRaises(ValueError):
            query(self.conn, "SELECT a.name, b.name FROM t AS a JOIN t AS b "
                             "ON a.visits = b.visits")

    def test_group_matches_table(self):
        t = sample()
        r = query(self.conn, "SELECT region, COUNT(*) AS n, SUM(spend) AS total "
                             "FROM t WHERE region IS NOT NULL GROUP BY region")
        g = t.where(t["region"] != "").group("region", n=("spend", "size"),
                                              total=("spend", "sum"))
        self.assertEqual(r["region"].tolist(), g["region"].tolist())
        self.assertEqual(r["n"].tolist(), g["n"].tolist())
        np.testing.assert_allclose(r["total"], g["total"])


class TestKeysAndSchema(unittest.TestCase):
    def setUp(self):
        self.conn = to_sqlite(
            {"parents": Table(pid=["a", "b"]),
             "kids": Table(kid=[1, 2, 3], pid=["a", "a", "b"])},
            primary_keys={"parents": "pid", "kids": "kid"},
            foreign_keys={"kids": [("pid", "parents", "pid")]})
        self.addCleanup(self.conn.close)

    def test_primary_key_enforced(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.conn.execute("INSERT INTO parents VALUES ('a')")
        with self.assertRaises(sqlite3.IntegrityError):
            self.conn.execute("INSERT INTO parents VALUES (NULL)")

    def test_foreign_key_enforced(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.conn.execute("INSERT INTO kids VALUES (4, 'zzz')")

    def test_bad_reference_rolls_back_the_load(self):
        conn = sqlite3.connect(":memory:")
        self.addCleanup(conn.close)
        with self.assertRaises(sqlite3.IntegrityError):
            to_sqlite({"parents": Table(pid=["a"]),
                       "kids": Table(kid=[1, 2], pid=["a", "nope"])}, conn,
                      primary_keys={"parents": "pid"},
                      foreign_keys={"kids": [("pid", "parents", "pid")]})
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM kids").fetchone()[0], 0)

    def test_describe_schema(self):
        s = describe_schema(self.conn)
        self.assertEqual(s.columns, ["table", "column", "type", "key", "references",
                                     "rows"])
        self.assertEqual(s["table"].tolist(), ["parents", "kids", "kids"])
        self.assertEqual(s["key"].tolist(), ["PK", "PK", ""])
        self.assertEqual(s["references"].tolist(), ["", "", "parents.pid"])
        self.assertEqual(s["rows"].tolist(), [2, 3, 3])

    def test_explain_shows_index(self):
        sql = "SELECT * FROM kids WHERE pid = ?"
        self.assertIn("SCAN", explain(self.conn, sql, ("a",)))
        self.conn.execute("CREATE INDEX kids_pid ON kids (pid)")
        self.assertIn("INDEX kids_pid", explain(self.conn, sql, ("a",)))
        # The plan must follow the schema, not a cached statement.
        self.conn.execute("DROP INDEX kids_pid")
        self.assertNotIn("kids_pid", explain(self.conn, sql, ("a",)))


class TestCompanyDatabase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.company = make_company()
        cls.conn = company_database(cls.company)

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()

    def test_every_table_round_trips(self):
        for name, table in self.company.items():
            with self.subTest(table=name):
                back = query(self.conn, f'SELECT * FROM "{name}"')
                self.assertTrue(back.equals(table))

    def test_keys(self):
        s = describe_schema(self.conn)
        self.assertEqual(sorted(set(s["table"].tolist())), sorted(COMPANY_KEYS))
        refs = s.where(s["references"] != "")
        self.assertEqual(sorted(refs["table"].tolist()), sorted(COMPANY_FOREIGN_KEYS))
        fk = self.conn.execute("PRAGMA foreign_key_check").fetchall()
        self.assertEqual(fk, [])

    def test_known_numbers(self):
        def one(sql):
            return self.conn.execute(sql).fetchone()[0]
        self.assertEqual(one("SELECT COUNT(*) FROM subscriptions "
                             "WHERE end_date IS NULL"), 6158)
        self.assertEqual(one("SELECT COUNT(*) FROM invoices WHERE paid_date IS NULL"),
                         2672)
        self.assertEqual(round(one("SELECT SUM(amount) FROM invoices "
                                   "WHERE invoice_date LIKE '2025%'")), 3492472)
        years = query(self.conn, "SELECT strftime('%Y', signup_date) AS y, "
                                 "COUNT(*) AS n FROM customers GROUP BY y")
        self.assertEqual(years["n"].tolist(), [1580, 1952, 2419, 3230, 3710, 4665])

    def test_running_total_matches_daily_active(self):
        r = query(self.conn, "SELECT date, SUM(signups - cancellations) "
                             "OVER (ORDER BY date) AS running, active FROM daily")
        self.assertTrue(np.array_equal(r["running"], r["active"]))

    def test_monthly_active_matches_daily(self):
        # Active at the end of a day: signed up by then and not ended by then.
        r = query(self.conn, """
            SELECT d.date, d.active,
                   (SELECT COUNT(*) FROM subscriptions AS s
                    WHERE s.start_date <= d.date
                      AND (s.end_date IS NULL OR s.end_date > d.date)) AS counted
            FROM daily AS d WHERE d.date IN ('2022-05-31', '2025-11-30')""")
        self.assertTrue(np.array_equal(r["active"], r["counted"]))


if __name__ == "__main__":
    unittest.main()
