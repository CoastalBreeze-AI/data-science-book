"""Chapter 5 lab: Listings 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 5.9, 5.10, 5.11, 5.12, 5.13, 5.14, 5.15, 5.16, 5.17, 5.18, 5.22, 5.23, 5.24, 5.25, 5.26, 5.27.

Generated from the chapter by tools/listings.py, so it matches the printed
code; regenerate it rather than editing it. Run it from the book's root
folder, so that figures are written to Figures/, for example:
    python "Instructor Materials/Labs/labs/ch05_database_lab.py"
"""
import os
import sys

# Make tinyds, in the folder above this one, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 5.1 ----
import numpy as np

from tinyds.sql import company_database, describe_schema, query

# make_company(seed=0), loaded into SQLite in memory
conn = company_database()
print(query(conn, "SELECT sqlite_version() AS version").row(0))
schema = describe_schema(conn)
schema.where(np.isin(schema["table"], ["customers", "invoices"])).show(20)


# ---- Listing 5.2 ----
import sqlite3


def attempt(sql):
    """Runs one statement and reports whether SQLite accepted it."""
    try:
        # commit if it works, roll back if it doesn't
        with conn:
            conn.execute(sql)
        print("accepted:", sql)
    except sqlite3.IntegrityError as error:
        print("refused: ", error)


attempt("INSERT INTO customers (customer_id, name) VALUES ('C000001', 'Copy')")
attempt("INSERT INTO customers (customer_id, name) VALUES (NULL, 'Nobody')")
attempt("INSERT INTO invoices VALUES ('I9999999', 'C999999', '2025-12-01', 30, NULL)")

# Declared types are only suggestions in SQLite. See what
# INTEGER does to a zip.
scratch = sqlite3.connect(":memory:")
scratch.execute("CREATE TABLE t (zip_integer INTEGER, zip_text TEXT)")
scratch.execute("INSERT INTO t VALUES ('01701', '01701')")
query(scratch, """SELECT zip_integer, typeof(zip_integer) AS stored_as,
                         zip_text, typeof(zip_text) AS stored_as_too
                  FROM t""").show()


# ---- Listing 5.3 ----
query(conn, """
    SELECT customer_id, plan, monthly_charge,
           ROUND(12 * monthly_charge, 2) AS per_year,
           CASE WHEN monthly_charge < 40 THEN 'under 40'
                WHEN monthly_charge < 70 THEN '40 to 70'
                ELSE '70 and up'
           END AS price_band
    FROM subscriptions
    WHERE contract = ? AND payment_method = ?
    ORDER BY monthly_charge DESC
    LIMIT 5
""", ("two-year", "electronic")).show()


# ---- Listing 5.4 ----
query(conn, """
    SELECT COUNT(*) AS customers,
           SUM(end_date >= '2025-07-01') AS ended_after,
           SUM(NOT (end_date >= '2025-07-01')) AS ended_before,
           SUM(end_date IS NULL) AS still_active,
           (SELECT COUNT(*) FROM subscriptions WHERE end_date = NULL) AS equals_null
    FROM subscriptions
""").show()


# ---- Listing 5.5 ----
query(conn, """
    SELECT plan,
           COUNT(*) AS customers,
           COUNT(end_date) AS ended,
           ROUND(AVG(end_date IS NOT NULL), 3) AS share_ended,
           ROUND(AVG(monthly_charge), 2) AS mean_charge,
           MIN(monthly_charge) AS lowest,
           MAX(monthly_charge) AS highest
    FROM subscriptions
    GROUP BY plan
    ORDER BY mean_charge
""").show()


# ---- Listing 5.6 ----
query(conn, """
    SELECT strftime('%Y', signup_date) AS year, COUNT(*) AS signups
    FROM customers
    GROUP BY year
""").show()
query(conn, """
    SELECT region, zip, COUNT(*) AS customers
    FROM customers
    GROUP BY region, zip
    HAVING COUNT(*) < 250
    ORDER BY customers
""").show()


# ---- Listing 5.7 ----
query(conn, """
    SELECT s.plan,
           COUNT(*) AS invoices,
           CAST(ROUND(SUM(i.amount)) AS INTEGER) AS revenue,
           ROUND(AVG(i.amount), 2) AS mean_invoice
    FROM invoices AS i
    JOIN subscriptions AS s ON s.customer_id = i.customer_id
    WHERE i.invoice_date BETWEEN '2025-01-01' AND '2025-12-31'
    GROUP BY s.plan
    ORDER BY revenue DESC
""").show()


# ---- Listing 5.8 ----
query(conn, """
    SELECT CASE WHEN n >= 3 THEN '3 or more' ELSE CAST(n AS TEXT) END AS tickets,
           COUNT(*) AS customers
    FROM (SELECT c.customer_id, COUNT(t.ticket_id) AS n
          FROM customers AS c
          LEFT JOIN tickets AS t ON t.customer_id = c.customer_id
          GROUP BY c.customer_id)
    GROUP BY tickets
""").show()


# ---- Listing 5.9 ----
from tinyds.sql import to_sqlite
from tinyds.table import Table

toy = to_sqlite({
    "customers": Table(customer_id=["A", "B"]),
    "invoices": Table(customer_id=["A", "A", "A", "B"],
                      amount=[10.0, 10.0, 10.0, 20.0]),
    "tickets": Table(customer_id=["A", "A", "B"], category=["billing"] * 3),
})
print("fanned out")
query(toy, """
    SELECT c.customer_id, SUM(i.amount) AS billed, COUNT(t.category) AS tickets
    FROM customers AS c
    LEFT JOIN invoices AS i ON i.customer_id = c.customer_id
    LEFT JOIN tickets AS t ON t.customer_id = c.customer_id
    GROUP BY c.customer_id
""").show()
print("aggregated first")
query(toy, """
    SELECT c.customer_id, i.billed, t.tickets
    FROM customers AS c
    LEFT JOIN (SELECT customer_id, SUM(amount) AS billed
               FROM invoices GROUP BY customer_id) AS i
           ON i.customer_id = c.customer_id
    LEFT JOIN (SELECT customer_id, COUNT(*) AS tickets
               FROM tickets GROUP BY customer_id) AS t
           ON t.customer_id = c.customer_id
""").show()


# ---- Listing 5.10 ----
never_billed = {
    "NOT EXISTS": """SELECT COUNT(*) AS n FROM customers AS c
                     WHERE NOT EXISTS (SELECT 1 FROM invoices AS i
                                       WHERE i.customer_id = c.customer_id)""",
    "LEFT JOIN ... IS NULL": """SELECT COUNT(*) AS n FROM customers AS c
                     LEFT JOIN invoices AS i ON i.customer_id = c.customer_id
                     WHERE i.invoice_id IS NULL""",
    "NOT IN": """SELECT COUNT(*) AS n FROM customers
                 WHERE customer_id NOT IN (SELECT customer_id FROM invoices)""",
    "NOT IN, one NULL": """SELECT COUNT(*) AS n FROM customers
                 WHERE customer_id NOT IN (SELECT customer_id FROM invoices
                                           UNION ALL SELECT NULL)""",
}
for name, sql in never_billed.items():
    print(f"{name:<22} {query(conn, sql)['n'][0]:5d}")
query(conn, """
    SELECT CASE WHEN s.end_date IS NULL THEN 'active' ELSE 'ended' END AS status,
           COUNT(*) AS never_billed
    FROM customers AS c
    JOIN subscriptions AS s ON s.customer_id = c.customer_id
    WHERE NOT EXISTS (SELECT 1 FROM invoices AS i WHERE i.customer_id = c.customer_id)
    GROUP BY status
""").show()


# ---- Listing 5.11 ----
query(conn, """
    SELECT a.category,
           COUNT(*) AS tickets,
           SUM(EXISTS (SELECT 1 FROM tickets AS b
                       WHERE b.customer_id = a.customer_id
                         AND b.opened > a.opened
                         AND b.opened <= date(a.opened, '+7 days'))) AS followed_up
    FROM tickets AS a
    GROUP BY a.category
""").show()


# ---- Listing 5.12 ----
query(conn, """
    SELECT plan,
           COUNT(*) AS customers,
           SUM(monthly_charge > (SELECT AVG(monthly_charge)
                                 FROM subscriptions)) AS above_overall,
           SUM(monthly_charge > (SELECT AVG(monthly_charge) FROM subscriptions AS p
                                 WHERE p.plan = s.plan)) AS above_own_plan
    FROM subscriptions AS s
    GROUP BY plan
""").show()


# ---- Listing 5.13 ----
query(conn, """
    WITH billed AS (
        SELECT customer_id, COUNT(*) AS invoices, SUM(amount) AS total
        FROM invoices
        GROUP BY customer_id
    ),
    ended AS (
        SELECT s.contract, b.invoices, b.total
        FROM subscriptions AS s
        JOIN billed AS b ON b.customer_id = s.customer_id
        WHERE s.end_date IS NOT NULL
    )
    SELECT contract,
           COUNT(*) AS customers,
           ROUND(AVG(invoices), 1) AS mean_invoices,
           ROUND(AVG(total), 2) AS mean_lifetime_revenue
    FROM ended
    GROUP BY contract
""").show()


# ---- Listing 5.14 ----
query(conn, """
    WITH ranked AS (
        SELECT customer_id, category,
               ROW_NUMBER() OVER (PARTITION BY customer_id
                                  ORDER BY opened, ticket_id) AS k
        FROM tickets
    )
    SELECT category,
           COUNT(*) AS first_tickets,
           ROUND(1.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 3) AS share
    FROM ranked
    WHERE k = 1
    GROUP BY category
    ORDER BY first_tickets DESC
""").show()


# ---- Listing 5.15 ----
monthly = query(conn, """
    WITH flows AS (
        SELECT date(date, 'start of month') AS month,
               SUM(signups) AS signups, SUM(cancellations) AS cancellations
        FROM daily
        GROUP BY month
    )
    SELECT month, signups, cancellations,
           SUM(signups - cancellations) OVER (ORDER BY month) AS active_at_end,
           signups - LAG(signups) OVER (ORDER BY month) AS change_in_signups
    FROM flows
""")
print(repr(monthly))
monthly.where(monthly["month"] >= np.datetime64("2025-07-01")).show()


# ---- Listing 5.16 ----
from tinyds.sql import explain

lookup = "SELECT COUNT(*), SUM(amount) FROM invoices WHERE customer_id = ?"
print(explain(conn, lookup, ("C000042",)))
conn.execute("CREATE INDEX invoices_by_customer ON invoices (customer_id)")
print(explain(conn, lookup, ("C000042",)))
print(explain(conn, """
    SELECT c.region, SUM(i.amount)
    FROM customers AS c JOIN invoices AS i ON i.customer_id = c.customer_id
    GROUP BY c.region"""))


# ---- Listing 5.17 ----
def invoice_count():
    return query(conn, "SELECT COUNT(*) AS n FROM invoices")["n"][0]


print("before:", invoice_count())
try:
    with conn:
        conn.execute("INSERT INTO invoices VALUES "
                     "('I9000001', 'C000001', '2026-01-05', 30.0, NULL)")
        print("inside the transaction:", invoice_count())
        conn.execute("INSERT INTO invoices VALUES "
                     "('I9000002', 'C999999', '2026-01-05', 30.0, NULL)")
except sqlite3.IntegrityError as error:
    print("rolled back:", error)
print("after:", invoice_count())


# ---- Listing 5.18 ----
import time

from tinyds.data import make_company

company = make_company()

start = time.perf_counter()
in_sql = query(conn, """
    SELECT c.region, COUNT(*) AS invoices, SUM(i.amount) AS revenue
    FROM invoices AS i JOIN customers AS c ON c.customer_id = i.customer_id
    WHERE i.invoice_date >= '2025-01-01'
    GROUP BY c.region
    ORDER BY c.region
""")
sql_seconds = time.perf_counter() - start

start = time.perf_counter()
invoices = company["invoices"]
recent = invoices.where(invoices["invoice_date"] >= np.datetime64("2025-01-01"))
with_region = recent.join(company["customers"].select("customer_id", "region"),
                          on="customer_id")
in_table = with_region.group("region", invoices=("amount", "size"),
                             revenue=("amount", "sum"))
table_seconds = time.perf_counter() - start

in_sql.with_column("revenue", np.round(in_sql["revenue"]).astype(int)).show()
print("same regions and counts:", in_sql.select("region", "invoices").equals(
    in_table.select("region", "invoices")))
print("largest revenue difference:",
      np.abs(in_sql["revenue"] - in_table["revenue"]).max())
print(f"SQL {sql_seconds:.3f} s, Table {table_seconds:.3f} s")


# ---- Listing 5.22 ----
active = query(conn, """
    WITH RECURSIVE months(month) AS (
        SELECT '2020-02-01'
        UNION ALL
        SELECT date(month, '+1 month') FROM months WHERE month < '2025-12-01'
    ),
    at_start AS (
        SELECT m.month, COUNT(s.customer_id) AS active_at_start
        FROM months AS m
        LEFT JOIN subscriptions AS s
          ON s.start_date < m.month
         AND (s.end_date IS NULL OR s.end_date >= m.month)
        GROUP BY m.month
    ),
    during AS (
        SELECT month, COUNT(*) AS active_during FROM usage GROUP BY month
    )
    SELECT a.month, a.active_at_start, d.active AS daily_check, u.active_during
    FROM at_start AS a
    JOIN daily AS d ON d.date = date(a.month, '-1 day')
    JOIN during AS u ON u.month = a.month
""")
print("start-of-month counts match daily:",
      np.array_equal(active["active_at_start"], active["daily_check"]))
january = active["month"].astype("datetime64[M]").astype(int) % 12 == 0
active.where(january | (active["month"] == np.datetime64("2025-12-01"))).show()


# ---- Listing 5.23 ----
query(conn, """
    SELECT date(i.invoice_date, 'start of month') AS month,
           CAST(ROUND(SUM(CASE WHEN s.plan = 'basic' THEN i.amount END)) AS INTEGER)
               AS basic,
           CAST(ROUND(SUM(CASE WHEN s.plan = 'standard' THEN i.amount END)) AS INTEGER)
               AS standard,
           CAST(ROUND(SUM(CASE WHEN s.plan = 'premium' THEN i.amount END)) AS INTEGER)
               AS premium,
           CAST(ROUND(SUM(i.amount)) AS INTEGER) AS total
    FROM invoices AS i
    JOIN subscriptions AS s ON s.customer_id = i.customer_id
    WHERE i.invoice_date >= '2025-01-01'
    GROUP BY month
""").show(12)


# ---- Listing 5.24 ----
query(conn, """
    SELECT date(start_date, 'start of month') AS cohort,
           COUNT(*) AS customers,
           ROUND(AVG(end_date IS NULL OR end_date > date(start_date, '+1 month')), 3)
               AS m1,
           ROUND(AVG(end_date IS NULL OR end_date > date(start_date, '+3 months')), 3)
               AS m3,
           ROUND(AVG(end_date IS NULL OR end_date > date(start_date, '+6 months')), 3)
               AS m6,
           ROUND(AVG(end_date IS NULL OR end_date > date(start_date, '+12 months')), 3)
               AS m12
    FROM subscriptions
    WHERE start_date BETWEEN '2024-01-01' AND '2024-12-31'
    GROUP BY cohort
""").show(12)


# ---- Listing 5.25 ----
query(conn, """
    SELECT s.customer_id, s.contract, s.end_date,
           COUNT(t.ticket_id) AS tickets_90d,
           SUM(t.category = 'cancellation') AS cancellation,
           SUM(t.category <> 'cancellation') AS other
    FROM subscriptions AS s
    JOIN tickets AS t
      ON t.customer_id = s.customer_id
     AND t.opened >= date(s.end_date, '-90 days') AND t.opened < s.end_date
    GROUP BY s.customer_id
    ORDER BY tickets_90d DESC, s.customer_id
    LIMIT 5
""").show()


# ---- Listing 5.26 ----
query(conn, """
    SELECT s.payment_method,
           COUNT(*) AS invoices,
           SUM(i.paid_date IS NULL) AS unpaid,
           SUM(julianday(i.paid_date) - julianday(i.invoice_date) > 30) AS paid_late,
           ROUND(AVG(i.paid_date IS NULL
                     OR julianday(i.paid_date) - julianday(i.invoice_date) > 30), 4)
               AS share_not_in_30
    FROM invoices AS i
    JOIN subscriptions AS s ON s.customer_id = i.customer_id
    WHERE i.invoice_date <= '2025-11-30'
    GROUP BY s.payment_method
    ORDER BY share_not_in_30 DESC
""").show()


# ---- Listing 5.27 ----
wrong = query(conn, """
    SELECT s.contract, SUM(i.amount) AS revenue, COUNT(t.ticket_id) AS tickets
    FROM subscriptions AS s
    LEFT JOIN invoices AS i ON i.customer_id = s.customer_id
    LEFT JOIN tickets AS t ON t.customer_id = s.customer_id
    GROUP BY s.contract
""")
right = query(conn, """
    WITH billed AS (SELECT customer_id, SUM(amount) AS revenue
                    FROM invoices GROUP BY customer_id),
         contacts AS (SELECT customer_id, COUNT(*) AS tickets
                      FROM tickets GROUP BY customer_id)
    SELECT s.contract, SUM(b.revenue) AS revenue, SUM(c.tickets) AS tickets
    FROM subscriptions AS s
    LEFT JOIN billed AS b ON b.customer_id = s.customer_id
    LEFT JOIN contacts AS c ON c.customer_id = s.customer_id
    GROUP BY s.contract
""")
total = query(conn, "SELECT SUM(amount) AS revenue FROM invoices")["revenue"][0]
for name, result in [("fanned out", wrong), ("aggregated first", right)]:
    print(f"{name:<17} revenue {result['revenue'].sum():14,.2f}  "
          f"tickets {result['tickets'].sum():9,.0f}")
print(f"{'invoices table':<17} revenue {total:14,.2f}")
