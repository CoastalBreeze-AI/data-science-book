"""Moving Tables in and out of SQLite (Chapter 5).

SQLite stores five kinds of value: NULL, INTEGER, REAL, TEXT, and BLOB. A
Table has its own conventions for missing values (NaN, "", and NaT), so
every value crosses the boundary through one of two conversions:

    Table column          SQLite column         back in a query result
    float64, NaN          REAL, NULL            float64, NaN
    int64 or bool         INTEGER               int64 (float64 if NULLs)
    str, ""               TEXT, NULL            str, ""
    datetime64[D], NaT    DATE (ISO text), NULL datetime64[D], NaT

SQLite has no date type. Dates are stored as ISO 8601 text ("2024-03-05"),
which sorts in date order and works with SQLite's date functions. A query
result can't say which columns are dates, so query() treats a text column
as a date column when every non-NULL value in it looks like an ISO date.
"""
import itertools
import re
import sqlite3

import numpy as np

from tinyds.table import Table, is_missing

ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_plans = itertools.count()  # numbers the calls to explain()


def sqlite_type(column):
    """Returns the SQLite type to declare for a Table column."""
    kind = column.dtype.kind
    if kind in "biu":
        return "INTEGER"
    if kind == "f":
        return "REAL"
    if kind == "M":
        # A declared type containing none of INT, CHAR, CLOB,
        # TEXT, BLOB,
        # REAL, FLOA, or DOUB gets NUMERIC affinity, which
        # leaves ISO date
        # text alone. The name records what the column holds.
        return "DATE"
    return "TEXT"


def _python_values(column):
    """Returns a column as a list of Python values, with None for missing."""
    missing = is_missing(column)
    if column.dtype.kind == "M":
        values = np.datetime_as_string(column.astype("datetime64[D]")).tolist()
    elif column.dtype.kind == "b":
        values = column.astype(int).tolist()
    else:
        values = column.tolist()
    if missing.any():
        for i in np.flatnonzero(missing):
            values[i] = None
    return values


def _quote(name):
    """Quotes an identifier, so names like "order" or "date" are safe."""
    return '"' + name.replace('"', '""') + '"'


def to_sqlite(tables, conn=None, primary_keys=None, foreign_keys=None):
    """Creates one SQLite table per Table and returns the connection.

    tables maps table names to Tables, created in that order, so a table
    must come after the tables its foreign keys refer to. primary_keys maps
    a table name to a column name or a list of names. foreign_keys maps a
    table name to a list of (column, other_table, other_column). With no
    conn, the database is a new one in memory.
    """
    conn = sqlite3.connect(":memory:") if conn is None else conn
    # SQLite checks foreign keys only when asked to, once per
    # connection.
    conn.execute("PRAGMA foreign_keys = ON")
    primary_keys = primary_keys or {}
    foreign_keys = foreign_keys or {}
    for name, table in tables.items():
        key = primary_keys.get(name, [])
        key = [key] if isinstance(key, str) else list(key)
        # SQLite lets a PRIMARY KEY column hold NULL, an old bug
        # it keeps for
        # compatibility, so key columns are declared NOT NULL
        # explicitly.
        lines = [f"{_quote(c)} {sqlite_type(table[c])}"
                 + (" NOT NULL" if c in key else "") for c in table]
        if key:
            lines.append(f"PRIMARY KEY ({', '.join(map(_quote, key))})")
        for column, other, other_column in foreign_keys.get(name, []):
            lines.append(f"FOREIGN KEY ({_quote(column)}) REFERENCES "
                         f"{_quote(other)} ({_quote(other_column)})")
        columns = [_python_values(table[c]) for c in table]
        marks = ", ".join("?" * len(columns))
        # One transaction per table: all its rows go in, or none
        # do.
        with conn:
            conn.execute(f"CREATE TABLE {_quote(name)} (\n    "
                         + ",\n    ".join(lines) + "\n)")
            conn.executemany(f"INSERT INTO {_quote(name)} VALUES ({marks})",
                             zip(*columns))
    return conn


def _column_from_sqlite(values, parse_dates=True):
    """Builds a Table column from one result column's Python values."""
    present = [v for v in values if v is not None]
    if all(isinstance(v, int) for v in present):
        if present and len(present) == len(values):
            return np.array(values, dtype=np.int64)
        # An all-NULL column also lands here and becomes all
        # NaN.
        return np.array([np.nan if v is None else v for v in values], dtype=float)
    if all(isinstance(v, (int, float)) for v in present):
        return np.array([np.nan if v is None else v for v in values], dtype=float)
    if (parse_dates and all(isinstance(v, str) for v in present)
            and all(ISO_DATE.fullmatch(v) for v in present)):
        return np.array(["NaT" if v is None else v for v in values],
                        dtype="datetime64[D]")
    # Text, or a mix of types (SQLite allows that): everything
    # becomes text.
    return np.array(["" if v is None else str(v) for v in values], dtype=str)


def query(conn, sql, params=(), parse_dates=True):
    """Runs one SQL statement and returns its result as a Table.

    params fills the statement's ? placeholders. Never paste values into
    the SQL text yourself; placeholders keep data from being read as SQL.
    With parse_dates=False, ISO date text stays text.
    """
    cursor = conn.execute(sql, params)
    # a statement that returns no rows
    if cursor.description is None:
        return Table()
    names = [d[0] for d in cursor.description]
    if len(set(names)) < len(names):
        raise ValueError(f"result has repeated column names {names}; "
                         "rename them with AS")
    rows = cursor.fetchall()
    columns = list(zip(*rows)) if rows else [()] * len(names)
    return Table({name: _column_from_sqlite(list(values), parse_dates)
                  for name, values in zip(names, columns)})


def describe_schema(conn):
    """Returns one row per column of every table: its type, keys, and rows."""
    rows = []
    tables = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' "
                          "ORDER BY rowid").fetchall()
    for (name,) in tables:
        n = conn.execute(f"SELECT COUNT(*) FROM {_quote(name)}").fetchone()[0]
        refs = {fk[3]: f"{fk[2]}.{fk[4]}" for fk in
                conn.execute(f"PRAGMA foreign_key_list({_quote(name)})")}
        for _, column, declared, notnull, _, pk in conn.execute(
                f"PRAGMA table_info({_quote(name)})"):
            rows.append({"table": name, "column": column, "type": declared,
                         "key": "PK" if pk else "", "references": refs.get(column, ""),
                         "rows": n})
    return Table.from_rows(rows, columns=["table", "column", "type", "key",
                                          "references", "rows"])


def explain(conn, sql, params=()):
    """Returns SQLite's plan for a query as indented text, one step a line."""
    # sqlite3 caches prepared statements by their text, and a
    # cached EXPLAIN
    # keeps the plan it was prepared with even after an index is
    # created or
    # dropped. A comment that differs on every call forces a
    # fresh plan.
    marker = f" /* plan {next(_plans)} */"
    steps = conn.execute("EXPLAIN QUERY PLAN " + sql + marker, params).fetchall()
    depth = {0: -1}
    lines = []
    for step_id, parent, _, detail in steps:
        depth[step_id] = depth.get(parent, -1) + 1
        lines.append("  " * depth[step_id] + detail)
    return "\n".join(lines)


# The company's database
# --------------------------------------------------

COMPANY_KEYS = {
    "customers": "customer_id",
    # one subscription per customer
    "subscriptions": "customer_id",
    "invoices": "invoice_id",
    "tickets": "ticket_id",
    # one row per customer-month
    "usage": ["customer_id", "month"],
    "daily": "date",
}
COMPANY_FOREIGN_KEYS = {
    name: [("customer_id", "customers", "customer_id")]
    for name in ["subscriptions", "invoices", "tickets", "usage"]
}


def company_database(company=None, seed=0):
    """Loads make_company(seed), or the given tables, into SQLite in memory."""
    if company is None:
        from tinyds.data import make_company
        company = make_company(seed)
    return to_sqlite(company, primary_keys=COMPANY_KEYS,
                     foreign_keys=COMPANY_FOREIGN_KEYS)
