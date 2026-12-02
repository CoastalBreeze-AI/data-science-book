"""Cleaning and transforming tables (Chapter 6).

The functions here turn the text that tinyds.io reads into values with a
meaning: numbers, dates, canonical categories, and one record per entity.
None of them guesses silently. A value that can't be parsed raises an error
that names it, ambiguity is flagged rather than resolved, and each step can
be counted in a CleaningLog, so that clean data can be rebuilt, and checked,
from the raw files.
"""
import datetime
import re
import unicodedata
from collections import Counter

import numpy as np

from tinyds.table import Table, is_missing

_NUMBER = re.compile(r"\d+\.?\d*|\.\d+")
_GROUPED = re.compile(r"\d{1,3}(,\d{3})+")


def _bad(raw, what, errors):
    """Raises for a value that can't be read, unless errors is "missing"."""
    if errors == "raise":
        raise ValueError(f"cannot read {raw!r} as {what}")
    if errors != "missing":
        raise ValueError(f"errors must be 'raise' or 'missing', not {errors!r}")


def parse_number(values, currency="$", thousands=",", decimal=".", errors="raise"):
    """Parses numbers written as text, such as '$1,234.50' or '(12.00)'.

    Removes spaces and the currency symbol, checks that thousands separators
    fall every three digits, reads a minus sign or parentheses as negative,
    and returns a float array with NaN for empty text. Text that still isn't
    a number raises ValueError, or becomes NaN if errors is "missing". Pass
    thousands=".", decimal="," for text written as '1.234,50'.
    """
    out = np.full(len(values), np.nan)
    for i, raw in enumerate(values):
        text = str(raw).replace(currency, "").replace(" ", "")
        if not text:
            continue
        sign = 1.0
        if text[0] == "(" and text[-1] == ")":
            # accountants' negative numbers
            sign, text = -1.0, text[1:-1]
        if text[:1] in ("-", "+"):
            sign, text = (-sign if text[0] == "-" else sign), text[1:]
        whole = text.split(decimal)[0]
        if thousands in whole:
            # '12,50' is twelve and a half somewhere, not twelve
            # hundred.
            if not _GROUPED.fullmatch(whole.replace(thousands, ",")):
                _bad(raw, "a number", errors)
                continue
            text = text.replace(thousands, "")
        text = text.replace(decimal, ".")
        if not _NUMBER.fullmatch(text):
            _bad(raw, "a number", errors)
            continue
        out[i] = sign * float(text)
    return out


DATE_FORMATS = ("%Y-%m-%d", "%m/%d/%Y", "%d %b %Y")
_TIMESTAMP = re.compile(r"(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}(?::\d{2})?)"
                        r"(Z|[+-]\d{2}:?\d{2})?")


def _strptime(text, fmt):
    """Returns the date that text denotes in format fmt, or None."""
    try:
        return datetime.datetime.strptime(text, fmt).date()
    except ValueError:
        return None


def parse_date(values, formats=DATE_FORMATS, errors="raise"):
    """Parses dates written in several formats, and flags ambiguous ones.

    Each value is tried against every format, written as for strptime (in
    the default C locale, %b means Jan, Feb, ...). The first format that
    fits gives the date. Returns a Table with columns date (datetime64[D],
    NaT for empty text), format (the format used), and ambiguous (True if
    another format also fits and gives a different date, as 03/05/2024 does
    for "%m/%d/%Y" and "%d/%m/%Y"). A value that fits no format raises
    ValueError, or becomes NaT if errors is "missing".
    """
    dates, used, ambiguous = [], [], []
    for raw in values:
        text = str(raw).strip()
        found = [(f, _strptime(text, f)) for f in formats] if text else []
        found = [(f, d) for f, d in found if d is not None]
        if text and not found:
            _bad(raw, "a date", errors)
        dates.append(found[0][1] if found else None)
        used.append(found[0][0] if found else "")
        ambiguous.append(len({d for _, d in found}) > 1)
    return Table(date=np.array(dates, dtype="datetime64[D]"),
                 format=np.array(used, dtype=str),
                 ambiguous=np.array(ambiguous, dtype=bool))


def parse_timestamp(values, default_offset=None):
    """Parses ISO 8601 timestamps and returns them in UTC, as datetime64[s].

    'Z' marks UTC, and an offset such as '+05:30' is subtracted to give UTC.
    A timestamp without a zone doesn't say which clock wrote it, so it
    raises ValueError unless default_offset gives that clock's offset from
    UTC in hours. Empty text becomes NaT.
    """
    out = np.full(len(values), np.datetime64("NaT", "s"))
    for i, raw in enumerate(values):
        text = str(raw).strip()
        if not text:
            continue
        match = _TIMESTAMP.fullmatch(text)
        if not match:
            raise ValueError(f"cannot read {raw!r} as a timestamp")
        zone = match.group(3)
        if zone is None and default_offset is None:
            raise ValueError(f"{raw!r} has no time zone; pass default_offset")
        if zone is None:
            minutes = round(60 * default_offset)
        elif zone == "Z":
            minutes = 0
        else:
            minutes = int(zone[1:3]) * 60 + int(zone[-2:])
            minutes = minutes if zone[0] == "+" else -minutes
        local = np.datetime64(f"{match.group(1)}T{match.group(2)}", "s")
        out[i] = local - np.timedelta64(minutes, "m")
    return out


def normalize_text(values, case="fold", accents=True, punctuation=True):
    """Gives text one canonical spelling, so that equal things compare equal.

    Every value is put in Unicode NFC, trimmed, and has each run of
    whitespace replaced by one space. case is "fold" (str.casefold),
    "lower", or None to keep case. accents=False removes accents by
    decomposing (NFKD) and dropping combining marks, so é becomes e; letters
    such as ø that aren't built from a base and a mark are kept.
    punctuation=False replaces each character that isn't a letter, digit,
    or space with a space.
    """
    out = []
    for raw in values:
        text = unicodedata.normalize("NFC", str(raw))
        if not accents:
            text = "".join(c for c in unicodedata.normalize("NFKD", text)
                           if not unicodedata.combining(c))
        if not punctuation:
            text = re.sub(r"[^\w\s]|_", " ", text)
        text = " ".join(text.split())
        if case == "fold":
            text = text.casefold()
        elif case == "lower":
            text = text.lower()
        out.append(text)
    return np.array(out, dtype=str)


def map_categories(values, mapping, default=None):
    """Maps each spelling of a category to its canonical value.

    mapping maps variants to canonical values; each canonical value also
    maps to itself. Values and keys are compared after normalize_text with
    punctuation removed, so ' North', 'NORTH', and 'north.' are one key.
    Empty text stays empty. Values with no mapping raise ValueError, which
    lists them all, unless default is given, in which case they get it.
    """
    def key(text):
        return normalize_text([text], punctuation=False)[0]

    keys = {key(v): v for v in mapping.values()}
    keys.update({key(k): v for k, v in mapping.items()})
    norm = normalize_text(values, punctuation=False)
    unknown = sorted({str(v) for v, k in zip(values, norm) if k and k not in keys})
    if unknown and default is None:
        raise ValueError(f"no mapping for {unknown}")
    return np.array([keys.get(k, default) if k else "" for k in norm], dtype=str)


def lump_rare(values, min_count, other="other"):
    """Replaces categories seen fewer than min_count times with other."""
    counts = Counter(values)
    return np.array([v if v == "" or counts[v] >= min_count else other
                     for v in values], dtype=str)


def pivot(table, index, columns, values, how="sum", fill=np.nan):
    """Reshapes a long table to a wide one.

    The result has one row per distinct value of index and one column per
    distinct value of columns, holding the values aggregated by how (any
    aggregate that Table.group accepts). Cells with no rows get fill. An
    aggregate is required because several long rows may share a cell.
    """
    g = table.group([index, columns], cell=(values, how))
    rows, names = np.unique(g[index]), np.unique(g[columns])
    grid = np.full((len(rows), len(names)), fill, dtype=float)
    r, c = np.searchsorted(rows, g[index]), np.searchsorted(names, g[columns])
    grid[r, c] = g["cell"]
    out = Table({index: rows})
    for j, name in enumerate(names):
        if str(name) in out:
            raise ValueError(f"column name {str(name)!r} is used twice")
        out[str(name)] = grid[:, j]
    return out


def melt(table, id_columns, value_columns=None, var_name="variable",
         value_name="value"):
    """Reshapes a wide table to a long one: the inverse of pivot.

    Each row becomes one row per value column, holding the id columns, the
    value column's name in var_name, and its value in value_name. The value
    columns default to every column that isn't an id column.
    """
    ids = [id_columns] if isinstance(id_columns, str) else list(id_columns)
    if value_columns is None:
        value_columns = [c for c in table.columns if c not in ids]
    k = len(value_columns)
    out = Table({c: np.repeat(table[c], k) for c in ids})
    out[var_name] = np.tile(np.array(value_columns, dtype=str), table.num_rows)
    out[value_name] = np.column_stack([table[c] for c in value_columns]).ravel()
    return out


def levenshtein(a, b):
    """Returns the edit distance between strings a and b.

    That is the fewest insertions, deletions, and substitutions of single
    characters that turn a into b. The dynamic program of Wagner and
    Fischer keeps one row of the table, so it takes O(len(a) len(b)) time
    and O(min(len(a), len(b))) memory.
    """
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            # delete ca
            current.append(min(previous[j] + 1,
                               # insert cb
                               current[j - 1] + 1,
                               # substitute
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def similarity(a, b):
    """Returns 1 - levenshtein(a, b) / the longer length, between 0 and 1."""
    longest = max(len(a), len(b))
    return 1.0 if longest == 0 else 1.0 - levenshtein(a, b) / longest


def duplicated(table, columns=None):
    """Returns a mask, True for each row equal to an earlier row.

    Rows are compared on columns (default: all of them), with missing equal
    to missing, so the rows to keep are table.where(~duplicated(table)).
    """
    names = table.columns if columns is None else list(columns)
    keys = zip(*(np.asarray(table[c]).astype(str) for c in names))
    seen, mask = set(), []
    for key in keys:
        mask.append(key in seen)
        seen.add(key)
    return np.array(mask, dtype=bool)


def candidate_pairs(table, block=None):
    """Returns the pairs of row numbers (i, j), i < j, that share a block.

    block is a column or list of columns; rows are compared only with rows
    that have the same values there. A row with a missing block value is in
    no block, so it is never compared. With block=None, every pair is a
    candidate: n(n - 1)/2 of them.
    """
    n = table.num_rows
    if block is None:
        i, j = np.triu_indices(n, k=1)
        return np.column_stack([i, j])
    names = [block] if isinstance(block, str) else list(block)
    groups = {}
    present = ~np.any([is_missing(table[c]) for c in names], axis=0)
    for row in np.flatnonzero(present):
        groups.setdefault(tuple(table[c][row] for c in names), []).append(row)
    pairs = [(a, b) for rows in groups.values()
             for x, a in enumerate(rows) for b in rows[x + 1:]]
    return np.array(pairs, dtype=int).reshape(-1, 2)


def find_duplicates(table, fields, block=None, threshold=0.85, id_column=None):
    """Finds pairs of rows that probably describe the same entity.

    fields maps string columns to weights. A candidate pair's score is the
    weighted mean of similarity() over the fields, skipping a field that is
    empty in either row. Pairs scoring at least threshold are returned as a
    Table with columns left and right (ids from id_column, or row numbers,
    the smaller on the left) and score, best first.
    """
    found = []
    for i, j in candidate_pairs(table, block):
        total = weight = 0.0
        for name, w in fields.items():
            a, b = table[name][i], table[name][j]
            if a and b:
                total, weight = total + w * similarity(a, b), weight + w
        score = total / weight if weight else 0.0
        if score >= threshold:
            found.append((i, j, score))
    found.sort(key=lambda t: -t[2])
    ids = table[id_column] if id_column else np.arange(table.num_rows)
    pairs = np.array([sorted((ids[i], ids[j])) for i, j, _ in found],
                     dtype=ids.dtype).reshape(-1, 2)
    return Table(left=pairs[:, 0], right=pairs[:, 1],
                 score=np.array([s for _, _, s in found], dtype=float))


def pair_quality(found, truth):
    """Compares found pairs with true pairs; the order within a pair is ignored.

    Returns a dict with true positives, false positives, false negatives,
    precision (the share of found pairs that are true), and recall (the
    share of true pairs that were found).
    """
    found = {frozenset(p) for p in found}
    truth = {frozenset(p) for p in truth}
    tp = len(found & truth)
    return {"tp": tp, "fp": len(found - truth), "fn": len(truth - found),
            "precision": tp / len(found) if found else float("nan"),
            "recall": tp / len(truth) if truth else float("nan")}


class ValidationError(ValueError):
    """Raised by require() when data breaks a rule."""


def validate(table, rules, id_column=None, examples=3):
    """Checks every rule and returns a report, one row per rule.

    rules maps a rule's name to a function of the table that returns a
    boolean array, True for rows that pass. The report has columns rule,
    failed (the number of rows that fail), share (failed / rows), and
    examples (up to that many ids, or row numbers, of failing rows).
    """
    ids = table[id_column] if id_column else np.arange(table.num_rows)
    report = []
    for name, rule in rules.items():
        ok = np.asarray(rule(table))
        if ok.dtype != bool or ok.shape != (table.num_rows,):
            raise ValueError(f"rule {name!r} must return {table.num_rows} booleans")
        bad = np.flatnonzero(~ok)
        report.append({"rule": name, "failed": len(bad),
                       "share": len(bad) / max(table.num_rows, 1),
                       "examples": " ".join(str(x) for x in ids[bad[:examples]])})
    return Table.from_rows(report)


def require(table, rules, id_column=None):
    """Returns table unchanged if it passes every rule; raises otherwise.

    Use it where data crosses a boundary, such as just before a clean table
    is saved, so that bad data stops the pipeline instead of flowing on.
    """
    report = validate(table, rules, id_column)
    failed = report.where(report["failed"] > 0)
    if failed.num_rows:
        raise ValidationError(f"{failed.num_rows} rule(s) failed:\n"
                              + failed.format(len(rules)))
    return table


def not_missing(column):
    """A rule: the column has a value in every row."""
    return lambda t: ~is_missing(t[column])


def one_of(column, allowed):
    """A rule: every value is in allowed. Missing values pass."""
    allowed = list(allowed)
    return lambda t: is_missing(t[column]) | np.isin(t[column], allowed)


def between(column, low, high):
    """A rule: low <= value <= high. Missing values pass."""
    def rule(t):
        values = t[column]
        return is_missing(values) | ((values >= low) & (values <= high))
    return rule


def matches(column, pattern):
    """A rule: every value matches the regular expression. Missing values pass."""
    rx = re.compile(pattern)
    return lambda t: np.array([v == "" or bool(rx.fullmatch(v)) for v in t[column]],
                              dtype=bool)


def unique(column):
    """A rule: no value appears in more than one row. Missing values pass."""
    def rule(t):
        values = np.asarray(t[column]).astype(str)
        _, inverse, counts = np.unique(values, return_inverse=True,
                                       return_counts=True)
        return is_missing(t[column]) | (counts[inverse] == 1)
    return rule


_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")


def tokenize(text):
    """Splits text into lowercase word tokens.

    A token is a run of letters and digits, which may contain apostrophes
    ("can't"). The text is NFKC-normalized and case-folded first, so the
    same word always gives the same token.
    """
    return _WORD.findall(unicodedata.normalize("NFKC", str(text)).casefold())


def keyword_category(texts, keywords, default=""):
    """Assigns each text the first category with a keyword among its tokens.

    keywords maps categories to collections of words, checked in order; a
    text with none of the words gets default.
    """
    sets = [(category, set(words)) for category, words in keywords.items()]
    out = []
    for text in texts:
        tokens = set(tokenize(text))
        out.append(next((c for c, words in sets if tokens & words), default))
    return np.array(out, dtype=str)


class CleaningLog:
    """A record of cleaning steps: what was done, to which column, how often.

    Each entry has a step, a column, the number of rows affected, and a
    note saying why. log.table() returns the entries as a Table, which is
    the start of the documentation that should travel with clean data.
    """

    def __init__(self):
        self.entries = []

    def record(self, step, column, rows, note=""):
        """Adds an entry."""
        self.entries.append({"step": step, "column": column, "rows": int(rows),
                             "note": note})

    def changed(self, step, column, before, after, note=""):
        """Records how many text values differ between before and after.

        Use it for steps that turn text into text, such as standardizing
        spellings. It returns after, so a step can be logged where it runs.
        """
        before, after = np.asarray(before, dtype=str), np.asarray(after, dtype=str)
        self.record(step, column, int((before != after).sum()), note)
        return after

    def table(self):
        """Returns the entries as a Table."""
        return Table.from_rows(self.entries)
