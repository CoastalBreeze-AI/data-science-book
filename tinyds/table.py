"""The Table class: named, equal-length NumPy columns (Chapter 2).

A Table maps column names to one-dimensional NumPy arrays of the same length;
position i across all the arrays is row i. Every tinyds module uses the same
conventions for missing values:

    numbers    float64 with NaN        (an integer column can't hold NaN)
    strings    NumPy unicode, "<U..."  with "" for missing
    dates      datetime64[D]           with NaT for missing
    booleans   bool                    (no missing value)

Table is a dict subclass, so code that expects a dict of arrays (such as
tinyml) accepts it. Note that len(table) is the number of columns; use
table.num_rows for the number of rows.
"""
import datetime

import numpy as np

AGGREGATES = ("size", "count", "sum", "mean", "median", "min", "max", "std",
              "nunique", "first")


def is_missing(column):
    """Returns a boolean array that is True where column holds a missing value."""
    column = np.asarray(column)
    kind = column.dtype.kind
    if kind == "f":
        return np.isnan(column)
    if kind == "M":
        return np.isnat(column)
    if kind == "U":
        return column == ""
    return np.zeros(column.shape, dtype=bool)


def _fillable(column):
    """Returns column in a dtype that can hold a missing value, and that value."""
    kind = column.dtype.kind
    if kind == "U":
        return column, ""
    if kind == "M":
        return column, np.datetime64("NaT", "D")
    # Integers and booleans have no missing value, so they
    # become floats.
    return column.astype(float), np.nan


def _to_column(values):
    """Builds a typed column from a list of Python values, where None is missing."""
    present = [v for v in values if v is not None]
    complete = len(present) == len(values)
    if present and complete and all(isinstance(v, (bool, np.bool_)) for v in present):
        return np.array(values, dtype=bool)
    if all(isinstance(v, (int, float, np.integer, np.floating)) for v in present):
        if present and complete and all(isinstance(v, (int, np.integer))
                                        for v in present):
            return np.array(values, dtype=np.int64)
        return np.array([np.nan if v is None else v for v in values], dtype=float)
    if all(isinstance(v, (datetime.date, np.datetime64)) for v in present):
        missing = np.datetime64("NaT", "D")
        return np.array([missing if v is None else np.datetime64(v, "D")
                         for v in values], dtype="datetime64[D]")
    return np.array(["" if v is None else str(v) for v in values], dtype=str)


def _as_list(names):
    """Accepts a name or a list of names and returns a list."""
    return [names] if isinstance(names, str) else list(names)


def _name_list(names):
    """Lets select("a", "b") and select(["a", "b"]) mean the same thing."""
    if len(names) == 1 and not isinstance(names[0], str):
        return list(names[0])
    return list(names)


class Table(dict):
    """A dict that maps column names to equal-length one-dimensional arrays.

    Build one from a dict, keyword arguments, or both: Table({"x": [1, 2]},
    y=["a", "b"]). Methods return a new Table, which may share arrays with
    the original; use copy() when you need independence.
    """

    def __init__(self, columns=None, **named):
        super().__init__()
        for name, values in {**(columns or {}), **named}.items():
            self[name] = values

    def __setitem__(self, name, values):
        column = np.asarray(values)
        if column.dtype == object:
            # A list with None or Python dates in it arrives as
            # an object array.
            column = _to_column(column.tolist())
        if column.ndim != 1:
            raise ValueError(f"column {name!r} must be 1-D, not {column.ndim}-D")
        others = [c for n, c in self.items() if n != name]
        if others and len(column) != len(others[0]):
            raise ValueError(f"column {name!r} has {len(column)} rows, "
                             f"but the table has {len(others[0])}")
        super().__setitem__(name, column)

    @classmethod
    def from_rows(cls, rows, columns=None):
        """Builds a Table from a list of dicts, or from tuples plus column names.

        For dicts, the first row's keys set the column order unless columns is
        given; a key missing from a row, or a value of None, becomes missing.
        """
        rows = list(rows)
        if rows and isinstance(rows[0], dict):
            columns = list(rows[0]) if columns is None else list(columns)
            data = {c: [row.get(c) for row in rows] for c in columns}
        else:
            if columns is None:
                raise ValueError("from_rows needs column names for tuple rows")
            if any(len(row) != len(columns) for row in rows):
                raise ValueError("every row must have one value per column")
            data = {c: [row[j] for row in rows] for j, c in enumerate(columns)}
        return cls({name: _to_column(values) for name, values in data.items()})

    @property
    def columns(self):
        """The column names, in order."""
        return list(self)

    @property
    def num_rows(self):
        """The number of rows. (len(table) is the number of columns.)"""
        for column in self.values():
            return len(column)
        return 0

    # Choosing columns
    # --------------------------------------------------------

    def select(self, *names):
        """Returns a Table with only the named columns, in the order given."""
        return Table({name: self[name] for name in _name_list(names)})

    def drop(self, *names):
        """Returns a Table without the named columns."""
        names = _name_list(names)
        for name in names:
            if name not in self:
                raise KeyError(name)
        return Table({n: c for n, c in self.items() if n not in names})

    def rename(self, mapping):
        """Returns a Table with columns renamed by mapping, a dict of old to new."""
        for old in mapping:
            if old not in self:
                raise KeyError(old)
        return Table({mapping.get(n, n): c for n, c in self.items()})

    def with_column(self, name, values):
        """Returns a Table with one column added or replaced.

        A single value, such as 0 or "north", is repeated for every row.
        """
        if np.ndim(values) == 0:
            values = np.full(self.num_rows, values)
        result = Table(self)
        result[name] = values
        return result

    def with_columns(self, **columns):
        """Returns a Table with several columns added or replaced."""
        result = self
        for name, values in columns.items():
            result = result.with_column(name, values)
        return result

    # Choosing and ordering rows
    # ----------------------------------------------

    def where(self, mask):
        """Returns the rows where mask, a boolean array, is True."""
        mask = np.asarray(mask)
        if mask.dtype != bool or mask.shape != (self.num_rows,):
            raise ValueError(f"where needs a boolean array of length {self.num_rows}")
        return Table({n: c[mask] for n, c in self.items()})

    def take(self, indices):
        """Returns the rows at the given positions, in that order."""
        indices = np.asarray(indices, dtype=int)
        return Table({n: c[indices] for n, c in self.items()})

    def sort(self, by, descending=False):
        """Returns the rows sorted by one column or a list of columns.

        The sort is stable: rows with equal keys keep their order. Missing
        values go last, whether the sort is ascending or descending.
        descending may be one bool or a list with one bool per column.
        """
        names = _as_list(by)
        flags = (descending if isinstance(descending, (list, tuple))
                 else [descending] * len(names))
        # np.lexsort sorts by its last key first, so keys are
        # listed from the
        # least to the most important. Replacing each column by
        # its rank among
        # the distinct values lets strings and dates be reversed
        # by negation.
        keys = []
        for name, flag in reversed(list(zip(names, flags))):
            _, rank = np.unique(self[name], return_inverse=True)
            keys.append(-rank if flag else rank)
            keys.append(is_missing(self[name]))
        return self.take(np.lexsort(keys))

    def head(self, n=5):
        """Returns the first n rows."""
        return Table({name: column[:n] for name, column in self.items()})

    # Grouping and joining
    # ----------------------------------------------------

    def group(self, by, **aggregates):
        """Returns one row per distinct value of by, sorted by it.

        by is a column name or a list of names. Each keyword argument names an
        output column and gives (column, how), where how is a callable that
        takes an array, or one of these strings:

            "size"     rows in the group (the column is ignored)
            "count"    non-missing values
            "sum", "mean", "median", "min", "max", "std" (sample, ddof=1)
            "nunique"  distinct non-missing values
            "first"    the value in the group's first row

        All but "size" and "first" skip missing values. A callable receives
        every value in the group, missing or not.
        """
        keys = _as_list(by)
        if self.num_rows == 0:
            result = Table({k: self[k] for k in keys})
            for name in aggregates:
                result[name] = np.array([], dtype=float)
            return result
        # Number the distinct keys 0, 1, 2, ... in sorted order.
        # With several
        # key columns, number each distinct combination of their
        # numbers.
        codes = np.column_stack([np.unique(self[k], return_inverse=True)[1]
                                 for k in keys])
        group_of_row = np.unique(codes, axis=0, return_inverse=True)[1].ravel()
        # Sorting rows by group number puts each group's rows
        # next to each
        # other, so each group is a segment found where the
        # number changes.
        # The sort is stable, so rows keep their original order
        # in a group.
        order = np.argsort(group_of_row, kind="stable")
        sorted_groups = group_of_row[order]
        starts = np.flatnonzero(np.r_[True, sorted_groups[1:] != sorted_groups[:-1]])
        result = Table({k: self[k][order[starts]] for k in keys})
        for name, (column, how) in aggregates.items():
            result[name] = _aggregate(self[column][order], starts, how)
        return result

    def join(self, other, on, how="inner", suffix="_right"):
        """Matches rows of this table with rows of other that have equal keys.

        on is a name or a list of names in both tables. how="inner" keeps
        matched rows; how="left" keeps every row here and fills other's
        columns with missing values. A row appears once per match. Missing
        keys never match. Names already used here get suffix. Rows keep this
        table's order.
        """
        if how not in ("inner", "left"):
            raise ValueError("how must be 'inner' or 'left'")
        keys = _as_list(on)
        # A hash index of the right table: each key maps to its
        # row numbers.
        index = {}
        for j, key in enumerate(_key_tuples(other, keys)):
            if key is not None:
                index.setdefault(key, []).append(j)
        left_rows, right_rows = [], []
        for i, key in enumerate(_key_tuples(self, keys)):
            matches = index.get(key, []) if key is not None else []
            if matches:
                left_rows.extend([i] * len(matches))
                right_rows.extend(matches)
            elif how == "left":
                left_rows.append(i)
                right_rows.append(-1)  # no match; see below
        left_rows = np.array(left_rows, dtype=int)
        right_rows = np.array(right_rows, dtype=int)
        result = Table({n: c[left_rows] for n, c in self.items()})
        unmatched = (right_rows < 0).any()
        for name, column in other.items():
            if name in keys:
                continue
            if unmatched:
                # Append one missing value, so that row number
                # -1 selects it.
                column, missing = _fillable(column)
                column = np.append(column, np.array([missing], dtype=column.dtype))
            result[name + suffix if name in self else name] = column[right_rows]
        return result

    # Rows, display, and conversion
    # -------------------------------------------

    def row(self, i):
        """Returns row i as a dict of Python values (NaT becomes None)."""
        return {name: column[i].item() for name, column in self.items()}

    def rows(self):
        """Yields each row as a dict."""
        for i in range(self.num_rows):
            yield self.row(i)

    def to_matrix(self, columns):
        """Returns the named numeric columns as an n x d float array."""
        return np.column_stack([np.asarray(self[c], dtype=float)
                                for c in _as_list(columns)])

    def copy(self):
        """Returns a Table whose column arrays are copies, not shared."""
        return Table({name: column.copy() for name, column in self.items()})

    def equals(self, other):
        """True if both tables have the same columns, dtypes, and values.

        (table == other compares arrays, as dict equality does, and fails.)
        """
        if list(self) != list(other):
            return False
        for name, column in self.items():
            theirs = other[name]
            # Strings of different widths (<U5 and <U9) can hold
            # equal values.
            strings = column.dtype.kind == theirs.dtype.kind == "U"
            if not (strings or column.dtype == theirs.dtype):
                return False
            if column.shape != theirs.shape:
                return False
            both_missing = is_missing(column) & is_missing(theirs)
            if not np.all((column == theirs) | both_missing):
                return False
        return True

    def show(self, n=10):
        """Prints the first n rows as an aligned text table."""
        print(self.format(n))

    def format(self, n=10):
        """Returns the text that show() prints."""
        shown = self.head(n)
        cells = [[_format_cell(v) for v in column] for column in shown.values()]
        numeric = [column.dtype.kind in "biuf" for column in shown.values()]
        widths = [max([len(name)] + [len(s) for s in col])
                  for name, col in zip(shown, cells)]

        def line(parts):
            # Numbers align right so their digits line up; text
            # aligns left.
            return "  ".join(p.rjust(w) if right else p.ljust(w)
                             for p, w, right in zip(parts, widths, numeric)).rstrip()

        lines = [line(list(shown)), line(["-" * w for w in widths])]
        lines += [line([col[i] for col in cells]) for i in range(shown.num_rows)]
        if self.num_rows > n:
            lines.append(f"... ({self.num_rows - n:,} more rows)")
        return "\n".join(lines)

    def __repr__(self):
        lines = [f"Table: {self.num_rows:,} rows x {len(self)} columns"]
        width = max((len(name) for name in self), default=0)
        for name, column in self.items():
            lines.append(f"  {name.ljust(width)}  {_dtype_name(column)}")
        return "\n".join(lines)


def _aggregate(values, starts, how):
    """Reduces each segment values[starts[g]:starts[g + 1]] to one value."""
    if callable(how):
        return np.array([how(segment) for segment in np.split(values, starts[1:])])
    if how not in AGGREGATES:
        raise ValueError(f"unknown aggregate {how!r}; use one of {AGGREGATES}")
    if how == "size":
        return np.diff(np.r_[starts, len(values)])
    if how == "first":
        return values[starts]
    present = ~is_missing(values)
    counts = np.add.reduceat(present.astype(int), starts)
    if how == "count":
        return counts
    if how in ("sum", "mean"):
        # reduceat adds each segment in one compiled pass.
        # Missing values
        # count as 0 in the sum and are left out of the count.
        sums = np.add.reduceat(np.where(present, values, 0).astype(float), starts)
        if how == "sum":
            return sums
        return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    # The remaining summaries loop over groups, not rows, which
    # is fast
    # enough unless there are very many small groups.
    _, missing = _fillable(values)
    results = []
    for segment in np.split(values[present], np.cumsum(counts)[:-1]):
        if how == "nunique":
            results.append(len(np.unique(segment)))
        elif how == "std":
            results.append(np.std(segment, ddof=1) if len(segment) > 1 else np.nan)
        elif len(segment) == 0:
            results.append(missing)
        elif how == "median":
            results.append(np.median(segment))
        else:
            # Sorting works for strings and dates as well as
            # numbers.
            ordered = np.sort(segment)
            results.append(ordered[0] if how == "min" else ordered[-1])
    return np.array(results)


def _key_tuples(table, keys):
    """Yields each row's key as a tuple, or None if any part of it is missing."""
    missing = np.zeros(table.num_rows, dtype=bool)
    for key in keys:
        missing |= is_missing(table[key])
    # tolist() gives Python values, so 1 and 1.0 hash and
    # compare as equal.
    for i, key in enumerate(zip(*[table[k].tolist() for k in keys])):
        yield None if missing[i] else key


def _format_cell(value):
    """Formats one value for show(): six significant digits, NaN, or text."""
    if isinstance(value, np.floating):
        return "NaN" if np.isnan(value) else f"{value:.6g}"
    return str(value)


def _dtype_name(column):
    """Names a column's type for repr(): str, date, or the NumPy dtype."""
    kind = column.dtype.kind
    if kind == "U":
        return "str"
    if column.dtype == np.dtype("datetime64[D]"):
        return "date"
    return str(column.dtype)
