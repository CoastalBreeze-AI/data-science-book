"""Exploratory data analysis: summaries, profiles, and densities (Chapter 7).

Every function skips missing values (NaN, "", NaT), so it can be pointed at
a column straight from a Table. Functions that summarize many columns
return a Table, so their results can be sorted, filtered, and shown like
any other data.
"""
import numpy as np

from tinyds.prob import ecdf_function
from tinyds.table import Table, is_missing


def _present(values):
    """Returns the non-missing values of a numeric column as floats."""
    values = np.asarray(values, dtype=float)
    return values[~np.isnan(values)]


# Quantiles and robust summaries
# -----------------------------------------------

def quantile(values, q):
    """Returns the q-th quantile (0 <= q <= 1) of values, ignoring NaNs.

    The quantile sits at position h = (n - 1) q of the sorted values, found
    by linear interpolation: type 7 of Hyndman and Fan. q may be an array.
    """
    x = np.sort(_present(values))
    if len(x) == 0:
        return np.full(np.shape(q), np.nan)[()]
    h = (len(x) - 1) * np.asarray(q, dtype=float)
    below = np.floor(h).astype(int)
    above = np.minimum(below + 1, len(x) - 1)
    return (x[below] + (h - below) * (x[above] - x[below]))[()]


def iqr(values):
    """The interquartile range, Q3 - Q1."""
    q1, q3 = quantile(values, [0.25, 0.75])
    return q3 - q1


def mad(values, normal=True):
    """The median absolute deviation from the median.

    With normal=True it is multiplied by 1.4826, which makes it estimate
    the standard deviation when the data are normal.
    """
    x = _present(values)
    raw = np.median(np.abs(x - np.median(x)))
    return 1.4826 * raw if normal else raw


def skewness(values):
    """The sample skewness, mean((x - mean)^3) / sd^3 (sd with ddof=0)."""
    x = _present(values)
    d = x - x.mean()
    return np.mean(d ** 3) / np.mean(d ** 2) ** 1.5


def robust_z(values):
    """Each value's distance from the median, in units of the (scaled) MAD."""
    values = np.asarray(values, dtype=float)
    return (values - np.nanmedian(values)) / mad(values)


# Summaries of whole tables
# ------------------------------------------------------

def _is_numeric(column):
    return column.dtype.kind in "iuf"


def describe(table, columns=None):
    """Returns a Table of summaries, one row per numeric column: the count,
    the share missing, mean, sd, five-number summary, and skewness.
    """
    if columns is None:
        columns = [n for n, c in table.items() if _is_numeric(c)]
    rows = []
    for name in columns:
        x = _present(table[name])
        q = quantile(x, [0, 0.25, 0.5, 0.75, 1])
        rows.append({"column": name, "count": len(x),
                     "missing": 1 - len(x) / table.num_rows,
                     "mean": x.mean(), "std": x.std(ddof=1),
                     "min": q[0], "q1": q[1], "median": q[2], "q3": q[3],
                     "max": q[4], "skew": skewness(x)})
    return Table.from_rows(rows)


def _type_name(column):
    kind = column.dtype.kind
    return {"U": "str", "M": "date", "f": "float", "b": "bool"}.get(kind, "int")


def _top_values(column, top):
    """Formats the most common values as 'value (share%)', most common first."""
    values, counts = np.unique(column, return_counts=True)
    order = np.argsort(-counts, kind="stable")[:top]
    total = counts.sum()
    return ", ".join(f"{values[i]} ({100 * counts[i] / total:.0f}%)"
                     for i in order)


def profile(table, top=3):
    """Returns a Table with one row per column describing what it holds.

    For every column: its type, share missing, number of distinct values,
    and most common values; for numbers and dates, also the min, median,
    and max, as text so that numbers and dates can share a column.
    """
    rows = []
    for name, column in table.items():
        missing = is_missing(column)
        present = column[~missing]
        row = {"column": name, "type": _type_name(column),
               "missing": missing.mean() if len(column) else 0.0,
               "distinct": len(np.unique(present)),
               "top": _top_values(present, top) if len(present) else "",
               "min": "", "median": "", "max": ""}
        if len(present) and column.dtype.kind in "iufM":
            # Dates are numbered by day, so their quantiles are
            # dates too.
            days = present.astype("int64") if column.dtype.kind == "M" else present
            lo, mid, hi = quantile(days, [0, 0.5, 1])
            if column.dtype.kind == "M":
                lo, mid, hi = (np.datetime64(int(round(v)), "D") for v in (lo, mid, hi))
                row.update(min=str(lo), median=str(mid), max=str(hi))
            else:
                row.update(min=f"{lo:.4g}", median=f"{mid:.4g}", max=f"{hi:.4g}")
        rows.append(row)
    return Table.from_rows(rows)


# Distributions of one variable
# ---------------------------------------------------

def bin_edges(values, bins="fd"):
    """Returns histogram bin edges for values, ignoring NaNs.

    bins is a number of bins, an array of edges, or a rule: "sturges"
    (1 + log2 n bins), "scott" (width 3.49 s n^(-1/3)), or "fd"
    (Freedman-Diaconis, width 2 IQR n^(-1/3)).
    """
    x = _present(values)
    lo, hi = x.min(), x.max()
    if not isinstance(bins, str):
        if np.ndim(bins) > 0:
            return np.asarray(bins, dtype=float)
        return np.linspace(lo, hi, int(bins) + 1)
    n = len(x)
    if bins == "sturges":
        count = int(np.ceil(np.log2(n) + 1))
    elif bins in ("scott", "fd"):
        spread = 3.49 * x.std(ddof=1) if bins == "scott" else 2 * iqr(x)
        width = spread * n ** (-1 / 3)
        count = max(1, int(np.ceil((hi - lo) / width))) if width > 0 else 1
    else:
        raise ValueError(f"unknown bin rule {bins!r}")
    return np.linspace(lo, hi, count + 1)


def text_histogram(values, bins="fd", width=40, digits=1):
    """Returns a histogram drawn with '#' characters, one line per bin.

    Bins include their left edge (the last also its right edge). The
    tallest bar is width characters; a nonempty bin gets at least one '#'.
    """
    x = _present(values)
    edges = bin_edges(x, bins)
    counts, _ = np.histogram(x, edges)
    tallest = max(counts.max(), 1)
    label = max(len(f"{e:.{digits}f}") for e in edges)
    lines = []
    for count, low, high in zip(counts, edges[:-1], edges[1:]):
        bar = "#" * max(int(count > 0), round(width * count / tallest))
        lines.append(f"{low:{label}.{digits}f} to {high:{label}.{digits}f} | "
                     + (f"{bar} " if bar else "") + str(count))
    return "\n".join(lines)


def _boxplot_stats(x):
    """The box (Q1, median, Q3), whisker ends, and points beyond the whiskers."""
    q1, med, q3 = quantile(x, [0.25, 0.5, 0.75])
    low_fence, high_fence = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    inside = x[(x >= low_fence) & (x <= high_fence)]
    beyond = x[(x < low_fence) | (x > high_fence)]
    return q1, med, q3, inside.min(), inside.max(), beyond


def text_boxplot(groups, width=60, lo=None, hi=None, digits=1):
    """Returns boxplots, one line per group, on a shared scale.

    groups maps a label to values. Whiskers are '-', the box (Q1 to Q3)
    '=', the median '|', and values beyond 1.5 IQR from the box 'o'. lo and
    hi fix the ends of the scale; by default it spans all the data.
    """
    data = {label: _present(v) for label, v in groups.items()}
    lo = min(x.min() for x in data.values()) if lo is None else lo
    hi = max(x.max() for x in data.values()) if hi is None else hi

    def col(v):
        return int(round((min(max(v, lo), hi) - lo) / (hi - lo) * (width - 1)))

    name_width = max(len(str(label)) for label in data)
    lines = []
    for label, x in data.items():
        q1, med, q3, w_lo, w_hi, beyond = _boxplot_stats(x)
        cells = [" "] * width
        for i in range(col(w_lo), col(w_hi) + 1):
            cells[i] = "-"
        for i in range(col(q1), col(q3) + 1):
            cells[i] = "="
        for v in beyond:
            cells[col(v)] = "o"
        cells[col(med)] = "|"
        lines.append(f"{str(label):<{name_width}} {''.join(cells)}".rstrip())
    ticks = f"{lo:.{digits}f}", f"{hi:.{digits}f}"
    gap = width - len(ticks[0]) - len(ticks[1])
    lines.append(" " * (name_width + 1) + ticks[0] + " " * max(gap, 1) + ticks[1])
    return "\n".join(lines)


def ecdf_table(values, points):
    """Returns a Table giving, for each point t, the share of values <= t."""
    F = ecdf_function(values)
    points = np.asarray(points, dtype=float)
    return Table(x=points, share_at_or_below=np.atleast_1d(F(points)))


# Two variables
# -------------------------------------------------------------------

def rank(values):
    """Returns the ranks 1..n of values, giving tied values their average rank.

    Missing values (NaN) keep NaN as their rank and don't count toward n.
    """
    values = np.asarray(values, dtype=float)
    ranks = np.full(len(values), np.nan)
    present = np.flatnonzero(~np.isnan(values))
    x = values[present]
    order = np.argsort(x, kind="stable")
    sorted_x = x[order]
    # Each run of equal values gets the mean of the positions it
    # occupies.
    starts = np.flatnonzero(np.r_[True, sorted_x[1:] != sorted_x[:-1]])
    ends = np.r_[starts[1:], len(x)]
    # mean of positions start+1 .. end
    average = (starts + ends + 1) / 2
    r = np.empty(len(x))
    r[order] = np.repeat(average, ends - starts)
    ranks[present] = r
    return ranks


def correlation(x, y, method="pearson"):
    """The correlation of x and y over the rows where both are present.

    method is "pearson" (linear association) or "spearman" (Pearson's
    correlation of the ranks, which measures monotone association).
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    both = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[both], y[both]
    if method == "spearman":
        x, y = rank(x), rank(y)
    elif method != "pearson":
        raise ValueError("method must be 'pearson' or 'spearman'")
    dx, dy = x - x.mean(), y - y.mean()
    return float(np.sum(dx * dy) / np.sqrt(np.sum(dx ** 2) * np.sum(dy ** 2)))


def correlation_matrix(table, columns, method="pearson"):
    """Returns a Table of pairwise correlations, one row per column."""
    result = Table(column=np.array(columns))
    for other in columns:
        result[other] = [correlation(table[c], table[other], method)
                         for c in columns]
    return result


def crosstab(table, row, col, normalize=None):
    """Counts the rows for each combination of two columns' values.

    Returns one row per value of row, one column per value of col, and a
    "total" column. normalize="row" gives the distribution of col within
    each row value, "col" divides each column by its total, and "all"
    divides by the number of rows. Missing values are left out.
    """
    keep = ~is_missing(table[row]) & ~is_missing(table[col])
    r_values, r_codes = np.unique(table[row][keep], return_inverse=True)
    c_values, c_codes = np.unique(table[col][keep], return_inverse=True)
    counts = np.zeros((len(r_values), len(c_values)))
    np.add.at(counts, (r_codes, c_codes), 1)
    totals = counts.sum(axis=1)
    if normalize == "row":
        counts = counts / totals[:, None]
        totals = totals / totals
    elif normalize == "col":
        counts, totals = counts / counts.sum(axis=0), totals / totals.sum()
    elif normalize == "all":
        counts, totals = counts / keep.sum(), totals / keep.sum()
    elif normalize is not None:
        raise ValueError("normalize must be None, 'row', 'col', or 'all'")
    result = Table({row: r_values})
    for j, value in enumerate(c_values):
        result[str(value)] = counts[:, j]
    result["total"] = totals
    return result


# Comparing groups
# ----------------------------------------------------------------

def standardized_difference(a, b):
    """The difference in means of a and b over the pooled sd,
    sqrt((s_a^2 + s_b^2) / 2). Unlike a t statistic, it doesn't grow with n.
    """
    a, b = _present(a), _present(b)
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return (a.mean() - b.mean()) / pooled


def stratified_rates(table, outcome, by, within):
    """Compares the mean of outcome across the values of by, within strata.

    Returns a first row, "(all)", for the whole table, then one row per
    value of within. For each value v of by it gives the count (n_v) and
    mean outcome (v). Rows where outcome is NaN are left out.
    """
    y = np.asarray(table[outcome], dtype=float)
    keep = ~np.isnan(y)
    groups, strata = table[by][keep], table[within][keep]
    y = y[keep]
    levels = np.unique(groups)
    labels = ["(all)"] + [str(s) for s in np.unique(strata)]
    masks = [np.ones(len(y), bool)] + [strata == s for s in np.unique(strata)]
    result = Table({within: np.array(labels)})
    for level in levels:
        in_level = groups == level
        result[f"n_{level}"] = [np.sum(m & in_level) for m in masks]
        result[str(level)] = [y[m & in_level].mean() if np.any(m & in_level)
                              else np.nan for m in masks]
    return result


# Densities
# -------------------------------------------------------------------------

def silverman_bandwidth(values):
    """Silverman's rule of thumb, 0.9 min(s, IQR / 1.34) n^(-1/5)."""
    x = _present(values)
    spread = min(x.std(ddof=1), iqr(x) / 1.34)
    return 0.9 * spread * len(x) ** (-0.2)


def kde(values, grid, bandwidth="silverman", lower=None):
    """A Gaussian kernel density estimate of values, evaluated at grid.

    bandwidth is a number or "silverman". If lower is given, the data lie
    at or above it: each point gets a mirror image at 2 lower - x, which
    folds the mass that spills below lower back above it.
    """
    x = _present(values)
    h = silverman_bandwidth(x) if bandwidth == "silverman" else float(bandwidth)
    grid = np.asarray(grid, dtype=float)
    density = np.zeros(grid.shape)
    # mirror images
    centers = [x] if lower is None else [x, 2 * lower - x]
    # Work in chunks so the grid-by-data matrix stays small.
    for start in range(0, len(x), 2000):
        for c in centers:
            u = (grid[:, None] - c[None, start:start + 2000]) / h
            density += np.exp(-0.5 * u ** 2).sum(axis=1)
    density /= len(x) * h * np.sqrt(2 * np.pi)
    if lower is not None:
        density[grid < lower] = 0.0
    return density


# Choosing a bandwidth by cross-validation (Chapter 7, Advanced)
# -----------------

def lscv_score(values, h, step=None):
    """The least-squares cross-validation score of a Gaussian KDE.

    LSCV(h) = integral of f_h^2 - (2/n) sum_i f_h,-i(x_i); smaller is
    better. If step is given, values are rounded to a grid of that spacing
    first, so the pair sums run over grid cells instead of points.
    """
    x = _present(values)
    n = len(x)
    if step is not None:
        x = np.round(x / step) * step
    centers, weight = np.unique(x, return_counts=True)
    d2 = ((centers[:, None] - centers[None, :]) / h) ** 2
    pairs = weight[:, None] * weight[None, :]
    # The convolution of two N(0, h^2) kernels is an N(0, 2 h^2)
    # density.
    integral = np.sum(pairs * np.exp(-d2 / 4)) / (np.sqrt(4 * np.pi) * n ** 2 * h)
    # The n pairs (i, i) are removed: each contributes exp(0) =
    # 1.
    leave_one_out = (np.sum(pairs * np.exp(-d2 / 2)) - n) / np.sqrt(2 * np.pi)
    return integral - 2 * leave_one_out / (n * (n - 1) * h)


def lscv_bandwidth(values, candidates, step=None):
    """Returns the candidate bandwidth with the smallest LSCV score, and the scores."""
    scores = np.array([lscv_score(values, h, step) for h in candidates])
    return float(np.asarray(candidates)[np.argmin(scores)]), scores
