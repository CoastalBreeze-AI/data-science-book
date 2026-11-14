"""Privacy checks for data releases (Chapter 16).

k-anonymity and l-diversity measure how well quasi-identifiers hide people;
generalization and suppression change a table until it meets a target; and
randomized response collects sensitive answers that no single answer reveals.
"""
import itertools
import math

import numpy as np

from tinyds.infer import Interval, z_critical
from tinyds.table import Table


def class_sizes(table, quasi):
    """For each row, the size of its equivalence class: the number of rows
    with the same values in every column of quasi."""
    keys = [np.unique(table[name], return_inverse=True)[1] for name in quasi]
    _, inverse, counts = np.unique(np.column_stack(keys), axis=0,
                                   return_inverse=True, return_counts=True)
    return counts[inverse.ravel()]


def k_anonymity(table, quasi):
    """The k for which the table is k-anonymous: its smallest class size."""
    return int(class_sizes(table, quasi).min()) if table.num_rows else 0


def equivalence_classes(table, quasi):
    """One row per equivalence class, with its size, largest classes first."""
    classes = table.group(quasi, size=(quasi[0], "size"))
    return classes.sort("size", descending=True)


def l_diversity(table, quasi, sensitive):
    """The smallest number of distinct sensitive values in any class."""
    classes = table.group(quasi, distinct=(sensitive, "nunique"))
    return int(classes["distinct"].min())


def generalize_zip(zips, digits):
    """Keeps the first digits of each ZIP code: "01702" becomes "017**" for 3."""
    return np.array([z[:digits] + "*" * (len(z) - digits) if z else ""
                     for z in np.asarray(zips).tolist()])


DATE_LEVELS = ("day", "month", "year", "5 years", "10 years", "none")


def generalize_date(dates, level):
    """Coarsens dates to a level in DATE_LEVELS, returned as strings.

    "month" gives "1984-05", "year" "1984", "5 years" "1980-1984",
    "10 years" "1980-1989", and "none" "*". NaT becomes "".
    """
    dates = np.asarray(dates, dtype="datetime64[D]")
    year = dates.astype("datetime64[Y]").astype(np.int64) + 1970
    if level == "day":
        out = dates.astype(str)
    elif level == "month":
        out = dates.astype("datetime64[M]").astype(str)
    elif level == "year":
        out = year.astype(str)
    elif level in ("5 years", "10 years"):
        width = 5 if level == "5 years" else 10
        start = year // width * width
        out = np.char.add(np.char.add(start.astype(str), "-"),
                          (start + width - 1).astype(str))
    elif level == "none":
        out = np.full(dates.shape, "*")
    else:
        raise ValueError(f"level must be one of {DATE_LEVELS}, not {level!r}")
    return np.where(np.isnat(dates), "", out)


def suppress(table, quasi, k):
    """Removes the rows whose equivalence class has fewer than k rows."""
    return table.where(class_sizes(table, quasi) >= k)


def apply_levels(table, hierarchies, levels):
    """Generalizes each column to a level, a position on its ladder.

    hierarchies maps a column to its ladder, a list of (label, function)
    pairs from least to most general.
    """
    changed = {name: hierarchies[name][levels[name]][1](table[name])
               for name in hierarchies}
    return table.with_columns(**changed)


def generalization_lattice(table, hierarchies, k):
    """Measures every combination of levels: the generalization lattice.

    Reports each node's labels, height (the sum of the positions), k, number
    of classes, and at_risk, the rows in classes smaller than k.
    """
    names = list(hierarchies)
    rows = []
    for combo in itertools.product(*(range(len(hierarchies[n])) for n in names)):
        levels = dict(zip(names, combo))
        sizes = class_sizes(apply_levels(table, hierarchies, levels), names)
        row = {n: hierarchies[n][levels[n]][0] for n in names}
        row.update(height=sum(combo), k=int(sizes.min()),
                   classes=int(np.sum(1.0 / sizes).round()),
                   at_risk=int(np.sum(sizes < k)))
        row["_levels"] = ",".join(map(str, combo))
        rows.append(row)
    return Table.from_rows(rows)


def anonymize(table, hierarchies, k, max_suppressed=0.01):
    """Generalizes as little as possible, then suppresses, to reach k.

    Of the nodes needing at most max_suppressed of the rows suppressed, takes
    the lowest, breaking ties by fewer suppressed rows. Returns the released
    table and the chosen levels.
    """
    lattice = generalization_lattice(table, hierarchies, k)
    ok = lattice.where(lattice["at_risk"] <= max_suppressed * table.num_rows)
    if ok.num_rows == 0:
        raise ValueError("no generalization reaches k within max_suppressed")
    best = ok.sort(["height", "at_risk"]).row(0)
    levels = dict(zip(hierarchies, map(int, best["_levels"].split(","))))
    released = suppress(apply_levels(table, hierarchies, levels),
                        list(hierarchies), k)
    return released, {n: hierarchies[n][levels[n]][0] for n in hierarchies}


def randomized_response(truth, p, rng):
    """Simulates Warner's survey, returning the recorded yes answers.

    With probability p, a respondent answers "Is the statement true of you?",
    and otherwise "Is it false of you?". Only the answer is recorded.
    """
    truth = np.asarray(truth, dtype=bool)
    if not 0 <= p <= 1 or p == 0.5:
        raise ValueError("p must be in [0, 1] and not 0.5")
    asked_true = rng.random(truth.size) < p
    return np.where(asked_true, truth, ~truth)


def rr_estimate(answers, p, level=0.95):
    """Warner's unbiased estimate of the true proportion, with an interval.

    The estimate isn't clipped, so it can fall outside [0, 1].
    """
    answers = np.asarray(answers, dtype=float)
    lam = answers.mean()
    estimate = (lam - (1 - p)) / (2 * p - 1)
    se = math.sqrt(lam * (1 - lam) / answers.size) / abs(2 * p - 1)
    half = z_critical(level) * se
    return Interval(float(estimate), float(estimate - half),
                    float(estimate + half), level)


def rr_epsilon(p):
    """The epsilon for which randomized response with p is differentially private."""
    q = max(p, 1 - p)
    return math.log(q / (1 - q))
