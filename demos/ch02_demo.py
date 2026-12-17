"""Chapter 2 demonstrations: Listings 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8,
2.9, 2.10, 2.11, 2.12, 2.13, 2.26, 2.27, 2.28.

Generated from the chapter, so it matches the printed code.
Printed numbers match the book's, except timings.
Run it from the folder that contains demos/ and tinyds/:
    python -X utf8 demos/ch02_demo.py
"""
import os
import sys

# Make tinyds, in the folder above demos/, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 2.1 ----
import datetime
import re

MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT",
          "NOV", "DEC"]


def guess(text):
    """Converts text to whatever it looks like, as a careless tool might."""
    if re.fullmatch(r"[+-]?\d+", text):
        return int(text)
    try:
        return float(text)
    except ValueError:
        pass
    # A month name, perhaps spelled out further ("SEPT",
    # "MARCH"), then a day.
    match = re.fullmatch(r"([A-Z]{3})[A-Z]*(\d{1,2})", text)
    if match and match.group(1) in MONTHS:
        month = MONTHS.index(match.group(1)) + 1
        return datetime.date(2026, month, int(match.group(2)))
    return text


for text in ["SEPT2", "MARCH1", "DEC1", "TP53", "01701", "2310009E13", "nan"]:
    value = guess(text)
    print(f"{text:>11} -> {value!r:<28} {type(value).__name__}")


# ---- Listing 2.2 ----
import math
from decimal import Decimal

import numpy as np

print(0.1 + 0.2 == 0.3, 0.1 + 0.2)
# the exact value of the double nearest 0.1
print(Decimal(0.1))
# 0.1 repeats in binary; 0.5 doesn't
print((0.1).hex(), (0.5).hex())
eps = np.finfo(np.float64).eps
print(f"machine epsilon {eps:.3g}; 1 + eps/2 == 1: {1.0 + eps / 2 == 1.0}")
print(f"largest {np.finfo(np.float64).max:.4g}, 2**53 + 1 = {float(2**53 + 1):.0f}")
print(math.isclose(0.1 + 0.2, 0.3), abs((0.1 + 0.2) - 0.3) < 1e-9)


# ---- Listing 2.3 ----
import math

import numpy as np

# Variance two ways: the one-pass textbook formula E[x^2] -
# E[x]^2, and the
# two-pass formula that subtracts the mean first.
rng = np.random.default_rng(0)
# true variance 1, huge offset
x = 1e9 + rng.normal(0.0, 1.0, 100_000)
one_pass = np.mean(x**2) - np.mean(x) ** 2
two_pass = np.mean((x - np.mean(x)) ** 2)
print(f"one-pass variance {one_pass:12.4f}   two-pass variance {two_pass:.4f}")

# Adding 0.1 a million times: a running sum, NumPy's sum, and
# math.fsum.
values = [0.1] * 1_000_000
total = 0.0
for v in values:
    total += v
print(f"loop   {total:.10f}")
print(f"np.sum {np.sum(values):.10f}")
print(f"fsum   {math.fsum(values):.10f}")


# ---- Listing 2.4 ----
from decimal import Decimal

# 3,000 line items, in dollars
prices = [19.99, 5.10, 0.70] * 1000
balance = 0.0
# a running balance, one item at a time
for p in prices:
    balance += p
print(f"float dollars:   {balance!r}   equal to 25790? {balance == 25790}")

# convert once, where the data enters
cents = [round(p * 100) for p in prices]
total = 0
for c in cents:
    total += c
print(f"integer cents:   {total}   -> ${total // 100:,}.{total % 100:02d}")

# built from text, not the float
exact = sum(Decimal(str(p)) for p in prices)
print(f"decimal dollars: {exact}")
print(f"round(2.675, 2) = {round(2.675, 2)}   Decimal(2.675) = {Decimal(2.675):.20f}")


# ---- Listing 2.5 ----
import numpy as np

charges = np.array([30.5, 55.0, 80.25, 61.0])
counts = np.array([3, 0, 1, 7])
print(charges.dtype, counts.dtype, charges.shape, charges.itemsize, "bytes each")
print(np.array([1, 2.5]).dtype, np.array([1, "2"]).dtype, np.array([True, 2]).dtype)
# 3 rows, 4 columns
M = np.arange(12).reshape(3, 4)
# column sums, then row sums
print(M.shape, M.sum(axis=0), M.sum(axis=1))
# holds -128 to 127 only
small = np.array([100, 27], dtype=np.int8)
# both wrap around
print(small + small, np.array([2**62, 2**62]).sum())


# ---- Listing 2.6 ----
import time

import numpy as np

rng = np.random.default_rng(0)
x = rng.random(1_000_000)
as_list = x.tolist()

start = time.perf_counter()
total = 0.0
for v in as_list:
    total += v * v
loop_seconds = time.perf_counter() - start

start = time.perf_counter()
vector_total = np.sum(x * x)
vector_seconds = time.perf_counter() - start

print(f"loop   {loop_seconds * 1000:7.1f} ms   result {total:.4f}")
print(f"NumPy  {vector_seconds * 1000:7.1f} ms   result {vector_total:.4f}")
print(f"speedup about {loop_seconds / vector_seconds:.0f}x")


# ---- Listing 2.7 ----
import numpy as np

charge = np.array([30.0, 55.0, 80.0, 62.5, 35.0])
region = np.array(["north", "west", "west", "east", "north"])

# a scalar broadcasts to every element
print(charge * 1.1)
# so does a computed scalar
print(charge - charge.mean())
M = np.arange(6.0).reshape(2, 3)
# (2, 3) minus (3,): row by row
print(M - M.mean(axis=0))
# a boolean mask, one entry per row
west = region == "west"
print(west, charge[west], charge[west].sum())
# & and |, with parentheses
print(charge[(charge > 40) & (region != "east")])
# fancy indexing, and the order
print(charge[[4, 0, 0]], np.argsort(charge))


# ---- Listing 2.8 ----
import numpy as np

a = np.arange(6.0)
# slicing makes a view of the same memory
view = a[1:4]
view[0] = 99.0
print(a, np.shares_memory(a, view))
# a mask (or an index array) makes a copy
copy = a[a > 2]
copy[0] = -1.0
print(a, np.shares_memory(a, copy))
b = a[1:4].copy()           # ask for a copy when you need one
print(np.shares_memory(a, b))


# ---- Listing 2.9 ----
import numpy as np

hours = np.array([12.0, np.nan, 30.0, 18.0, np.nan])
print(hours.mean(), np.nanmean(hours), np.nansum(hours), np.nanmax(hours))
print(np.nan == np.nan, np.isnan(hours), np.isnan(hours).sum(), "missing")
# a comparison with NaN is always False
print(hours > 15)
# keep only the values that are present
print(hours[~np.isnan(hours)])
try:
    # an integer array has no NaN
    np.array([1, 2, 3])[0] = np.nan
except ValueError as error:
    print("ValueError:", error)
print(np.array([1, 2, None]).dtype, np.array([1, 2, None], dtype=float))


# ---- Listing 2.10 ----
import numpy as np

# explicit units
DAY, MONTH = np.timedelta64(1, "D"), np.timedelta64(1, "M")
signup = np.array(["2024-01-31", "2024-02-29", "NaT", "2025-12-19"],
                  dtype="datetime64[D]")
# thirty days later
print(signup.dtype, signup + 30 * DAY)
# differences are timedelta64
age = np.datetime64("2026-01-01") - signup
# dividing gives floats, NaN
print(age, age / DAY)
# truncate to the month
month = signup.astype("datetime64[M]")
# first of next month
print(month, (month + MONTH).astype("datetime64[D]"))
# days since 1970-01-01
print(np.isnat(signup), signup.astype(np.int64))
# 1970-01-05 was a Monday
weekday = (signup.astype(np.int64) - 4) % 7
print(np.where(np.isnat(signup), -1, weekday))    # 0 = Monday


# ---- Listing 2.11 ----
import numpy as np

region = np.array([" North", "west", "WEST ", "", "east."])
# fixed width: 6 characters
print(region.dtype)
clean = np.strings.lower(np.strings.strip(region, " ."))
print(clean, clean.dtype)
print(np.strings.startswith(clean, "w"), np.strings.str_len(clean))
codes = np.array(["01701", "30301"])
# leading zero lost
print(np.strings.add(codes, "-0000"), codes.astype(int))
# too long for <U6
region[0] = "northeast"
print(region[0], "<- silently cut to the array's width")


# ---- Listing 2.12 ----
import numpy as np

# Untidy: one row per customer, one column per month (values are
# hours).
wide = {"customer": ["C1", "C2", "C3"],
        "jan": [12.0, 30.5, np.nan], "feb": [10.0, 28.0, 4.5]}
# Tidy: one row per customer-month, one column per variable.
months = ["jan", "feb"]
tidy = {"customer": np.repeat(wide["customer"], len(months)),
        "month": np.tile(months, len(wide["customer"])),
        "hours": np.column_stack([wide[m] for m in months]).ravel()}
for i in range(len(tidy["hours"])):
    print(tidy["customer"][i], tidy["month"][i], tidy["hours"][i])
# A question about every month is now one expression over one
# column.
print("mean hours per customer-month:", np.nanmean(tidy["hours"]))


# ---- Listing 2.13 ----
import numpy as np

subs = {"customer": np.array(["C1", "C2", "C3", "C4", "C5", "C6"]),
        "plan": np.array(["basic", "premium", "basic", "standard", "premium", "basic"]),
        "charge": np.array([31.0, 84.5, 36.0, 58.0, 80.0, 30.0])}
people = {"customer": np.array(["C1", "C2", "C3", "C5", "C6"]),
          "region": np.array(["west", "north", "west", "east", "north"])}

# Filter: a boolean mask applied to every column.
mask = subs["charge"] > 35
print("filter:", subs["customer"][mask])
# Sort: one permutation, applied to every column (descending by
# charge).
order = np.argsort(-subs["charge"], kind="stable")
print("sort:  ", subs["customer"][order])
# Group: number each distinct plan, then add up charges by
# number.
plans, code = np.unique(subs["plan"], return_inverse=True)
totals = np.bincount(code, weights=subs["charge"])
sizes = np.bincount(code)
print("group: ", dict(zip(plans.tolist(), (totals / sizes).round(2).tolist())))
# Join: a dict from key to row number in one table, looked up
# from the other.
where = {key: j for j, key in enumerate(people["customer"].tolist())}
right = np.array([where.get(key, -1) for key in subs["customer"].tolist()])
matched = right >= 0
print("join:  ", list(zip(subs["customer"][matched].tolist(),
                          people["region"][right[matched]].tolist())))


# ---- Listing 2.26 ----
import time

import numpy as np

from tinyds.table import Table


def nested_loop_join(left, right):
    """Compares every pair of keys: O(n m)."""
    return [(i, j) for i, a in enumerate(left) for j, b in enumerate(right) if a == b]


def hash_join(left, right):
    """Builds a dict on right, then probes it once per left key: O(n + m + k)."""
    index = {}
    for j, b in enumerate(right):
        index.setdefault(b, []).append(j)
    return [(i, j) for i, a in enumerate(left) for j in index.get(a, [])]


def sort_merge_join(left, right):
    """Sorts both sides, then walks them in step: O(n log n + m log m + k)."""
    lo = sorted(range(len(left)), key=left.__getitem__)
    ro = sorted(range(len(right)), key=right.__getitem__)
    pairs, i, j = [], 0, 0
    while i < len(lo) and j < len(ro):
        a, b = left[lo[i]], right[ro[j]]
        if a < b:
            i += 1
        elif a > b:
            j += 1
        else:
            # Find the run of equal keys on each side and pair
            # them all.
            i_end, j_end = i, j
            while i_end < len(lo) and left[lo[i_end]] == a:
                i_end += 1
            while j_end < len(ro) and right[ro[j_end]] == a:
                j_end += 1
            pairs += [(lo[p], ro[q]) for p in range(i, i_end) for q in range(j, j_end)]
            i, j = i_end, j_end
    return sorted(pairs)


def seconds(join, left, right):
    start = time.perf_counter()
    result = join(left, right)
    return time.perf_counter() - start, len(result)


rng = np.random.default_rng(0)
print(f"{'n':>7} {'pairs':>7} {'nested s':>9} {'hash s':>8} {'sort s':>8}")
for n in [1_000, 2_000, 4_000, 8_000, 64_000]:
    left = rng.integers(0, n, size=n).tolist()       # n orders
    # n customers, unique keys
    right = rng.permutation(n).tolist()
    t_hash, k = seconds(hash_join, left, right)
    t_sort, k2 = seconds(sort_merge_join, left, right)
    if n <= 4_000:
        t_nest, k3 = seconds(nested_loop_join, left, right)
        assert k == k2 == k3
        nested = f"{t_nest:9.3f}"
    else:
        nested = f"{'-':>9}"
    assert k == k2
    print(f"{n:>7,} {k:>7,} {nested} {t_hash:8.4f} {t_sort:8.4f}")


# ---- Listing 2.27 ----
def sorted_join_rows(left_keys, right_keys):
    """Inner-join row numbers when right's keys are unique: sort, then search."""
    order = np.argsort(right_keys, kind="stable")
    ranks = np.searchsorted(right_keys[order], left_keys)
    # keys past the end
    ranks = np.minimum(ranks, len(order) - 1)
    found = right_keys[order][ranks] == left_keys
    return np.flatnonzero(found), order[ranks[found]]


print(f"{'left rows':>10} {'right rows':>10} {'Table.join s':>13} {'sorted s':>9}")
for n in [10_000, 100_000, 1_000_000]:
    m = n // 10
    ids = np.char.add("C", np.arange(m).astype(str))
    right = Table(customer_id=rng.permutation(ids), value=np.arange(m) * 1.0)
    left = Table(customer_id=rng.choice(ids, size=n), amount=rng.random(n))
    start = time.perf_counter()
    joined = left.join(right, on="customer_id")
    t_table = time.perf_counter() - start
    start = time.perf_counter()
    li, ri = sorted_join_rows(left["customer_id"], right["customer_id"])
    t_sorted = time.perf_counter() - start
    assert np.array_equal(joined["value"], right["value"][ri])
    print(f"{n:>10,} {m:>10,} {t_table:13.3f} {t_sorted:9.3f}")


# ---- Listing 2.28 ----
# row-major: each row's 8 values are adjacent
X = rng.random((4_000_000, 8))
# the same values, stored contiguously
column = X[:, 0].copy()
for label, values in [("strided column of X", X[:, 0]), ("contiguous column", column)]:
    start = time.perf_counter()
    for _ in range(10):
        total = values.sum()
    # milliseconds per sum
    ms = (time.perf_counter() - start) * 100
    print(f"{label:<20} stride {values.strides[0]:2d} bytes  {ms:6.2f} ms per sum")
