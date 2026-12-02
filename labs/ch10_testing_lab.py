"""Chapter 10 lab: Listings 10.15, 10.16, 10.17.

Generated from the chapter by tools/listings.py, so it matches the printed
code; regenerate it rather than editing it. Run it from the book's root
folder, so that figures are written to Figures/, for example:
    python "Instructor Materials/Labs/labs/ch10_testing_lab.py"
"""
import os
import sys

# Make tinyds, in the folder above this one, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 10.15 ----
from itertools import combinations

import numpy as np

from tinyds.data import make_company
from tinyds.hypothesis import (adjust_pvalues, chi2_independence, proportion_test,
                               risk_ratio)

company = make_company()
people = company["subscriptions"].join(company["customers"], on="customer_id")
cutoff, horizon = np.datetime64("2024-12-31"), np.datetime64("2025-07-01")
start, end = people["start_date"], people["end_date"]
people = people.where((start <= cutoff) & (np.isnat(end) | (end > cutoff)))
churned = people["end_date"] < horizon
people = people.with_column("churned", churned * 1.0)

g = people.group("payment_method", n=("churned", "size"), k=("churned", "sum"))
print(chi2_independence(np.column_stack([g["k"], g["n"] - g["k"]])))
counts = {m: (k, n) for m, k, n in zip(g["payment_method"], g["k"], g["n"])}
pairs = list(combinations(sorted(counts), 2))
tests = [proportion_test(*counts[a], *counts[b]) for a, b in pairs]
holm = adjust_pvalues([t.pvalue for t in tests], "holm")
print(f"{'comparison':<29}{'difference':>10}  {'95% interval':<17}"
      f"{'risk ratio':>10}{'p':>10}{'Holm':>8}")
for (a, b), t, h in zip(pairs, tests, holm):
    rr = risk_ratio(*counts[a], *counts[b]).estimate
    print(f"{a + ' - ' + b:<29}{t.estimate:+10.3f}  "
          f"[{t.interval.low:+.3f}, {t.interval.high:+.3f}]{rr:10.2f}"
          f"{t.pvalue:10.2g}{h:8.3f}")


# ---- Listing 10.16 ----
from tinyds.hypothesis import permutation_test, welch_t_test

tickets = company["tickets"]
t25 = tickets.where(tickets["opened"] >= np.datetime64("2025-01-01"))
t25 = t25.join(company["customers"].select("customer_id", "region"), on="customer_id")
hours, category, region = t25["hours_to_resolve"], t25["category"], t25["region"]
median_gap = lambda a, b: np.median(a) - np.median(b)
checks = [("billing vs account", hours[category == "billing"],
           hours[category == "account"]),
          ("technical: north vs south",
           hours[(category == "technical") & (region == "north")],
           hours[(category == "technical") & (region == "south")])]
for name, a, b in checks:
    perm = permutation_test(a, b, statistic=median_gap, n_perm=1999, seed=8)
    logs = welch_t_test(np.log(a), np.log(b))
    ratio = np.exp(logs.interval[:3])
    print(f"{name}: n = {a.size:,} and {b.size:,}")
    print(f"  medians {np.median(a):.1f} and {np.median(b):.1f} hours, "
          f"permutation p = {perm.pvalue:.4f}")
    print(f"  Welch on log hours: p = {logs.pvalue:.3g}, ratio of geometric means "
          f"{ratio[0]:.3f} [{ratio[1]:.3f}, {ratio[2]:.3f}]")


# ---- Listing 10.17 ----
from tinyds.plot import Figure, OKABE_ITO

age = (cutoff - people["birth_date"]).astype(int) / 365.25
# (name, segment, comparison group, real effect in the
# generator?)
family = []
for z in np.unique(people["zip"]):
    seg = people["zip"] == z
    own_region = people["region"] == people["region"][seg][0]
    family.append((f"zip {z}", seg, own_region & ~seg, False))
for column, real in [("channel", False), ("plan", True), ("contract", True),
                     ("payment_method", True)]:
    for value in np.unique(people[column]):
        seg = people[column] == value
        family.append((f"{column} {value}", seg, ~seg, real))
for lo, hi in [(18, 35), (35, 50), (50, 65), (65, 120)]:
    seg = (age >= lo) & (age < hi)
    family.append((f"age {lo}-{min(hi, 99)}", seg, ~seg, True))

p = np.array([proportion_test(churned[s].sum(), s.sum(), churned[r].sum(),
                              r.sum()).pvalue for _, s, r, _ in family])
real = np.array([f[3] for f in family])
print(f"{len(family)} tests, {real.sum()} with a real difference in the generator")
print(f"{'method':<12}{'rejected':>9}{'real':>6}{'false':>7}")
for method in ("none", "bonferroni", "holm", "bh"):
    reject = (p if method == "none" else adjust_pvalues(p, method)) <= 0.05
    print(f"{method:<12}{reject.sum():9d}{(reject & real).sum():6d}"
          f"{(reject & ~real).sum():7d}")
order = np.argsort(p)
print("smallest p-values among the true nulls:")
for i in order[~real[order]][:3]:
    name, s, r, _ = family[i]
    print(f"  {name:<17} n = {s.sum():4d}, churn {churned[s].mean():.3f} vs "
          f"{churned[r].mean():.3f}, p = {p[i]:.2g}")
bh = adjust_pvalues(p, "bh") <= 0.05
print("real differences BH missed:")
for i in order[real[order] & ~bh[order]]:
    print(f"  {family[i][0]:<29} p = {p[i]:.2f}")

m, rank = len(p), np.arange(1, len(p) + 1)
# the smallest p-values sit on the floor
shown = np.maximum(p[order], 1e-6)
fig = Figure(640, 340, "42 segment comparisons of six-month churn, sorted",
             xlabel="Rank of p-value", ylabel="p-value (log scale)",
             yscale="log", ylim=(1e-6, 1))
fig.scatter(rank[real[order]], shown[real[order]], color=OKABE_ITO["blue"],
            size=4, alpha=1, label="real difference")
fig.scatter(rank[~real[order]], shown[~real[order]], color=OKABE_ITO["orange"],
            size=4, alpha=1, label="no difference")
fig.line(rank, 0.05 * rank / m, color=OKABE_ITO["green"], label="BH: 0.05 i / m")
fig.line(rank, np.full(m, 0.05 / m), dash="4 3", color=OKABE_ITO["vermillion"],
         label="Bonferroni: 0.05 / m")
fig.legend()
fig.save("Figures/ch10/fig10_04.svg")
