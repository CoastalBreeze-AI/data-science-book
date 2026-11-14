"""Chapter 9 lab: Listings 9.16, 9.17, 9.18.

Generated from the chapter by tools/listings.py, so it matches the printed
code; regenerate it rather than editing it. Run it from the book's root
folder, so that figures are written to Figures/, for example:
    python "Instructor Materials/Labs/labs/ch09_uncertainty_lab.py"
"""
import os
import sys

# Make tinyds, in the folder above this one, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 9.16 ----
import numpy as np

from tinyds.data import make_company
from tinyds.infer import bootstrap, proportion_interval, t_interval

company = make_company()
inv = company["invoices"]
in_2025 = inv["invoice_date"].astype("datetime64[Y]") == np.datetime64("2025", "Y")
revenue = inv.where(in_2025).group("customer_id", rev=("amount", "sum"))["rev"]
print(f"population: {revenue.size:,} customers billed in 2025, "
      f"mean revenue {revenue.mean():.2f}, median {np.median(revenue):.2f}")

rng = np.random.default_rng(16)
audit = rng.choice(revenue, 400, replace=False)  # the analyst's sample
print("t interval:        ", t_interval(audit))
print("bootstrap (BCa):   ", bootstrap(audit, np.mean, method="bca"))
print("mean, 99% t:       ", t_interval(audit, level=0.99))


# ---- Listing 9.17 ----
from tinyds.plot import INK, Figure

subs = company["subscriptions"].join(
    company["customers"].select("customer_id", "region"), on="customer_id")
cutoff, horizon = np.datetime64("2024-12-31"), np.datetime64("2025-07-01")
start, end = subs["start_date"], subs["end_date"]
at_risk = subs.where((start <= cutoff) & (np.isnat(end) | (end > cutoff)))
at_risk = at_risk.with_column("churned", (at_risk["end_date"] < horizon) * 1.0)
g = at_risk.group("region", n=("churned", "size"), k=("churned", "sum"))
iv = proportion_interval(g["k"], g["n"])
wald = proportion_interval(g["k"], g["n"], method="wald")
print(f"{'region':<7}{'n':>6}{'churn':>8}   {'Wilson 95%':<17}{'Wald 95%'}")
for i, region in enumerate(g["region"]):
    print(f"{region:<7}{g['n'][i]:6.0f}{iv.estimate[i]:8.3f}   "
          f"[{iv.low[i]:.3f}, {iv.high[i]:.3f}]   "
          f"[{wald.low[i]:.3f}, {wald.high[i]:.3f}]")

fig = Figure(640, 300, "Six-month churn by region, customers on Dec 31, 2024",
             ylabel="Share who cancel by June 30, 2025", ylim=(0.18, 0.30))
fig.errorbar(g["region"], iv.estimate, iv.low, iv.high, color=INK)
fig.hline(at_risk["churned"].mean())
fig.save("Figures/ch09/fig09_05.svg")


# ---- Listing 9.18 ----
from tinyds.infer import coverage

tickets = company["tickets"]
hours = tickets["hours_to_resolve"][tickets["opened"] >= np.datetime64("2025-01-01")]
sample = rng.choice(hours, 300, replace=False)
print(f"2025 tickets: {hours.size:,}, population median {np.median(hours):.2f}")
for method in ("percentile", "bca"):
    print(f"median of 300, {method:<10}", bootstrap(sample, np.median, method=method))

churned = at_risk["churned"]
checks = [
    ("t, revenue", revenue, revenue.mean(), t_interval),
    ("Wilson, churn", churned, churned.mean(),
     lambda s: proportion_interval(s.sum(), s.size)),
    ("percentile, median hours", hours, np.median(hours),
     lambda s: bootstrap(s, np.median, n_boot=1000)),
    ("BCa, median hours", hours, np.median(hours),
     lambda s: bootstrap(s, np.median, n_boot=1000, method="bca")),
]
print(f"{'procedure (n = 50)':<27}{'coverage':>9}{'mc se':>8}{'mean width':>12}")
for name, pop, truth, interval in checks:
    c = coverage(lambda r: r.choice(pop, 50, replace=False), interval, truth,
                 n_sims=1000, seed=17)
    print(f"{name:<27}{c.rate:9.3f}{c.se:8.3f}{np.mean(c.high - c.low):12.3f}")
