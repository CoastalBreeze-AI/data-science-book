"""Chapter 8 demonstrations: Listings 8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 8.16.

Generated from the chapter, so it matches the printed code.
Printed numbers match the book's, except timings.
Run it from the folder that contains demos/ and tinyds/:
    python -X utf8 demos/ch08_demo.py
"""
import os
import sys

# Make tinyds, in the folder above demos/, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 8.1 ----
import numpy as np

from tinyds.data import make_company
from tinyds.plot import Figure

company = make_company()
daily = company["daily"]
in_2024 = (daily["date"] >= np.datetime64("2024-01-01")) & (
    daily["date"] <= np.datetime64("2024-12-31"))
days, hours = daily["date"][in_2024], daily["hours_streamed"][in_2024]
print(f"days {hours.size}, mean {hours.mean():,.0f}, median {np.median(hours):,.0f}, "
      f"sd {hours.std(ddof=1):,.0f}")
print(f"quartiles {np.percentile(hours, 25):,.0f} and {np.percentile(hours, 75):,.0f}")

fig = Figure(640, 300, "Hours streamed per day, 2024", ylabel="Hours streamed")
fig.line(days, hours, width=1.2)
fig.save("Figures/ch08/fig08_01.svg")
print(fig)
low = np.argmin(hours)
print(f"lowest day: {days[low]}, {hours[low]:,.0f} hours")


# ---- Listing 8.2 ----
viewing = company["usage"].group("customer_id", hours=("hours", "mean"))
people = viewing.join(company["subscriptions"], on="customer_id")
rng = np.random.default_rng(8)
sample = people.take(rng.choice(people.num_rows, size=1500, replace=False))

fig = Figure(640, 400, "Monthly charge and viewing, by plan",
             xlabel="Monthly charge (dollars)", ylabel="Mean hours streamed per month")
for plan in ["basic", "standard", "premium"]:
    rows = sample.where(sample["plan"] == plan)
    fig.scatter(rows["monthly_charge"], rows["hours"], alpha=0.5, label=plan)
    print(f"{plan:<9} n={rows.num_rows:4d}  charge {rows['monthly_charge'].mean():5.1f}"
          f"  hours {rows['hours'].mean():5.1f}")
fig.legend("Plan")
fig.save("Figures/ch08/fig08_02.svg")


# ---- Listing 8.3 ----
charge = company["subscriptions"]["monthly_charge"]
fig = Figure(640, 300, "Monthly charge at signup, with two bin widths",
             xlabel="Monthly charge (dollars)", ylabel="Customers", ncols=2)
for panel, bins in zip(fig.panels, [6, 60]):
    panel.hist(charge, bins=bins).set(title=f"{bins} bins")
fig.save("Figures/ch08/fig08_03.svg")

counts, edges = np.histogram(charge, bins=6)
print("6 bins: ", " ".join(f"{c:,}" for c in counts))
counts, edges = np.histogram(charge, bins=60)
peaks = [i for i in range(1, 59) if counts[i] > max(counts[i - 1], counts[i + 1])
         and counts[i] > 300]
print("60 bins, peaks at", ", ".join(f"{edges[i]:.1f}-{edges[i + 1]:.1f}"
                                     for i in peaks))


# ---- Listing 8.4 ----
resolve = company["tickets"]["hours_to_resolve"]
fig = Figure(640, 300, "Hours to resolve a support ticket",
             xlabel="Hours to resolve", ylabel="Tickets", ncols=2)
fig.panels[0].hist(resolve, bins=40).set(title="Linear scale")
fig.panels[1].hist(resolve, bins=np.logspace(-1, 3, 41)).set(title="Log scale",
                                                             xscale="log")
fig.save("Figures/ch08/fig08_04.svg")

q = np.percentile(resolve, [1, 25, 50, 75, 99])
print("percentiles 1, 25, 50, 75, 99:", " ".join(f"{v:.1f}" for v in q))
print(f"share under 25 hours: {np.mean(resolve < 25):.1%}")


# ---- Listing 8.5 ----
from tinyds.data import PRICE_CHANGE_DATE
from tinyds.plot import facet

subs, customers = company["subscriptions"], company["customers"]
months = np.arange("2023-01", "2026-02", dtype="datetime64[M]").astype("datetime64[D]")


def churn_by_month(rows):
    """Share of customers active on the 1st of each month who cancel that month."""
    start, end = rows["start_date"], rows["end_date"]
    rates = []
    for first, nxt in zip(months[:-1], months[1:]):
        active = (start <= first) & (np.isnat(end) | (end > first))
        # comparisons with NaT are False
        left = active & (end < nxt)
        rates.append(left.sum() / active.sum())
    return np.array(rates)


regions = {r: subs.where(customers["region"] == r)
           for r in ["north", "south", "east", "west"]}
rates = {r: churn_by_month(rows) for r, rows in regions.items()}
fig = facet(rates, lambda panel, r: panel.line(months[:-1], r).vline(PRICE_CHANGE_DATE),
            ncols=2, width=640, height=420, title="Monthly churn rate by region",
            ylabel="Share of customers who cancel")
fig.save("Figures/ch08/fig08_05.svg")
for r, values in rates.items():
    print(f"{r:<6} Jan-Jun 2025 {values[-12:-6].mean():.4f}   "
          f"Jul-Dec 2025 {values[-6:].mean():.4f}")


# ---- Listing 8.6 ----
names = list(rates)
late_2025 = np.array([rates[r][-6:].mean() for r in names])
fig = Figure(640, 300, "Churn, July to December 2025: two charts of the same numbers",
             ylabel="Monthly churn rate", ncols=2)
fig.panels[0].bar(names, late_2025).set(title="Axis from 0.045", ylim=(0.045, 0.075))
fig.panels[1].bar(names, late_2025).set(title="Axis from zero")
fig.save("Figures/ch08/fig08_06.svg")

others = late_2025[:3].mean()
# how much higher west's rate is
in_data = late_2025[3] / others - 1
# how much taller its bar is
in_graphic = (late_2025[3] - 0.045) / (others - 0.045) - 1
print(f"west vs others: {late_2025[3]:.4f} vs {others:.4f}")
print(f"effect in data {in_data:.0%}, in truncated graphic {in_graphic:.0%}, "
      f"lie factor {in_graphic / in_data:.1f}")


# ---- Listing 8.16 ----
from tinyds.prob import binom_cdf
from tinyds.table import Table

year, nxt = np.datetime64("2024-01-01"), np.datetime64("2025-01-01")
customers, subs, tickets = (company[k] for k in ["customers", "subscriptions",
                                                 "tickets"])
whole_year = (customers["signup_date"] < year) & (
    np.isnat(subs["end_date"]) | (subs["end_date"] > nxt))
opened = (tickets["opened"] >= year) & (tickets["opened"] < nxt) & (
    tickets["category"] != "cancellation")
counts = Table(customer_id=tickets["customer_id"][opened]).group(
    "customer_id", tickets=("customer_id", "size"))
people = Table(customer_id=customers["customer_id"][whole_year],
               born=customers["birth_date"][whole_year]).join(counts, "customer_id",
                                                              how="left")
age = ((year - people["born"]).astype(int) // 365.25).astype(int)
# no row means no tickets
n_tickets = np.nan_to_num(people["tickets"])
ages = np.arange(age.min(), age.max() + 1)


def mean_by_age(values):
    """Mean of values for each age with at least 5 customers (NaN otherwise)."""
    sums = np.bincount(age - ages[0], weights=values, minlength=ages.size)
    sizes = np.bincount(age - ages[0], minlength=ages.size)
    return np.where(sizes >= 5, sums / np.maximum(sizes, 1), np.nan)


rng = np.random.default_rng(2026)
real = int(rng.integers(20))  # where the real data hides
panels = {}
for k in range(20):
    values = n_tickets if k == real else rng.permutation(n_tickets)
    panels[str(k + 1)] = mean_by_age(values)
fig = facet(panels, lambda panel, means: panel.scatter(ages, means, size=2.5,
                                                       alpha=0.9),
            ncols=5, width=640, height=560, xlabel="Age",
            ylabel="Mean tickets in 2024", title="Which panel is the real data?")
fig.save("Figures/ch08/fig08_09.svg")
print(f"{people.num_rows:,} customers, ages {ages[0]} to {ages[-1]}")

for observers, picked in [(1, 1), (10, 3), (10, 6)]:
    # P(at least `picked` by chance)
    p = 1 - binom_cdf(picked - 1, observers, 1 / 20)
    print(f"{picked} of {observers} observers pick the real panel: p = {p:.2g}")
print(f"The real data is in panel {real + 1}.")
