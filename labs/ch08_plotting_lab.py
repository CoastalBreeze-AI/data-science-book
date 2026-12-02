"""Chapter 8 lab: Listings 8.14, 8.15.

Generated from the chapter by tools/listings.py, so it matches the printed
code; regenerate it rather than editing it. Run it from the book's root
folder, so that figures are written to Figures/, for example:
    python "Instructor Materials/Labs/labs/ch08_plotting_lab.py"
"""
import os
import sys

# Make tinyds, in the folder above this one, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 8.14 ----
import numpy as np

from tinyds.data import PROMO_START, make_company, signup_rate
from tinyds.plot import Figure

company = make_company()
# from Monday, 2020-01-06
daily = company["daily"].take(np.arange(5, 2192))
weeks = daily.num_rows // 7
week_start = daily["date"][:weeks * 7:7]
actual = daily["signups"][:weeks * 7].reshape(weeks, 7).sum(axis=1)
expected = signup_rate(daily["date"][:weeks * 7]).reshape(weeks, 7).sum(axis=1)
promo = int(np.flatnonzero(week_start == PROMO_START)[0])

fig = Figure(640, 320, "New customers per week, 2020 to 2025",
             ylabel="Signups per week")
fig.line(week_start, actual, width=1.5, label="observed")
fig.line(week_start, expected, color="#000000", width=1.0, dash="4 3",
         label="expected")
fig.text(PROMO_START - np.timedelta64(14, "D"), actual[promo], "promotion week",
         anchor="end")
fig.legend()
fig.save("Figures/ch08/fig08_07.svg")
print(f"{weeks} weeks; promotion week {actual[promo]} signups "
      f"(expected {expected[promo]:.0f}); the week before {actual[promo - 1]}")
for year in range(2020, 2026):
    in_year = week_start.astype("datetime64[Y]") == np.datetime64(str(year), "Y")
    print(f"{year}: mean {actual[in_year].mean():5.1f} a week, "
          f"expected {expected[in_year].mean():5.1f}, "
          f"busiest {actual[in_year].max()}")


# ---- Listing 8.15 ----
from tinyds.plot import INK, facet

cutoff, horizon = np.datetime64("2024-12-31"), np.datetime64("2025-07-01")
subs = company["subscriptions"]
start, end = subs["start_date"], subs["end_date"]
at_risk = subs.where((start <= cutoff) & (np.isnat(end) | (end > cutoff)))
tenure = (cutoff.astype("datetime64[M]")
          - at_risk["start_date"].astype("datetime64[M]")).astype(int)
bands = np.array(["0-6", "7-12", "13-24", "25-48", "49+"])
table = at_risk.with_columns(
    band=bands[np.searchsorted([6, 12, 24, 48], tenure)],
    # NaT compares False
    churned=(at_risk["end_date"] < horizon).astype(float))


def churn_by_band(panel, rows):
    """Bars of the churn rate in each tenure band, with +/- 2 standard errors."""
    g = rows.group("band", n=("churned", "size"), rate=("churned", "mean"))
    order = [list(g["band"]).index(b) for b in bands]
    n, rate = g["n"][order], g["rate"][order]
    se = np.sqrt(rate * (1 - rate) / n)
    # a rate is never < 0
    low, high = np.maximum(rate - 2 * se, 0), rate + 2 * se
    panel.bar(bands, rate).errorbar(bands, rate, low, high, color=INK)
    print(f"{panel.title:<15}" + "".join(f"{r:7.3f}" for r in rate)
          + "   n = " + " ".join(str(k) for k in n))


contracts = ["month-to-month", "one-year", "two-year"]
print(" " * 15 + "".join(f"{b:>7}" for b in bands))
fig = facet({c: table.where(table["contract"] == c) for c in contracts},
            churn_by_band, width=640, height=300, xlabel="Tenure (months)",
            ylabel="Share who cancel by June 30, 2025",
            title="Six-month churn by contract and tenure, customers on Dec 31, 2024")
fig.save("Figures/ch08/fig08_08.svg")
print(f"customers: {table.num_rows:,}, overall churn {table['churned'].mean():.3f}")
