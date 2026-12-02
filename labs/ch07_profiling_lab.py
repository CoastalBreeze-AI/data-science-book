"""Chapter 7 lab: Listings 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7, 7.8, 7.9, 7.10, 7.11, 7.12, 7.13, 7.14, 7.15, 7.16, 7.17, 7.24, 7.25, 7.26, 7.27.

Generated from the chapter by tools/listings.py, so it matches the printed
code; regenerate it rather than editing it. Run it from the book's root
folder, so that figures are written to Figures/, for example:
    python "Instructor Materials/Labs/labs/ch07_profiling_lab.py"
"""
import os
import sys

# Make tinyds, in the folder above this one, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 7.1 ----
import numpy as np

from tinyds.data import SNAPSHOT, make_company
from tinyds.table import Table

company = make_company(seed=0)
customers = company["customers"].join(
    company["subscriptions"].drop("start_date"), on="customer_id")
# Cancellation tickets are opened by customers already on their
# way out, so
# they are left out of the count of support contacts (explained
# below).
support = company["tickets"].where(company["tickets"]["category"] != "cancellation")
counts = support.group("customer_id", tickets=("ticket_id", "size"))
customers = customers.join(counts, on="customer_id", how="left")

signup, end = customers["signup_date"], customers["end_date"]
stopped = np.where(np.isnat(end), SNAPSHOT, end)
# First-year churn is defined only for customers who could be
# watched for a
# full year before the snapshot; for the rest it is missing, not
# zero.
watched = signup <= np.datetime64("2024-12-31")
left_in_year = ~np.isnat(end) & ((end - signup).astype(int) <= 365)
customers = customers.with_columns(
    age=np.floor((signup - customers["birth_date"]).astype(int) / 365.25),
    tenure_months=(stopped.astype("datetime64[M]")
                   - signup.astype("datetime64[M]")).astype(float),
    churned=(~np.isnat(end)).astype(float),
    churn_1y=np.where(watched, left_in_year, np.nan),
    # no ticket rows means zero
    tickets=np.nan_to_num(customers["tickets"]),
    signup_year=signup.astype("datetime64[Y]").astype(str))
print(repr(customers))


def rounded(table, digits=3):
    """A copy of table with float columns rounded, for easier reading."""
    return Table({name: np.round(c, digits) if c.dtype.kind == "f" else c
                  for name, c in table.items()})


# ---- Listing 7.2 ----
from tinyds.explore import bin_edges, text_histogram

charge = customers["monthly_charge"]
print(text_histogram(charge, bins=5, width=30))
print()
print(text_histogram(charge, bins="sturges", width=30))
for rule in ["sturges", "scott", "fd"]:
    edges = bin_edges(charge, rule)
    print(f"{rule:<8} {len(edges) - 1:3d} bins of width {edges[1] - edges[0]:.2f}")


# ---- Listing 7.3 ----
from tinyds.explore import ecdf_table, quantile

tickets = company["tickets"]
hours = tickets["hours_to_resolve"]
levels = [0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
print("quantile:", "  ".join(f"{q:g}: {v:.1f}" for q, v in
                            zip(levels, quantile(hours, levels))))
rounded(ecdf_table(hours, [1, 2, 4, 8, 24, 48, 168])).show()


# ---- Listing 7.4 ----
from tinyds.explore import iqr, mad, skewness

print(f"mean {hours.mean():.1f}  sd {hours.std(ddof=1):.1f}  "
      f"median {np.median(hours):.1f}  IQR {iqr(hours):.1f}  MAD {mad(hours):.1f}  "
      f"skewness {skewness(hours):.2f}")
top = hours >= quantile(hours, 0.99)
print(f"the slowest 1% of tickets ({top.sum()}) hold "
      f"{hours[top].sum() / hours.sum():.1%} of all resolution hours")


# ---- Listing 7.5 ----
usage = company["usage"]
columns = {"hours_to_resolve": hours, "usage hours": usage["hours"],
           "tickets per customer": customers["tickets"]}
print(f"{'':<22}{'raw':>8}{'sqrt':>8}{'log1p':>8}")
for name, x in columns.items():
    print(f"{name:<22}" + "".join(f"{skewness(f(x)):8.2f}"
                                  for f in [np.asarray, np.sqrt, np.log1p]))
print(f"log of hours_to_resolve (no zeros, so no + 1): "
      f"skewness {skewness(np.log(hours)):.2f}")
print()
from tinyds.explore import text_boxplot

logged = {c: np.log10(hours[tickets["category"] == c])
          for c in ["cancellation", "account", "billing", "technical"]}
print(text_boxplot(logged, width=64, lo=-1, hi=3, digits=0))


# ---- Listing 7.6 ----
age_band = np.digitize(customers["age"], [35, 50, 65, 75])
band_names = np.array(["18-34", "35-49", "50-64", "65-74", "75+"])
customers = customers.with_columns(
    age_band=band_names[age_band],
    tickets_per_month=customers["tickets"] / (customers["tenure_months"] + 1))
rounded(customers.group("age_band", customers=("age", "size"),
                        mean_age=("age", "mean"),
                        tickets_per_month=("tickets_per_month", "mean"))).show()


# ---- Listing 7.7 ----
from tinyds.explore import correlation_matrix

per_customer = usage.group("customer_id", hours_per_month=("hours", "mean"))
customers = customers.join(per_customer, on="customer_id", how="left")
numeric = ["age", "monthly_charge", "tenure_months", "tickets_per_month",
           "hours_per_month"]
short = ["age", "charge", "tenure", "tix/mo", "hrs/mo"]
for method in ["pearson", "spearman"]:
    r = correlation_matrix(customers, numeric, method)
    print(f"{method:<9}" + "".join(f"{s:>8}" for s in short))
    for name, i in zip(short, range(len(numeric))):
        print(f"{name:<9}" + "".join(f"{r[c][i]:8.2f}" for c in numeric))


# ---- Listing 7.8 ----
from tinyds.explore import crosstab

rounded(crosstab(customers, "age_band", "contract", normalize="row")).show()
print()
rounded(crosstab(customers, "plan", "contract", normalize="row")).show()
print()
rounded(customers.group("contract", watched=("churn_1y", "count"),
                        churn_1y=("churn_1y", "mean"))).show()


# ---- Listing 7.9 ----
from tinyds.explore import standardized_difference

plan_hours = customers.group(
    "plan", customers=("hours_per_month", "count"),
    mean=("hours_per_month", "mean"), median=("hours_per_month", "median"),
    iqr=("hours_per_month", iqr))
rounded(plan_hours, 1).show()
h, plan = customers["hours_per_month"], customers["plan"]
for a, b in [("premium", "basic"), ("standard", "basic"), ("premium", "standard")]:
    d = standardized_difference(h[plan == a], h[plan == b])
    print(f"{a} vs {b}: standardized difference {d:.2f}")


# ---- Listing 7.10 ----
from tinyds.explore import stratified_rates

# Berkeley, fall 1973, the six largest departments (published
# counts).
dept = ["A", "B", "C", "D", "E", "F"]
men_applied = [825, 560, 325, 417, 191, 373]
men_admitted = [512, 353, 120, 138, 53, 22]
women_applied = [108, 25, 593, 375, 393, 341]
women_admitted = [89, 17, 202, 131, 94, 24]
rows = []
for sex, applied, admitted in [("men", men_applied, men_admitted),
                               ("women", women_applied, women_admitted)]:
    for d, n, k in zip(dept, applied, admitted):
        rows += [(d, sex, 1.0)] * k + [(d, sex, 0.0)] * (n - k)
berkeley = Table.from_rows(rows, columns=["dept", "sex", "admitted"])
rates = stratified_rates(berkeley, "admitted", by="sex", within="dept")
rounded(rates).show()
# Direct standardization: weight each department's rate by its
# share of all
# applicants, so that men and women are compared with the same
# department mix.
share = (rates["n_men"][1:] + rates["n_women"][1:]) / berkeley.num_rows
for sex in ["men", "women"]:
    print(f"{sex:<6} crude {rates[sex][0]:.3f}  standardized "
          f"{np.sum(share * rates[sex][1:]):.3f}")


# ---- Listing 7.11 ----
customers = customers.with_column(
    "electronic", np.where(customers["payment_method"] == "electronic",
                           "electronic", "other"))
rounded(stratified_rates(customers, "churn_1y", by="electronic",
                         within="contract")).show()
print()
customers = customers.with_column(
    "age_50", np.where(customers["age"] >= 50, "50+", "under 50"))
rounded(stratified_rates(customers, "churn_1y", by="age_50",
                         within="contract")).show()


# ---- Listing 7.12 ----
import itertools

factors = ["region", "channel", "plan", "payment_method", "contract",
           "age_band", "signup_year"]
watched = customers.where(~np.isnan(customers["churn_1y"]))
checked, reversed_all, reversed_most = 0, [], []
for by, within in itertools.permutations(factors, 2):
    rates = stratified_rates(watched, "churn_1y", by=by, within=within)
    for a, b in itertools.combinations(np.unique(watched[by]), 2):
        # gap[0] is overall, the rest by stratum
        gap = rates[a] - rates[b]
        flipped = np.sign(gap[1:]) == -np.sign(gap[0])
        checked += 1
        if flipped.all():
            reversed_all.append((by, a, b, within))
        elif flipped.mean() >= 0.5 and abs(gap[0]) >= 0.02:
            reversed_most.append((by, a, b, within, gap[0]))
print(f"{checked} comparisons")
print(f"reversed in every stratum: {len(reversed_all)}")
print(f"reversed in at least half, overall gap >= 0.02: {len(reversed_most)}")
for by, a, b, within, g in reversed_most:
    print(f"  {by}: {a} - {b} = {g:+.3f} overall, within {within}")


# ---- Listing 7.13 ----
from tinyds.explore import profile
from tinyds.table import is_missing

invoices = company["invoices"].join(
    company["subscriptions"].select("customer_id", "payment_method"), on="customer_id")
report = profile(invoices.drop("invoice_id", "customer_id"))
rounded(report.drop("top"), 4).show()
print()
invoices = invoices.with_columns(
    unpaid=is_missing(invoices["paid_date"]).astype(float),
    month=invoices["invoice_date"].astype("datetime64[M]").astype(str),
    old=np.where(invoices["invoice_date"] < np.datetime64("2025-11-01"),
                 "before Nov 2025", "Nov-Dec 2025"))
recent = invoices.where(invoices["invoice_date"] >= np.datetime64("2025-09-01"))
rounded(recent.group("month", invoices=("unpaid", "size"),
                     unpaid=("unpaid", "mean"))).show()
print()
by_method = stratified_rates(invoices, "unpaid", by="old", within="payment_method")
rounded(by_method, 4).show()


# ---- Listing 7.14 ----
customers = customers.with_column(
    "month", np.array([d[5:7] for d in customers["signup_date"].astype(str)]))
crosstab(customers, "signup_year", "month").drop("total").show()


# ---- Listing 7.15 ----
rounded(customers.group("signup_year", customers=("churned", "size"),
                        churned_by_snapshot=("churned", "mean"),
                        churn_1y=("churn_1y", "mean"),
                        m2m_share=("contract", lambda c: np.mean(c == "month-to-month"))
                        )).show()


# ---- Listing 7.16 ----
from tinyds.explore import robust_z

daily = company["daily"]
streamed = daily["hours_streamed"]
print("lowest day:", daily["date"][np.argmin(streamed)], f"{streamed.min():.1f} hours")
per_customer = streamed / daily["active"]
# Compare each day with the same weekday in the four weeks
# before it.
expected = np.full(daily.num_rows, np.nan)
for i in range(28, daily.num_rows):
    expected[i] = np.median(per_customer[i - 28:i:7])
z = robust_z(np.log(per_customer / expected))
for i in np.argsort(np.nan_to_num(z, nan=0.0))[:3]:
    print(daily["date"][i], f"hours {streamed[i]:7.1f}  ratio to usual "
          f"{per_customer[i] / expected[i]:.2f}  robust z {z[i]:6.1f}")


# ---- Listing 7.17 ----
rng = np.random.default_rng(7)
half = rng.permutation(watched.num_rows) < watched.num_rows // 2
explore, confirm = watched.where(half), watched.where(~half)


def excess_by(table, column):
    """First-year churn for each value of column, minus its region's rate."""
    rates = table.group([column, "region"], n=("churn_1y", "size"),
                        rate=("churn_1y", "mean"))
    regional = table.group("region", rate=("churn_1y", "mean"))
    base = dict(zip(regional["region"], regional["rate"]))
    return rates.with_column("excess", rates["rate"] - np.array(
        [base[r] for r in rates["region"]]))


for column in ["plan", "zip"]:
    found, check = excess_by(explore, column), excess_by(confirm, column)
    r = np.corrcoef(found["excess"], check["excess"])[0, 1]
    print(f"{column}: {found.num_rows} groups, correlation of excess churn "
          f"across halves {r:.2f}")
    for i in np.argsort(-found["excess"])[:3]:
        print(f"  {found[column][i]:<9}{found['region'][i]:<6} explore "
              f"{found['excess'][i]:+.3f} (n={found['n'][i]:4d})   confirm "
              f"{check['excess'][i]:+.3f} (n={check['n'][i]:4d})")


# ---- Listing 7.24 ----
from tinyds.explore import describe

for name in ["customers", "subscriptions", "tickets"]:
    report = rounded(profile(company[name], top=3), 3)
    print(name)
    report.select("column", "type", "missing", "distinct", "min", "median",
                  "max").show()
    for i in np.flatnonzero((report["type"] == "str") & (report["distinct"] <= 10)):
        print(f"  {report['column'][i]}: {report['top'][i]}")
    print()


# ---- Listing 7.25 ----
numeric = ["age", "monthly_charge", "tenure_months", "tickets", "tickets_per_month",
           "hours_per_month", "churned", "churn_1y"]
rounded(describe(customers, numeric), 2).drop("count").show()


# ---- Listing 7.26 ----
segments = watched.group(["contract", "payment_method"], n=("churn_1y", "size"),
                         churn_1y=("churn_1y", "mean"))
rounded(segments).show(12)
print()
gone = customers.where((customers["churned"] == 1)
                       & (customers["contract"] == "one-year"))
print("one-year contracts: months from signup to cancellation")
print(text_histogram(gone["tenure_months"], bins=np.arange(0, 52, 3), digits=0))
print(f"(and {np.sum(gone['tenure_months'] > 51)} cancellations after month 51)")


# ---- Listing 7.27 ----
import textwrap

from tinyds.explore import kde

grid = np.arange(25, 125, 0.25)
for h in ["silverman", 0.5]:
    f = kde(customers["monthly_charge"], grid, bandwidth=h)
    peak = (f[1:-1] > f[:-2]) & (f[1:-1] >= f[2:])
    modes = ", ".join(f"{g:.2f}" for g in grid[1:-1][peak])
    print(textwrap.fill(f"bandwidth {h}: {peak.sum()} modes, at {modes}", 80))
