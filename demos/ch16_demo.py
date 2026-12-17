"""Chapter 16 demonstrations: Listings 16.1, 16.2, 16.3, 16.4, 16.5, 16.16.

Generated from the chapter, so it matches the printed code.
Printed numbers match the book's, except timings.
Run it from the folder that contains demos/ and tinyds/:
    python -X utf8 demos/ch16_demo.py
"""
import os
import sys

# Make tinyds, in the folder above demos/, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 16.1 ----
import hashlib
import os
import tempfile

import numpy as np

from tinyds.data import make_company
from tinyds.infer import bootstrap

company = make_company()
hours = company["tickets"]["hours_to_resolve"][:400]
for seed in [0, 0, 1]:
    ci = bootstrap(hours, np.median, n_boot=1000, seed=seed)
    print(f"seed {seed}: median resolution time {ci} hours")

text = "contract,churn_rate\nmonth-to-month,0.512\n"
path = os.path.join(tempfile.mkdtemp(), "rates.csv")
for name, newline in [("platform default", None), ("always LF", "\n")]:
    with open(path, "w", encoding="utf-8", newline=newline) as f:
        f.write(text)
    with open(path, "rb") as f:
        data = f.read()
    digest = hashlib.sha256(data).hexdigest()[:16]
    print(f"{name:<16} {len(data)} bytes, SHA-256 {digest}")


# ---- Listing 16.2 ----
from tinyds.infer import mean_diff_interval


def churn_population(company, cutoff="2024-12-31", horizon_months=6):
    """Customers active at the cutoff, and whether they left within the horizon.

    churned is 1 if the customer's end date falls after the cutoff and within
    the horizon_months calendar months that follow the cutoff's month, as in
    Chapter 15's churn table. tenure_months counts calendar months to the cutoff.
    """
    subs = company["subscriptions"]
    cut = np.datetime64(cutoff, "D")
    month = cut.astype("datetime64[M]")
    stop = (month + np.timedelta64(1 + horizon_months, "M")).astype("datetime64[D]")
    end = subs["end_date"]
    active = (subs["start_date"] <= cut) & (np.isnat(end) | (end > cut))
    pop = subs.where(active)
    churned = ~np.isnat(pop["end_date"]) & (pop["end_date"] < stop)
    tenure = (month - pop["start_date"].astype("datetime64[M]")).astype(int)
    return pop.with_columns(tenure_months=tenure.astype(float),
                            churned=churned.astype(float))


pop = churn_population(company)
electronic = pop["payment_method"] == "electronic"
a, b = pop["churned"][electronic], pop["churned"][~electronic]
diff = mean_diff_interval(a, b)
print(f"{pop.num_rows:,} customers; 6-month churn {pop['churned'].mean():.3f}")
print(f"electronic {a.mean():.3f} (n={a.size:,}), others {b.mean():.3f} "
      f"(n={b.size:,})")
print(f"difference {diff}; ratio {a.mean() / b.mean():.2f}")
print(f"per 1,000 customers: {1000 * a.mean():.0f} vs {1000 * b.mean():.0f}")


# ---- Listing 16.3 ----
from tinyds.privacy import class_sizes, generalize_date

customers = company["customers"].with_columns(
    birth_year=generalize_date(company["customers"]["birth_date"], "year"))
print("quasi-identifiers           unique  in a class under 5")
for quasi in [["region"], ["zip"], ["birth_year"], ["birth_date"],
              ["region", "birth_year"], ["zip", "birth_year"],
              ["zip", "birth_date"]]:
    sizes = class_sizes(customers, quasi)
    print(f"{' + '.join(quasi):<26} {np.mean(sizes == 1):6.1%}  "
          f"{np.mean(sizes < 5):8.1%}")


# ---- Listing 16.4 ----
# The "de-identified" release: the churn population without
# names or emails.
release = pop.join(customers.select("customer_id", "zip", "birth_date"),
                   on="customer_id")
release = release.select("customer_id", "zip", "birth_date", "plan", "churned")
# Public information about a random tenth of all customers, with
# names.
rng = np.random.default_rng(16)
public = customers.take(rng.choice(customers.num_rows, customers.num_rows // 10,
                                   replace=False))
public = public.select("customer_id", "name", "zip", "birth_date")
links = public.join(release.rename({"customer_id": "matched_id"}),
                    on=["zip", "birth_date"])
per_person = links.group("customer_id", candidates=("matched_id", "size"))
unique = per_person.where(per_person["candidates"] == 1)["customer_id"]
hits = links.where(np.isin(links["customer_id"], unique))
correct = np.sum(hits["customer_id"] == hits["matched_id"])
in_release = np.isin(public["customer_id"], release["customer_id"]).sum()
print(f"public list: {public.num_rows:,} names; {in_release} are in the release")
print(f"linked to exactly one released row: {unique.size}, correctly: {correct}")
hits.select("name", "zip", "birth_date", "plan", "churned").head(3).show()


# ---- Listing 16.5 ----
from tinyds.plot import Figure
from tinyds.privacy import randomized_response, rr_epsilon, rr_estimate
from tinyds.report import write_text

# The sensitive fact: did the customer pay any 2024 invoice over
# 14 days late?
inv = company["invoices"]
in_2024 = inv.where(inv["invoice_date"].astype("datetime64[Y]")
                    == np.datetime64("2024", "Y"))
days = (in_2024["paid_date"] - in_2024["invoice_date"]).astype(float)
late = np.isnat(in_2024["paid_date"]) | (days > 14)
billed = np.unique(in_2024["customer_id"])
truth = np.isin(billed, in_2024["customer_id"][late])
print(f"{billed.size:,} customers billed in 2024; {truth.mean():.4f} ever late")

rng = np.random.default_rng(2024)
n, sims = 1000, 2000
print("    p  epsilon  formula SE  simulated SD  mean estimate")
rows = []
for p in [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55]:
    estimates = []
    for _ in range(sims):
        sample = truth[rng.choice(billed.size, n, replace=False)]
        answers = randomized_response(sample, p, rng)
        estimates.append(rr_estimate(answers, p).estimate)
    lam = (1 - p) + (2 * p - 1) * truth.mean()
    se = np.sqrt(lam * (1 - lam) / n) / abs(2 * p - 1)
    eps = rr_epsilon(p) if p < 1 else np.inf
    rows.append((p, eps, se, np.std(estimates)))
    print(f"{p:5.2f}  {eps:7.2f}  {se:10.4f}  {np.std(estimates):12.4f}  "
          f"{np.mean(estimates):13.4f}")

finite = [r for r in rows if np.isfinite(r[1])]
fig = Figure(640, 320, "The price of privacy in randomized response (n = 1,000)",
             xlabel="Privacy parameter epsilon (smaller is more private)",
             ylabel="Standard error of the estimate")
fig.line([r[1] for r in finite], [r[2] for r in finite], label="formula")
fig.scatter([r[1] for r in finite], [r[3] for r in finite], size=4, alpha=1,
            label="simulated, 2,000 surveys")
fig.hline(rows[0][2], label="direct question, no privacy")
fig.legend()
write_text(fig.to_svg(), "Figures/ch16/fig16_02.svg")


# ---- Listing 16.16 ----
import itertools

from tinyds.regress import Logit, design_matrix
from tinyds.table import Table

choices = {"cutoff": ["2023-12-31", "2024-06-30", "2024-12-31"],
           "horizon": [3, 6],
           "adjust": ["none", "contract", "contract+tenure+charge"],
           "population": ["all", "tenure >= 3"]}
terms = {"none": [], "contract": ["contract"],
         "contract+tenure+charge": ["contract", "tenure_months", "monthly_charge"]}
results = []
for cutoff, horizon, adjust, population in itertools.product(*choices.values()):
    pop = churn_population(company, cutoff, horizon)
    if population == "tenure >= 3":
        pop = pop.where(pop["tenure_months"] >= 3)
    pop = pop.with_column("electronic",
                          (pop["payment_method"] == "electronic").astype(float))
    X, names = design_matrix(pop, ["electronic"] + terms[adjust])
    fit = Logit().fit(X, pop["churned"], names)
    results.append({"cutoff": cutoff, "horizon": horizon, "adjust": adjust,
                    "population": population, "n": pop.num_rows,
                    "coef": fit.coef_[1], "se": fit.se_[1]})
multiverse = Table.from_rows(results)
odds = np.exp(multiverse["coef"])
print(f"{multiverse.num_rows} analyses; odds ratio {odds.min():.2f} to "
      f"{odds.max():.2f}, median {np.median(odds):.2f}")
z = multiverse["coef"] / multiverse["se"]
print("significant at 5%:", int(np.sum(np.abs(z) > 1.96)))
print(f"median standard error of a log odds ratio: {np.median(multiverse['se']):.3f}")
for choice in choices:
    summary = multiverse.group(choice, mean_coef=("coef", "mean"),
                               lo=("coef", "min"), hi=("coef", "max"))
    for row in summary.rows():
        print(f"  {choice:<10} {str(row[choice]):<24} odds ratio "
              f"{np.exp(row['mean_coef']):.2f} (range {np.exp(row['lo']):.2f} "
              f"to {np.exp(row['hi']):.2f})")

order = np.argsort(multiverse["coef"], kind="stable")
ranked = multiverse.take(order).with_column("rank", np.arange(1, 37.0))
fig = Figure(640, 320, "A multiverse of 36 analyses: electronic payment and churn",
             xlabel="Analysis, sorted by estimate",
             ylabel="Odds ratio for electronic payment", yscale="log")
for horizon in [3, 6]:
    part = ranked.where(ranked["horizon"] == horizon)
    fig.errorbar(part["rank"], np.exp(part["coef"]),
                 np.exp(part["coef"] - 1.96 * part["se"]),
                 np.exp(part["coef"] + 1.96 * part["se"]),
                 label=f"{horizon}-month horizon")
fig.hline(1.0)
fig.legend()
write_text(fig.to_svg(), "Figures/ch16/fig16_04.svg")
