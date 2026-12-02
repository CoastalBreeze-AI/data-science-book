"""Chapter 16 lab: Listings 16.1, 16.2, 16.3, 16.4, 16.5, 16.13, 16.14, 16.15.

Generated from the chapter by tools/listings.py, so it matches the printed
code; regenerate it rather than editing it. Run it from the book's root
folder, so that figures are written to Figures/, for example:
    python "Instructor Materials/Labs/labs/ch16_release_lab.py"
"""
import os
import sys

# Make tinyds, in the folder above this one, importable.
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


# ---- Listing 16.13 ----
import shutil

from tinyds.infer import proportion_interval
from tinyds.io import write_csv
from tinyds.report import (check_manifest, figure_markdown, manifest,
                           markdown_table, render_report, to_json, write_json)


def build_report(folder, seed=0, cutoff="2024-12-31", horizon_months=6,
                 n_boot=2000):
    """Writes the churn report and every file it rests on; returns the manifest."""
    pop = churn_population(make_company(), cutoff, horizon_months)
    by = pop.group("contract", customers=("churned", "size"),
                   churned=("churned", "sum"))
    ci = proportion_interval(by["churned"], by["customers"])
    rates = by.with_columns(rate=ci.estimate, low=ci.low, high=ci.high)
    m2m = pop["contract"] == "month-to-month"
    gap = bootstrap((pop["churned"][m2m], pop["churned"][~m2m]),
                    lambda a, b: a.mean() - b.mean(), n_boot=n_boot, seed=seed)

    fig = Figure(640, 300, f"Churn within {horizon_months} months of {cutoff}, "
                 "by contract", ylabel="Share who cancelled")
    fig.errorbar(rates["contract"], rates["rate"], rates["low"], rates["high"])
    paths = [os.path.join(folder, name) for name in
             ["churn_by_contract.svg", "rates.csv", "results.json"]]
    # fixed line endings, like fig.save
    write_text(fig.to_svg(), paths[0])
    write_csv(rates, paths[1])
    write_json({"customers": pop.num_rows, "churn_rate": pop["churned"].mean(),
                "gap": gap.estimate, "gap_low": gap.low, "gap_high": gap.high},
               paths[2])
    params = {"cutoff": cutoff, "horizon_months": horizon_months, "n_boot": n_boot}

    points = [round(100 * v) for v in (gap.estimate, gap.low, gap.high)]
    summary = [
        f"Month-to-month customers cancelled at a rate {points[0]} percentage "
        f"points higher than customers on contracts (95% interval {points[1]} "
        f"to {points[2]} points).",
        f"Of {pop.num_rows:,} customers active on {cutoff}, "
        f"{pop['churned'].mean():.1%} cancelled within {horizon_months} months.",
        "This is an association. Customers chose their contracts, so it doesn't "
        "show how many would stay if moved to a contract."]
    body = ["Churn rates with 95% Wilson intervals:",
            markdown_table(rates.select("contract", "customers", "rate", "low",
                                        "high")),
            figure_markdown("churn_by_contract.svg", "Churn by contract type: "
                            "month-to-month far above one-year and two-year",
                            "Churn by contract, with 95% intervals.")]
    text = render_report("Who Cancels? Churn by Contract", summary,
                         [("Churn by contract", body)],
                         manifest(paths, folder, seed, params))
    paths.append(write_text(text, os.path.join(folder, "report.md")))
    record = manifest(paths, folder, seed, params)
    write_json(record, os.path.join(folder, "MANIFEST.json"))
    return record


runs = [tempfile.mkdtemp() for _ in range(3)]
first, second = build_report(runs[0]), build_report(runs[1])
print("manifests identical:", to_json(first) == to_json(second))
print("rerun checked against the first manifest:", check_manifest(first, runs[1]))
build_report(runs[2], seed=1)
print("seed 1 checked against it:", check_manifest(first, runs[2]))
for f in first["files"]:
    print(f"{f['path']:<22} {f['bytes']:6,} bytes  {f['sha256'][:16]}")
shutil.copyfile(os.path.join(runs[0], "churn_by_contract.svg"),
                "Figures/ch16/fig16_03.svg")
with open(os.path.join(runs[0], "report.md"), encoding="utf-8") as f:
    print("\nreport.md, indented:")
    print("".join("  " + line if line.strip() else line for line in f), end="")


# ---- Listing 16.14 ----
from tinyds.privacy import (DATE_LEVELS, anonymize, equivalence_classes,
                            generalization_lattice, generalize_zip, k_anonymity,
                            l_diversity)

quasi = ["zip", "birth_date"]
print(f"release: {release.num_rows:,} rows, k = {k_anonymity(release, quasi)}")
ladders = {
    "zip": [("5 digits", lambda z: z), ("3 digits", lambda z: generalize_zip(z, 3)),
            ("1 digit", lambda z: generalize_zip(z, 1)),
            ("none", lambda z: generalize_zip(z, 0))],
    "birth_date": [(level, lambda d, level=level: generalize_date(d, level))
                   for level in DATE_LEVELS],
}
lattice = generalization_lattice(release, ladders, k=5)
lattice.where(lattice["at_risk"] < 500).drop("_levels").show(20)

safe, levels = anonymize(release, ladders, k=5, max_suppressed=0.02)
print(f"\nchosen: {levels}; kept {safe.num_rows:,} of {release.num_rows:,} rows, "
      f"k = {k_anonymity(safe, quasi)}")
classes = equivalence_classes(safe, quasi)
print(f"{classes.num_rows} classes; sizes {classes['size'].min()} to "
      f"{classes['size'].max()}, median {np.median(classes['size']):.0f}")
print("l-diversity for churned:", l_diversity(safe, quasi, "churned"))
share = safe.group(quasi, n=("churned", "size"), rate=("churned", "mean"))
same = (share["rate"] == 0) | (share["rate"] == 1)
print(f"classes where everyone has the same churned value: {same.sum()}, "
      f"holding {share['n'][same].sum()} customers")

# The attacker generalizes the public list the same way and
# tries again.
coarse = public.with_columns(birth_date=generalize_date(public["birth_date"],
                                                         levels["birth_date"]))
tries = coarse.join(safe.rename({"customer_id": "matched_id"}), on=quasi)
counts = tries.group("customer_id", candidates=("matched_id", "size"))
print(f"public names with candidates: {counts.num_rows:,}; with exactly one: "
      f"{np.sum(counts['candidates'] == 1)}; median candidates: "
      f"{np.median(counts['candidates']):.0f}")


# ---- Listing 16.15 ----
from tinyds.infer import coverage


def survey(rng, p=0.75, n=1000):
    """One randomized response survey of n customers billed in 2024."""
    sample = truth[rng.choice(billed.size, n, replace=False)]
    return randomized_response(sample, p, rng)


answers = survey(np.random.default_rng(7))
print(f"yes answers: {answers.mean():.3f}; estimate {rr_estimate(answers, 0.75)}; "
      f"truth {truth.mean():.3f}; epsilon {rr_epsilon(0.75):.2f}")
for p in [0.75, 0.9]:
    cov = coverage(lambda rng: survey(rng, p), lambda a: rr_estimate(a, p),
                   truth.mean(), n_sims=1000, seed=1)
    print(f"p = {p}: 95% interval covered the truth in {cov.rate:.3f} of "
          f"1,000 surveys (se {cov.se:.3f}); mean width "
          f"{np.mean(cov.high - cov.low):.3f}")
