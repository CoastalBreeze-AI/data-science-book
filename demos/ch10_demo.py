"""Chapter 10 demonstrations: Listings 10.1, 10.2, 10.3, 10.4, 10.5, 10.6,
10.7, 10.8, 10.9, 10.10, 10.18.

Generated from the chapter, so it matches the printed code.
Printed numbers match the book's, except timings.
Run it from the folder that contains demos/ and tinyds/:
    python -X utf8 demos/ch10_demo.py
"""
import os
import sys

# Make tinyds, in the folder above demos/, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 10.1 ----
from itertools import combinations
from math import comb

cups = range(8)
# which four cups really had milk poured first
milk_first = {0, 1, 2, 3}
# Under H0 the lady can't tell, so her four choices are a random
# 4 of 8.
choices = list(combinations(cups, 4))
correct = [len(milk_first & set(c)) for c in choices]
print(f"ways to choose 4 cups of 8: {len(choices)} (comb(8, 4) = {comb(8, 4)})")
print("correct  ways  probability  P(at least this many)")
for k in range(4, -1, -1):
    ways = correct.count(k)
    tail = sum(1 for c in correct if c >= k)
    print(f"{k:>7} {ways:>5} {ways / 70:>12.4f} {tail / 70:>22.4f}")


# ---- Listing 10.2 ----
import numpy as np

from tinyds.data import make_company
from tinyds.plot import Figure

company = make_company()
subs, usage = company["subscriptions"], company["usage"]
# The 2025 customers: signed up before 2025 and still active at
# the snapshot.
full_year = (subs["start_date"] < np.datetime64("2025-01-01")) & np.isnat(
    subs["end_date"])
in_2025 = usage["month"] >= np.datetime64("2025-01-01")
hours = usage.where(in_2025).group("customer_id", hours=("hours", "mean"))
year = subs.where(full_year).select("customer_id", "plan").join(hours, on="customer_id")
premium = year["hours"][year["plan"] == "premium"]
basic = year["hours"][year["plan"] == "basic"]
print(f"all 2025 customers: premium {premium.size:,}, mean {premium.mean():.2f}; "
      f"basic {basic.size:,}, mean {basic.mean():.2f}")

rng = np.random.default_rng(1)
# the analyst's samples
x = rng.choice(premium, 30, replace=False)
y = rng.choice(basic, 30, replace=False)
observed = x.mean() - y.mean()
pooled = np.concatenate([x, y])
null = np.empty(9999)
for i in range(null.size):
    # H0: the plan labels don't matter
    shuffled = rng.permutation(pooled)
    null[i] = shuffled[:30].mean() - shuffled[30:].mean()
extreme = np.sum(np.abs(null) >= abs(observed))
print(f"sample means {x.mean():.2f} and {y.mean():.2f}, difference {observed:.2f}")
print(f"shuffles at least as extreme: {extreme} of {null.size}, "
      f"p = {(1 + extreme) / (null.size + 1):.4f}")

fig = Figure(640, 300, "Differences in mean hours after shuffling the plan labels",
             xlabel="Premium minus basic, mean monthly hours", ylabel="Shuffles")
fig.hist(null, bins=np.arange(-20, 20.5, 1.0)).vline(observed).vline(-observed)
fig.save("Figures/ch10/fig10_01.svg")


# ---- Listing 10.3 ----
from tinyds.hypothesis import permutation_test, welch_t_test

result = welch_t_test(x, y)
print(result)
print("permutation p:", permutation_test(x, y, seed=3).pvalue)
for level in (0.95, 0.99):
    iv = welch_t_test(x, y, level=level).interval
    print(f"{level:.0%} interval {iv}: excludes 0 = {not iv.covers(0)}, "
          f"p < {1 - level:.2f} = {result.pvalue < 1 - level}")


# ---- Listing 10.4 ----
from tinyds.hypothesis import paired_t_test

def month_hours(month, name):
    """Hours in one month, one row per customer, in a column called name."""
    rows = usage.where(usage["month"] == np.datetime64(month))
    return rows.select("customer_id", "hours").rename({"hours": name})

both = (subs.where(full_year).select("customer_id")
        .join(month_hours("2025-01-01", "jan"), on="customer_id")
        .join(month_hours("2025-07-01", "jul"), on="customer_id"))
diff = both["jan"] - both["jul"]
print(f"population: {both.num_rows:,} customers, mean January "
      f"{both['jan'].mean():.2f}, July {both['jul'].mean():.2f}, "
      f"difference {diff.mean():.2f}")
s = both.take(rng.choice(both.num_rows, 100, replace=False))
print(paired_t_test(s["jan"], s["jul"]))
print(permutation_test(s["jan"], s["jul"], paired=True, seed=4))
print("ignoring the pairing:")
print(welch_t_test(s["jan"], s["jul"]))
print(f"sd of hours {np.std(s['jan'], ddof=1):.1f}, sd of differences "
      f"{np.std(s['jan'] - s['jul'], ddof=1):.1f}")


# ---- Listing 10.5 ----
from tinyds.hypothesis import chi2_independence, expected_counts

subs_r = subs.join(company["customers"].select("customer_id", "region"),
                   on="customer_id")
cutoff, horizon = np.datetime64("2024-12-31"), np.datetime64("2025-07-01")
start, end = subs_r["start_date"], subs_r["end_date"]
at_risk = subs_r.where((start <= cutoff) & (np.isnat(end) | (end > cutoff)))
at_risk = at_risk.with_column("churned", (at_risk["end_date"] < horizon) * 1.0)
g = at_risk.group("region", n=("churned", "size"), k=("churned", "sum"))
# churned, stayed
observed = np.column_stack([g["k"], g["n"] - g["k"]])
expected = expected_counts(observed)
print("region   churned  stayed   expected churned  stayed")
for i, region in enumerate(g["region"]):
    print(f"{region:<8}{observed[i, 0]:8.0f}{observed[i, 1]:8.0f}"
          f"{expected[i, 0]:19.1f}{expected[i, 1]:8.1f}")
stat = np.sum((observed - expected) ** 2 / expected)
print(f"chi-square by hand: {stat:.3f}")
print(chi2_independence(observed))


# ---- Listing 10.6 ----
from tinyds.hypothesis import power_by_simulation

standard = year["hours"][year["plan"] == "standard"]
pairs = {"basic vs basic (H0 true)": (basic, basic),
         "premium vs standard": (premium, standard),
         "premium vs basic": (premium, basic)}
sizes = [10, 20, 40, 80, 160, 320]
power = {}
print(f"{'n per group':<26}" + "".join(f"{n:>7}" for n in sizes))
for name, (pop_x, pop_y) in pairs.items():
    power[name] = [power_by_simulation(
        # independent draws
        lambda r: (r.choice(pop_x, n), r.choice(pop_y, n)),
        welch_t_test, n_sims=1000, seed=5) for n in sizes]
    print(f"{name:<26}" + "".join(f"{p.power:7.3f}" for p in power[name]))

fig = Figure(640, 320, "Power of Welch's t-test at the 5 percent level",
             xlabel="Customers per group", ylabel="Share of samples rejecting H0",
             xscale="log", ylim=(0, 1))
for name, results in power.items():
    fig.line(sizes, [p.power for p in results], label=name)
fig.hline(0.05).hline(0.8)
fig.legend()
fig.save("Figures/ch10/fig10_02.svg")


# ---- Listing 10.7 ----
from tinyds.hypothesis import cohens_d, proportion_test, risk_ratio
from tinyds.infer import z_critical

# two-sided 5 percent, 80 percent power
z = z_critical(0.95) + z_critical(0.60)
for name, other in [("basic", basic), ("standard", standard)]:
    delta = premium.mean() - other.mean()
    n80 = z ** 2 * (premium.var() + other.var()) / delta ** 2
    print(f"premium vs {name}: difference {delta:.2f} hours, "
          f"d = {cohens_d(premium, other):.2f}, n for 80% power about {n80:.0f}")
churn = at_risk["churned"]
e = at_risk["payment_method"] == "electronic"
k1, n1, k2, n2 = churn[e].sum(), e.sum(), churn[~e].sum(), (~e).sum()
print(f"churn, electronic vs other: {k1 / n1:.3f} vs {k2 / n2:.3f}")
print("  risk difference:", proportion_test(k1, n1, k2, n2).interval)
print("  risk ratio:     ", risk_ratio(k1, n1, k2, n2))
# Two huge groups whose true churn rates differ by 0.2
# percentage points.
big = 2_000_000
k_a, k_b = rng.binomial(big, 0.250), rng.binomial(big, 0.252)
print("two groups of 2,000,000:")
print(proportion_test(k_b, big, k_a, big))


# ---- Listing 10.8 ----
from tinyds.plot import facet

at_40 = {name: results[sizes.index(40)].pvalues for name, results in power.items()}
fig = facet(at_40, lambda panel, p: panel.hist(p, bins=np.linspace(0, 1, 21)),
            width=640, height=260, title="p-values from 1,000 samples of 40 per group",
            xlabel="p-value", ylabel="Samples")
fig.save("Figures/ch10/fig10_03.svg")
for name, p in at_40.items():
    print(f"{name:<26} share below 0.05: {np.mean(p < 0.05):.3f}, "
          f"below 0.5: {np.mean(p < 0.5):.3f}")
s_prem = rng.choice(premium, 30, replace=False)
s_std = rng.choice(standard, 30, replace=False)
print("premium vs standard, 30 each:")
print(welch_t_test(s_prem, s_std))


# ---- Listing 10.9 ----
from tinyds.hypothesis import adjust_pvalues

rng = np.random.default_rng(6)
print("   m  any p < 0.05  1 - 0.95^m  Bonferroni  Holm")
for m in (1, 5, 20, 100):
    # 10,000 families of m true null hypotheses
    p = rng.random((10_000, m))
    raw = np.mean((p < 0.05).any(axis=1))
    bonf = np.mean((p < 0.05 / m).any(axis=1))
    holm = np.mean([(adjust_pvalues(row, "holm") <= 0.05).any() for row in p[:2000]])
    print(f"{m:>4}{raw:14.3f}{1 - 0.95 ** m:12.3f}{bonf:12.3f}{holm:6.3f}")

p = np.array([0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344, 0.0459,
              0.3240, 0.4262])
for method in ("bonferroni", "holm", "bh"):
    adj = adjust_pvalues(p, method)
    print(f"{method:<11}", " ".join(f"{a:.3f}" for a in adj),
          f" rejected: {np.sum(adj <= 0.05)}")


# ---- Listing 10.10 ----
from tinyds.hypothesis import proportion_test

people = at_risk.join(company["customers"].select("customer_id", "channel",
                                                  "birth_date"), on="customer_id")
age_now = (cutoff - people["birth_date"]).astype(int) / 365.25
end = people["end_date"]
outcomes = {"6 months": end < horizon, "3 months": end < np.datetime64("2025-04-01")}


def p_value(rows, outcome):
    """Two-proportion test: social-channel customers against the rest."""
    social = people["channel"][rows] == "social"
    y = outcome[rows]
    # no events (or all): nothing to compare
    if y.sum() in (0, y.size):
        return 1.0
    return proportion_test(y[social].sum(), social.sum(),
                           y[~social].sum(), (~social).sum()).pvalue


rng = np.random.default_rng(7)
honest = hacked = 0
n_studies = 1000
for _ in range(n_studies):
    rows = rng.choice(people.num_rows, 600, replace=False)
    ps = []
    for outcome in outcomes.values():
        for keep in (np.ones(rows.size, bool), age_now[rows] < 70):
            for contract in ("all", "month-to-month", "one-year", "two-year"):
                sub = keep if contract == "all" else keep & (
                    people["contract"][rows] == contract)
                ps.append(p_value(rows[sub], outcome))
    # the one analysis planned in advance
    honest += ps[0] < 0.05
    hacked += min(ps) < 0.05  # the best of 16 analyses
social = people["channel"] == "social"
print(f"population churn: social {people['churned'][social].mean():.3f}, "
      f"others {people['churned'][~social].mean():.3f}")
print(f"planned analysis significant in {honest / n_studies:.3f} of studies")
print(f"best of 16 analyses significant in {hacked / n_studies:.3f} of studies")


# ---- Listing 10.18 ----
import numpy as np

from tinyds.hypothesis import adjust_pvalues
from tinyds.prob import norm_sf

m, m0, shift, q = 200, 160, 2.5, 0.10
real = np.arange(m) >= m0
rng = np.random.default_rng(9)


def simulate(rho, n_sims=2000):
    """FDR, FWER, and power of four procedures for one-sided z-tests whose
    statistics are equicorrelated with correlation rho."""
    out = {name: np.zeros(3) for name in ("holm", "bh", "by", "storey")}
    for _ in range(n_sims):
        shared = rng.normal()
        z = np.sqrt(rho) * shared + np.sqrt(1 - rho) * rng.normal(size=m)
        p = norm_sf(z + shift * real)
        # Storey's estimate, lambda = 0.5
        pi0 = min(1.0, np.mean(p > 0.5) / 0.5)
        adjusted = {"holm": adjust_pvalues(p, "holm"), "bh": adjust_pvalues(p, "bh"),
                    "by": adjust_pvalues(p, "by"),
                    "storey": pi0 * adjust_pvalues(p, "bh")}
        for name, adj in adjusted.items():
            reject = adj <= q
            false = np.sum(reject & ~real)
            out[name] += [false / max(reject.sum(), 1), false > 0,
                          np.sum(reject & real) / real.sum()]
    return {name: v / n_sims for name, v in out.items()}


print(f"m = {m}, m0 = {m0}, q = {q}; BH's bound q m0 / m = {q * m0 / m:.3f}")
for rho in (0.0, 0.5):
    print(f"correlation {rho}:   FDR   FWER  power")
    for name, (fdr, fwer, power) in simulate(rho).items():
        print(f"  {name:<16}{fdr:6.3f}{fwer:7.3f}{power:7.3f}")
