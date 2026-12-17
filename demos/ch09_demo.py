"""Chapter 9 demonstrations: Listings 9.1, 9.2, 9.3, 9.4, 9.5, 9.6, 9.7, 9.8,
9.9, 9.10, 9.11, 9.19.

Generated from the chapter, so it matches the printed code.
Printed numbers match the book's, except timings.
Run it from the folder that contains demos/ and tinyds/:
    python -X utf8 demos/ch09_demo.py
"""
import os
import sys

# Make tinyds, in the folder above demos/, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 9.1 ----
import numpy as np

from tinyds.data import make_company

company = make_company()
# the population
charge = company["subscriptions"]["monthly_charge"]
N, mu, sigma = charge.size, charge.mean(), charge.std()
print(f"population: N = {N:,}, mean = {mu:.2f}, sd = {sigma:.2f}")

rng = np.random.default_rng(1)
for draw in range(3):
    sample = rng.choice(charge, size=100, replace=False)
    print(f"sample {draw + 1}: n = 100, mean = {sample.mean():.2f}, "
          f"sd = {sample.std(ddof=1):.2f}")


# ---- Listing 9.2 ----
from tinyds.plot import facet


def sample_means(population, n, n_samples, rng):
    """Means of n_samples simple random samples of size n, without replacement."""
    return np.array([rng.choice(population, size=n, replace=False).mean()
                     for _ in range(n_samples)])


rng = np.random.default_rng(2)
sizes = (10, 40, 160)
means = {f"n = {n}": sample_means(charge, n, 10_000, rng) for n in sizes}
print(f"{'':>9}{'mean':>9}{'sd':>8}{'sigma/sqrt(n)':>15}")
for (label, m), n in zip(means.items(), sizes):
    print(f"{label:>9}{m.mean():9.2f}{m.std():8.2f}{sigma / np.sqrt(n):15.2f}")

fig = facet(means, lambda panel, m: panel.hist(m, bins=np.arange(36, 83, 1.0))
            .vline(mu), width=640, height=260, xlim=(36, 82),
            title="Sampling distribution of the mean monthly charge",
            xlabel="Sample mean ($)", ylabel="Samples")
fig.save("Figures/ch09/fig09_01.svg")


# ---- Listing 9.3 ----
def tank_estimates(N, k, n_sims, rng):
    """Three estimates of N from k serial numbers drawn without replacement."""
    est = np.empty((n_sims, 3))
    for i in range(n_sims):
        # numbered 1..N
        serials = rng.choice(N, size=k, replace=False) + 1
        m = serials.max()
        est[i] = m, 2 * serials.mean() - 1, m + m / k - 1
    return est


rng = np.random.default_rng(3)
N = 300
print(f"{'k':>4} {'estimator':<16}{'mean':>8}{'bias':>8}{'sd':>8}{'rmse':>8}")
for k in (5, 20, 80):
    est = tank_estimates(N, k, 20_000, rng)
    for j, name in enumerate(["maximum", "2 * mean - 1", "m + m/k - 1"]):
        e = est[:, j]
        rmse = np.sqrt(np.mean((e - N) ** 2))
        print(f"{k:>4} {name:<16}{e.mean():8.1f}{e.mean() - N:8.1f}"
              f"{e.std():8.1f}{rmse:8.1f}")


# ---- Listing 9.4 ----
from tinyds.infer import proportion_se, standard_error

sample = np.random.default_rng(4).choice(charge, size=100, replace=False)
print(f"one sample of 100: mean {sample.mean():.2f}, "
      f"estimated SE {standard_error(sample):.2f} (true SE {sigma / 10:.2f})")

# Customers active on 2024-12-31; churned = cancelled by
# 2025-06-30.
subs = company["subscriptions"]
cutoff, horizon = np.datetime64("2024-12-31"), np.datetime64("2025-07-01")
start, end = subs["start_date"], subs["end_date"]
at_risk = subs.where((start <= cutoff) & (np.isnat(end) | (end > cutoff)))
# NaT compares False
churned = (at_risk["end_date"] < horizon).astype(float)
p = churned.mean()
print(f"churn population: {churned.size:,} customers, churn rate {p:.4f}")

rng = np.random.default_rng(5)
M = churned.size
print(f"{'n':>6}{'SE formula':>12}{'with FPC':>10}{'sd of 5,000 sample rates':>26}")
for n in (100, 400, 1600):
    rates = [rng.choice(churned, n, replace=False).mean() for _ in range(5000)]
    se = np.sqrt(p * (1 - p) / n)
    # sampling a large share of a finite group
    fpc = np.sqrt((M - n) / (M - 1))
    print(f"{n:>6}{se:12.4f}{se * fpc:10.4f}{np.std(rates):26.4f}")
k = rng.choice(churned, 400, replace=False).sum()
print(f"one sample of 400: {k:.0f} churned, rate {k / 400:.3f}, "
      f"estimated SE {proportion_se(k, 400):.4f}")


# ---- Listing 9.5 ----
from tinyds.infer import t_interval
from tinyds.plot import Figure

print("one sample of 100:", t_interval(sample))

rng = np.random.default_rng(6)
ivs = [t_interval(rng.choice(charge, 40, replace=False)) for _ in range(100)]
low, high = np.array([iv.low for iv in ivs]), np.array([iv.high for iv in ivs])
miss = (low > mu) | (high < mu)
est = np.array([iv.estimate for iv in ivs])
x = np.arange(1, 101)
fig = Figure(640, 300, "100 t intervals from samples of 40 customers",
             xlabel="Sample", ylabel="Mean monthly charge ($)")
fig.errorbar(x[~miss], est[~miss], low[~miss], high[~miss], label="covers")
fig.errorbar(x[miss], est[miss], low[miss], high[miss], label="misses")
fig.hline(mu).legend()
fig.save("Figures/ch09/fig09_02.svg")
print(f"{miss.sum()} of 100 intervals miss the population mean {mu:.2f}")


# ---- Listing 9.6 ----
from tinyds.infer import coverage

hours = company["tickets"]["hours_to_resolve"]
print(f"hours to resolve: mean {hours.mean():.2f}, median {np.median(hours):.2f}, "
      f"max {hours.max():.0f}")
print(f"{'n':>5}{'monthly charge':>16}{'hours to resolve':>18}")
for n in (10, 40, 160):
    row = []
    for pop in (charge, hours):
        c = coverage(lambda rng: rng.choice(pop, n, replace=False), t_interval,
                     truth=pop.mean(), n_sims=10_000, seed=n)
        row.append(f"{c.rate:.3f} ({c.se:.3f})")
    print(f"{n:>5}{row[0]:>16}{row[1]:>18}")


# ---- Listing 9.7 ----
from tinyds.infer import proportion_interval
from tinyds.prob import binom_pmf


def exact_coverage(n, p_grid, method):
    """P(interval covers p) for each p, summing over every possible count k."""
    k = np.arange(n + 1)
    iv = proportion_interval(k, n, method=method)
    covers = (iv.low[None, :] <= p_grid[:, None]) & (p_grid[:, None] <= iv.high)
    return (binom_pmf(k, n, p_grid[:, None]) * covers).sum(axis=1)


n, grid = 50, np.linspace(0.005, 0.995, 397)
fig = Figure(640, 320, f"Coverage of nominal 95% intervals for a proportion, n = {n}",
             xlabel="True proportion p", ylabel="Coverage", ylim=(0.2, 1.0))
print(f"{'method':<15}{'min':>7}{'mean':>7}   coverage at p = .02, .05, .10, .25")
for method in ("wald", "agresti-coull", "wilson"):
    cov = exact_coverage(n, grid, method)
    at = exact_coverage(n, np.array([0.02, 0.05, 0.10, 0.25]), method)
    print(f"{method:<15}{cov.min():7.3f}{cov.mean():7.3f}   "
          + "  ".join(f"{c:.3f}" for c in at))
    fig.line(grid, cov, width=1.2, label=method)
fig.hline(0.95).legend()
fig.save("Figures/ch09/fig09_03.svg")

for m in ("wald", "wilson"):
    print(f"{m:<7} 0 of 30:", proportion_interval(0, 30, method=m),
          "   3 of 30:", proportion_interval(3, 30, method=m))


# ---- Listing 9.8 ----
from tinyds.infer import bootstrap, bootstrap_replicates

rng = np.random.default_rng(8)
tickets = rng.choice(hours, 200, replace=False)
reps = bootstrap_replicates(tickets, np.median, n_boot=4000, seed=1)
truth = [np.median(rng.choice(hours, 200, replace=False)) for _ in range(4000)]
print(f"population median {np.median(hours):.2f}; "
      f"sample median {np.median(tickets):.2f}")
print(f"sd of bootstrap medians {reps.std():.2f}; "
      f"sd of medians of new samples {np.std(truth):.2f}")
for method in ("percentile", "bca"):
    print(f"{method:<10}", bootstrap(tickets, np.median, 4000, method=method, seed=1))

pct = bootstrap(tickets, np.median, 4000, seed=1)
fig = Figure(640, 300, "4,000 bootstrap medians from one sample of 200 tickets",
             xlabel="Median hours to resolve", ylabel="Resamples")
fig.hist(reps, bins=np.arange(3.0, 9.0, 0.2))
fig.vline(pct.low, label="95% percentile interval").vline(pct.high)
fig.vline(np.median(hours), color="#000000", dash=None, label="population median")
fig.legend()
fig.save("Figures/ch09/fig09_04.svg")


# ---- Listing 9.9 ----
def in_2025(dates):
    """True for dates in calendar year 2025."""
    return dates.astype("datetime64[Y]") == np.datetime64("2025", "Y")


def ratio(rows):
    """Total revenue divided by total hours, for rows of (revenue, hours)."""
    return rows[:, 0].sum() / rows[:, 1].sum()


def diff_medians(a, b):
    """Median of the first group minus median of the second."""
    return np.median(a) - np.median(b)


inv, use = company["invoices"], company["usage"]
rev = inv.where(in_2025(inv["invoice_date"])).group("customer_id",
                                                    rev=("amount", "sum"))
hrs = use.where(in_2025(use["month"])).group("customer_id", hours=("hours", "sum"))
both = rev.join(hrs, on="customer_id")
# one row per customer
pairs = np.column_stack([both["rev"], both["hours"]])
print(f"{both.num_rows:,} customers billed in 2025; "
      f"revenue per hour streamed {ratio(pairs):.4f}")

rng = np.random.default_rng(9)
pick = pairs[rng.choice(len(pairs), 300, replace=False)]
print("ratio, sample of 300:  ", bootstrap(pick, ratio, method="bca"))

tk = company["tickets"]
tech = hours[tk["category"] == "technical"]
bill = hours[tk["category"] == "billing"]
print(f"population medians: technical {np.median(tech):.1f}, "
      f"billing {np.median(bill):.1f}")
groups = (rng.choice(tech, 100, replace=False), rng.choice(bill, 100, replace=False))
print("difference in medians: ", bootstrap(groups, diff_medians))


# ---- Listing 9.10 ----
plan = company["subscriptions"]["plan"]
# each customer's inclusion chance
pi = np.where(plan == "premium", 0.10, 0.02)
print(f"expected sample size {pi.sum():.0f}; premium share: population "
      f"{np.mean(plan == 'premium'):.3f}, expected in sample "
      f"{pi[plan == 'premium'].sum() / pi.sum():.3f}")


def estimates(rng):
    """Naive, Horvitz-Thompson, and Hajek means from one Poisson sample."""
    # each customer is included independently
    s = rng.random(charge.size) < pi
    y, w = charge[s], 1 / pi[s]
    return y.mean(), (w * y).sum() / charge.size, (w * y).sum() / w.sum()


rng = np.random.default_rng(10)
est = np.array([estimates(rng) for _ in range(4000)])
print(f"true mean {mu:.2f}")
for j, name in enumerate(["unweighted", "Horvitz-Thompson", "Hajek"]):
    e = est[:, j]
    print(f"{name:<17} mean {e.mean():6.2f}  bias {e.mean() - mu:5.2f}  "
          f"sd {e.std():.2f}")


# ---- Listing 9.11 ----
rows = use.where(in_2025(use["month"]))
ids, cluster = np.unique(rows["customer_id"], return_inverse=True)
# per customer
total = np.bincount(cluster, weights=rows["hours"])
months = np.bincount(cluster).astype(float)
print(f"{rows.num_rows:,} customer-months from {ids.size:,} customers; "
      f"mean hours per customer-month {total.sum() / months.sum():.2f}")


def clustered_sample(rng, n=100):
    """Mean hours per row and two standard errors, from n sampled customers."""
    c = rng.choice(ids.size, n, replace=False)
    # every month of each sampled customer
    y = rows["hours"][np.isin(cluster, c)]
    mean = total[c].sum() / months[c].sum()
    # pretends rows are independent
    naive = y.std(ddof=1) / np.sqrt(y.size)
    # ratio estimator, linearized
    resid = total[c] - mean * months[c]
    clustered = np.sqrt(np.sum(resid ** 2) / (n * (n - 1))) / months[c].mean()
    return mean, naive, clustered


rng = np.random.default_rng(11)
sims = np.array([clustered_sample(rng) for _ in range(2000)])
print(f"sd of the estimate over 2,000 samples: {sims[:, 0].std():.2f}")
print(f"average naive SE {sims[:, 1].mean():.2f}, "
      f"average clustered SE {sims[:, 2].mean():.2f}")
print(f"design effect {(sims[:, 0].std() / sims[:, 1].mean()) ** 2:.1f}")


# ---- Listing 9.19 ----
import math

import numpy as np

from tinyds.infer import bootstrap_replicates

N, k, level = 300, 20, 0.95
lo_q, hi_q = (1 - level) / 2, (1 + level) / 2
rng = np.random.default_rng(18)
serials = rng.choice(N, k, replace=False) + 1
reps = bootstrap_replicates(serials, np.max, n_boot=10_000, seed=1)
print(f"observed maximum {serials.max()}; bootstrap maxima equal to it: "
      f"{np.mean(reps == serials.max()):.3f} (theory {1 - (1 - 1 / k) ** k:.3f})")


def log_choose(n, r):
    """log C(n, r), or -inf when r > n."""
    if r > n:
        return -math.inf
    return math.lgamma(n + 1) - math.lgamma(r + 1) - math.lgamma(n - r + 1)


def exact_interval(M, k):
    """Every N under which the observed maximum M is not in either 2.5% tail."""
    Ns = np.arange(M, int(2 * M * lo_q ** (-1 / k)) + 2)
    log_total = np.array([log_choose(n, k) for n in Ns])
    # P(max <= M | N)
    below = np.exp(log_choose(M, k) - log_total)
    # P(max >= M | N)
    above = 1 - np.exp(log_choose(M - 1, k) - log_total)
    ok = Ns[(below >= lo_q) & (above >= lo_q)]
    return ok.min(), ok.max()


def three_intervals(serials, rng, m_sub=5, n_boot=1000):
    """Percentile bootstrap, m-out-of-n bootstrap, and exact intervals for N."""
    k, M = len(serials), serials.max()
    draws = serials[rng.integers(0, k, (n_boot, k))].max(axis=1)
    percentile = np.quantile(draws + draws / k - 1, [lo_q, hi_q])
    # k (N - M) / N has a limiting distribution; estimate it
    # from resamples of
    # size m_sub, where m_sub (M - M*) / M plays the same role.
    small = serials[rng.integers(0, k, (n_boot, m_sub))].max(axis=1)
    t_lo, t_hi = np.quantile(m_sub * (M - small) / M, [lo_q, hi_q])
    m_out_of_n = M / (1 - t_lo / k), M / (1 - min(t_hi, 0.999 * k) / k)
    return percentile, m_out_of_n, exact_interval(M, k)


print("for this sample:", ", ".join(f"[{lo:.0f}, {hi:.0f}]"
                                    for lo, hi in three_intervals(serials, rng)))
hits = np.zeros(3)
for _ in range(2000):
    s = rng.choice(N, k, replace=False) + 1
    hits += [lo <= N <= hi for lo, hi in three_intervals(s, rng)]
names = ["percentile bootstrap", "5-out-of-20 bootstrap", "exact"]
for name, h in zip(names, hits):
    print(f"{name:<22} coverage {h / 2000:.3f}")
