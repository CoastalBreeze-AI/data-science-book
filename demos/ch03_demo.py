"""Chapter 3 demonstrations: Listings 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8,
3.9, 3.10, 3.19.

Generated from the chapter, so it matches the printed code.
Printed numbers match the book's, except timings.
Run it from the folder that contains demos/ and tinyds/:
    python -X utf8 demos/ch03_demo.py
"""
import os
import sys

# Make tinyds, in the folder above demos/, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 3.1 ----
import itertools

import numpy as np

# Exact: list the 36 equally likely outcomes and count those in
# each event.
outcomes = list(itertools.product(range(1, 7), repeat=2))
events = {
    "A: sum >= 10": lambda a, b: a + b >= 10,
    "B: doubles": lambda a, b: a == b,
    "A and B": lambda a, b: a + b >= 10 and a == b,
    "A or B": lambda a, b: a + b >= 10 or a == b,
}
for name, event in events.items():
    count = sum(event(a, b) for a, b in outcomes)
    label = f"P({name})"
    print(f"{label:<16} = {count:2d}/36 = {count / 36:.4f}")

# Simulated: roll two dice many times and count how often A or B
# happens.
rng = np.random.default_rng(0)
for n in [100, 10_000, 1_000_000]:
    a, b = rng.integers(1, 7, size=(2, n))
    share = np.mean((a + b >= 10) | (a == b))
    print(f"n = {n:>9,}: share of rolls with A or B = {share:.4f}")


# ---- Listing 3.2 ----
import numpy as np

from tinyds.prob import binom_pmf, poisson_pmf

rng = np.random.default_rng(1)
n_draws = 100_000

# Binomial(20, 0.3): churners among 20 customers who each churn
# with p = 0.3.
binomial = rng.binomial(20, 0.3, size=n_draws)
# Poisson(8): signups on a day when 8 are expected.
poisson = rng.poisson(8.0, size=n_draws)
# Geometric(0.15): the first month (1, 2, ...) in which a
# customer cancels,
# if each month they cancel with probability 0.15.
geometric = rng.geometric(0.15, size=n_draws)


def geometric_pmf(k, p):
    """P(X = k) = (1 - p)^(k - 1) p, for k = 1, 2, ..."""
    return (1 - p) ** (k - 1) * p


names = ["Binomial(20, .3)", "Poisson(8)", "Geometric(.15)"]
print("  k  " + "".join(f"{name:<17}" for name in names).rstrip())
print("     " + ("exact   simul.   " * 3).rstrip())
for k in [1, 3, 6, 8, 12]:
    print(f"{k:3d}  {binom_pmf(k, 20, 0.3):.4f}  {np.mean(binomial == k):.4f}   "
          f"{poisson_pmf(k, 8.0):.4f}  {np.mean(poisson == k):.4f}   "
          f"{geometric_pmf(k, 0.15):.4f}  {np.mean(geometric == k):.4f}")


# ---- Listing 3.3 ----
import numpy as np

from tinyds.data import make_company

company = make_company()
customers, subs = company["customers"], company["subscriptions"]

# Month-to-month customers who signed up in 2020. Almost all
# have churned by
# the snapshot, so their tenure at cancellation is almost fully
# observed.
cohort = ((subs["contract"] == "month-to-month")
          & (customers["signup_date"] < np.datetime64("2021-01-01"))
          & ~np.isnat(subs["end_date"]))
start = customers["signup_date"][cohort].astype("datetime64[M]")
end = subs["end_date"][cohort].astype("datetime64[M]")
# the tenure month in which they cancelled
months = (end - start).astype(int)

# a geometric distribution with the same mean
p = 1 / months.mean()
print(f"{cohort.sum()} customers, mean tenure at cancellation {months.mean():.2f} "
      f"months, so p = {p:.3f}")
print(" month   observed   geometric   observed hazard")
for k in [1, 2, 3, 6, 12, 24]:
    still_here = np.sum(months >= k)
    print(f"{k:6d}   {np.mean(months == k):8.3f}   {(1 - p) ** (k - 1) * p:9.3f}"
          f"   {np.sum(months == k) / still_here:8.3f} of {still_here}")


# ---- Listing 3.4 ----
import numpy as np

from tinyds.prob import (expon_cdf, expon_pdf, expon_ppf, norm_cdf, norm_pdf,
                         norm_ppf)

# Normal(45, 15): roughly the age of a new customer.
for k in [1, 2, 3]:
    inside = norm_cdf(45 + k * 15, 45, 15) - norm_cdf(45 - k * 15, 45, 15)
    print(f"P(within {k} sd of the mean) = {inside:.4f}")
print(f"P(age < 30) = {norm_cdf(30, 45, 15):.4f}; median {norm_ppf(0.5, 45, 15):.1f};"
      f" 90th percentile {norm_ppf(0.9, 45, 15):.1f}")
print(f"density at the mean {norm_pdf(45, 45, 15):.4f}; "
      f"density of Normal(0, 0.1) at 0: {norm_pdf(0, 0, 0.1):.4f}")

# Exponential with rate 8 per day: the wait, in days, between
# signups when
# they arrive at random at 8 a day.
rate = 8.0
print(f"\nP(wait > 1 hour) = {1 - expon_cdf(1 / 24, rate):.4f}; "
      f"mean wait {24 / rate:.1f} hours; median wait "
      f"{24 * expon_ppf(0.5, rate):.2f} hours")
print(f"density at 0: {expon_pdf(0, rate):.1f} per day")

# Inverse-transform sampling: if U is uniform on (0, 1), then
# F^-1(U) has cdf F.
rng = np.random.default_rng(2)
u = rng.random(100_000)
waits = expon_ppf(u, rate)
# NumPy uses the scale, 1 / rate
direct = rng.exponential(1 / rate, 100_000)
for name, x in [("inverse transform", waits), ("rng.exponential", direct)]:
    print(f"{name:<18} mean {24 * x.mean():.3f} hours, "
          f"P(wait > 1 hour) {np.mean(x > 1 / 24):.4f}")


# ---- Listing 3.5 ----
import numpy as np

prior = 0.001        # P(disease): 1 person in 1,000 has it
sensitivity = 0.99   # P(positive | disease)
false_pos = 0.05     # P(positive | no disease)

# Bayes' rule, with P(positive) from the law of total
# probability.
evidence = sensitivity * prior + false_pos * (1 - prior)
posterior = sensitivity * prior / evidence
print(f"P(positive) = {evidence:.5f}")
print(f"P(disease | positive) = {posterior:.4f}")

# The same answer by simulating a population of a million
# people.
rng = np.random.default_rng(3)
n = 1_000_000
sick = rng.random(n) < prior
positive = np.where(sick, rng.random(n) < sensitivity, rng.random(n) < false_pos)
print(f"simulated: {positive.sum():,} positives, of whom {np.sum(sick & positive):,} "
      f"are sick: {np.mean(sick[positive]):.4f}")

# A second, independent test on the people who tested positive
# once. The
# first posterior becomes the prior for the second test.
second = np.where(sick, rng.random(n) < sensitivity, rng.random(n) < false_pos)
both = positive & second
exact = sensitivity * posterior / (sensitivity * posterior
                                   + false_pos * (1 - posterior))
print(f"after two positives: {np.mean(sick[both]):.4f} simulated, {exact:.4f} exact")


# ---- Listing 3.6 ----
import numpy as np

from tinyds.data import make_company

company = make_company()
tickets = company["tickets"].join(
    company["subscriptions"].select("customer_id", "end_date"), on="customer_id")

# A: the customer's subscription ends within 30 days after the
# ticket opens.
# B: the ticket is in the "cancellation" category.
days_left = (tickets["end_date"] - tickets["opened"]).astype(int)
# Customers who never cancelled have a NaT end date, which
# astype(int) turns
# into a huge negative number, so the NaT test must come first.
A = ~np.isnat(tickets["end_date"]) & (days_left <= 30)
B = tickets["category"] == "cancellation"

prior, likelihood, evidence = A.mean(), B[A].mean(), B.mean()
print(f"{tickets.num_rows:,} tickets")
print(f"P(A)         = {prior:.4f}  (churn within 30 days of a ticket)")
print(f"P(B | A)     = {likelihood:.4f}  (cancellation ticket, among those)")
print(f"P(B | not A) = {B[~A].mean():.4f}")
print(f"P(B)         = {evidence:.4f}")
print(f"P(A | B)     = {likelihood * prior / evidence:.4f} by Bayes' rule, "
      f"{A[B].mean():.4f} directly")
for category in ["billing", "technical", "account"]:
    label = f"P(A | {category})"
    print(f"{label:<20} = {A[tickets['category'] == category].mean():.4f}")


# ---- Listing 3.7 ----
import numpy as np

# NumPy's default generator: the same seed always gives the same
# numbers.
rng = np.random.default_rng(42)
print("generator:", type(rng.bit_generator).__name__)
print("seed 42:      ", rng.integers(0, 100, 8))
print("seed 42 again:", np.random.default_rng(42).integers(0, 100, 8))
print("seed 43:      ", np.random.default_rng(43).integers(0, 100, 8))

# Independent streams for parallel workers, derived from one
# seed.
for i, worker in enumerate(np.random.default_rng(42).spawn(3)):
    print(f"worker {i}: {worker.random(3).round(4)}")


# ---- Listing 3.8 ----
import numpy as np

from tinyds.prob import monte_carlo, monte_carlo_se


def p_shared_exact(k, days=365):
    """P(at least two of k people share a birthday), by counting."""
    return 1 - np.prod((days - np.arange(k)) / days)


def shared_birthday(rng, k=23, days=365):
    """One simulated room: 1.0 if two of the k birthdays coincide."""
    birthdays = rng.integers(0, days, k)
    return float(len(np.unique(birthdays)) < k)


exact = p_shared_exact(23)
print(f"exact P(shared birthday among 23) = {exact:.4f}")
print("   n_sims   estimate   std. error   |error|   error / SE")
for n_sims in [100, 1_000, 10_000, 100_000]:
    results = monte_carlo(shared_birthday, n_sims, seed=4)
    estimate, se = results.mean(), monte_carlo_se(results)
    print(f"{n_sims:9,}   {estimate:8.4f}   {se:10.4f}   {abs(estimate - exact):7.4f}"
          f"   {abs(estimate - exact) / se:10.2f}")

# How the probability grows with the size of the room.
print("\n".join(f"k = {k:2d}: {p_shared_exact(k):.4f}" for k in [10, 23, 40, 57]))


# ---- Listing 3.9 ----
import numpy as np

from tinyds.data import make_company
from tinyds.prob import norm_cdf

hours = make_company()["tickets"]["hours_to_resolve"]
mu, sigma = hours.mean(), hours.std()
print(f"population: {len(hours):,} tickets, mean {mu:.2f} hours, sd {sigma:.2f}, "
      f"max {hours.max():.0f}")

# Law of large numbers: running means of random draws from the
# tickets.
rng = np.random.default_rng(5)
draws = rng.choice(hours, size=100_000)
running = np.cumsum(draws) / np.arange(1, len(draws) + 1)
for n in [10, 100, 1_000, 10_000, 100_000]:
    error = running[n - 1] - mu
    print(f"mean of first {n:7,} draws: {running[n - 1]:6.2f}   "
          f"error {error:+6.2f}   sigma/sqrt(n) {sigma / np.sqrt(n):5.2f}")

# Central limit theorem: 20,000 sample means for each sample
# size n.
print(f"\n   n   skewness   P(Z < -1.645)   P(Z > 1.645)   (normal: 0, "
      f"{norm_cdf(-1.645):.3f}, {norm_cdf(-1.645):.3f})")
for n in [1, 5, 30, 200, 1000]:
    means = rng.choice(hours, size=(20_000, n)).mean(axis=1)
    z = (means - mu) / (sigma / np.sqrt(n))
    print(f"{n:4d}   {np.mean(z ** 3):8.3f}   {np.mean(z < -1.645):13.4f}"
          f"   {np.mean(z > 1.645):12.4f}")

# No finite mean: the mean of n Cauchy draws is as spread out as
# one draw.
print("\n     n   IQR of 1,000 Cauchy means   IQR of 1,000 normal means")
for n in [1, 10, 100, 10_000]:
    q = [np.percentile(draw((1_000, n)).mean(axis=1), [25, 75])
         for draw in (rng.standard_cauchy, rng.standard_normal)]
    print(f"{n:6,}   {q[0][1] - q[0][0]:25.3f}   {q[1][1] - q[1][0]:25.3f}")


# ---- Listing 3.10 ----
import numpy as np

from tinyds.prob import binom_cdf, norm_cdf, poisson_cdf

print("    n      p     k   exact P(X<=k)   normal   corrected   Poisson")
for n, p, k in [(1000, 0.25, 230), (1000, 0.25, 270), (100, 0.25, 18),
                (20, 0.05, 0), (20, 0.05, 2), (2000, 0.002, 1)]:
    mean, sd = n * p, np.sqrt(n * p * (1 - p))
    exact = binom_cdf(k, n, p)
    normal = norm_cdf(k, mean, sd)
    # the continuity correction
    corrected = norm_cdf(k + 0.5, mean, sd)
    print(f"{n:5d}  {p:5.3f}  {k:4d}   {exact:13.4f}   {normal:6.4f}   "
          f"{corrected:9.4f}   {poisson_cdf(k, mean):7.4f}")


# ---- Listing 3.19 ----
import math

import numpy as np

from tinyds.data import make_company
from tinyds.prob import binom_cdf, norm_ppf, norm_sf

# Markov's inequality on ticket resolution times: P(X >= a) <=
# E[X] / a.
hours = make_company()["tickets"]["hours_to_resolve"]
print("   a   P(hours >= a)   Markov bound   Chebyshev bound")
for a in [24, 48, 100, 200]:
    # P(|X - mu| >= a - mu)
    chebyshev = hours.var() / (a - hours.mean()) ** 2
    print(f"{a:4d}   {np.mean(hours >= a):13.4f}   {hours.mean() / a:12.4f}"
          f"   {min(chebyshev, 1):15.4f}")

# A churn rate estimated from n = 100 customers, true p = 0.3.
n, p = 100, 0.3
rng = np.random.default_rng(8)
p_hat = rng.binomial(n, p, size=1_000_000) / n
print("\n   eps   exact    simulated   normal approx   Chebyshev   Hoeffding")
for eps in [0.05, 0.10, 0.15]:
    # P(|p_hat - p| >= eps) = P(X <= n(p - eps)) + P(X >= n(p +
    # eps)).
    lo, hi = math.floor(n * (p - eps) + 1e-9), math.ceil(n * (p + eps) - 1e-9)
    exact = binom_cdf(lo, n, p) + 1 - binom_cdf(hi - 1, n, p)
    simulated = np.mean(np.abs(p_hat - p) >= eps - 1e-9)
    normal = 2 * norm_sf(eps / math.sqrt(p * (1 - p) / n))
    chebyshev = p * (1 - p) / (n * eps ** 2)
    hoeffding = 2 * math.exp(-2 * n * eps ** 2)
    print(f"{eps:6.2f}   {exact:.4f}   {simulated:9.4f}   {normal:13.4f}"
          f"   {min(chebyshev, 1):9.4f}   {min(hoeffding, 1):9.4f}")

# Sample sizes that guarantee P(|p_hat - p| >= eps) <= delta for
# any p.
eps, delta = 0.01, 0.05
sizes = {"Chebyshev (worst case p = 1/2)": 0.25 / (eps ** 2 * delta),
         "Hoeffding": math.log(2 / delta) / (2 * eps ** 2),
         "normal approximation, p = 1/2": (norm_ppf(1 - delta / 2) * 0.5 / eps) ** 2}
print(f"\nn for eps = {eps}, delta = {delta}:")
for name, size in sizes.items():
    print(f"  {name:<31} {math.ceil(size):7,}")
