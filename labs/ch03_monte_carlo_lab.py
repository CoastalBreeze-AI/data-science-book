"""Chapter 3 lab: Listings 3.16, 3.17, 3.18.

Generated from the chapter by tools/listings.py, so it matches the printed
code; regenerate it rather than editing it. Run it from the book's root
folder, so that figures are written to Figures/, for example:
    python "Instructor Materials/Labs/labs/ch03_monte_carlo_lab.py"
"""
import os
import sys

# Make tinyds, in the folder above this one, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 3.16 ----
import numpy as np

from tinyds.prob import (chi2_cdf, chi2_ppf, ecdf_function, norm_cdf, t_cdf,
                         t_ppf)

rng = np.random.default_rng(6)
n, reps = 6, 200_000

# Samples of 6 from Normal(10, 3), and from a skewed population
# with the
# same mean and sd (10 + 3 * (Exponential(1) - 1)).
normal = rng.normal(10, 3, size=(reps, n))
skewed = 10 + 3 * (rng.exponential(1.0, size=(reps, n)) - 1)


def t_statistic(x, mu=10.0):
    return (x.mean(axis=1) - mu) / (x.std(axis=1, ddof=1) / np.sqrt(x.shape[1]))


print("Student's t with 5 df: P(T <= t)")
print("     t    exact t   normal approx   simulated (normal)   simulated (skewed)")
F_normal = ecdf_function(t_statistic(normal))
F_skewed = ecdf_function(t_statistic(skewed))
for t in [-2.571, -1.0, 0.0, 1.0, 2.571]:
    print(f"{t:6.3f}   {t_cdf(t, n - 1):8.4f}   {norm_cdf(t):13.4f}   "
          f"{F_normal(t):18.4f}   {F_skewed(t):18.4f}")
print(f"t_ppf(0.975, 5) = {t_ppf(0.975, n - 1):.4f}")

# Chi-square: (n - 1) s^2 / sigma^2 has the chi-square
# distribution with n - 1 df.
scaled_var = (n - 1) * normal.var(axis=1, ddof=1) / 3 ** 2
F = ecdf_function(scaled_var)
print("\nChi-square with 5 df: P(X <= x)")
for x in chi2_ppf([0.05, 0.5, 0.95], n - 1):
    print(f"x = {x:6.3f}: exact {chi2_cdf(x, n - 1):.4f}, simulated {F(x):.4f}")


# ---- Listing 3.17 ----
import numpy as np

from tinyds.data import make_company, signup_rate
from tinyds.prob import poisson_cdf

daily = make_company()["daily"]
y = daily["signups"].astype(float)
print(f"{daily.num_rows:,} days: mean {y.mean():.2f}, variance {y.var(ddof=1):.2f}, "
      f"dispersion index {y.var(ddof=1) / y.mean():.2f}")

# Model 1: one Poisson distribution with the overall mean, for
# every day.
# Model 2: a different Poisson mean for each day, the true rate
# in data.py.
rate = signup_rate(daily["date"])
bins = [(0, 2), (3, 5), (6, 8), (9, 11), (12, 14), (15, 19), (20, 99)]
print(" signups   observed   one Poisson   Poisson per day")
for lo, hi in bins:
    observed = np.sum((y >= lo) & (y <= hi))
    one = daily.num_rows * (poisson_cdf(hi, y.mean()) - poisson_cdf(lo - 1, y.mean()))
    per_day = np.sum(poisson_cdf(hi, rate) - poisson_cdf(lo - 1, rate))
    print(f"{lo:3d} to {hi:2d}   {observed:8d}   {one:11.1f}   {per_day:15.1f}")

# If each day's count is Poisson with mean rate, (y - rate) /
# sqrt(rate) has
# mean 0 and variance 1, whatever the rate.
z = (y - rate) / np.sqrt(rate)
print(f"standardized counts: mean {z.mean():.3f}, variance {z.var():.3f}")
year = daily["date"].astype("datetime64[Y]").astype(int) + 1970
for yr in [2020, 2025]:
    in_year = year == yr
    print(f"{yr}: dispersion index {y[in_year].var(ddof=1) / y[in_year].mean():.2f}"
          f", after dividing out the rate {z[in_year].var():.2f}")


# ---- Listing 3.18 ----
import numpy as np

from tinyds.data import cancel_probability, make_company, ticket_rate
from tinyds.prob import monte_carlo, monte_carlo_se

CHARGE, AGE = 60.0, 45.0


def stays_a_year(rng, payment="credit_card", region="north"):
    """Simulates one new month-to-month customer through tenure months 1 to 12.

    Returns 1.0 if they never cancel. Each month they may open tickets, and
    tickets in the previous three months raise the chance of cancelling.
    """
    # signup month
    tickets = [rng.poisson(ticket_rate(CHARGE, AGE, region))]
    for tenure in range(1, 13):
        p = cancel_probability("month-to-month", tenure, CHARGE,
                               sum(tickets[-3:]), payment, AGE)
        if rng.random() < p:
            return 0.0
        tickets.append(rng.poisson(ticket_rate(CHARGE, AGE, region)))
    return 1.0


results = monte_carlo(stays_a_year, 10_000, seed=7)
estimate, se = results.mean(), monte_carlo_se(results)
print(f"P(stays 12 months), simulated: {estimate:.4f} +/- {1.96 * se:.4f} "
      f"(standard error {se:.4f})")

# Without tickets, the answer has a closed form: a product of 12
# survival terms.
never_calls = np.prod([1 - cancel_probability("month-to-month", t, CHARGE, 0,
                                              "credit_card", AGE)
                       for t in range(1, 13)])
print(f"P(stays 12 months | never opens a ticket), exact: {never_calls:.4f}")

# Similar customers in the company's records.
company = make_company()
customers, subs = company["customers"], company["subscriptions"]
age = (customers["signup_date"] - customers["birth_date"]).astype(int) / 365.25
similar = ((subs["contract"] == "month-to-month")
           & (subs["payment_method"] != "electronic")
           & (np.abs(subs["monthly_charge"] - CHARGE) < 10) & (np.abs(age - AGE) < 10)
           & (customers["signup_date"] < np.datetime64("2024-12-01")))
months = (subs["end_date"].astype("datetime64[M]")
          - customers["signup_date"].astype("datetime64[M]")).astype(int)
stayed = np.isnat(subs["end_date"]) | (months > 12)
share = stayed[similar].mean()
print(f"in the data: {similar.sum():,} similar customers, {share:.4f} stayed a year "
      f"(standard error {np.sqrt(share * (1 - share) / similar.sum()):.4f})")
