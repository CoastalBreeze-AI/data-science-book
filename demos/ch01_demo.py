"""Chapter 1 demonstrations: Listings 1.1, 1.2, 1.3.

Generated from the chapter, so it matches the printed code.
Printed numbers match the book's, except timings.
Run it from the folder that contains demos/ and tinyds/:
    python -X utf8 demos/ch01_demo.py
"""
import os
import sys

# Make tinyds, in the folder above demos/, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 1.1 ----
from tinyds.data import make_company

# a dict that maps table names to Tables
company = make_company(seed=0)
for name, table in company.items():
    print(f"{name:<14} {table.num_rows:>8,} rows  {len(table.columns):>2} columns")

customers = company["customers"]
customers.select("customer_id", "signup_date", "region", "channel").show(3)


# ---- Listing 1.2 ----
import numpy as np

from tinyds.data import SNAPSHOT

subs = company["subscriptions"]
# end_date is NaT ("not a time") for customers still subscribed
# at the snapshot.
cancelled = (~np.isnat(subs["end_date"])).astype(float)
years_since_signup = (SNAPSHOT - subs["start_date"]).astype(float) / 365.25
subs = subs.with_columns(cancelled=cancelled, years=years_since_signup)
summary = subs.group("contract", customers=("cancelled", "size"),
                     share_cancelled=("cancelled", "mean"),
                     mean_years=("years", "mean"))
summary.show()


# ---- Listing 1.3 ----
import numpy as np

BETA = np.array([1.0, 0.3])   # true effects of x1 and x2 on y
# corr(x1, x2) and the noise standard deviation
RHO, NOISE = 0.9, 2.0


def simulate(rng, reps, n):
    """Draws reps datasets of n rows each from the true model."""
    x1 = rng.normal(size=(reps, n))
    x2 = RHO * x1 + np.sqrt(1 - RHO**2) * rng.normal(size=(reps, n))
    y = BETA[0] * x1 + BETA[1] * x2 + NOISE * rng.normal(size=(reps, n))
    return np.stack([np.ones((reps, n)), x1, x2], axis=2), y


def fit(X, y):
    """Least squares for a stack of datasets: solves X'X b = X'y for each one."""
    Xt = np.swapaxes(X, 1, 2)
    return np.linalg.solve(Xt @ X, (Xt @ y[..., None]))[..., 0]


rng = np.random.default_rng(0)
models = {"true model (x1, x2)": [0, 1, 2], "omits x2 (x1 only)": [0, 1]}
print(f"true effect of x1: {BETA[0]:.2f}, irreducible error: {NOISE**2:.2f}")
for n in [20, 500]:
    X, y = simulate(rng, reps=4000, n=n)
    # fresh data to predict
    X_new, y_new = simulate(rng, reps=4000, n=200)
    for name, cols in models.items():
        b = fit(X[:, :, cols], y)
        mse = np.mean((y_new - (X_new[:, :, cols] @ b[..., None])[..., 0]) ** 2)
        print(f"n={n:<4} {name:<20} x1 coef {b[:, 1].mean():5.2f} "
              f"(sd {b[:, 1].std():4.2f})  test MSE {mse:6.3f}")
