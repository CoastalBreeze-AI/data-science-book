"""Chapter 14 lab: Listings 14.16, 14.17, 14.18.

Generated from the chapter by tools/listings.py, so it matches the printed
code; regenerate it rather than editing it. Run it from the book's root
folder, so that figures are written to Figures/, for example:
    python "Instructor Materials/Labs/labs/ch14_forecasting_lab.py"
"""
import os
import sys

# Make tinyds, in the folder above this one, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 14.16 ----
import numpy as np

from tinyds.data import make_company, signup_rate
from tinyds.explore import robust_z
from tinyds.plot import Figure
from tinyds.timeseries import (backtest, coverage, decompose, fit_ar, forecast_ar,
                               holt_winters, interval_from_errors,
                               seasonal_naive)

daily = make_company()["daily"]
dates, hours = daily["date"], daily["hours_streamed"]
signups = daily["signups"].astype(float)

# Anomalies: days whose remainder is far from typical, in robust
# units.
remainder = decompose(np.log(hours), 7)["remainder"]
z = robust_z(remainder)
flagged = np.flatnonzero(np.abs(z) > 4.5)
# "12-25" for December 25
month_day = np.array([str(d)[5:] for d in dates])
holiday = np.isin(month_day, ["12-24", "12-25", "12-31", "01-01"])
print(f"{flagged.size} days flagged, {holiday[flagged].sum()} of them holidays "
      "(Dec 24, 25, 31, Jan 1); the others:")
for i in flagged[~holiday[flagged]]:
    print(f"{dates[i]}  robust z {z[i]:6.1f}  hours {hours[i]:7,.0f}  "
          f"({np.exp(remainder[i]):.2f} times typical)")


# ---- Listing 14.17 ----
H = 28
calibrate = int(np.flatnonzero(dates == np.datetime64("2023-01-02"))[0])
first = int(np.flatnonzero(dates == np.datetime64("2024-01-01"))[0])
models = {
    "seasonal naive": lambda y, h: seasonal_naive(y, h, 7),
    "Holt-Winters, no trend": lambda y, h: holt_winters(y[-730:], h, 7, False),
    "AR(14)": lambda y, h: forecast_ar(y, fit_ar(y[-365:], 14)[0], h),
}
year = dates.astype("datetime64[Y]").astype(int) + 1970
bands = {}
print(f"{'model':<24}{'width h=1':>10}{'h=28':>7}{'2024':>7}{'2025':>7}{'Dec':>6}")
for name, model in models.items():
    # Errors from weekly origins in 2023, using only data before
    # 2024.
    _, past_f, past_a = backtest(signups[:first], model, calibrate, H, step=7)
    lo, hi = interval_from_errors(past_a - past_f, level=0.8)
    origins, forecasts, actuals = backtest(signups, model, first, H)
    # the row of each forecast day
    target = origins[:, None] + np.arange(H)
    inside = (actuals >= forecasts + lo) & (actuals <= forecasts + hi)
    december = dates[target].astype("datetime64[M]").astype(int) % 12 == 11
    print(f"{name:<24}{hi[0] - lo[0]:10.1f}{hi[-1] - lo[-1]:7.1f}"
          f"{inside[year[target] == 2024].mean():7.2f}"
          f"{inside[year[target] == 2025].mean():7.2f}{inside[december].mean():6.2f}")
    bands[name] = (lo, hi)
print(f"overall coverage of {inside.size} AR(14) forecasts: "
      f"{coverage(actuals, forecasts + lo, forecasts + hi):.3f}")


# ---- Listing 14.18 ----
origin = signups.size - H
history = slice(origin - 56, origin)
future = dates[origin:]
fig = Figure(640, 320, "Signups per day: the last 8 weeks and a 4-week forecast",
             ylabel="Signups")
fig.line(dates[history], signups[history], color="#000000", width=1.0,
         label="observed")
fig.line(future, signups[origin:], color="#000000", width=1.0, dash="2 2",
         label="observed (held out)")
for name in ["Holt-Winters, no trend", "AR(14)"]:
    forecast = models[name](signups[:origin], H)
    lo, hi = bands[name]
    fig.line(future, forecast, width=1.8, label=name)
    # 80% interval, same color
    fig.band(future, forecast + lo, forecast + hi)
fig.line(future, signup_rate(future), color="#999999", width=1.2, dash="7 3 2 3",
         label="true expected signups")
fig.legend()
fig.save("Figures/ch14/fig14_04.svg")
print(fig)
