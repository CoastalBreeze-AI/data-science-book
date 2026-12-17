"""Chapter 14 demonstrations: Listings 14.1, 14.2, 14.3, 14.4, 14.5, 14.6,
14.7, 14.8, 14.9, 14.19.

Generated from the chapter, so it matches the printed code.
Printed numbers match the book's, except timings.
Run it from the folder that contains demos/ and tinyds/:
    python -X utf8 demos/ch14_demo.py
"""
import os
import sys

# Make tinyds, in the folder above demos/, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 14.1 ----
import numpy as np

from tinyds.data import make_company
from tinyds.timeseries import resample

company = make_company()
daily = company["daily"]
weekly = resample(daily["date"], daily["signups"], "W")
print(f"{weekly.num_rows} weeks; the first two and the last two:")
weekly.take([0, 1, weekly.num_rows - 2, weekly.num_rows - 1]).show()

monthly = resample(daily["date"], daily["signups"], "M")
per_day = resample(daily["date"], daily["signups"], "M", how="mean")
for i in [60, 61, 62]:  # January to March 2025
    print(f"{monthly['start'][i]}: {monthly['days'][i]} days, "
          f"{monthly['value'][i]:4.0f} signups, {per_day['value'][i]:5.2f} a day")

# Tickets are events at irregular times. Counting them per day
# makes a series.
opened = company["tickets"]["opened"]
counts = np.bincount((opened - daily["date"][0]).astype(int),
                     minlength=daily.num_rows)
print(f"\n{opened.size:,} tickets; days with none: {np.sum(counts == 0)} "
      f"of {counts.size:,}")


# ---- Listing 14.2 ----
from tinyds.plot import Figure
from tinyds.timeseries import rolling

dates, hours = daily["date"], daily["hours_streamed"]
smooth = rolling(hours, 7, center=True)
year = dates.astype("datetime64[Y]").astype(int) + 1970
print("year  hours/day  typical |hours - MA|  typical |log(hours / MA)|")
for y in range(2020, 2026):
    k = (year == y) & ~np.isnan(smooth)
    gap = np.median(np.abs(hours[k] - smooth[k]))
    log_gap = np.median(np.abs(np.log(hours[k] / smooth[k])))
    print(f"{y}  {hours[k].mean():9,.0f}  {gap:20,.0f}  {log_gap:26.3f}")

fig = Figure(640, 300, "Hours streamed per day, with a centered 7-day average",
             ylabel="Hours streamed")
fig.line(dates, hours, color="#BBBBBB", width=0.6, label="daily")
fig.line(dates, smooth, width=1.4, label="7-day moving average")
fig.legend()
fig.save("Figures/ch14/fig14_01.svg")


# ---- Listing 14.3 ----
from tinyds.timeseries import acf, difference

signups = daily["signups"].astype(float)
r = acf(signups, 28)
r7 = acf(difference(signups, 7), 28)
bound = 1.96 / np.sqrt(signups.size)
print(f"white-noise band: +/-{bound:.3f}")
for k in [1, 2, 3, 6, 7, 8, 14, 21, 28]:
    print(f"lag {k:2d}: signups {r[k]:6.3f}   weekly differences {r7[k]:6.3f}")

lags = np.arange(29)
fig = Figure(640, 300, "Autocorrelation of daily signups", xlabel="Lag (days)",
             ylabel="Autocorrelation", ylim=(-0.6, 1.0))
for k, series, label in [(0, r, "signups"), (0.3, r7, "weekly differences")]:
    # each stem is a segment from 0 to r[k]
    x = np.repeat(lags + k, 3)
    y = np.column_stack([np.zeros(29), series, np.full(29, np.nan)]).ravel()
    fig.line(x, y, width=1.6, label=label)
fig.hline(bound).hline(-bound).hline(0, dash=None)
fig.legend()
fig.save("Figures/ch14/fig14_02.svg")


# ---- Listing 14.4 ----
rng = np.random.default_rng(0)
phi, n, reps = 0.6, 100, 4000
x = np.zeros((reps, n + 100))
e = rng.normal(size=x.shape)
for t in range(1, x.shape[1]):
    x[:, t] = phi * x[:, t - 1] + e[:, t]
# drop a burn-in so the start value doesn't matter
x = x[:, 100:]
mean, sd = x.mean(axis=1), x.std(axis=1, ddof=1)
r1 = np.array([acf(row, 1)[1] for row in x])
n_eff = n * (1 - r1) / (1 + r1)
for label, size in [("naive, n = 100", n), ("effective n", n_eff)]:
    covered = np.abs(mean) <= 1.96 * sd / np.sqrt(size)
    print(f"{label:<15} coverage of the true mean 0: {covered.mean():.3f}")
print(f"average effective n: {n_eff.mean():.1f}")


# ---- Listing 14.5 ----
from tinyds.data import HOURS_WEEKDAY, OUTAGE_DATE
from tinyds.timeseries import decompose

parts = decompose(np.log(hours), 7)
monday = 5  # 2020-01-06, the first Monday, is row 5
factors = np.exp(parts["seasonal"][monday:monday + 7])
truth = HOURS_WEEKDAY / np.exp(np.mean(np.log(HOURS_WEEKDAY)))
print("        " + "".join(f"{d:>6}" for d in ["Mon", "Tue", "Wed", "Thu", "Fri",
                                                "Sat", "Sun"]))
print("factor  " + "".join(f"{f:6.3f}" for f in factors))
print("truth   " + "".join(f"{f:6.3f}" for f in truth))

remainder = parts["remainder"]
order = np.argsort(np.nan_to_num(remainder))
for label, rows in [("lowest", order[:3]), ("highest", order[-5:][::-1])]:
    print(f"{label}: " + ", ".join(f"{dates[i]} ({np.exp(remainder[i]):.2f})"
                                    for i in rows))
i = int(np.flatnonzero(dates == OUTAGE_DATE)[0])
median_trend = rolling(np.log(hours), 7, how="median", center=True)
robust = np.log(hours) - median_trend - parts["seasonal"]
print("day         moving-average remainder   moving-median remainder")
for j in range(i - 1, i + 2):
    print(f"{dates[j]}  {remainder[j]:24.3f}  {robust[j]:24.3f}")

window = (dates >= np.datetime64("2024-01-01")) & (dates <= np.datetime64("2024-06-30"))
fig = Figure(640, 460, "Decomposition of log hours streamed, January to June 2024",
             nrows=3, sharex=True)
top, middle, bottom = fig.panels
top.line(dates[window], np.log(hours)[window], color="#BBBBBB", width=1.0)
top.line(dates[window], parts["trend"][window], width=1.6)
top.set(title="Observed and trend (log hours)")
middle.line(dates[window], parts["seasonal"][window], width=1.2)
middle.set(title="Weekly seasonal component")
bottom.line(dates[window], remainder[window], width=1.2).hline(0)
bottom.set(title="Remainder")
bottom.text(OUTAGE_DATE + np.timedelta64(4, "D"), remainder[i], "outage, March 14")
fig.save("Figures/ch14/fig14_03.svg")


# ---- Listing 14.6 ----
from tinyds.data import signup_rate
from tinyds.timeseries import drift, naive, seasonal_naive

H = 28
train, test = signups[:-H], signups[-H:]
print(f"train ends {dates[-H - 1]}; test {dates[-H]} to {dates[-1]}")
baselines = {
    "naive": naive(train, H),
    "seasonal naive": seasonal_naive(train, H, 7),
    "mean of last 28 days": np.full(H, train[-28:].mean()),
    "drift": drift(train, H),
    "true expected signups": signup_rate(dates[-H:]),
}
for name, forecast in baselines.items():
    print(f"{name:<22} MAE {np.mean(np.abs(test - forecast)):5.2f}")


# ---- Listing 14.7 ----
from tinyds.timeseries import fit_holt_winters, holt_winters

recent = train[-730:]  # two years of history
for name, period, trend in [("simple", None, False), ("Holt (trend)", None, True),
                            ("Holt-Winters", 7, True),
                            ("Holt-Winters, no trend", 7, False)]:
    params = fit_holt_winters(recent, period, trend)
    forecast = holt_winters(recent, H, period, trend, params)
    print(f"{name:<23} (alpha, beta, gamma) = {params}  "
          f"MAE {np.mean(np.abs(test - forecast)):5.2f}")


# ---- Listing 14.8 ----
from tinyds.timeseries import fit_ar, forecast_ar

last_year = train[-365:]
for p in [1, 7, 14, 28]:
    coef, sigma = fit_ar(last_year, p)
    forecast = forecast_ar(train, coef, H)
    print(f"AR({p:2d}): sigma {sigma:.2f}, sum of phi {coef[1:].sum():5.2f}, "
          f"MAE {np.mean(np.abs(test - forecast)):5.2f}")
coef, sigma = fit_ar(last_year, 14)
print("AR(14) phi at lags 1, 7, 14:", np.round(coef[[1, 7, 14]], 3))
fitted = np.array([coef[0] + coef[1:] @ last_year[t - 14:t][::-1]
                   for t in range(14, 365)])
resid_acf = acf(last_year[14:] - fitted, 14)[1:]
print(f"largest |residual autocorrelation|, lags 1-14: {np.abs(resid_acf).max():.3f} "
      f"(band +/-{1.96 / np.sqrt(351):.3f})")


# ---- Listing 14.9 ----
from tinyds.timeseries import accuracy, backtest, mase_scale

first = int(np.flatnonzero(dates == np.datetime64("2024-01-01"))[0])
scale = mase_scale(signups[first - 365:first], 7)
models = {
    "naive": naive,
    "seasonal naive": lambda y, h: seasonal_naive(y, h, 7),
    "mean of last 28 days": lambda y, h: np.full(h, y[-28:].mean()),
    "Holt-Winters": lambda y, h: holt_winters(y[-730:], h, 7),
    "Holt-Winters, no trend": lambda y, h: holt_winters(y[-730:], h, 7, False),
    "AR(14)": lambda y, h: forecast_ar(y, fit_ar(y[-365:], 14)[0], h),
    "true expected signups": lambda y, h: signup_rate(dates[len(y):len(y) + h]),
}
print(f"MASE scale (seasonal naive MAE in 2023): {scale:.2f}")
print(f"{'model':<24}{'MAE':>6}{'RMSE':>7}{'MAPE':>7}{'MASE':>7}")
for name, model in models.items():
    origins, forecasts, actuals = backtest(signups, model, first, H)
    a = accuracy(actuals, forecasts, scale)
    print(f"{name:<24}{a['MAE']:6.2f}{a['RMSE']:7.2f}{a['MAPE']:6.1f}%{a['MASE']:7.2f}")
print(f"{origins.size} origins, from {dates[origins[0]]} to {dates[origins[-1]]}")
early = accuracy(signups[7:366], signups[:359])
print(f"seasonal naive in 2020: MAE {early['MAE']:.2f}, MAPE {early['MAPE']}")


# ---- Listing 14.19 ----
import numpy as np

from tinyds.data import make_company
from tinyds.timeseries import resample


def local_level_filter(y, q, p1=1e7):
    """Kalman filter for y[t] = mu[t] + eps, mu[t+1] = mu[t] + eta, with
    Var(eps) = 1 and Var(eta) = q. Returns the one-step predictions a[t],
    their error variances F[t], and the final state mean and variance."""
    # a nearly diffuse start: mu[1] is unknown
    a, p = float(y[0]), p1
    pred, var = np.empty(len(y)), np.empty(len(y))
    for t, obs in enumerate(y):
        pred[t], var[t] = a, p + 1.0
        gain = p / (p + 1.0)
        a, p = a + gain * (obs - a), p * (1 - gain) + q
    return pred, var, a, p


def concentrated_loglik(y, q):
    """Gaussian log likelihood with Var(eps) estimated, skipping the first
    (diffuse) observation."""
    pred, var, _, _ = local_level_filter(y, q)
    v, f = (y - pred)[1:], var[1:]
    s2 = np.mean(v ** 2 / f)
    return -0.5 * (len(v) * np.log(s2) + np.sum(np.log(f))), s2


daily = make_company()["daily"]
weeks = resample(daily["date"], daily["signups"], "W")
y = weeks["value"][weeks["days"] == 7]  # whole weeks only

qs = np.exp(np.linspace(np.log(1e-3), np.log(10), 400))
fits = [concentrated_loglik(y, q) for q in qs]
best = int(np.argmax([ll for ll, _ in fits]))
q, s2 = qs[best], fits[best][1]
# steady state of p -> p(1 - k) + q
p_bar = (q + np.sqrt(q * q + 4 * q)) / 2
print(f"{y.size} weeks; q = {q:.3f}, sigma_eps = {np.sqrt(s2):.2f}, "
      f"steady-state gain {p_bar / (p_bar + 1):.3f}")


def ses_sse(y, alpha):
    level, sse = y[0], 0.0
    for obs in y[1:]:
        sse += (obs - level) ** 2
        level += alpha * (obs - level)
    return sse


alphas = np.linspace(0.01, 0.99, 99)
best_alpha = alphas[np.argmin([ses_sse(y, a) for a in alphas])]
print(f"SES alpha by least squares: {best_alpha:.2f}")

_, _, a, p = local_level_filter(y, q)
for h in [1, 4, 13]:
    sd = np.sqrt(s2 * (p + (h - 1) * q + 1.0))
    print(f"h = {h:2d}: forecast {a:5.1f}, 80% interval +/- {1.2816 * sd:5.1f}")
