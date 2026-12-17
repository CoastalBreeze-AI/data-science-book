"""Chapter 12 demonstrations: Listings 12.1, 12.2, 12.3, 12.4, 12.5, 12.6,
12.7, 12.15.

Generated from the chapter, so it matches the printed code.
Printed numbers match the book's, except timings.
Run it from the folder that contains demos/ and tinyds/:
    python -X utf8 demos/ch12_demo.py
"""
import os
import sys

# Make tinyds, in the folder above demos/, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 12.1 ----
import numpy as np

from tinyds.data import make_experiment

exp = make_experiment()
treated = exp["variant"] == "treatment"
print(f"{exp.num_rows:,} users, {treated.sum():,} in treatment")
print(f"{'':<24}{'control':>9}{'treatment':>11}")
checks = [("mean pre-period hours", exp["pre_hours"]),
          ("share watching on tv", exp["device"] == "tv"),
          ("share in the west", exp["region"] == "west")]
for name, values in checks:
    v = values.astype(float)
    print(f"{name:<24}{v[~treated].mean():9.3f}{v[treated].mean():11.3f}")

# Suppose users had chosen whether to see the new row, and
# heavier viewers
# chose it more often. Among control users, who never saw it,
# compare those
# who would have opted in with those who wouldn't.
control = exp.where(~treated)
rng = np.random.default_rng(1)
pre = control["pre_hours"]
opted = rng.random(control.num_rows) < pre / (pre + 40)
week1 = control["hours_week1"]
print(f"opt-in share {opted.mean():.3f}; week-1 hours: would opt in "
      f"{week1[opted].mean():.2f}, wouldn't {week1[~opted].mean():.2f}")


# ---- Listing 12.2 ----
from tinyds.experiment import power_of, sample_size, simulate_peeking
from tinyds.plot import Figure

for effect in (0.10, 0.05, 0.02):
    print(f"effect {effect:.2f} sd: {sample_size(effect, 1.0):,} users per arm")
for n in (1000, 3000, 6280):
    sim = simulate_peeking(1, n, effect=0.05, n_sims=20_000, seed=n).fixed
    print(f"n = {n:>5} per arm, effect 0.05 sd: power by formula "
          f"{power_of(n, 0.05, 1.0):.3f}, by simulation {sim:.3f}")

# The control arm stands in for the history an analyst would
# plan from.
hours_mean, hours_sd = week1.mean(), week1.std(ddof=1)
base = control["upgraded"].mean()
upgrade_sd = np.sqrt(base * (1 - base))
print(f"weekly hours: mean {hours_mean:.2f}, sd {hours_sd:.2f}; "
      f"upgrade rate {base:.4f}, sd {upgrade_sd:.3f}")
metrics = [("hours, 3% lift", 0.03 * hours_mean, hours_sd),
           ("upgrades, +0.006", 0.006, upgrade_sd)]
n = np.linspace(500, 60_000, 120)
fig = Figure(640, 320, "Power of a two-arm test at the 5% level",
             xlabel="Users per arm", ylabel="Power", ylim=(0, 1))
for name, effect, sd in metrics:
    print(f"{name:<17} needs {sample_size(effect, sd):>6,} per arm; "
          f"power with 10,000 per arm {power_of(10_000, effect, sd):.3f}")
    fig.line(n, power_of(n, effect, sd), label=name)
fig.hline(0.8).vline(10_000).legend()
fig.save("Figures/ch12/fig12_02.svg")


# ---- Listing 12.3 ----
from tinyds.experiment import analyze_ab

total = sum(exp[f"hours_week{w}"] for w in range(1, 5))
metrics = [("hours, week 1", exp["hours_week1"]), ("hours, week 4", exp["hours_week4"]),
           ("hours, 4 weeks", total), ("upgraded", exp["upgraded"])]
for name, y in metrics:
    r = analyze_ab(y, treated)
    print(f"{name:<15} control {r.mean_control:.4f}, treatment {r.mean_treatment:.4f}, "
          f"p = {r.p_value:.2g}")
    print(f"{'':<15} difference {r.diff}, lift {r.lift}")


# ---- Listing 12.4 ----
from tinyds.experiment import srm_check

for n_c, n_t in ((10_000, 10_000), (10_067, 9_933), (500_000, 505_000)):
    s = srm_check(n_c, n_t)
    print(f"control {n_c:>7,}, treatment {n_t:>7,}: share {s.share:.4f}, "
          f"chi-square {s.statistic:6.2f}, p = {s.p_value:.3g}")

# An A/A test: split the control users in two at random, 2,000
# times.
rng = np.random.default_rng(2)
p = np.array([analyze_ab(week1, rng.random(week1.size) < 0.5).p_value
              for _ in range(2000)])
print(f"A/A tests: share of p-values below 0.05 {np.mean(p < 0.05):.3f}, "
      f"below 0.01 {np.mean(p < 0.01):.3f}")
print("deciles of the p-values:", np.round(np.quantile(p, np.arange(0.1, 1, 0.1)), 2))


# ---- Listing 12.5 ----
looks = [1, 2, 5, 10, 20, 50, 100]
rates = []
for k in looks:
    result = simulate_peeking(k, 10_000 // k, n_sims=10_000, seed=k)
    rates.append(result.peeking)
    print(f"{k:>3} looks of {10_000 // k:>5} users per arm: false positive rate "
          f"{result.peeking:.3f} (last look alone {result.fixed:.3f})")
fig = Figure(640, 300, "Stopping at the first p < 0.05 in A/A tests",
             xlabel="Number of looks (log scale)", ylabel="False positive rate",
             xscale="log", ylim=(0, 0.4))
fig.line(looks, rates).scatter(looks, rates, size=4).hline(0.05)
fig.save("Figures/ch12/fig12_03.svg")


# ---- Listing 12.6 ----
# The true lift in week 4 is 3 percent for every user, so every
# subgroup has it.
week4 = exp["hours_week4"]
devices, regions = np.unique(exp["device"]), np.unique(exp["region"])
print(f"{'':<9}" + "".join(f"{r:>10}" for r in regions))
for d in devices:
    cells = []
    for r in regions:
        m = (exp["device"] == d) & (exp["region"] == r)
        res = analyze_ab(week4[m], treated[m])
        cells.append(f"{res.lift.estimate:+.3f}" + ("*" if res.p_value < 0.05 else " "))
    print(f"{d:<9}" + "".join(f"{c:>10}" for c in cells))


# ---- Listing 12.7 ----
from tinyds.experiment import cuped
from tinyds.regress import OLS

y, pre = exp["hours_week1"], exp["pre_hours"]
adjusted, theta = cuped(y, pre)
rho = np.corrcoef(pre, y)[0, 1]
print(f"theta {theta:.4f}, correlation {rho:.3f}; variance kept "
      f"{adjusted.var() / y.var():.3f} (1 - rho^2 = {1 - rho ** 2:.3f})")
for name, outcome in (("plain", y), ("CUPED", adjusted)):
    r = analyze_ab(outcome, treated)
    print(f"{name:<22} diff {str(r.diff):<24} width {r.diff.width:.4f}")

# Post-stratification on device: compare within devices, then
# weight.
est = var = 0.0
for d in devices:
    m = exp["device"] == d
    yt, yc = y[m & treated], y[m & ~treated]
    w = m.mean()
    est += w * (yt.mean() - yc.mean())
    var += w ** 2 * (yt.var(ddof=1) / yt.size + yc.var(ddof=1) / yc.size)
print(f"{'post-stratified':<22} diff {est:.4f}, width {2 * 1.96 * np.sqrt(var):.4f}")

# Regression adjustment with an interaction (Lin, 2013), robust
# standard errors.
xc = pre - pre.mean()
X = np.column_stack([np.ones(y.size), treated, xc, treated * xc])
fit = OLS().fit(X, y, names=["intercept", "treated", "pre", "treated:pre"])
row = fit.summary(kind="HC2").where(fit.summary()["term"] == "treated")
print(f"{'regression (HC2)':<22} diff {row['coef'][0]:.4f}, "
      f"width {row['hi'][0] - row['lo'][0]:.4f}")


# ---- Listing 12.15 ----
import numpy as np

from tinyds.prob import norm_ppf


def msprt(diff, var, tau):
    """The mixture likelihood ratio against no effect for a normal estimate diff
    with variance var, mixing over true effects drawn from Normal(0, tau^2)."""
    total = var + tau ** 2
    return np.sqrt(var / total) * np.exp(tau ** 2 * diff ** 2 / (2 * var * total))


def monitor(effect, n_sims=5000, batch=100, n_looks=100, tau=0.05, alpha=0.05,
            seed=0):
    """Looks after every batch of users per arm, with a z-test and with mSPRT."""
    rng = np.random.default_rng(seed)
    shape, sd = (n_sims, n_looks), np.sqrt(batch)
    # Each batch's sum of standard normal outcomes, treatment
    # minus control.
    s = (rng.normal(effect * batch, sd, shape) - rng.normal(0, sd, shape)).cumsum(1)
    n = batch * np.arange(1, n_looks + 1)
    diff, var = s / n, 2 / n
    naive = np.abs(diff) / np.sqrt(var) > norm_ppf(1 - alpha / 2)
    p_always = np.minimum.accumulate(np.minimum(1, 1 / msprt(diff, var, tau)), axis=1)
    valid = p_always <= alpha
    stop = np.where(valid.any(1), n[valid.argmax(1)], np.nan)
    return naive, valid, stop, p_always


for effect in (0.0, 0.05):
    naive, valid, stop, p_always = monitor(effect)
    print(f"effect {effect:.2f} sd, share rejecting by 10,000 per arm: peeking "
          f"{naive.any(1).mean():.3f}, fixed test {naive[:, -1].mean():.3f}, "
          f"mSPRT {valid.any(1).mean():.3f}")
stopped = stop[~np.isnan(stop)]
print(f"effect 0.05 sd, mSPRT stops: median {np.median(stopped):,.0f} users per arm, "
      f"by 6,300 in {np.mean(stop <= 6300):.3f} of runs")
p_null = monitor(0.0, seed=1)[3]
shares = ", ".join(f"{k * 100:,} users {np.mean(p_null[:, k - 1] <= 0.05):.3f}"
                   for k in (10, 50, 100))
print(f"no effect, share with always-valid p <= 0.05 after {shares}")
