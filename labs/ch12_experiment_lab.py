"""Chapter 12 lab: Listings 12.11, 12.12, 12.13, 12.14.

Generated from the chapter by tools/listings.py, so it matches the printed
code; regenerate it rather than editing it. Run it from the book's root
folder, so that figures are written to Figures/, for example:
    python "Instructor Materials/Labs/labs/ch12_experiment_lab.py"
"""
import os
import sys

# Make tinyds, in the folder above this one, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 12.11 ----
import numpy as np

from tinyds.data import EXPERIMENT_HOURS_LIFT, EXPERIMENT_UPGRADE_LIFT, make_experiment
from tinyds.experiment import (analyze_ab, cuped, detectable_effect, sample_size,
                               srm_check)

exp = make_experiment()
treated = exp["variant"] == "treatment"
# stands in for the weeks before the test
control = exp.where(~treated)
print(f"{'outcome':<15}{'sd':>6}{'rho':>7}{'n for a 3% lift':>17}{'with CUPED':>12}"
      f"{'MDE at 10,000':>15}{'with CUPED':>12}")
for week in (1, 4):
    y = control[f"hours_week{week}"]
    sd, rho = y.std(ddof=1), np.corrcoef(control["pre_hours"], y)[0, 1]
    sd_cuped = sd * np.sqrt(1 - rho ** 2)  # what CUPED leaves
    mde = [detectable_effect(10_000, s) / y.mean() for s in (sd, sd_cuped)]
    print(f"{f'hours, week {week}':<15}{sd:6.2f}{rho:7.3f}"
          f"{sample_size(0.03 * y.mean(), sd):>17,}"
          f"{sample_size(0.03 * y.mean(), sd_cuped):>12,}{mde[0]:15.3f}{mde[1]:12.3f}")
base = control["upgraded"].mean()
sd = np.sqrt(base * (1 - base))
print(f"upgrades: base rate {base:.4f}; n for +{EXPERIMENT_UPGRADE_LIFT} "
      f"{sample_size(EXPERIMENT_UPGRADE_LIFT, sd):,} per arm; "
      f"MDE at 10,000 per arm {detectable_effect(10_000, sd):.4f}")


# ---- Listing 12.12 ----
buggy = make_experiment(srm=True)
for label, table in (("as designed", exp), ("logging bug", buggy)):
    t = table["variant"] == "treatment"
    s = srm_check((~t).sum(), t.sum())
    print(f"{label:<12} control {(~t).sum():>6,}  treatment {t.sum():>5,}  "
          f"share {s.share:.4f}  chi-square {s.statistic:6.1f}  p = {s.p_value:.2g}")

t = buggy["variant"] == "treatment"
y, pre = buggy["hours_week1"], buggy["pre_hours"]
for name, arm in (("control", ~t), ("treatment", t)):
    print(f"{name:<10} share with week-1 hours < 2: {np.mean(y[arm] < 2):.3f}; "
          f"mean pre-period hours {pre[arm].mean():.2f}")
print("week-1 lift, plain:", analyze_ab(y, t).lift)
print("week-1 lift, CUPED:", analyze_ab(cuped(y, pre)[0], t).lift)


# ---- Listing 12.13 ----
from tinyds.plot import Figure

pre = exp["pre_hours"]
weeks = np.arange(1, 5)
lifts = {"plain": [], "CUPED": []}
print(f"{'week':<6}{'true':>6}   {'plain lift [95% CI]':<29}{'CUPED lift [95% CI]'}")
for week, truth in zip(weeks, EXPERIMENT_HOURS_LIFT):
    y = exp[f"hours_week{week}"]
    plain = analyze_ab(y, treated).lift
    adjusted = analyze_ab(cuped(y, pre)[0], treated).lift
    lifts["plain"].append(plain)
    lifts["CUPED"].append(adjusted)
    print(f"{week:<6}{truth:6.3f}   {str(plain):<29}{adjusted}")

# Did the effect shrink? Compare each user's week-1 and week-4
# hours.
fade = analyze_ab(exp["hours_week1"] - exp["hours_week4"], treated)
print(f"week 1 minus week 4, difference between arms: {fade.diff} hours")

fig = Figure(640, 320, "Relative lift in weekly hours, with 95% intervals",
             xlabel="Week of the experiment", ylabel="Lift in mean weekly hours")
for (name, ivs), shift in zip(lifts.items(), (-0.08, 0.08)):
    fig.errorbar(weeks + shift, [iv.estimate for iv in ivs], [iv.low for iv in ivs],
                 [iv.high for iv in ivs], label=name)
fig.line(weeks, EXPERIMENT_HOURS_LIFT, color="#000000", width=1.2, dash="4 3",
         label="true lift")
fig.hline(0.0).legend()
fig.save("Figures/ch12/fig12_04.svg")


# ---- Listing 12.14 ----
results = []
# 400 more runs of the same experiment
for seed in range(1, 401):
    e = make_experiment(seed=seed)
    t = e["variant"] == "treatment"
    y = e["hours_week1"]
    plain = analyze_ab(y, t).lift
    adjusted = analyze_ab(cuped(y, e["pre_hours"])[0], t).lift
    upgrade = analyze_ab(e["upgraded"], t)
    results.append([plain.estimate, plain.covers(0.10), adjusted.estimate,
                    adjusted.covers(0.10), upgrade.diff.covers(0.006),
                    upgrade.p_value < 0.05])
r = np.array(results, dtype=float)
for name, j in (("plain", 0), ("CUPED", 2)):
    print(f"week-1 lift (true 0.10), {name:<5}: mean {r[:, j].mean():.4f}, "
          f"sd {r[:, j].std():.4f}, coverage {r[:, j + 1].mean():.3f}")
print(f"upgrades (true +0.006): coverage {r[:, 4].mean():.3f}, "
      f"share significant at 0.05 {r[:, 5].mean():.3f}")

fig = Figure(640, 300, "Week-1 lift estimates from 400 runs of the experiment",
             xlabel="Estimated relative lift", ylabel="Runs")
bins = np.arange(0.04, 0.165, 0.005)
fig.hist(r[:, 0], bins=bins, label="plain").hist(r[:, 2], bins=bins, label="CUPED")
fig.vline(0.10, color="#000000", dash=None, label="true lift").legend()
fig.save("Figures/ch12/fig12_05.svg")
