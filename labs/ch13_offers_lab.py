"""Chapter 13 lab: Listings 13.1, 13.2, 13.3, 13.4, 13.5, 13.6, 13.7, 13.8, 13.9, 13.10, 13.11, 13.12, 13.13, 13.14, 13.15, 13.20, 13.21.

Generated from the chapter by tools/listings.py, so it matches the printed
code; regenerate it rather than editing it. Run it from the book's root
folder, so that figures are written to Figures/, for example:
    python "Instructor Materials/Labs/labs/ch13_offers_lab.py"
"""
import os
import sys

# Make tinyds, in the folder above this one, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 13.1 ----
import numpy as np

from tinyds.data import make_retention_study

study, truth = make_retention_study(seed=0)
offer, churned = study["offer"], study["churned_90d"]
print(f"{study.num_rows} at-risk customers, {offer.mean():.3f} offered")
print(f"90-day churn: offered {churned[offer == 1].mean():.3f}, "
      f"not offered {churned[offer == 0].mean():.3f}")
for contract in ["month-to-month", "one-year", "two-year"]:
    rows = study["contract"] == contract
    print(f"{contract:<15} n {rows.sum():>4}  share offered {offer[rows].mean():.3f}"
          f"  churn: offered {churned[rows & (offer == 1)].mean():.3f}, "
          f"not {churned[rows & (offer == 0)].mean():.3f}")


# ---- Listing 13.2 ----
from tinyds.table import Table

y1, y0 = truth["churned_if_offered"], truth["churned_if_not_offered"]
seen = Table(customer_id=study["customer_id"], offer=offer,
             y1=np.where(offer == 1, y1.astype(str), "?"),
             y0=np.where(offer == 0, y0.astype(str), "?"))
seen.head(6).show()
print(f"In the simulation, offers changed the outcome of {np.mean(y1 != y0):.3f} "
      f"of customers")
print(f"ATE: sample {np.mean(y1 - y0):+.4f}, expected {truth['ate']:+.4f}")
print(f"ATT: sample {np.mean((y1 - y0)[offer == 1]):+.4f}, "
      f"expected {truth['att']:+.4f}")


# ---- Listing 13.3 ----
rng = np.random.default_rng(13)
differences = []
for _ in range(2000):
    # a randomized offer
    coin = rng.random(study.num_rows) < offer.mean()
    # the world reveals one potential outcome
    outcome = np.where(coin, y1, y0)
    differences.append(outcome[coin].mean() - outcome[~coin].mean())
print(f"2,000 randomized versions: mean difference {np.mean(differences):+.4f}, "
      f"SD {np.std(differences):.4f}")


# ---- Listing 13.4 ----
from tinyds.regress import OLS, add_constant

rng = np.random.default_rng(4)
n = 100_000
# how much a customer watches (standardized)
hours = rng.normal(size=n)
# how happy they are with billing
billing = rng.normal(size=n)
# answers a survey
responds = hours + billing + rng.normal(size=n) > 1.0
print(f"correlation, all customers {np.corrcoef(hours, billing)[0, 1]:+.3f}")
print(f"correlation, respondents   "
      f"{np.corrcoef(hours[responds], billing[responds])[0, 1]:+.3f}")
alone = OLS().fit(add_constant(hours), billing)
adjusted = OLS().fit(add_constant(np.column_stack([hours, responds])), billing)
print(f"slope of billing on hours: alone {alone.coef_[1]:+.3f}, "
      f"adjusting for responding {adjusted.coef_[1]:+.3f}")


# ---- Listing 13.5 ----
from tinyds.causal import naive_effect, stratified_effect

study = study.with_columns(
    electronic=(study["payment_method"] == "electronic").astype(float),
    # 0, 1, 2, and 3 or more
    calls=np.minimum(study["support_calls"], 3),
    tenure_band=np.searchsorted([6, 12, 24, 48], study["tenure_months"]).astype(float))
print(f"naive {naive_effect(churned, offer):+.4f}")
for strata in [["contract"], ["contract", "electronic"],
               ["contract", "electronic", "calls"],
               ["contract", "electronic", "calls", "tenure_band"]]:
    estimate, table = stratified_effect(study, "offer", "churned_90d", strata)
    empty = np.isnan(table["effect"])
    print(f"{' x '.join(strata):<44}{estimate:+.4f}  strata {table.num_rows:>3}, "
          f"without overlap {empty.sum():>2} ({table['n'][empty].sum()} customers)")


# ---- Listing 13.6 ----
from tinyds.causal import regression_effect

confounders = ["contract", "support_calls", "tenure_months", "electronic"]
for terms in [confounders, confounders + ["monthly_charges", "age"]]:
    ate, model = regression_effect(study, "offer", "churned_90d", terms)
    att, _ = regression_effect(study, "offer", "churned_90d", terms, "att")
    print(f"{len(terms)} terms: offer coefficient {model.coef_[1]:+.3f} "
          f"(SE {model.se_[1]:.3f}); ATE {ate:+.4f}, ATT {att:+.4f}")


# ---- Listing 13.7 ----
from tinyds.causal import propensity_scores
from tinyds.data import PROPENSITY

e, ps_model = propensity_scores(study, "offer", confounders)
for name, coef, se in zip(ps_model.names_, ps_model.coef_, ps_model.se_):
    print(f"{name:<18} {coef:+.3f} (SE {se:.3f})")
print("truth:", PROPENSITY)
for label, rows in [("offered", offer == 1), ("not offered", offer == 0)]:
    print(f"{label:<12} scores: min {e[rows].min():.3f}, median "
          f"{np.median(e[rows]):.3f}, max {e[rows].max():.3f}")


# ---- Listing 13.8 ----
from tinyds.plot import Figure

bins = np.linspace(0, 1, 21)
fig = Figure(640, 380, "Estimated propensity scores of the retention offer",
             xlabel="Estimated probability of an offer", ylabel="Customers",
             nrows=2, sharex=True)
fig.panels[0].set(title="Offered")
fig.panels[0].hist(e[offer == 1], bins=bins)
fig.panels[1].set(title="Not offered")
fig.panels[1].hist(e[offer == 0], bins=bins, color="#E69F00")
fig.save("Figures/ch13/fig13_03.svg")


# ---- Listing 13.9 ----
from tinyds.causal import balance_table, ipw_weights, match

treated_rows, control_rows = match(offer, e)
uses = np.bincount(control_rows, minlength=study.num_rows)
print(f"{len(treated_rows)} offered customers matched to "
      f"{np.sum(uses > 0)} distinct controls; most uses of one control "
      f"{uses.max()}")
print(f"matched ATT {np.mean(churned[treated_rows] - churned[control_rows]):+.4f}")
tr, co = match(offer, e, caliper=0.2)
print(f"with a caliper of 0.2 SD: {len(tr)} matched, ATT "
      f"{np.mean(churned[tr] - churned[co]):+.4f}")

columns = ["contract", "support_calls", "tenure_months", "payment_method",
           "monthly_charges", "age"]
# a control counts once per use
matched_weights = np.where(offer == 1, 1.0, uses)
before = balance_table(study, "offer", columns)
after = balance_table(study, "offer", columns, weights=matched_weights)
weighted = balance_table(study, "offer", columns, weights=ipw_weights(offer, e))
print(f"{'covariate':<29}{'offered':>8}{'not':>8}{'SMD':>7}{'matched':>9}"
      f"{'IPW':>7}")
for j, name in enumerate(before["column"]):
    print(f"{name:<29}{before['treated'][j]:>8.3f}{before['control'][j]:>8.3f}"
          f"{before['smd'][j]:>7.2f}{after['smd'][j]:>9.2f}{weighted['smd'][j]:>7.2f}")


# ---- Listing 13.10 ----
fig = Figure(700, 360, "Covariate balance before and after adjustment",
             ylabel="Standardized mean difference, offered minus not")
labels = ["m2m", "1-year", "2-year", "calls", "tenure", "bank", "card", "elec.",
          # short names, in the order of the rows
          "check", "charge", "age"]
for label, table in [("unadjusted", before), ("matched", after),
                     ("IPW (ATE)", weighted)]:
    fig.scatter(labels, table["smd"], size=5.0, alpha=1.0, label=label)
fig.hline(0.1)
fig.hline(-0.1)
fig.legend()
fig.save("Figures/ch13/fig13_04.svg")


# ---- Listing 13.11 ----
from tinyds.causal import effective_sample_size, ipw_effect

true_e = truth["propensity"]
print(f"{'':<22}{'ATE':>9}{'ATT':>9}")
for label, scores, normalized in [("Horvitz-Thompson", e, False),
                                  ("Hajek", e, True),
                                  ("Hajek, true scores", true_e, True)]:
    print(f"{label:<22}" + "".join(
        f"{ipw_effect(churned, offer, scores, k, normalized):>+9.4f}"
        for k in ["ate", "att"]))
w = ipw_weights(offer, e)
for label, rows in [("offered", offer == 1), ("not offered", offer == 0)]:
    print(f"{label:<12} n {rows.sum():>4}, largest weight {w[rows].max():6.1f}, "
          f"effective sample size {effective_sample_size(w[rows]):6.0f}")
stable = ipw_weights(offer, e, stabilized=True)
print(f"stabilized: mean weight {stable.mean():.3f}, largest {stable.max():.1f}, "
      f"Hajek ATE unchanged")
for a in [0.05, 0.1]:
    keep = (e >= a) & (e <= 1 - a)
    print(f"trim at {a}: drop {np.sum(~keep)}, estimate "
          f"{ipw_effect(churned, offer, e, trim=a):+.4f}, sample ATE of those "
          f"kept {np.mean((y1 - y0)[keep]):+.4f}")


# ---- Listing 13.12 ----
from tinyds.data import make_company

company, company_truth = make_company(seed=0, return_truth=True)
customers = company["customers"].join(
    company["subscriptions"].select("customer_id", "end_date"), on="customer_id")
signup_month = customers["signup_date"].astype("datetime64[M]")
# NaT if still active
end_month = customers["end_date"].astype("datetime64[M]")
pieces = []
for month in np.arange(np.datetime64("2024-01"), np.datetime64("2026-01")):
    # At risk: joined before this month and hadn't cancelled
    # before it.
    rows = np.flatnonzero((signup_month < month)
                          & (np.isnat(end_month) | (end_month >= month)))
    pieces.append(Table(customer_id=customers["customer_id"][rows],
                        west=(customers["region"][rows] == "west").astype(float),
                        month=np.full(len(rows), month.astype("datetime64[D]")),
                        cancel=(end_month[rows] == month).astype(float)))
panel = Table({name: np.concatenate([p[name] for p in pieces])
               for name in pieces[0].columns})
print(repr(panel))


# ---- Listing 13.13 ----
rates = panel.group(["west", "month"], rate=("cancel", "mean"))
fig = Figure(640, 340, "Monthly churn rate, west region and the rest, 2024-2025",
             ylabel="Share of customers at risk who cancel")
for value, label in [(0.0, "other regions"), (1.0, "west")]:
    rows = rates["west"] == value
    fig.line(rates["month"][rows], rates["rate"][rows], label=label)
fig.vline(np.datetime64("2025-07-01"))
fig.text(np.datetime64("2025-07-10"), 0.081, "west price rise", size=10)
fig.legend()
fig.save("Figures/ch13/fig13_05.svg")


# ---- Listing 13.14 ----
from tinyds.causal import bootstrap, diff_in_diff


def did_table(panel, start, change, end):
    """Customer-months from start to end, with post = 1 from change on."""
    month = panel["month"]
    part = panel.where((month >= np.datetime64(start)) & (month < np.datetime64(end)))
    return part.with_column("post",
                            (part["month"] >= np.datetime64(change)).astype(float))


def did(table):
    return diff_in_diff(table, "cancel", "west", "post")[0]


year = did_table(panel, "2025-01-01", "2025-07-01", "2026-01-01")
estimate, means = diff_in_diff(year, "cancel", "west", "post")
means.show()
se, lo, hi = bootstrap(did, year, n_boot=400, seed=1, cluster="customer_id")
print(f"DiD {estimate:+.4f}, cluster bootstrap SE {se:.4f}, 95% interval "
      f"[{lo:+.4f}, {hi:+.4f}]")
print(f"truth (ATT on the monthly probability) "
      f"{company_truth['price_change_att']:+.4f}")
placebo = did_table(panel, "2024-07-01", "2025-01-01", "2025-07-01")
print(f"placebo change on 2025-01-01: {did(placebo):+.4f}")
A = add_constant(np.column_stack([year["west"], year["post"],
                                  year["west"] * year["post"]]))
print(f"regression with an interaction: {OLS().fit(A, year['cancel']).coef_[3]:+.4f}")


# ---- Listing 13.15 ----
from tinyds.causal import e_value

w1, w0 = w * offer, w * (1 - offer)
risk_ratio = (np.sum(w1 * churned) / w1.sum()) / (np.sum(w0 * churned) / w0.sum())


def ipw_rr(s):
    """Reruns the propensity model and returns the weighted risk ratio."""
    scores, _ = propensity_scores(s, "offer", confounders)
    weights = ipw_weights(s["offer"], scores)
    t, y = s["offer"], s["churned_90d"]
    return ((np.sum(weights * t * y) / np.sum(weights * t))
            / (np.sum(weights * (1 - t) * y) / np.sum(weights * (1 - t))))


_, lo, hi = bootstrap(ipw_rr, study, n_boot=200, seed=2)
point, limit = e_value(risk_ratio, hi)
print(f"risk ratio {risk_ratio:.3f}, 95% interval [{lo:.3f}, {hi:.3f}]")
print(f"E-value {point:.2f}; for the upper limit {limit:.2f}")
without_calls, _ = propensity_scores(study, "offer",
                                     ["contract", "tenure_months", "electronic"])
print(f"IPW ATE if support calls had not been recorded: "
      f"{ipw_effect(churned, offer, without_calls):+.4f}")


# ---- Listing 13.20 ----
results = {}


def stratified(s):
    return stratified_effect(s, "offer", "churned_90d",
                             ["contract", "electronic", "calls", "tenure_band"])[0]


def regression(s, estimand="ate"):
    return regression_effect(s, "offer", "churned_90d", confounders, estimand)[0]


def ipw(s, estimand="ate"):
    scores, _ = propensity_scores(s, "offer", confounders)
    return ipw_effect(s["churned_90d"], s["offer"], scores, estimand)


estimators = [("naive", lambda s: naive_effect(s["churned_90d"], s["offer"]), "ate"),
              ("stratified", stratified, "ate"),
              ("regression", regression, "ate"),
              ("IPW", ipw, "ate"),
              ("regression", lambda s: regression(s, "att"), "att"),
              ("IPW", lambda s: ipw(s, "att"), "att")]
print(f"{'method':<12}{'target':>7}{'estimate':>10}{'SE':>8}{'95% interval':>20}"
      f"{'truth':>9}")
for name, statistic, estimand in estimators:
    estimate = statistic(study)
    se, lo, hi = bootstrap(statistic, study, n_boot=200, seed=3)
    short = {"stratified": "strata", "regression": "reg."}.get(name, name)
    results[f"{short} {estimand.upper()}"] = (estimate, lo, hi)
    print(f"{name:<12}{estimand.upper():>7}{estimate:>+10.4f}{se:>8.4f}"
          f"{f'[{lo:+.4f}, {hi:+.4f}]':>20}{truth[estimand]:>+9.4f}")
matched = np.mean(churned[treated_rows] - churned[control_rows])
print(f"{'matching':<12}{'ATT':>7}{matched:>+10.4f}{'':>28}{truth['att']:>+9.4f}")


# ---- Listing 13.21 ----
fig = Figure(700, 340, "Estimates of the retention offer's effect on 90-day churn",
             ylabel="Effect on 90-day churn (95% bootstrap interval)")
for label, (estimate, lo, hi) in results.items():
    fig.errorbar([label], [estimate], [lo], [hi], color="#0072B2")
fig.scatter(["match ATT"], [matched], size=5.0, alpha=1.0, color="#0072B2")
fig.hline(truth["ate"], color="#D55E00", label="true ATE")
fig.hline(truth["att"], color="#009E73", dash="2 2", label="true ATT")
fig.hline(0.0, color="#666666", dash=None)
fig.legend()
fig.save("Figures/ch13/fig13_06.svg")
