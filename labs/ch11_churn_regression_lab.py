"""Chapter 11 lab: Listings 11.1, 11.2, 11.3, 11.4, 11.5, 11.6, 11.7, 11.8, 11.9, 11.10, 11.11, 11.15, 11.16, 11.17.

Generated from the chapter by tools/listings.py, so it matches the printed
code; regenerate it rather than editing it. Run it from the book's root
folder, so that figures are written to Figures/, for example:
    python "Instructor Materials/Labs/labs/ch11_churn_regression_lab.py"
"""
import os
import sys

# Make tinyds, in the folder above this one, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 11.1 ----
import numpy as np

from tinyds.data import make_company

company = make_company(seed=0)
customers = company["customers"].join(
    company["subscriptions"].drop("start_date"), on="customer_id")
jan, jul = np.datetime64("2025-01-01"), np.datetime64("2025-07-01")

# The 2025 customers: signed up before 2025 and still active at
# the snapshot,
# so every one of them was watched for all twelve months of the
# year.
year = customers.where(np.isnat(customers["end_date"])
                       & (customers["signup_date"] < jan))
tickets = company["tickets"].where(company["tickets"]["opened"] >= jan)
usage = company["usage"].where(company["usage"]["month"] >= jan)


def month_hours(month, name):
    """Each customer's hours in one month of 2025, as a column called name."""
    rows = usage.where(usage["month"] == np.datetime64(month))
    return rows.select("customer_id", "hours").rename({"hours": name})


year = (year.join(tickets.group("customer_id", tickets=("ticket_id", "size")),
                  on="customer_id", how="left")
        .join(usage.group("customer_id", hours=("hours", "mean")), on="customer_id")
        .join(month_hours("2025-03-01", "march"), on="customer_id")
        .join(month_hours("2025-04-01", "april"), on="customer_id"))
year = year.with_columns(
    # no ticket rows means no tickets
    tickets=np.nan_to_num(year["tickets"]),
    age=np.floor((jul - year["birth_date"]).astype(int) / 365.25),
    tenure=(np.datetime64("2025-12") - year["signup_date"].astype("datetime64[M]"))
    .astype(float))
year = year.select("customer_id", "region", "plan", "contract", "payment_method",
                   "monthly_charge", "age", "tenure", "tickets", "hours", "march",
                   "april")
print(repr(year))


# ---- Listing 11.2 ----
x, y = year["march"], year["april"]
r = np.corrcoef(x, y)[0, 1]
slope = r * y.std() / x.std()        # the least-squares slope
intercept = y.mean() - slope * x.mean()
residuals = y - (intercept + slope * x)
print(f"n = {len(x)}, r = {r:.3f}, slope = {slope:.3f}, intercept = {intercept:.2f}")
print(f"R^2 = {1 - residuals.var() / y.var():.3f} (and r^2 = {r ** 2:.3f})")
for name, rows in [("top tenth in March", x >= np.quantile(x, 0.9)),
                   ("bottom tenth in March", x <= np.quantile(x, 0.1))]:
    print(f"{name:<22} March {x[rows].mean():5.1f}   April {y[rows].mean():5.1f}")
print(f"{'everyone':<22} March {x.mean():5.1f}   April {y.mean():5.1f}")


# ---- Listing 11.3 ----
from tinyds.plot import Figure

grid = np.array([0.0, 200.0])
fig = Figure(640, 400, "Hours streamed by the 2025 customers, March and April",
             xlabel="Hours in March 2025", ylabel="Hours in April 2025")
fig.scatter(x, y, size=2.0, alpha=0.3)
fig.line(grid, grid, color="#000000", width=1.0, dash="4 3", label="April = March")
fig.line(grid, intercept + slope * grid, label="least-squares line")
fig.legend()
fig.save("Figures/ch11/fig11_01.svg")


# ---- Listing 11.4 ----
from tinyds.regress import OLS, design_matrix


def rounded(table, digits=4):
    """A copy of table with float columns rounded to a few significant digits."""
    def r(column):
        return np.array([float(f"{v:.{digits}g}") for v in column])
    return table.with_columns(**{name: r(c) for name, c in table.items()
                                 if c.dtype.kind == "f"})


A, names = design_matrix(year, ["monthly_charge"])
fit = OLS().fit(A, year["tickets"], names)
rounded(fit.summary()).show()
print(f"residual SD {fit.sigma_:.3f} on {fit.df_resid_} df, R^2 {fit.r2_:.3f}")


# ---- Listing 11.5 ----
rng = np.random.default_rng(11)
population = fit.coef_[1]  # the slope for all 3,012 customers
slopes, ses, covered = [], [], 0
for _ in range(2000):
    rows = year.take(rng.choice(year.num_rows, 100, replace=False))
    A, _ = design_matrix(rows, ["monthly_charge"])
    small = OLS().fit(A, rows["tickets"])
    interval = small.summary()
    lo, hi = interval["lo"][1], interval["hi"][1]
    slopes.append(small.coef_[1])
    ses.append(small.se_[1])
    covered += lo <= population <= hi
print(f"population slope {population:.4f}; samples of 100: mean slope "
      f"{np.mean(slopes):.4f}")
print(f"SD of the 2,000 slopes {np.std(slopes):.4f}, mean standard error "
      f"{np.mean(ses):.4f}")
print(f"95% intervals that cover the population slope: {covered / 2000:.3f}")


# ---- Listing 11.6 ----
A, names = design_matrix(year, ["monthly_charge", "age", "region"],
                         reference={"region": "north"})
full = OLS().fit(A, year["tickets"], names)
rounded(full.summary()).show()
print(f"R^2 {full.r2_:.3f}")

# Holding the others fixed, by hand: remove from both the charge
# and the
# tickets the part that the other columns explain, then regress
# residual on
# residual (the Frisch-Waugh-Lovell theorem).
others = np.delete(A, 1, axis=1)
charge_left = OLS().fit(others, year["monthly_charge"]).resid_
tickets_left = OLS().fit(others, year["tickets"]).resid_
fwl = charge_left @ tickets_left / (charge_left @ charge_left)
print(f"slope of residual on residual: {fwl:.6f}")


# ---- Listing 11.7 ----
# centered at the threshold
year = year.with_columns(age_65=year["age"] - 65,
                         senior=(year["age"] >= 65).astype(float))
A, names = design_matrix(year, ["monthly_charge", "region", "age_65", "senior",
                                "age_65:senior"], reference={"region": "north"})
hinge = OLS().fit(A, year["tickets"], names)
rounded(hinge.summary()).show()
print(f"R^2 {hinge.r2_:.3f}")


# ---- Listing 11.8 ----
# five-year age bands, 20-24 to 90-94
bands = np.arange(20, 95, 5)
band = bands[np.searchsorted(bands, year["age"], side="right") - 1]
fig = Figure(640, 340, "Mean residual by age band, two models of tickets in 2025",
             xlabel="Age in mid-2025 (start of five-year band)",
             ylabel="Mean residual (tickets)")
for label, model in [("linear in age", full), ("break at 65", hinge)]:
    means = np.array([model.resid_[band == b].mean() for b in bands])
    ses = np.array([model.resid_[band == b].std(ddof=1) / np.sqrt(np.sum(band == b))
                    for b in bands])
    fig.errorbar(bands + (0.6 if label == "break at 65" else 0), means,
                 means - 2 * ses, means + 2 * ses, label=label)
    print(f"{label:<14}" + " ".join(f"{m:+.2f}" for m in means[7:]))
fig.hline(0.0)
fig.legend()
fig.save("Figures/ch11/fig11_02.svg")
print("bands from", bands[7], "; customers per band:",
      [int(np.sum(band == b)) for b in bands])


# ---- Listing 11.9 ----
from tinyds.regress import vif

totals = company["invoices"].group("customer_id", total=("amount", "sum"))
billed = year.join(totals, on="customer_id")
for terms in [["tenure", "monthly_charge"], ["tenure", "monthly_charge", "total"]]:
    A, names = design_matrix(billed, terms)
    model = OLS().fit(A, billed["tickets"], names)
    table = model.summary().select("term", "coef", "se")
    rounded(table.join(vif(A, names), on="term")).show()


# ---- Listing 11.10 ----
signup = customers["signup_date"]
watched = customers.where(signup <= np.datetime64("2024-12-31"))
signup, end = watched["signup_date"], watched["end_date"]
watched = watched.with_columns(
    churn_1y=(~np.isnat(end) & ((end - signup).astype(int) <= 365)).astype(float),
    age_10=(np.floor((signup - watched["birth_date"]).astype(int) / 365.25) - 45) / 10,
    charge_10=(watched["monthly_charge"] - 60) / 10)
print(f"{watched.num_rows} customers, first-year churn "
      f"{watched['churn_1y'].mean():.3f}")

A_short, short_names = design_matrix(watched, ["age_10"])
A_long, long_names = design_matrix(watched, ["age_10", "contract"])
crude = OLS().fit(A_short, watched["churn_1y"], short_names)
adjusted = OLS().fit(A_long, watched["churn_1y"], long_names)
for model in [crude, adjusted]:
    rounded(model.summary(kind="HC1").select("term", "coef", "se", "lo", "hi")).show()

# The omitted-variable formula: regress each omitted column on
# the included
# ones, and combine the slopes with the omitted columns'
# coefficients.
delta = np.array([OLS().fit(A_short, A_long[:, j]).coef_[1] for j in (2, 3)])
print("slopes of the contract dummies on age_10:", np.round(delta, 4))
print(f"adjusted + bias = {adjusted.coef_[1]:.5f} + {adjusted.coef_[2:] @ delta:.5f}"
      f" = {adjusted.coef_[1] + adjusted.coef_[2:] @ delta:.5f}; crude "
      f"{crude.coef_[1]:.5f}")


# ---- Listing 11.11 ----
from tinyds.regress import Logit

A, names = design_matrix(watched, ["contract", "payment_method", "age_10",
                                   "charge_10", "region"],
                         reference={"payment_method": "mailed_check",
                                    "region": "north"})
logit = Logit().fit(A, watched["churn_1y"], names)
table = logit.summary().join(logit.marginal_effects(A), on="term")
rounded(table.select("term", "coef", "se", "p", "odds_ratio", "or_lo", "or_hi",
                     "ame"), 3).show(12)
print(f"Newton iterations {logit.n_iter_}; log-likelihood {logit.loglik_:.1f}, "
      f"intercept only {logit.null_loglik_:.1f}")


# ---- Listing 11.15 ----
year = year.with_columns(log_hours=np.log(year["hours"]))
A, names = design_matrix(year, ["plan", "tenure"], reference={"plan": "standard"})
fig = Figure(640, 300, "Residuals against fitted values, mean monthly hours in 2025",
             xlabel="Fitted value", ylabel="Residual", ncols=2)
for panel, outcome in zip(fig.panels, ["hours", "log_hours"]):
    model = OLS().fit(A, year[outcome], names)
    table = model.summary().select("term", "coef", "se", "lo", "hi")
    table = table.with_column("se_hc3", model.summary(kind="HC3")["se"])
    print(f"{outcome}: R^2 {model.r2_:.3f}, largest Cook's distance "
          f"{model.influence()['cooks'].max():.4f}")
    rounded(table).show()
    sd = [model.resid_[year["plan"] == p].std() for p in ["basic", "standard",
                                                          "premium"]]
    print("residual SD for basic, standard, premium:",
          " ".join(f"{s:.3f}" for s in sd))
    panel.scatter(model.fitted_, model.resid_, size=2.0, alpha=0.25)
    panel.hline(0.0).set(title=outcome)
fig.save("Figures/ch11/fig11_03.svg")
print(f"true differences on the log scale: basic {np.log(0.8):.4f}, "
      f"premium {np.log(1.25):.4f}")


# ---- Listing 11.16 ----
from tinyds.data import HAZARD, PRICE_CHANGE_DATE, PRICE_CHANGE_LOGIT
from tinyds.table import Table


def month_number(dates):
    """Months since January 2020: 0 for January 2020, 71 for December 2025."""
    return (dates.astype("datetime64[M]") - np.datetime64("2020-01")).astype(int)


def customer_months(customers, tickets):
    """One row for each month in which a customer could cancel (tenure of at
    least one month), with the covariates of the generator's churn model."""
    n = customers.num_rows
    first = month_number(customers["signup_date"])
    end = customers["end_date"]
    last = np.where(np.isnat(end), 71, month_number(end))
    # Tickets per customer and month, accumulated so that a
    # window of months
    # is a difference: before[i, t] counts customer i's tickets
    # before month t.
    row = dict(zip(customers["customer_id"], range(n)))
    counts = np.zeros((n, 72))
    np.add.at(counts, ([row[c] for c in tickets["customer_id"]],
                       month_number(tickets["opened"])), 1)
    before = np.column_stack([np.zeros(n), np.cumsum(counts, axis=1)])
    reps = last - first
    i = np.repeat(np.arange(n), reps)
    t = first[i] + 1 + np.arange(len(i)) - np.repeat(np.cumsum(reps) - reps, reps)
    tenure = t - first[i]
    contract = customers["contract"][i]
    term = np.where(contract == "two-year", 24, 12)
    days_old = (customers["signup_date"][i] - customers["birth_date"][i]).astype(int)
    return Table(
        cancel=(~np.isnat(end[i]) & (last[i] == t)).astype(float),
        locked_in=((contract != "month-to-month") & (tenure % term != 0)).astype(float),
        tenure=tenure.astype(float),
        charge=customers["monthly_charge"][i] - 60,
        tickets=before[i, t] - before[i, np.maximum(t - 3, 0)],
        electronic=(customers["payment_method"][i] == "electronic").astype(float),
        age=np.floor(days_old / 365.25 + tenure / 12) - 45,
        price=((customers["region"][i] == "west")
               & (t >= month_number(PRICE_CHANGE_DATE))).astype(float))


all_tickets = company["tickets"]
honest = customer_months(customers,
                         all_tickets.where(all_tickets["category"] != "cancellation"))
leaky = customer_months(customers, all_tickets)
print(f"{honest.num_rows:,} customer-months, {int(honest['cancel'].sum()):,} "
      f"cancellations")

TERMS = ["locked_in", "tenure", "charge", "tickets", "electronic", "age", "price"]
# the generator's coefficients
TRUTH = dict(HAZARD, price=PRICE_CHANGE_LOGIT)
fits = {}
for label, panel, terms in [("true form", honest, TERMS),
                            ("no contract", honest, TERMS[1:]),
                            ("leaky tickets", leaky, TERMS)]:
    A, names = design_matrix(panel, terms)
    fits[label] = Logit().fit(A, panel["cancel"], names)

print(f"{'term':<11}{'truth':>6}{'true form (SE)':>20}{'no contract':>13}"
      f"{'leaky tickets':>15}")
for term in ["intercept"] + TERMS:
    cells = []
    for label, model in fits.items():
        if term in model.names_:
            j = model.names_.index(term)
            cells.append(f"{model.coef_[j]:.4f}" + (f" ({model.se_[j]:.4f})"
                                                     if label == "true form" else ""))
        else:
            cells.append(".")
    print(f"{term:<11}{TRUTH[term]:>6}{cells[0]:>20}{cells[1]:>13}{cells[2]:>15}")


# ---- Listing 11.17 ----
fig = Figure(640, 340, "Estimated churn coefficients as a multiple of the truth",
             ylabel="Estimate / true coefficient (95% interval)")
for label in ["true form", "no contract"]:
    model = fits[label]
    terms = [t for t in TERMS if t in model.names_]
    j = [model.names_.index(t) for t in terms]
    truth = np.array([TRUTH[t] for t in terms])
    summary = model.summary()
    # Dividing by a negative truth flips an interval, so sort
    # its ends.
    ends = np.column_stack([summary["lo"][j], summary["hi"][j]]) / truth[:, None]
    ends = np.sort(ends, axis=1)
    fig.errorbar(terms, model.coef_[j] / truth, ends[:, 0], ends[:, 1], label=label)
fig.hline(1.0)
fig.legend()
fig.save("Figures/ch11/fig11_04.svg")
