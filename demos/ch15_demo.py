"""Chapter 15 demonstrations: Listings 15.1, 15.2, 15.3, 15.4, 15.5, 15.6,
15.7, 15.8, 15.9, 15.10, 15.11, 15.12, 15.13, 15.21, 15.22.

Generated from the chapter, so it matches the printed code.
Printed numbers match the book's, except timings.
Run it from the folder that contains demos/ and tinyds/:
    python -X utf8 demos/ch15_demo.py
"""
import os
import sys

# Make tinyds, in the folder above demos/, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 15.1 ----
import numpy as np

from tinyds.data import make_company
from tinyds.predict import churn_table

company = make_company(seed=0)
for horizon in [3, 6, 12]:
    t = churn_table(company, cutoff="2024-12-31", horizon_months=horizon)
    west = t["region"] == "west"
    y = t["churned"]
    print(f"{horizon:2d} months: {t.num_rows} customers, churn rate {y.mean():.3f} "
          f"(west {y[west].mean():.3f}, other regions {y[~west].mean():.3f})")


# ---- Listing 15.2 ----
table = churn_table(company, keep_id=True)
print(repr(table))
table.head(4).show()


# ---- Listing 15.3 ----
from tinyds.explore import describe

summary = describe(table, ["tenure_months", "monthly_charges", "total_charges",
                           "support_calls", "age"])
summary = summary.select("column", "missing", "min", "median", "mean", "max")
summary.with_columns(**{c: np.round(summary[c], 3) for c in summary.columns[1:]}).show()
tenure, total = table["tenure_months"], table["total_charges"]
missing = np.isnan(total)
print("total_charges is missing exactly when tenure is 0:",
      np.array_equal(missing, tenure == 0))
ratio = total[~missing] / (tenure * table["monthly_charges"])[~missing]
print(f"total / (tenure * monthly): mean {ratio.mean():.3f}, std {ratio.std():.3f}")
for name in ["contract", "payment_method"]:
    rates = table.group(name, churn_rate=("churned", "mean"))
    print(", ".join(f"{v} {r:.3f}" for v, r in zip(rates[name], rates["churn_rate"])))
y = table["churned"]
print(f"churn rate {y.mean():.3f}; corr(tenure, churned) "
      f"{np.corrcoef(tenure, y)[0, 1]:.2f}")


# ---- Listing 15.4 ----
from tinyds.plot import Figure

tickets = company["tickets"].join(
    company["subscriptions"].select("customer_id", "end_date"), on="customer_id")
ended = ~np.isnat(tickets["end_date"])
# Days from each ticket to the customer's end date (NaN if still
# active).
lead = np.where(ended, (tickets["end_date"] - tickets["opened"]).astype(float),
                np.nan)
for category in ["billing", "technical", "account", "cancellation"]:
    rows = tickets["category"] == category
    soon = (lead[rows] >= 1) & (lead[rows] <= 14)
    print(f"{category:<13} {rows.sum():6,d} tickets, {soon.mean():6.1%} opened "
          f"1 to 14 days before the customer's end date")

fig = Figure(width=640, height=320, xlabel="Days from ticket to end date",
             ylabel="Tickets", title="Tickets from customers who later left, "
             "by days before their end date")
bins = np.arange(0, 121, 4)
cancel = tickets["category"] == "cancellation"
fig.hist(lead[cancel & ended & (lead <= 120)], bins=bins, label="cancellation")
fig.hist(lead[~cancel & ended & (lead <= 120)], bins=bins, label="other categories")
fig.legend()
fig.save("Figures/ch15/fig15_02.svg")
print(fig)


# ---- Listing 15.5 ----
from tinyds.predict import count_by_customer, window_end

cutoff, day = np.datetime64("2024-12-31"), np.timedelta64(1, "D")
ids, y = table["customer_id"], table["churned"]
cancels = tickets.where(tickets["category"] == "cancellation")
# inside the label window
after = (cutoff + day, window_end(cutoff, 6))
# the six months before
before = (window_end(cutoff, -6) + day, cutoff)
features = {
    "tickets after cutoff": count_by_customer(tickets, ids, "opened", *after),
    "cancellation tickets after": count_by_customer(cancels, ids, "opened", *after),
    "cancellation tickets before": count_by_customer(cancels, ids, "opened", *before),
}
for name, x in features.items():
    some = x > 0
    print(f"{name:<28} {some.sum():5d} customers with any: churn {y[some].mean():.3f}"
          f" vs {y[~some].mean():.3f} without")


# ---- Listing 15.6 ----
from tinyds.predict import train_test_split

data = table.drop("customer_id")
train, test = train_test_split(data, test_size=0.2, seed=0, stratify="churned")
# The test set is put aside until the lab. Models are compared
# on val.
fit, val = train_test_split(train, test_size=0.25, seed=1, stratify="churned")
for name, part in [("train", train), ("  fit", fit), ("  val", val), ("test", test)]:
    print(f"{name:<6}{part.num_rows:5d} rows, churn rate {part['churned'].mean():.3f}")


# ---- Listing 15.7 ----
from tinyds.predict import MajorityBaseline, encode, precision_recall, standardize

NUMERIC = ["tenure_months", "monthly_charges", "support_calls", "age"]
CATEGORICAL = ["contract", "payment_method", "region"]
X_fit, names, categories = encode(fit, NUMERIC, CATEGORICAL)
# training categories
X_val, _, _ = encode(val, NUMERIC, CATEGORICAL, categories)
y_fit, y_val = fit["churned"], val["churned"]
print(f"X_fit is {X_fit.shape[0]} x {X_fit.shape[1]}:", ", ".join(names[:5]), "...")

majority = MajorityBaseline().fit(X_fit, y_fit)
rule = (val["contract"] == "month-to-month").astype(int)
for name, guess in [("majority: nobody churns", majority.predict(X_val)),
                    ("rule: month-to-month churns", rule)]:
    precision, recall = precision_recall(y_val, guess)
    print(f"{name:<28} accuracy {np.mean(guess == y_val):.3f}, "
          f"precision {precision:.3f}, recall {recall:.3f}")


# ---- Listing 15.8 ----
from tinyds.predict import KNNClassifier, roc_auc

# means and sds from the fit rows only
Z_fit, Z_val = standardize(X_fit, X_val)
ks = [1, 3, 5, 9, 15, 25, 41, 65, 101, 151]
results = {"standardized": [], "raw": []}
for k in ks:
    for kind, (A, B) in [("standardized", (Z_fit, Z_val)), ("raw", (X_fit, X_val))]:
        model = KNNClassifier(k=k).fit(A, y_fit)
        accuracy = np.mean(model.predict(B) == y_val)
        results[kind].append((accuracy, roc_auc(y_val, model.predict_proba(B)[:, 1])))
print("   k   standardized: acc   AUC    raw: acc   AUC")
for k, (a, b), (c, d) in zip(ks, results["standardized"], results["raw"]):
    print(f"{k:4d}{a:21.3f}{b:6.3f}{c:11.3f}{d:6.3f}")

fig = Figure(width=640, height=320, nrows=1, ncols=2, xscale="log",
             xlabel="k (number of neighbors, log scale)",
             title="k-nearest neighbors on the validation rows")
for j, metric in enumerate(["Accuracy", "AUC"]):
    fig.panels[j].set(title=metric)
    for kind, dash in [("standardized", None), ("raw", "4 3")]:
        fig.panels[j].line(ks, [r[j] for r in results[kind]], dash=dash,
                           label=f"{kind} features")
fig.panels[0].hline(np.mean(y_val == 0), label="majority baseline")
fig.legend()
fig.save("Figures/ch15/fig15_03.svg")
print(fig)


# ---- Listing 15.9 ----
from tinyds.regress import Logit, design_matrix

terms = NUMERIC + CATEGORICAL
# the fit rows' levels
levels = {c: list(categories[c]) for c in CATEGORICAL}
A_fit, terms_out = design_matrix(fit, terms, levels=levels)
A_val, _ = design_matrix(val, terms, levels=levels)
logit = Logit().fit(A_fit, y_fit, terms_out)
# column 1 is P(churned = 1)
p_logit = logit.predict_proba(A_val)[:, 1]
knn = KNNClassifier(k=25).fit(Z_fit, y_fit)
p_knn = knn.predict_proba(Z_val)[:, 1]
for name, p in [("logistic regression", p_logit), ("25-nearest neighbors", p_knn)]:
    print(f"{name:<21} accuracy {np.mean((p >= 0.5) == y_val):.3f}, "
          f"AUC {roc_auc(y_val, p):.3f}")


# ---- Listing 15.10 ----
from tinyds.predict import confusion_matrix

for threshold in [0.5, 0.3]:
    guess = (p_logit >= threshold).astype(int)
    (tn, fp), (fn, tp) = confusion_matrix(y_val, guess)
    precision, recall = precision_recall(y_val, guess)
    print(f"threshold {threshold}: TN {tn}, FP {fp}, FN {fn}, TP {tp} | "
          f"accuracy {(tp + tn) / len(guess):.3f}, precision {precision:.3f}, "
          f"recall {recall:.3f}")


# ---- Listing 15.11 ----
from tinyds.predict import roc_curve

fig = Figure(width=420, height=400, xlabel="False positive rate",
             ylabel="True positive rate (recall)", title="ROC curves, validation rows")
for name, p in [("logistic regression", p_logit), ("25-nearest neighbors", p_knn),
                ("rule: month-to-month", rule)]:
    fpr, tpr, _ = roc_curve(y_val, p)
    fig.line(fpr, tpr, label=f"{name} (AUC {roc_auc(y_val, p):.3f})")
fig.line([0, 1], [0, 1], color="#999999", width=1.0, dash="4 3", label="chance")
fig.legend()
fig.save("Figures/ch15/fig15_04.svg")
print(fig)


# ---- Listing 15.12 ----
from tinyds.predict import calibration_table

for name, p in [("logistic", p_logit), ("kNN", p_knn)]:
    cal = calibration_table(y_val, p, bins=5)
    print(f"{name:<9}" + "  ".join(f"{a:.2f}->{b:.2f} (n={n})" for a, b, n in
                                    zip(cal["predicted"], cal["observed"], cal["n"])))
cal = calibration_table(y_val, p_logit, bins=10)
fig = Figure(width=420, height=400, xlabel="Mean predicted probability",
             ylabel="Observed churn rate", title="Calibration of the logistic model",
             xlim=(0, 1), ylim=(0, 1))
fig.line([0, 1], [0, 1], color="#999999", width=1.0, dash="4 3")
fig.line(cal["predicted"], cal["observed"]).scatter(cal["predicted"], cal["observed"],
                                                    size=4)
fig.save("Figures/ch15/fig15_05.svg")
print(fig)


# ---- Listing 15.13 ----
from tinyds.predict import bootstrap_interval, wilson_interval

n = len(y_val)
for name, guess in [("majority", majority.predict(X_val)),
                    ("logistic", (p_logit >= 0.5).astype(int))]:
    right = int(np.sum(guess == y_val))
    lo, hi = wilson_interval(right, n)
    print(f"{name:<9} accuracy {right / n:.3f}, "
          f"95% Wilson interval [{lo:.3f}, {hi:.3f}]")
lo, hi = bootstrap_interval(roc_auc, y_val, p_logit, n_boot=2000)
print(f"logistic AUC {roc_auc(y_val, p_logit):.3f}, bootstrap interval "
      f"[{lo:.3f}, {hi:.3f}]")


def auc_gap(y, a, b):
    """How much higher model a's AUC is than model b's, on the same rows."""
    return roc_auc(y, a) - roc_auc(y, b)


lo, hi = bootstrap_interval(auc_gap, y_val, p_logit, p_knn, n_boot=2000)
print(f"logistic minus kNN: {auc_gap(y_val, p_logit, p_knn):.3f}, paired bootstrap "
      f"interval [{lo:.3f}, {hi:.3f}]")


# ---- Listing 15.21 ----
import numpy as np

from tinyds.data import make_company
from tinyds.predict import churn_table, roc_auc, train_test_split
from tinyds.regress import Logit, design_matrix
from tinyds.table import Table

company = make_company(seed=0)
table = churn_table(company, keep_id=True)
usage = company["usage"]


def hours(month):
    """Each customer's hours streamed in one month (0 if none)."""
    rows = usage.where(usage["month"] == np.datetime64(month))
    g = rows.group("customer_id", h=("hours", "sum"))
    joined = Table(customer_id=table["customer_id"]).join(g, on="customer_id",
                                                           how="left")
    return np.nan_to_num(joined["h"])


# Viewing in December 2024 relative to August to October, on the
# log scale;
# 0 for customers too new to have a baseline. Known at the
# cutoff.
earlier = (hours("2024-08-01") + hours("2024-09-01") + hours("2024-10-01")) / 3
change = np.log((hours("2024-12-01") + 1) / (earlier + 1))
table = table.with_columns(
    viewing_change=np.where(table["tenure_months"] >= 5, change, 0.0),
    # no invoice yet: $0 billed
    billed=np.nan_to_num(table["total_charges"]))
train, test = train_test_split(table, test_size=0.2, seed=0, stratify="churned")
causes = ["contract", "tenure_months", "monthly_charges", "support_calls",
          "payment_method", "age"]
for extra in [[], ["billed"], ["viewing_change"]]:
    A, names = design_matrix(train, causes + extra)
    B, _ = design_matrix(test, causes + extra)
    model = Logit().fit(A, train["churned"], names)
    auc = roc_auc(test["churned"], model.predict_proba(B)[:, 1])
    coef = dict(zip(names, model.coef_))
    shown = ", ".join(f"{n} {coef[n]:+.4f}" for n in ["tenure_months"] + extra)
    print(f"{'+ ' + extra[0] if extra else 'causes only':<17} AUC {auc:.3f} | {shown}")


# ---- Listing 15.22 ----
from tinyds.regress import add_constant, sigmoid

rng = np.random.default_rng(15)
n = 20000
# a cause of churn
price = rng.normal(size=n)
churn = (rng.random(n) < sigmoid(-1.0 + 1.0 * price)).astype(int)
# A symptom: viewing falls before a customer leaves. It causes
# nothing.
viewing = rng.normal(size=n) - 1.5 * churn
half = n // 2
for name, X in [("cause only", price[:, None]),
                ("cause + symptom", np.column_stack([price, viewing]))]:
    A = add_constant(X)
    model = Logit().fit(A[:half], churn[:half])
    p = model.predict_proba(A[half:])[:, 1]
    # An intervention that raises everyone's viewing by 1
    # hour-unit.
    nudged = A[half:].copy()
    if X.shape[1] == 2:
        nudged[:, 2] += 1.0
    after = model.predict_proba(nudged)[:, 1].mean()
    print(f"{name:<16} AUC {roc_auc(churn[half:], p):.3f}, price coef "
          f"{model.coef_[1]:.2f}; predicted churn {p.mean():.3f} -> {after:.3f} "
          f"if viewing rises")
print(f"actual churn rate in the scored half: {churn[half:].mean():.3f} "
      f"(unchanged by any change in viewing)")
