"""Chapter 15 lab: Listings 15.1, 15.2, 15.3, 15.4, 15.5, 15.6, 15.7, 15.8, 15.9, 15.10, 15.11, 15.12, 15.13, 15.19, 15.20.

Generated from the chapter by tools/listings.py, so it matches the printed
code; regenerate it rather than editing it. Run it from the book's root
folder, so that figures are written to Figures/, for example:
    python "Instructor Materials/Labs/labs/ch15_churn_table_lab.py"
"""
import os
import sys

# Make tinyds, in the folder above this one, importable.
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
# Days from each ticket to the customer's end date (NaN if still active).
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
after = (cutoff + day, window_end(cutoff, 6))       # inside the label window
before = (window_end(cutoff, -6) + day, cutoff)     # the six months before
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
# The test set is put aside until the lab. Models are compared on val.
fit, val = train_test_split(train, test_size=0.25, seed=1, stratify="churned")
for name, part in [("train", train), ("  fit", fit), ("  val", val), ("test", test)]:
    print(f"{name:<6}{part.num_rows:5d} rows, churn rate {part['churned'].mean():.3f}")


# ---- Listing 15.7 ----
from tinyds.predict import MajorityBaseline, encode, precision_recall, standardize

NUMERIC = ["tenure_months", "monthly_charges", "support_calls", "age"]
CATEGORICAL = ["contract", "payment_method", "region"]
X_fit, names, categories = encode(fit, NUMERIC, CATEGORICAL)
X_val, _, _ = encode(val, NUMERIC, CATEGORICAL, categories)  # training categories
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

Z_fit, Z_val = standardize(X_fit, X_val)  # means and sds from the fit rows only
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
levels = {c: list(categories[c]) for c in CATEGORICAL}  # the fit rows' levels
A_fit, terms_out = design_matrix(fit, terms, levels=levels)
A_val, _ = design_matrix(val, terms, levels=levels)
logit = Logit().fit(A_fit, y_fit, terms_out)
p_logit = logit.predict_proba(A_val)[:, 1]  # column 1 is P(churned = 1)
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


# ---- Listing 15.19 ----
from tinyds.regress import add_constant

# Code the features the way make_churn's true model writes them.
X = np.column_stack([train["contract"] == "month-to-month",
                     train["contract"] == "one-year",
                     train["tenure_months"], train["monthly_charges"] - 60,
                     train["support_calls"], train["payment_method"] == "electronic",
                     train["age"] - 45])
names = ["intercept", "month-to-month", "one-year", "tenure", "charge - 60",
         "calls", "electronic", "age - 45"]
fitted = Logit().fit(add_constant(X.astype(float)), train["churned"], names)
make_churn_truth = [-1.2, 1.5, 0.3, -0.045, 0.03, 0.35, 0.5, -0.01]
print("term            estimate     se   make_churn truth")
for name, b, se, truth in zip(names, fitted.coef_, fitted.se_, make_churn_truth):
    print(f"{name:<15}{b:9.3f}{se:7.3f}{truth:12.3f}")


# ---- Listing 15.20 ----
# The same split with customer_id kept (same rows: same seed and strata),
# plus the leaky count of cancellation tickets opened after the cutoff.
leaky = table.with_column("cancels_after", features["cancellation tickets after"])
train_ids, test_ids = train_test_split(leaky, test_size=0.2, seed=0, stratify="churned")
y_train, y_test = train["churned"], test["churned"]


def logit_scores(fit_rows, score_rows, terms):
    """Fits Logit on fit_rows and returns P(churn) for score_rows."""
    A, out = design_matrix(fit_rows, terms, levels=levels)
    B, _ = design_matrix(score_rows, terms, levels=levels)
    return Logit().fit(A, fit_rows["churned"], out).predict_proba(B)[:, 1]


X_train, _, cats = encode(train, NUMERIC, CATEGORICAL)
X_test, _, _ = encode(test, NUMERIC, CATEGORICAL, cats)
Z_train, Z_test = standardize(X_train, X_test)
deployed = test_ids.with_column("cancels_after", np.zeros(test.num_rows))
june = churn_table(company, cutoff="2024-06-30")  # labels known by 2024-12-31
scores = {
    "majority baseline": MajorityBaseline().fit(Z_train, y_train)
                         .predict_proba(Z_test)[:, 1],
    "rule: month-to-month": (test["contract"] == "month-to-month").astype(float),
    "25-nearest neighbors": KNNClassifier(k=25).fit(Z_train, y_train)
                            .predict_proba(Z_test)[:, 1],
    "logistic regression": logit_scores(train, test, terms),
    "logistic, trained on June": logit_scores(june, test, terms),
    "leaky logistic": logit_scores(train_ids, test_ids, terms + ["cancels_after"]),
    "leaky, as deployed": logit_scores(train_ids, deployed, terms + ["cancels_after"]),
}
print(f"{'model':<27}{'accuracy':>9}  {'95% interval':<15}{'AUC':>6}  95% interval")
for name, p in scores.items():
    right = int(np.sum((p >= 0.5) == y_test))
    lo, hi = wilson_interval(right, len(y_test))
    auc = roc_auc(y_test, p)
    a_lo, a_hi = bootstrap_interval(roc_auc, y_test, p, n_boot=1000)
    print(f"{name:<27}{right / len(y_test):9.3f}  [{lo:.3f}, {hi:.3f}]"
          f"{auc:8.3f}  [{a_lo:.3f}, {a_hi:.3f}]")
