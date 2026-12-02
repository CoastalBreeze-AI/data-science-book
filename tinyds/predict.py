"""From data to prediction: a churn table, splits, baselines, a nearest-neighbor
classifier, and classification metrics (Chapter 15).

churn_table builds one row per customer as of a cutoff date, with the columns
of make_churn in Machine Learning, Chapter 3. Every feature uses only records
dated on or before the cutoff; only the label looks past it. The estimators
follow tinyml's conventions: hyperparameters in __init__, fit returns self,
and attributes learned from data end with an underscore.
"""
import numpy as np

from tinyds.prob import norm_ppf
from tinyds.table import Table


def _day(dates):
    """The day of the month, from 0, for a date or an array of dates."""
    dates = np.asarray(dates, dtype="datetime64[D]")
    return (dates - dates.astype("datetime64[M]").astype("datetime64[D]")).astype(int)


def _month(dates):
    """Months since 1970-01, as integers, for a date or an array of dates."""
    return np.asarray(dates, dtype="datetime64[D]").astype("datetime64[M]").astype(int)


def window_end(cutoff, months):
    """The last day of the calendar month that is months after cutoff's month."""
    month = np.datetime64(cutoff, "D").astype("datetime64[M]")
    # the month after that one
    after = month + np.timedelta64(months + 1, "M")
    return after.astype("datetime64[D]") - np.timedelta64(1, "D")


def count_by_customer(events, ids, column, start, end):
    """Counts each customer's events: rows of a table with a customer_id column
    whose date in column falls in [start, end]. Returns floats aligned with
    ids, with 0 for a customer who has none.
    """
    when = events[column]
    rows = events.where((when >= np.datetime64(start, "D"))
                        & (when <= np.datetime64(end, "D")))
    counts = rows.group("customer_id", n=("customer_id", "size"))
    joined = Table(customer_id=ids).join(counts, on="customer_id", how="left")
    # no match means no events
    return np.nan_to_num(joined["n"].astype(float))


def churn_table(company, cutoff="2024-12-31", horizon_months=6, calls_months=6,
                keep_id=False):
    """One row per customer active at the end of the cutoff day.

    Features use records dated on or before cutoff. The label churned is 1 if
    the customer's subscription ends after cutoff and no later than the last
    day of the horizon_months-th following month. support_calls counts tickets
    opened in the calls_months calendar months that end with cutoff's month.
    total_charges is NaN for a customer who hasn't been invoiced yet. The
    columns match make_churn in Machine Learning; keep_id=True also keeps
    customer_id, as the first column.
    """
    cutoff = np.datetime64(cutoff, "D")
    subs = company["subscriptions"].join(
        company["customers"].select("customer_id", "birth_date", "region"),
        on="customer_id")
    end = subs["end_date"]
    # NaT compares False with everything, so test for it before
    # comparing.
    active = (subs["start_date"] <= cutoff) & (np.isnat(end) | (end > cutoff))
    subs = subs.where(active)
    ids, end = subs["customer_id"], subs["end_date"]

    invoices = company["invoices"]
    billed = invoices.where(invoices["invoice_date"] <= cutoff).group(
        "customer_id", total_charges=("amount", "sum"))
    totals = Table(customer_id=ids).join(billed, on="customer_id", how="left")

    calls_start = window_end(cutoff, -calls_months) + np.timedelta64(1, "D")
    calls = count_by_customer(company["tickets"], ids, "opened", calls_start, cutoff)

    birth = subs["birth_date"]
    months_old = _month(cutoff) - _month(birth)
    # Before this month's birthday, the last whole month isn't
    # complete.
    months_old = months_old - (_day(cutoff) < _day(birth))
    churned = ~np.isnat(end) & (end <= window_end(cutoff, horizon_months))

    table = Table(customer_id=ids) if keep_id else Table()
    table["tenure_months"] = (_month(cutoff) - _month(subs["start_date"])).astype(float)
    table["monthly_charges"] = subs["monthly_charge"]
    table["total_charges"] = np.round(totals["total_charges"], 2)
    table["contract"] = subs["contract"]
    table["support_calls"] = calls
    table["payment_method"] = subs["payment_method"]
    table["region"] = subs["region"]
    table["age"] = (months_old // 12).astype(float)
    table["churned"] = churned.astype(np.int64)
    return table


def train_test_split(table, test_size=0.2, seed=0, stratify=None):
    """Splits the rows of a Table at random into (train, test) Tables.

    stratify names a column, usually the label, whose classes keep the same
    proportions in both parts. The rows chosen are the same as those of
    tinyml's train_test_split(X, y, test_size, seed, stratify=True), with
    y = table[stratify].
    """
    rng = np.random.default_rng(seed)
    n = table.num_rows
    if stratify is not None:
        y, test = table[stratify], []
        for label in np.unique(y):
            members = rng.permutation(np.flatnonzero(y == label))
            test.extend(members[:round(test_size * len(members))])
        test = np.array(sorted(test), dtype=int)
    else:
        test = np.sort(rng.permutation(n)[:round(test_size * n)])
    train = np.setdiff1d(np.arange(n), test)
    return table.take(train), table.take(test)


def encode(table, numeric, categorical, categories=None):
    """Turns columns of a Table into a matrix: numeric columns as they are, and
    one 0/1 column for each category of each categorical column.

    Pass the categories returned for the training rows when encoding other
    rows, so that they get the same columns; an unseen category is all zeros.
    Returns (X, names, categories). Missing numeric values stay NaN.
    """
    if categories is None:
        categories = {c: np.unique(table[c]) for c in categorical}
    parts = [np.asarray(table[c], dtype=float)[:, None] for c in numeric]
    names = list(numeric)
    for c in categorical:
        parts.append((table[c][:, None] == categories[c][None, :]).astype(float))
        names += [f"{c}={level}" for level in categories[c]]
    return np.hstack(parts), names, categories


def standardize(train, *others):
    """Rescales the columns of train to mean 0 and standard deviation 1, and
    applies the same shift and scale, learned from train alone, to each array
    in others. Returns the rescaled arrays in the order given.
    """
    mean, scale = train.mean(axis=0), train.std(axis=0)
    # leave a constant column alone
    scale = np.where(scale > 0, scale, 1.0)
    return tuple((X - mean) / scale for X in (train, *others))


class MajorityBaseline:
    """Predicts the most common training class for every row, and the training
    class proportions as probabilities."""

    def fit(self, X, y):
        self.classes_, counts = np.unique(y, return_counts=True)
        self.proportions_ = counts / counts.sum()
        return self

    def predict_proba(self, X):
        return np.tile(self.proportions_, (len(X), 1))

    def predict(self, X):
        return np.full(len(X), self.classes_[np.argmax(self.proportions_)])


class KNNClassifier:
    """Classifies each row by a vote among its k nearest training rows.

    Distances are Euclidean, so standardize the features first. The
    hyperparameters are set in __init__; fit stores the training rows in X_,
    their class numbers in y_, and the sorted class labels in classes_.
    """

    def __init__(self, k=15, batch_size=500):
        self.k = k
        self.batch_size = batch_size

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=float)
        self.classes_, self.y_ = np.unique(y, return_inverse=True)
        return self  # learning is just remembering

    def neighbors(self, X):
        """The indices of the k nearest training rows to each row of X."""
        X = np.asarray(X, dtype=float)
        k = min(self.k, len(self.X_))
        squared = (self.X_ ** 2).sum(axis=1)
        found = []
        # Work in batches, so that the distance matrix never
        # holds more than
        # batch_size * len(X_) numbers.
        for start in range(0, len(X), self.batch_size):
            Q = X[start:start + self.batch_size]
            # |q - x|^2 = |q|^2 - 2 q.x + |x|^2, and |q|^2
            # doesn't change
            # which x is nearest, so it is left out.
            d = squared[None, :] - 2 * Q @ self.X_.T
            # argpartition finds the k smallest without sorting
            # them all.
            found.append(np.argpartition(d, k - 1, axis=1)[:, :k])
        return np.vstack(found)

    def predict_proba(self, X):
        """The share of the k neighbors in each class, in the order of classes_."""
        votes = self.y_[self.neighbors(X)]
        return np.column_stack([(votes == c).mean(axis=1)
                                for c in range(len(self.classes_))])

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def confusion_matrix(y_true, y_pred):
    """The counts [[TN, FP], [FN, TP]] for 0/1 labels. Rows are the true class
    and columns the predicted class, as in tinyml."""
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    return np.bincount(2 * y_true + y_pred, minlength=4).reshape(2, 2)


def precision_recall(y_true, y_pred):
    """Precision TP / (TP + FP) and recall TP / (TP + FN) for 0/1 labels.

    Either is NaN when its denominator is 0.
    """
    (tn, fp), (fn, tp) = confusion_matrix(y_true, y_pred)
    with np.errstate(invalid="ignore"):
        return np.float64(tp) / (tp + fp), np.float64(tp) / (tp + fn)


def roc_curve(y_true, score):
    """False and true positive rates as the threshold falls through the scores.

    Returns (fpr, tpr, thresholds), starting at (0, 0). A row is predicted
    positive when its score is at least the threshold. Tied scores cross the
    threshold together, which draws a diagonal step.
    """
    y_true, score = np.asarray(y_true), np.asarray(score, dtype=float)
    order = np.argsort(-score, kind="stable")
    score, positive = score[order], y_true[order] == 1
    # end of each tie
    last = np.r_[np.flatnonzero(np.diff(score)), len(score) - 1]
    tp = np.cumsum(positive)[last]
    fp = last + 1 - tp
    return (np.r_[0.0, fp / (~positive).sum()], np.r_[0.0, tp / positive.sum()],
            np.r_[np.inf, score[last]])


def roc_auc(y_true, score):
    """The area under the ROC curve: the probability that a random positive
    scores above a random negative, with ties counted as one half."""
    fpr, tpr, _ = roc_curve(y_true, score)
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def calibration_table(y_true, prob, bins=10):
    """Puts rows into equal-width bins of predicted probability, and returns a
    Table of each bin's size, mean predicted probability, and observed rate."""
    prob = np.asarray(prob, dtype=float)
    which = np.minimum((prob * bins).astype(int), bins - 1)
    t = Table(bin=which, prob=prob, y=np.asarray(y_true, dtype=float))
    return t.group("bin", n=("y", "size"), predicted=("prob", "mean"),
                   observed=("y", "mean"))


def wilson_interval(successes, n, level=0.95):
    """Wilson's interval for a proportion, such as accuracy on n test rows."""
    z = norm_ppf(0.5 + level / 2)
    p = successes / n
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return center - half, center + half


def bootstrap_interval(metric, y_true, *scores, n_boot=1000, level=0.95, seed=0):
    """A percentile bootstrap interval for metric(y_true, *scores) on a test set.

    The test rows are resampled with replacement and the metric recomputed.
    With two scores, metric can compare them, for example as a difference in
    AUC; resampling the same rows for both makes the comparison paired.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    scores = [np.asarray(s) for s in scores]
    values = np.empty(n_boot)
    for b in range(n_boot):
        rows = rng.integers(0, len(y_true), len(y_true))
        values[b] = metric(y_true[rows], *(s[rows] for s in scores))
    tail = (1 - level) / 2
    return tuple(np.quantile(values, [tail, 1 - tail]))
