"""Causal effects from observational data (Chapter 13).

Stratification, regression adjustment (standardization), propensity scores,
balance checks, inverse probability weighting, matching on the propensity
score, difference-in-differences, a bootstrap that reruns a whole analysis,
and the E-value. Every estimator assumes that the variables it adjusts for
block all backdoor paths and that treated and untreated units overlap; none
of them can check that assumption.
"""
import numpy as np

from tinyds.regress import OLS, Logit, design_matrix
from tinyds.table import Table


def _binary(values, name):
    """values as a float array, checked to hold only 0s and 1s."""
    v = np.asarray(values, dtype=float)
    if not np.isin(v, [0.0, 1.0]).all():
        raise ValueError(f"{name} must contain only 0 and 1")
    return v


def naive_effect(y, t):
    """The difference in mean outcome between treated and untreated units."""
    y, t = np.asarray(y, dtype=float), _binary(t, "t")
    return y[t == 1].mean() - y[t == 0].mean()


def stratified_effect(table, treatment, outcome, strata, estimand="ate"):
    """Compares treated and untreated units within strata, then averages.

    strata is a list of columns whose distinct combinations define the
    strata. The within-stratum differences are weighted by the number of
    units ("ate") or of treated units ("att"). Strata without both treated
    and untreated units have no estimate and are left out of the average,
    which changes the population the estimate describes. Returns
    (estimate, Table) with one row per stratum.
    """
    t = _binary(table[treatment], treatment)
    y = np.asarray(table[outcome], dtype=float)
    code = np.zeros(table.num_rows, dtype=int)
    # one integer code per combination of values
    for name in strata:
        levels, inverse = np.unique(table[name], return_inverse=True)
        code = code * len(levels) + inverse
    keys, first, stratum = np.unique(code, return_index=True, return_inverse=True)
    n = np.bincount(stratum)
    treated = np.bincount(stratum, weights=t)
    with np.errstate(invalid="ignore", divide="ignore"):
        y1 = np.bincount(stratum, weights=y * t) / treated
        y0 = np.bincount(stratum, weights=y * (1 - t)) / (n - treated)
    effect = y1 - y0  # NaN where a stratum lacks one group
    weight = {"ate": n, "att": treated}[estimand] * ~np.isnan(effect)
    estimate = np.nansum(effect * weight) / weight.sum()
    result = Table({name: table[name][first] for name in strata})
    return estimate, result.with_columns(n=n, treated=treated.astype(int),
                                         y_treated=y1, y_control=y0, effect=effect)


def regression_effect(table, treatment, outcome, terms, estimand="ate", **options):
    """Regression adjustment by standardization (the g-formula).

    Fits a model of the outcome on the treatment and terms (Logit for a 0/1
    outcome, OLS otherwise), predicts every unit's outcome with the
    treatment set to 1 and to 0, and averages the difference over all units
    ("ate") or the treated ("att"). Terms may interact with the treatment,
    for example "offer:contract". options go to design_matrix. Returns
    (estimate, model).
    """
    y = np.asarray(table[outcome], dtype=float)
    A, names = design_matrix(table, [treatment] + list(terms), **options)
    binary = np.isin(y, [0.0, 1.0]).all()
    model = (Logit() if binary else OLS()).fit(A, y, names)
    predicted = []
    for value in (1.0, 0.0):
        world = table.with_column(treatment, np.full(table.num_rows, value))
        A_world, _ = design_matrix(world, [treatment] + list(terms), **options)
        predicted.append(model.predict_proba(A_world)[:, 1] if binary
                         else model.predict(A_world))
    difference = predicted[0] - predicted[1]
    if estimand == "att":
        difference = difference[_binary(table[treatment], treatment) == 1]
    return difference.mean(), model


def propensity_scores(table, treatment, terms, **options):
    """Estimated probabilities of treatment from a logistic regression.

    terms and options go to design_matrix. Returns (scores, model), where
    model is the fitted Logit.
    """
    A, names = design_matrix(table, terms, **options)
    model = Logit().fit(A, _binary(table[treatment], treatment), names)
    return model.predict_proba(A)[:, 1], model


def balance_table(table, treatment, columns, weights=None):
    """Weighted means of covariates in each group, and standardized differences.

    A string column gives one row per level, for the share of units at that
    level. The standardized mean difference divides the difference in means
    by sqrt((s1^2 + s0^2) / 2), with the groups' unweighted variances, so
    that the denominator stays the same when weights change the means.
    Returns a Table with columns column, treated, control, and smd.
    """
    t = _binary(table[treatment], treatment) == 1
    w = np.ones(table.num_rows) if weights is None else np.asarray(weights, float)
    labels, rows = [], []
    for name in columns:
        values = table[name]
        if values.dtype.kind in "US":
            for level in np.unique(values):
                labels.append(f"{name}={level}")
                rows.append((values == level).astype(float))
        else:
            labels.append(name)
            rows.append(values.astype(float))
    treated, control, smd = [], [], []
    for x in rows:
        m1 = np.average(x[t], weights=w[t])
        m0 = np.average(x[~t], weights=w[~t])
        scale = np.sqrt((x[t].var(ddof=1) + x[~t].var(ddof=1)) / 2)
        treated.append(m1)
        control.append(m0)
        smd.append((m1 - m0) / scale if scale > 0 else 0.0)
    return Table(column=np.array(labels), treated=np.array(treated),
                 control=np.array(control), smd=np.array(smd))


def _scores(e):
    e = np.asarray(e, dtype=float)
    if np.any((e <= 0) | (e >= 1)):
        raise ValueError("propensity scores must lie strictly between 0 and 1")
    return e


def ipw_weights(t, e, estimand="ate", stabilized=False):
    """Inverse probability weights.

    For the ATE, treated units get 1/e and untreated units 1/(1 - e); for
    the ATT, treated units get 1 and untreated units e/(1 - e). Stabilized
    ATE weights multiply by the share treated (or untreated), which keeps
    the weights near 1 on average without changing a normalized estimate.
    """
    t, e = _binary(t, "t"), _scores(e)
    if estimand == "att":
        return np.where(t == 1, 1.0, e / (1 - e))
    w = np.where(t == 1, 1 / e, 1 / (1 - e))
    if stabilized:
        w = w * np.where(t == 1, t.mean(), 1 - t.mean())
    return w


def ipw_effect(y, t, e, estimand="ate", normalized=True, trim=None):
    """The inverse probability weighted estimate of an average effect.

    normalized=True divides each group's weighted sum by its sum of weights
    (the Hajek form); normalized=False divides by the number of units (the
    Horvitz-Thompson form) for the ATE, or of treated units for the ATT.
    trim=a first drops units whose score lies outside [a, 1 - a], which
    changes the population the estimate describes.
    """
    y, t, e = np.asarray(y, dtype=float), _binary(t, "t"), _scores(e)
    if trim is not None:
        keep = (e >= trim) & (e <= 1 - trim)
        y, t, e = y[keep], t[keep], e[keep]
    w = ipw_weights(t, e, estimand)
    if normalized:
        return (np.sum(w * t * y) / np.sum(w * t)
                - np.sum(w * (1 - t) * y) / np.sum(w * (1 - t)))
    size = len(y) if estimand == "ate" else t.sum()
    return (np.sum(w * t * y) - np.sum(w * (1 - t) * y)) / size


def effective_sample_size(w):
    """Kish's effective sample size of weighted data, (sum w)^2 / sum w^2."""
    w = np.asarray(w, dtype=float)
    return w.sum() ** 2 / np.sum(w ** 2)


def match(t, e, caliper=None):
    """Matches each treated unit to the nearest untreated unit, with replacement.

    Distance is measured on the logit of the propensity score. caliper, in
    standard deviations of that logit, leaves treated units unmatched when
    their nearest control is farther away. Returns (treated_rows,
    control_rows), two arrays of row numbers, one pair per match.
    """
    t, e = _binary(t, "t"), _scores(e)
    score = np.log(e / (1 - e))
    treated_rows = np.flatnonzero(t == 1)
    controls = np.flatnonzero(t == 0)
    controls = controls[np.argsort(score[controls], kind="stable")]
    sorted_scores = score[controls]
    # The nearest control is just below or just above each
    # treated score.
    right = np.searchsorted(sorted_scores, score[treated_rows])
    left = np.clip(right - 1, 0, len(controls) - 1)
    right = np.clip(right, 0, len(controls) - 1)
    gap_left = np.abs(score[treated_rows] - sorted_scores[left])
    gap_right = np.abs(score[treated_rows] - sorted_scores[right])
    nearest = np.where(gap_right < gap_left, right, left)
    keep = np.ones(len(treated_rows), dtype=bool)
    if caliper is not None:
        keep = np.minimum(gap_left, gap_right) <= caliper * score.std(ddof=1)
    return treated_rows[keep], controls[nearest[keep]]


def diff_in_diff(table, outcome, group, post):
    """The difference-in-differences estimate from a 2 x 2 table of means.

    group is 1 for units that are treated in the post period and 0 for
    comparison units; post is 1 for observations after the change. The
    estimate is the treated group's change minus the comparison group's
    change, which equals the ATT if, without treatment, the two groups'
    means would have changed by the same amount (parallel trends). Returns
    (estimate, Table) with one row per group.
    """
    y = np.asarray(table[outcome], dtype=float)
    g, p = _binary(table[group], group), _binary(table[post], post)
    cells = np.array([[y[(g == a) & (p == b)].mean() for b in (0, 1)]
                      for a in (0, 1)])
    change = cells[:, 1] - cells[:, 0]
    means = Table({group: np.array([0, 1]), "before": cells[:, 0],
                   "after": cells[:, 1], "change": change})
    return change[1] - change[0], means


def bootstrap(statistic, table, n_boot=200, seed=0, level=0.95, cluster=None):
    """The bootstrap standard error and percentile interval of a statistic.

    statistic(table) must rerun the whole analysis, including any fitted
    propensity model, so that its uncertainty is counted. With cluster, the
    name of a column, whole clusters (such as all rows of one customer) are
    resampled instead of rows. Returns (se, lo, hi).
    """
    rng = np.random.default_rng(seed)
    n = table.num_rows
    if cluster is not None:
        _, inverse = np.unique(table[cluster], return_inverse=True)
        # rows grouped by cluster
        order = np.argsort(inverse, kind="stable")
        sizes = np.bincount(inverse)
        starts = np.cumsum(sizes) - sizes
    replicates = np.empty(n_boot)
    for b in range(n_boot):
        if cluster is None:
            rows = rng.integers(0, n, n)
        else:
            chosen = rng.integers(0, len(sizes), len(sizes))
            lengths = sizes[chosen]
            within = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths)
                                                          - lengths, lengths)
            rows = order[np.repeat(starts[chosen], lengths) + within]
        replicates[b] = statistic(table.take(rows))
    tail = (1 - level) / 2
    return (replicates.std(ddof=1), np.quantile(replicates, tail),
            np.quantile(replicates, 1 - tail))


def e_value(rr, limit=None):
    """VanderWeele and Ding's E-value for a risk ratio, and for a limit.

    The E-value is the minimum strength of association, on the risk ratio
    scale, that an unmeasured confounder would need with both the treatment
    and the outcome to explain away the estimate. For a confidence limit,
    pass the one nearer 1; an interval that contains 1 gives 1.
    """
    def one(r):
        r = 1 / r if r < 1 else r
        return r + np.sqrt(r * (r - 1))
    if limit is None:
        return one(rr)
    crosses = (rr - 1) * (limit - 1) <= 0
    return one(rr), 1.0 if crosses else one(limit)
