"""Hypothesis testing and multiple comparisons (Chapter 10).

Permutation tests, t-tests, chi-square tests, a test for two proportions,
effect sizes, power by simulation, and adjustments of p-values for many tests.
Every test returns a TestResult with the same fields, so results can be put
in one table and adjusted together. Tests of a difference also carry the
confidence interval for it from tinyds.infer (Chapter 9).
"""
import math
from typing import NamedTuple

import numpy as np

from tinyds.infer import (Interval, mean_diff_interval, standard_error,
                          t_interval, z_critical)
from tinyds.prob import chi2_sf, norm_sf, t_sf

ALTERNATIVES = ("two-sided", "greater", "less")


class TestResult(NamedTuple):
    """The outcome of a test: its statistic, p-value, degrees of freedom (NaN
    if none), the estimated effect, a confidence interval for it (or None),
    and the name of the method."""
    statistic: float
    pvalue: float
    df: float = math.nan
    estimate: float = math.nan
    interval: Interval | None = None
    method: str = ""

    def __str__(self):
        text = f"{self.method}: statistic {self.statistic:.4g}"
        if not math.isnan(self.df):
            text += f", df {self.df:.4g}"
        text += f", p = {self.pvalue:.3g}"
        if self.interval is not None:
            text += f", estimate {self.interval}"
        elif not math.isnan(self.estimate):
            text += f", estimate {self.estimate:.4g}"
        return text


def _clean(values):
    """A float array with NaNs dropped."""
    values = np.asarray(values, dtype=float)
    return values[~np.isnan(values)]


def _check(alternative):
    if alternative not in ALTERNATIVES:
        raise ValueError(f"alternative must be one of {ALTERNATIVES}")


def _tail_pvalue(stat, sf, alternative):
    """A p-value from a symmetric null distribution with survival function sf."""
    _check(alternative)
    if alternative == "greater":
        return float(sf(stat))
    if alternative == "less":
        return float(sf(-stat))
    return float(min(1.0, 2 * sf(abs(stat))))


# t-tests
# ---------------------------------------------------------------------

def t_test(x, mu=0.0, alternative="two-sided", level=0.95):
    """Student's one-sample t-test of H0: the population mean is mu.

    The interval is the t interval for the mean (Chapter 9); it excludes mu
    exactly when the two-sided p-value is below 1 - level.
    """
    x = _clean(x)
    df = x.size - 1
    t = (x.mean() - mu) / standard_error(x)
    p = _tail_pvalue(t, lambda s: t_sf(s, df), alternative)
    return TestResult(float(t), p, float(df), float(x.mean()),
                      t_interval(x, level), "one-sample t")


def paired_t_test(x, y, alternative="two-sided", level=0.95):
    """The paired t-test of H0: the mean of x - y is 0, for matched pairs.

    A pair with a missing value on either side is dropped.
    """
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    result = t_test(d, 0.0, alternative, level)
    return result._replace(method="paired t")


def welch_t_test(x, y, alternative="two-sided", level=0.95):
    """Welch's t-test of H0: mean(x) = mean(y), for two independent samples.

    The variances may differ. The standard error and the Welch-Satterthwaite
    degrees of freedom are those of mean_diff_interval, so the test rejects
    at 1 - level exactly when that interval excludes 0.
    """
    x, y = _clean(x), _clean(y)
    vx, vy = x.var(ddof=1) / x.size, y.var(ddof=1) / y.size
    df = (vx + vy) ** 2 / (vx ** 2 / (x.size - 1) + vy ** 2 / (y.size - 1))
    diff = x.mean() - y.mean()
    t = diff / math.sqrt(vx + vy)
    p = _tail_pvalue(t, lambda s: t_sf(s, df), alternative)
    return TestResult(float(t), p, float(df), float(diff),
                      mean_diff_interval(x, y, level), "Welch t")


# Permutation tests
# -----------------------------------------------------------

def mean_difference(x, y):
    """mean(x) - mean(y), the default statistic of a permutation test."""
    return np.mean(x) - np.mean(y)


def permutation_distribution(x, y, statistic=mean_difference, n_perm=9999,
                             paired=False, seed=0):
    """The statistic recomputed on n_perm rearrangements of the data.

    Unpaired, the pooled values are shuffled and split into groups of the
    original sizes, which is what H0 (the labels don't matter) permits.
    Paired, x and y must have the same length, and each pair is swapped
    with probability 1/2.
    """
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    null = np.empty(n_perm)
    if paired:
        if x.shape != y.shape:
            raise ValueError("paired samples must have the same length")
        for i in range(n_perm):
            swap = rng.random(x.size) < 0.5
            null[i] = statistic(np.where(swap, y, x), np.where(swap, x, y))
    else:
        pooled, n = np.concatenate([x, y]), x.size
        for i in range(n_perm):
            shuffled = rng.permutation(pooled)
            null[i] = statistic(shuffled[:n], shuffled[n:])
    return null


def permutation_test(x, y, statistic=mean_difference, n_perm=9999,
                     alternative="two-sided", paired=False, seed=0):
    """A Monte Carlo permutation test of H0: the group labels are exchangeable.

    statistic(x, y) returns a number. The one-sided p-values count the
    rearrangements at least as extreme as the data, plus the data itself,
    (1 + count) / (n_perm + 1), which is never 0 and keeps the test valid.
    The two-sided p-value doubles the smaller one-sided p-value.
    """
    _check(alternative)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if paired:
        keep = ~(np.isnan(x) | np.isnan(y))
        x, y = x[keep], y[keep]
    else:
        x, y = _clean(x), _clean(y)
    observed = float(statistic(x, y))
    null = permutation_distribution(x, y, statistic, n_perm, paired, seed)
    # Rearrangements that reproduce the data can differ from it
    # by rounding.
    tol = 1e-9 * max(1.0, abs(observed))
    greater = (1 + np.sum(null >= observed - tol)) / (n_perm + 1)
    less = (1 + np.sum(null <= observed + tol)) / (n_perm + 1)
    p = {"greater": greater, "less": less,
         "two-sided": min(1.0, 2 * min(greater, less))}[alternative]
    name = "paired permutation" if paired else "permutation"
    return TestResult(observed, float(p), math.nan, observed, None, name)


# Tests for counts and effect sizes
# -------------------------------------------

def expected_counts(counts):
    """The counts an r x c table would have, on average, under independence:
    row total times column total divided by the grand total."""
    counts = np.asarray(counts, dtype=float)
    return counts.sum(axis=1, keepdims=True) * counts.sum(axis=0) / counts.sum()


def chi2_independence(counts):
    """Pearson's chi-square test of independence for an r x c table of counts.

    The statistic is sum((observed - expected)^2 / expected), referred to a
    chi-square distribution with (r - 1)(c - 1) degrees of freedom; the
    approximation wants expected counts of about 5 or more. The estimate is
    Cramer's V, an effect size from 0 (independent) to 1.
    """
    counts = np.asarray(counts, dtype=float)
    if counts.ndim != 2 or min(counts.shape) < 2:
        raise ValueError("counts must be a table with at least 2 rows and 2 columns")
    expected = expected_counts(counts)
    if np.any(expected == 0):
        raise ValueError("every row and column needs a nonzero total")
    stat = float(np.sum((counts - expected) ** 2 / expected))
    df = (counts.shape[0] - 1) * (counts.shape[1] - 1)
    v = math.sqrt(stat / (counts.sum() * (min(counts.shape) - 1)))
    return TestResult(stat, float(chi2_sf(stat, df)), float(df), v, None,
                      "chi-square independence")


def chi2_goodness_of_fit(observed, expected, ddof=0):
    """Pearson's chi-square test that counts follow the expected counts.

    expected is rescaled to the observed total. ddof is the number of
    parameters estimated from the data, which each cost a degree of freedom.
    """
    observed = np.asarray(observed, dtype=float)
    expected = np.asarray(expected, dtype=float)
    expected = expected * observed.sum() / expected.sum()
    stat = float(np.sum((observed - expected) ** 2 / expected))
    df = observed.size - 1 - ddof
    return TestResult(stat, float(chi2_sf(stat, df)), float(df), math.nan, None,
                      "chi-square goodness of fit")


def proportion_test(k1, n1, k2, n2, alternative="two-sided", level=0.95):
    """The two-proportion z-test of H0: p1 = p2, from k1 of n1 and k2 of n2.

    The test uses the pooled standard error, which is right under H0; the
    interval for p1 - p2 uses the unpooled one. Two-sided, z squared equals
    chi2_independence on the 2 x 2 table.
    """
    p1, p2 = k1 / n1, k2 / n2
    pooled = (k1 + k2) / (n1 + n2)
    z = (p1 - p2) / math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    half = z_critical(level) * math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    diff = p1 - p2
    return TestResult(float(z), _tail_pvalue(z, norm_sf, alternative), math.nan,
                      diff, Interval(diff, diff - half, diff + half, level),
                      "two-proportion z")


def risk_ratio(k1, n1, k2, n2, level=0.95):
    """The ratio of two proportions, (k1/n1) / (k2/n2), with an interval
    computed on the log scale, where the ratio is closer to normal."""
    rr = (k1 / n1) / (k2 / n2)
    se = math.sqrt(1 / k1 - 1 / n1 + 1 / k2 - 1 / n2)
    z = z_critical(level)
    return Interval(rr, rr * math.exp(-z * se), rr * math.exp(z * se), level)


def cohens_d(x, y):
    """The difference in means in units of the pooled standard deviation."""
    x, y = _clean(x), _clean(y)
    pooled = ((x.size - 1) * x.var(ddof=1) + (y.size - 1) * y.var(ddof=1)) / (
        x.size + y.size - 2)
    return float((x.mean() - y.mean()) / math.sqrt(pooled))


# Power and many tests
# ----------------------------------------------------------

class Power(NamedTuple):
    """The share of simulated tests that rejected, its Monte Carlo standard
    error, and every simulated p-value."""
    power: float
    se: float
    pvalues: np.ndarray


def power_by_simulation(draw, test, n_sims=1000, alpha=0.05, seed=0):
    """Estimates the probability that test rejects H0 at level alpha.

    draw(rng) returns one simulated data set, as a tuple of arguments for
    test (or a single argument); test returns a TestResult. When the data
    are simulated with H0 true, the result is the Type I error rate.
    """
    rng = np.random.default_rng(seed)
    pvalues = np.empty(n_sims)
    for i in range(n_sims):
        data = draw(rng)
        result = test(*data) if isinstance(data, tuple) else test(data)
        pvalues[i] = result.pvalue
    rate = float(np.mean(pvalues <= alpha))
    return Power(rate, math.sqrt(rate * (1 - rate) / n_sims), pvalues)


def adjust_pvalues(pvalues, method="holm"):
    """Adjusts p-values for multiple testing; reject where adjusted <= alpha.

    "bonferroni" and "holm" control the family-wise error rate, the chance
    of any false rejection. "bh" (Benjamini-Hochberg) controls the false
    discovery rate for independent or positively dependent tests, and "by"
    (Benjamini-Yekutieli) under any dependence.
    """
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    order = np.argsort(p, kind="stable")
    ranked = p[order]
    rank = np.arange(1, m + 1)
    if method == "bonferroni":
        adjusted = ranked * m
    elif method == "holm":
        # Step down: the i-th smallest is compared with alpha /
        # (m - i + 1),
        # and an adjusted p-value can't be smaller than the one
        # before it.
        adjusted = np.maximum.accumulate(ranked * (m - rank + 1))
    elif method in ("bh", "by"):
        c = np.sum(1 / rank) if method == "by" else 1.0
        # Step up: the i-th smallest is compared with alpha i /
        # m, so take
        # running minima from the largest p-value down.
        adjusted = np.minimum.accumulate((ranked * m * c / rank)[::-1])[::-1]
    else:
        raise ValueError(f"unknown method {method!r}")
    out = np.empty(m)
    out[order] = np.minimum(adjusted, 1.0)
    return out
