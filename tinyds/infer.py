"""Estimation and uncertainty (Chapter 9).

Standard errors, confidence intervals for means and proportions, the
percentile and BCa bootstrap, and a helper that measures an interval's
coverage by simulation. Every interval is returned as an Interval, a named
tuple (estimate, low, high, level), so later chapters can treat them alike.
"""
import math
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from tinyds.prob import norm_cdf, norm_ppf, t_ppf


class Interval(NamedTuple):
    """An estimate with a confidence interval [low, high] at a stated level."""
    estimate: float
    low: float
    high: float
    level: float = 0.95

    @property
    def width(self):
        """high - low."""
        return self.high - self.low

    def covers(self, value):
        """True where low <= value <= high (elementwise for array intervals)."""
        return (self.low <= value) & (value <= self.high)

    def __str__(self):
        if np.ndim(self.estimate):
            return repr(self)
        return f"{self.estimate:.4g} [{self.low:.4g}, {self.high:.4g}]"


def _clean(values):
    """A float array with NaNs dropped."""
    values = np.asarray(values, dtype=float)
    return values[~np.isnan(values)]


def standard_error(values):
    """The estimated standard error of a sample mean, s / sqrt(n). Drops NaNs."""
    x = _clean(values)
    if x.size < 2:
        raise ValueError("a standard error needs at least two values")
    return float(np.std(x, ddof=1) / math.sqrt(x.size))


def proportion_se(k, n):
    """The plug-in standard error of a proportion, sqrt(p (1 - p) / n), p = k/n."""
    k, n = np.asarray(k, dtype=float), np.asarray(n, dtype=float)
    p = k / n
    return np.sqrt(p * (1 - p) / n)[()]


def z_critical(level=0.95):
    """The normal quantile z with P(-z < Z < z) = level."""
    return float(norm_ppf(0.5 + level / 2))


@lru_cache(maxsize=4096)
def t_critical(level, df):
    """The t quantile for a two-sided interval with df degrees of freedom.

    t_ppf works by bisection, so results are cached: a coverage simulation
    asks for the same quantile thousands of times.
    """
    return float(t_ppf(0.5 + level / 2, df))


# Intervals for means and proportions
# ----------------------------------------

def t_interval(values, level=0.95):
    """Student's t interval for a population mean: mean +/- t * s / sqrt(n).

    It assumes independent draws. It is exact for normal data and, by the
    central limit theorem, approximately right for other data when n is large.
    """
    x = _clean(values)
    se = standard_error(x)
    half = t_critical(level, x.size - 1) * se
    mean = float(x.mean())
    return Interval(mean, mean - half, mean + half, level)


def mean_diff_interval(x, y, level=0.95):
    """Welch's interval for mean(x) - mean(y), for two independent samples.

    The variances may differ. The degrees of freedom come from the
    Welch-Satterthwaite approximation, so they are usually not a whole number.
    """
    x, y = _clean(x), _clean(y)
    vx, vy = x.var(ddof=1) / x.size, y.var(ddof=1) / y.size
    df = (vx + vy) ** 2 / (vx ** 2 / (x.size - 1) + vy ** 2 / (y.size - 1))
    diff = float(x.mean() - y.mean())
    half = t_critical(level, round(float(df), 6)) * math.sqrt(vx + vy)
    return Interval(diff, diff - half, diff + half, level)


def proportion_interval(k, n, level=0.95, method="wilson"):
    """An interval for a proportion from k successes in n independent trials.

    method is "wilson" (the default), "agresti-coull", or "wald". k and n may
    be arrays, giving one interval per element. Wald's p +/- z * se is the
    textbook formula, but its coverage is poor when n p or n (1 - p) is small.
    """
    k, n = np.asarray(k, dtype=float), np.asarray(n, dtype=float)
    z = z_critical(level)
    p = k / n
    if method == "wald":
        center, half = p, z * np.sqrt(p * (1 - p) / n)
    elif method == "wilson":
        # The ends are the p0 values that put k/n exactly z
        # standard errors
        # away, where the standard error is computed at p0
        # itself.
        center = (k + z * z / 2) / (n + z * z)
        half = z * np.sqrt(n) / (n + z * z) * np.sqrt(p * (1 - p) + z * z / (4 * n))
    elif method == "agresti-coull":
        # Add z^2/2 successes and z^2/2 failures (about 2 and
        # 2), then use Wald.
        n_adj = n + z * z
        center = (k + z * z / 2) / n_adj
        half = z * np.sqrt(center * (1 - center) / n_adj)
    else:
        raise ValueError(f"unknown method {method!r}")
    low, high = np.clip(center - half, 0, 1), np.clip(center + half, 0, 1)
    # At k = 0 or k = n the formulas give 0 or 1 up to rounding;
    # make it exact.
    low, high = np.where(k == 0, 0.0, low), np.where(k == n, 1.0, high)
    return Interval(p[()], low[()], high[()], level)


# The bootstrap
# --------------------------------------------------------------

def _apply(statistic, data):
    return float(statistic(*data) if isinstance(data, tuple) else statistic(data))


def bootstrap_replicates(data, statistic, n_boot=2000, seed=0):
    """The statistic recomputed on n_boot resamples drawn with replacement.

    data is an array, whose rows are resampled (so a 2-D array keeps each
    row's values together, as a ratio of two columns needs), or a tuple of
    arrays, each resampled separately, for independent groups; statistic is
    then called with one argument per group.
    """
    rng = np.random.default_rng(seed)
    if isinstance(data, tuple):
        data = tuple(np.asarray(d) for d in data)
        draw = lambda: tuple(d[rng.integers(0, len(d), len(d))] for d in data)
    else:
        data = np.asarray(data)
        draw = lambda: data[rng.integers(0, len(data), len(data))]
    return np.array([_apply(statistic, draw()) for _ in range(n_boot)])


def _acceleration(data, statistic):
    """BCa's acceleration, from the skewness of the jackknife values."""
    n = len(data)
    keep = np.ones(n, dtype=bool)
    jack = np.empty(n)
    for i in range(n):
        keep[i] = False
        jack[i] = statistic(data[keep])
        keep[i] = True
    d = jack.mean() - jack
    denom = 6 * np.sum(d * d) ** 1.5
    return float(np.sum(d ** 3) / denom) if denom > 0 else 0.0


def bootstrap(data, statistic, n_boot=2000, level=0.95, method="percentile",
              seed=0):
    """A bootstrap confidence interval for statistic(data).

    method "percentile" takes quantiles of the replicates. Method "bca"
    (bias-corrected and accelerated) shifts those quantiles to correct for
    bias and skewness; it needs one sample (not a tuple) and n extra
    evaluations of the statistic for the jackknife.
    """
    estimate = _apply(statistic, data)
    reps = bootstrap_replicates(data, statistic, n_boot, seed)
    alpha = (1 - level) / 2
    if method == "percentile":
        q = np.array([alpha, 1 - alpha])
    elif method == "bca":
        if isinstance(data, tuple):
            raise ValueError("bca needs a single sample")
        # z0 measures median bias: the share of replicates below
        # the estimate.
        share = np.mean(reps < estimate) + 0.5 * np.mean(reps == estimate)
        z0 = norm_ppf(np.clip(share, 1 / n_boot, 1 - 1 / n_boot))
        a = _acceleration(np.asarray(data), statistic)
        z = norm_ppf(np.array([alpha, 1 - alpha]))
        q = norm_cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
    else:
        raise ValueError(f"unknown method {method!r}")
    low, high = np.quantile(reps, q)
    return Interval(estimate, float(low), float(high), level)


# Checking coverage by simulation
# --------------------------------------------

class Coverage(NamedTuple):
    """The share of simulated intervals that covered the truth, with its
    Monte Carlo standard error, and every interval's endpoints."""
    rate: float
    se: float
    low: np.ndarray
    high: np.ndarray


def coverage(draw, interval, truth, n_sims=1000, seed=0):
    """Estimates how often interval(draw(rng)) contains truth.

    draw(rng) returns one simulated sample, and interval(sample) returns an
    Interval. A 95 percent procedure should cover the truth in about 95
    percent of simulations; the se tells you how far chance moves the rate.
    """
    rng = np.random.default_rng(seed)
    ends = np.array([interval(draw(rng))[1:3] for _ in range(n_sims)], dtype=float)
    low, high = ends[:, 0], ends[:, 1]
    rate = float(np.mean((low <= truth) & (truth <= high)))
    return Coverage(rate, math.sqrt(rate * (1 - rate) / n_sims), low, high)
