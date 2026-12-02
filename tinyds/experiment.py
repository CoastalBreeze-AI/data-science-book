"""Experiments and A/B tests (Chapter 12).

Planning an experiment's size, analyzing a two-arm test with intervals for
the difference and the relative lift, checking the sample ratio, reducing
variance with pre-experiment data (CUPED), and simulating what repeated
looks at the data do to the false positive rate. The p-values use the normal
approximation, which is accurate with the thousands of users per arm that
online experiments have; Chapter 10 explains tests and p-values in general.
"""
import math
from typing import NamedTuple

import numpy as np

from tinyds.infer import Interval, mean_diff_interval, z_critical
from tinyds.prob import chi2_sf, norm_cdf, norm_ppf, norm_sf
from tinyds.regress import OLS, add_constant


# Planning
# --------------------------------------------------------------------

def _z_sum(alpha, power):
    """z for the test's level plus z for the power: every planning formula's core."""
    return float(norm_ppf(1 - alpha / 2) + norm_ppf(power))


def sample_size(mde, sd, alpha=0.05, power=0.8):
    """Users per arm needed to detect a difference of mde in a mean.

    sd is the outcome's standard deviation per user; for a proportion p, use
    sqrt(p (1 - p)). It assumes two equal arms, a two-sided test at level
    alpha, and the normal approximation: n = 2 (z_alpha + z_power)^2 sd^2 / mde^2.
    """
    return math.ceil(2 * (_z_sum(alpha, power) * sd / mde) ** 2)


def detectable_effect(n, sd, alpha=0.05, power=0.8):
    """The minimum detectable effect with n users per arm."""
    return _z_sum(alpha, power) * sd * math.sqrt(2 / n)


def power_of(n, effect, sd, alpha=0.05):
    """The chance that a two-sided test at level alpha detects a true effect.

    n is the number of users per arm and may be an array.
    """
    se = sd * np.sqrt(2 / np.asarray(n, dtype=float))
    z = norm_ppf(1 - alpha / 2)
    # Rejections in the wrong direction count too, though they
    # are rare.
    return (norm_cdf(effect / se - z) + norm_cdf(-effect / se - z))[()]


# Analysis
# --------------------------------------------------------------------

class ABResult(NamedTuple):
    """A two-arm comparison: the arms' sizes and means, the difference
    (treatment minus control) and the relative lift with intervals, and the
    two-sided p-value for no difference."""
    n_control: int
    n_treatment: int
    mean_control: float
    mean_treatment: float
    diff: Interval
    lift: Interval
    p_value: float

    def __str__(self):
        return (f"control {self.mean_control:.4g}, treatment "
                f"{self.mean_treatment:.4g}; diff {self.diff}; "
                f"lift {self.lift}; p = {self.p_value:.2g}")


def analyze_ab(y, treated, level=0.95):
    """Compares the mean of y for treated (True) and control (False) units.

    The difference gets Welch's interval from Chapter 9. The relative lift,
    mean_t / mean_c - 1, is a ratio of two independent means, so its interval
    comes from the delta method. y must have no missing values.
    """
    y, treated = np.asarray(y, dtype=float), np.asarray(treated, dtype=bool)
    yt, yc = y[treated], y[~treated]
    mt, mc = float(yt.mean()), float(yc.mean())
    # squared SEs
    vt, vc = yt.var(ddof=1) / yt.size, yc.var(ddof=1) / yc.size
    diff = mean_diff_interval(yt, yc, level)
    p = float(2 * norm_sf(abs(mt - mc) / math.sqrt(vt + vc)))
    # Delta method: Var(mt / mc) is about (mt / mc)^2 (vt / mt^2
    # + vc / mc^2).
    ratio = mt / mc
    half = z_critical(level) * ratio * math.sqrt(vt / mt ** 2 + vc / mc ** 2)
    lift = Interval(ratio - 1, ratio - 1 - half, ratio - 1 + half, level)
    return ABResult(int(yc.size), int(yt.size), mc, mt, diff, lift, p)


class SRMResult(NamedTuple):
    """A sample ratio check: the chi-square statistic, its p-value, and the
    observed share of units in treatment."""
    statistic: float
    p_value: float
    share: float


def srm_check(n_control, n_treatment, expected=0.5):
    """Tests whether the arms' sizes match the designed split.

    expected is the designed share of units in treatment. A very small
    p-value (practitioners often use 0.001 or less) means that assignment or
    logging is broken, and the experiment's results can't be trusted.
    """
    observed = np.array([n_control, n_treatment], dtype=float)
    total = observed.sum()
    planned = total * np.array([1 - expected, expected])
    statistic = float(np.sum((observed - planned) ** 2 / planned))
    p_value = float(chi2_sf(statistic, 1))
    return SRMResult(statistic, p_value, float(n_treatment / total))


# Variance reduction and peeking
# ----------------------------------------------

def cuped(y, x):
    """CUPED: y - theta (x - mean(x)), with theta the slope of y on x.

    x must be measured before assignment, so the treatment can't change it.
    The adjusted outcome has the same expected difference between arms and
    variance (1 - rho^2) Var(y), where rho is the correlation of x and y.
    Returns the adjusted outcome and theta.
    """
    y, x = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    theta = float(OLS().fit(add_constant(x), y).coef_[1])
    return y - theta * (x - x.mean()), theta


class Peeking(NamedTuple):
    """Rejection rates for one test at the end and for stopping at the first
    significant look, and the look at which each simulation first rejected
    (0 if it never did)."""
    fixed: float
    peeking: float
    stop_look: np.ndarray


def simulate_peeking(n_looks, n_per_look, effect=0.0, alpha=0.05, n_sims=10_000,
                     seed=0):
    """Simulates experiments tested after every n_per_look users per arm.

    Outcomes are standard normal, shifted by effect (in standard deviations)
    in treatment, so with effect=0 every rejection is a false positive.
    """
    rng = np.random.default_rng(seed)
    # A sum of m standard normal outcomes is normal with
    # variance m, so each
    # batch of users can be drawn as one number.
    shape, sd = (n_sims, n_looks), math.sqrt(n_per_look)
    sum_t = rng.normal(effect * n_per_look, sd, shape).cumsum(axis=1)
    sum_c = rng.normal(0.0, sd, shape).cumsum(axis=1)
    n = n_per_look * np.arange(1, n_looks + 1)
    z = (sum_t - sum_c) / n / np.sqrt(2 / n)
    reject = np.abs(z) > norm_ppf(1 - alpha / 2)
    stop = np.where(reject.any(axis=1), reject.argmax(axis=1) + 1, 0)
    return Peeking(float(reject[:, -1].mean()), float(reject.any(axis=1).mean()), stop)
