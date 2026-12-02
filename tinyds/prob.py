"""Probability distributions and Monte Carlo helpers (Chapter 3).

Every function accepts a number or a NumPy array and works elementwise.
The normal, exponential, binomial, and Poisson functions have closed forms
or nearly so. The t and chi-square distributions need two special functions,
the regularized incomplete beta and gamma functions, which are computed here
by the series and continued fractions in Press et al., Numerical Recipes,
3rd ed., Sections 6.2 and 6.4. Quantile (ppf) functions invert a cdf: the
normal by a rational approximation, the others by bisection.

Results agree with SciPy to about 1e-10 relative error or better in the
ranges the book uses.
"""
import math

import numpy as np

_MAX_ITER = 10_000
_EPS = 1e-15
_TINY = 1e-300

_erfc = np.vectorize(math.erfc, otypes=[float])
_lgamma = np.vectorize(math.lgamma, otypes=[float])


def _out(x):
    """Returns a NumPy scalar for scalar input and an array for array input."""
    return np.asarray(x)[()]


# The normal distribution
# ----------------------------------------------------

def norm_pdf(x, mu=0.0, sigma=1.0):
    """The density of the normal distribution with mean mu and sd sigma."""
    z = (np.asarray(x, dtype=float) - mu) / sigma
    return _out(np.exp(-0.5 * z * z) / (sigma * math.sqrt(2 * math.pi)))


def norm_cdf(x, mu=0.0, sigma=1.0):
    """P(X <= x) for a normal X. NumPy has no erf, so math.erfc is vectorized."""
    z = (np.asarray(x, dtype=float) - mu) / sigma
    # Phi(z) = erfc(-z / sqrt(2)) / 2. Using erfc instead of 1 +
    # erf keeps
    # full relative accuracy far into the lower tail, where 1 +
    # erf cancels.
    return _out(0.5 * _erfc(-z / math.sqrt(2)))


def norm_sf(x, mu=0.0, sigma=1.0):
    """P(X > x) for a normal X, accurate even when it is tiny."""
    z = (np.asarray(x, dtype=float) - mu) / sigma
    return _out(0.5 * _erfc(z / math.sqrt(2)))


# Coefficients of P. J. Acklam's rational approximation to the
# normal
# quantile (2003), whose relative error is below 1.15e-9.
_A = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
      1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
_B = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
      6.680131188771972e+01, -1.328068155288572e+01, 1.0]
_C = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
      -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
_D = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
      3.754408661907416e+00, 1.0]


def norm_ppf(p, mu=0.0, sigma=1.0):
    """The x with P(X <= x) = p for a normal X: the inverse of norm_cdf.

    Acklam's approximation is accurate to about 1e-9. One step of Halley's
    method, which uses the exact cdf, brings it to nearly full precision.
    """
    p = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # The center uses one formula in q = p - 1/2; the tails
        # use another,
        # in sqrt(-2 log tail), and symmetry gives the upper
        # tail.
        q = p - 0.5
        central = q * np.polyval(_A, q * q) / np.polyval(_B, q * q)
        tail = np.minimum(p, 1 - p)
        s = np.sqrt(-2 * np.log(tail))
        lower = np.polyval(_C, s) / np.polyval(_D, s)
        x = np.where(tail < 0.02425, np.where(p < 0.5, lower, -lower), central)
        error = norm_cdf(x) - p
        u = error * math.sqrt(2 * math.pi) * np.exp(0.5 * x * x)
        x = x - u / (1 + 0.5 * x * u)
    x = np.where(p == 0, -np.inf, np.where(p == 1, np.inf, x))
    x = np.where((p < 0) | (p > 1), np.nan, x)
    return _out(mu + sigma * x)


# Special functions
# ----------------------------------------------------------

def _nonzero(v):
    # Lentz's method divides by these quantities; nudging an
    # exact zero to a
    # tiny number is the standard fix, and it doesn't change the
    # result.
    return v if abs(v) > _TINY else _TINY


def _beta_cf(a, b, x):
    """The continued fraction for I_x(a, b), by the modified Lentz method."""
    c, d = 1.0, 1.0 / _nonzero(1 - (a + b) * x / (a + 1))
    h = d
    for m in range(1, _MAX_ITER):
        # Each step applies an even term and then an odd term of
        # the fraction.
        for coef in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                     -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1.0 / _nonzero(1 + coef * d)
            c = _nonzero(1 + coef / c)
            h *= d * c
        if abs(d * c - 1) < _EPS:
            return h
    raise ArithmeticError("incomplete beta continued fraction did not converge")


def _betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    log_front = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                 + a * math.log(x) + b * math.log1p(-x))
    # The fraction converges fast when x < (a + 1) / (a + b +
    # 2). Otherwise
    # use the symmetry I_x(a, b) = 1 - I_(1-x)(b, a).
    if x < (a + 1) / (a + b + 2):
        return math.exp(log_front) * _beta_cf(a, b, x) / a
    return 1 - math.exp(log_front) * _beta_cf(b, a, 1 - x) / b


def betainc(a, b, x):
    """The regularized incomplete beta function I_x(a, b), for a, b > 0."""
    return _out(np.vectorize(_betainc, otypes=[float])(a, b, x))


def _gamma_series(a, x):
    """P(a, x) by its power series, which converges fast for x < a + 1."""
    term = total = 1.0 / a
    k = a
    while abs(term) > abs(total) * _EPS:
        k += 1
        term *= x / k
        total += term
    return total * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gamma_cf(a, x):
    """Q(a, x) by its continued fraction (modified Lentz), for x >= a + 1."""
    b = x + 1 - a
    c, d = 1.0 / _TINY, 1.0 / b
    h = d
    for i in range(1, _MAX_ITER):
        coef = -i * (i - a)
        b += 2
        d = 1.0 / _nonzero(coef * d + b)
        c = _nonzero(b + coef / c)
        h *= d * c
        if abs(d * c - 1) < _EPS:
            return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h
    raise ArithmeticError("incomplete gamma continued fraction did not converge")


def _gammainc(a, x, upper):
    if x <= 0:
        return 1.0 if upper else 0.0
    if x < a + 1:
        p = _gamma_series(a, x)
        return 1 - p if upper else p
    q = _gamma_cf(a, x)
    return q if upper else 1 - q


def gammainc(a, x):
    """The regularized lower incomplete gamma function P(a, x), for a > 0."""
    return _out(np.vectorize(_gammainc, otypes=[float])(a, x, False))


def gammaincc(a, x):
    """The regularized upper incomplete gamma function Q(a, x) = 1 - P(a, x).

    It is computed directly, not as 1 - P, so it stays accurate when tiny.
    """
    return _out(np.vectorize(_gammainc, otypes=[float])(a, x, True))


def _invert(cdf, p, lo, hi):
    """Finds x with cdf(x) = p, for an increasing cdf, by bisection.

    The bracket [lo, hi] is widened until it contains the answer. Bisection
    is slow but can't fail, and each halving adds one bit of precision.
    The callers handle p = 0, p = 1, and p outside [0, 1].
    """
    while cdf(lo) > p:
        lo = 2 * lo - 1
    while cdf(hi) < p:
        hi = 2 * hi + 1
    # Stop at a relative width, so tiny answers (near 0) are
    # found as
    # precisely as large ones; the second test ends the search
    # at 0 itself.
    while hi - lo > 1e-14 * max(abs(lo), abs(hi)) and hi - lo > 1e-300:
        mid = 0.5 * (lo + hi)
        if cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# Student's t and chi-square
# -------------------------------------------------

def t_pdf(x, df):
    """The density of Student's t distribution with df degrees of freedom."""
    x, df = np.asarray(x, dtype=float), np.asarray(df, dtype=float)
    log_c = _lgamma((df + 1) / 2) - _lgamma(df / 2) - 0.5 * np.log(df * math.pi)
    return _out(np.exp(log_c - (df + 1) / 2 * np.log1p(x * x / df)))


def _t_cdf(x, df):
    # P(|T| > |x|) = I_w(df / 2, 1 / 2) with w = df / (df +
    # x^2), which also
    # equals 1 - I_(1-w)(1 / 2, df / 2). Near 0, w rounds to 1
    # and loses the
    # information in x, so there the second form is used. For
    # |x| < 1 the
    # probability is above 0.3, so subtracting from 1 loses
    # nothing.
    if x * x < 1:
        both_tails = 1 - _betainc(0.5, df / 2, x * x / (df + x * x))
    else:
        both_tails = _betainc(df / 2, 0.5, df / (df + x * x))
    tail = 0.5 * both_tails
    return 1 - tail if x > 0 else tail


def t_cdf(x, df):
    """P(T <= x) for Student's t with df degrees of freedom."""
    return _out(np.vectorize(_t_cdf, otypes=[float])(x, df))


def t_sf(x, df):
    """P(T > x), computed by symmetry as P(T <= -x) so small tails are exact."""
    return t_cdf(-np.asarray(x, dtype=float), df)


def t_ppf(p, df):
    """The x with P(T <= x) = p for Student's t: the inverse of t_cdf."""
    def solve(p, df):
        if not 0 < p < 1:
            return {0: -math.inf, 1: math.inf}.get(p, math.nan)
        return _invert(lambda t: _t_cdf(t, df), p, -1.0, 1.0)
    return _out(np.vectorize(solve, otypes=[float])(p, df))


def chi2_pdf(x, df):
    """The density of the chi-square distribution with df degrees of freedom."""
    x, k = np.asarray(x, dtype=float), np.asarray(df, dtype=float) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        log_pdf = (k - 1) * np.log(x) - x / 2 - k * math.log(2) - _lgamma(k)
    return _out(np.where(x > 0, np.exp(log_pdf), 0.0))


def chi2_cdf(x, df):
    """P(X <= x) for chi-square X with df degrees of freedom: P(df/2, x/2)."""
    return gammainc(np.asarray(df, dtype=float) / 2, np.asarray(x, dtype=float) / 2)


def chi2_sf(x, df):
    """P(X > x) for chi-square X, the p-value of a chi-square test."""
    return gammaincc(np.asarray(df, dtype=float) / 2, np.asarray(x, dtype=float) / 2)


def chi2_ppf(p, df):
    """The x with P(X <= x) = p for chi-square X: the inverse of chi2_cdf."""
    def solve(p, df):
        if not 0 < p < 1:
            return {0: 0.0, 1: math.inf}.get(p, math.nan)
        return _invert(lambda x: _gammainc(df / 2, x / 2, False), p, 0.0, df)
    return _out(np.vectorize(solve, otypes=[float])(p, df))


# Discrete distributions and the exponential
# ---------------------------------

def _xlogy(x, y):
    """x * log(y), taken to be 0 when x is 0, as in the limit."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(x == 0, 0.0, x * np.log(np.where(x == 0, 1.0, y)))


def binom_pmf(k, n, p):
    """P(X = k) for X ~ Binomial(n, p), computed on the log scale.

    Factorials overflow quickly, so the binomial coefficient is formed from
    log-gamma values, using lgamma(m + 1) = log(m!).
    """
    k, n, p = (np.asarray(v, dtype=float) for v in (k, n, p))
    inside = (k >= 0) & (k <= n) & (k == np.floor(k))
    # keep lgamma's arguments positive outside the support
    k = np.clip(k, 0, n)
    log_pmf = (_lgamma(n + 1) - _lgamma(k + 1) - _lgamma(n - k + 1)
               + _xlogy(k, p) + _xlogy(n - k, 1 - p))
    return _out(np.where(inside, np.exp(log_pmf), 0.0))


def binom_cdf(k, n, p):
    """P(X <= k) for X ~ Binomial(n, p).

    Instead of adding up to n + 1 terms, this uses the identity
    P(X <= k) = I_(1-p)(n - k, k + 1), an incomplete beta function.
    """
    k, n, p = (np.asarray(v, dtype=float) for v in (k, n, p))
    k = np.floor(k)
    middle = betainc(np.maximum(n - k, 1), np.clip(k, 0, None) + 1, 1 - p)
    return _out(np.where(k < 0, 0.0, np.where(k >= n, 1.0, middle)))


def poisson_pmf(k, mu):
    """P(X = k) for X ~ Poisson(mu), computed on the log scale."""
    k, mu = np.asarray(k, dtype=float), np.asarray(mu, dtype=float)
    inside = (k >= 0) & (k == np.floor(k))
    k = np.clip(k, 0, None)
    log_pmf = _xlogy(k, mu) - mu - _lgamma(k + 1)
    return _out(np.where(inside, np.exp(log_pmf), 0.0))


def poisson_cdf(k, mu):
    """P(X <= k) for X ~ Poisson(mu), using P(X <= k) = Q(k + 1, mu)."""
    k, mu = np.floor(np.asarray(k, dtype=float)), np.asarray(mu, dtype=float)
    upper = gammaincc(np.clip(k, 0, None) + 1, mu)
    return _out(np.where(k < 0, 0.0, upper))


def expon_pdf(x, rate=1.0):
    """The density of the exponential distribution with the given rate."""
    x = np.asarray(x, dtype=float)
    return _out(np.where(x >= 0, rate * np.exp(-rate * np.maximum(x, 0)), 0.0))


def expon_cdf(x, rate=1.0):
    """P(X <= x) = 1 - exp(-rate x), via expm1 to stay accurate for small x."""
    x = np.asarray(x, dtype=float)
    return _out(np.where(x > 0, -np.expm1(-rate * np.maximum(x, 0)), 0.0))


def expon_ppf(p, rate=1.0):
    """The inverse of expon_cdf, as used in inverse-transform sampling."""
    return _out(-np.log1p(-np.asarray(p, dtype=float)) / rate)


# Empirical distributions and simulation
# -------------------------------------

def ecdf(values):
    """Returns (x, F): the sorted values and the share of values <= each one.

    NaNs are dropped. Plotting F against x as a step function draws the
    empirical cumulative distribution function.
    """
    x = np.sort(np.asarray(values, dtype=float))
    x = x[~np.isnan(x)]
    return x, np.arange(1, len(x) + 1) / len(x)


def ecdf_function(values):
    """Returns a function F with F(t) = share of values <= t."""
    x, _ = ecdf(values)

    def F(t):
        return _out(np.searchsorted(x, np.asarray(t, dtype=float), side="right")
                    / len(x))
    return F


def monte_carlo(simulate, n_sims, seed=0):
    """Runs simulate(rng) n_sims times and returns the results as an array.

    simulate takes a NumPy random generator and returns one number, such as
    a statistic computed from one simulated dataset. Sharing one seeded
    generator makes the whole experiment reproducible.
    """
    rng = np.random.default_rng(seed)
    return np.array([simulate(rng) for _ in range(n_sims)], dtype=float)


def monte_carlo_se(results):
    """The standard error of the mean of Monte Carlo results: s / sqrt(n)."""
    results = np.asarray(results, dtype=float)
    return float(np.std(results, ddof=1) / math.sqrt(len(results)))
