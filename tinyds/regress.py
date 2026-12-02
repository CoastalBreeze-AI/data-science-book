"""Regression for explanation: design matrices, least squares with inference
and diagnostics, and logistic regression (Chapter 11).

The models here report uncertainty, not just estimates. OLS gives classical
and heteroskedasticity-robust standard errors, t statistics, p-values, and
confidence intervals; Logit, fitted by Newton's method, gives standard errors
from the information matrix and odds ratios. Neither model adds an intercept:
design_matrix (or add_constant) puts a column of ones in X.
"""
import warnings

import numpy as np

from tinyds.prob import norm_ppf, norm_sf, t_ppf, t_sf
from tinyds.table import Table, is_missing


def _coding(table, name, reference, levels):
    """The columns and names that represent one column of table."""
    values = table[name]
    if is_missing(values).any():
        raise ValueError(f"column {name!r} has missing values; remove those rows")
    if values.dtype.kind not in "US":
        return values.astype(float)[:, None], [name]
    found = np.unique(values)
    known = np.asarray(levels.get(name, found))
    if not np.isin(found, known).all():
        raise ValueError(f"column {name!r} has values not in its levels")
    base = reference.get(name, known[0])
    # one dummy per level except the reference
    keep = known[known != base]
    return ((values[:, None] == keep[None, :]).astype(float),
            [f"{name}={level}" for level in keep])


def design_matrix(table, terms, intercept=True, reference=None, levels=None):
    """Builds the design matrix of a regression from the columns of a Table.

    terms is a list of column names and interactions such as "plan:tenure".
    A numeric or bool column gives one column. A string column gives a 0/1
    dummy column for each level except the reference level, which is the
    first in sorted order unless reference names another, for example
    reference={"plan": "standard"}. An interaction gives the products of its
    parts' columns. levels, a dict of column -> list of levels, fixes the
    dummy columns, so that new data gets the same ones. Returns (X, names).
    Missing values raise ValueError: decide what to do about them first.
    """
    reference, levels = reference or {}, levels or {}
    n = table.num_rows
    columns, names = ([np.ones((n, 1))], ["intercept"]) if intercept else ([], [])
    for term in terms:
        block, labels = np.ones((n, 1)), [""]
        for part in term.split(":"):
            B, part_labels = _coding(table, part, reference, levels)
            # Every product of a column so far with a column of
            # this part.
            block = (block[:, :, None] * B[:, None, :]).reshape(n, -1)
            labels = [f"{a}:{b}" if a else b for a in labels for b in part_labels]
        columns.append(block)
        names.extend(labels)
    return np.column_stack(columns), names


def add_constant(X):
    """Returns X with a leading column of ones, for an intercept."""
    X = np.asarray(X, dtype=float)
    X = X[:, None] if X.ndim == 1 else X
    return np.column_stack([np.ones(len(X)), X])


def _check(X, y):
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    X = X[:, None] if X.ndim == 1 else X
    if np.isnan(X).any() or np.isnan(y).any():
        raise ValueError("X and y must not contain NaN")
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError("the columns of X are linearly dependent (Section 11.4)")
    return X, y


def _names(names, k):
    return list(names) if names is not None else [f"x{j}" for j in range(k)]


class OLS:
    """Ordinary least squares, with classical and robust inference.

    fit(X, y) uses the columns of X exactly as given. After fitting, the
    attributes are coef_, se_, t_, p_ (two-sided), cov_ (the classical
    covariance of coef_), sigma_ (the residual standard deviation),
    df_resid_, r2_, adj_r2_, fitted_, resid_, leverage_, and names_.
    """

    def fit(self, X, y, names=None):
        X, y = _check(X, y)
        n, k = X.shape
        # X = QR, so X'X = R'R and the fit is stable
        Q, R = np.linalg.qr(X)
        self.coef_ = np.linalg.solve(R, Q.T @ y)
        self.fitted_ = X @ self.coef_
        self.resid_ = y - self.fitted_
        self.df_resid_ = n - k
        self.sigma_ = np.sqrt(self.resid_ @ self.resid_ / self.df_resid_)
        R_inv = np.linalg.solve(R, np.eye(k))
        # (X'X)^-1, without inverting X'X
        self.xtx_inv_ = R_inv @ R_inv.T
        self.cov_ = self.sigma_ ** 2 * self.xtx_inv_
        self.se_ = np.sqrt(np.diag(self.cov_))
        self.t_ = self.coef_ / self.se_
        self.p_ = 2 * t_sf(np.abs(self.t_), self.df_resid_)
        # the diagonal of the hat matrix
        self.leverage_ = np.sum(Q ** 2, axis=1)
        # R^2 assumes X has an intercept
        tss = np.sum((y - y.mean()) ** 2)
        self.r2_ = 1 - self.resid_ @ self.resid_ / tss
        self.adj_r2_ = 1 - (1 - self.r2_) * (n - 1) / self.df_resid_
        self.names_ = _names(names, k)
        self._X = X
        return self

    def predict(self, X):
        """Fitted values X @ coef_ for new rows built like the training X."""
        X = np.asarray(X, dtype=float)
        return (X[:, None] if X.ndim == 1 else X) @ self.coef_

    def cov(self, kind="classical"):
        """The covariance matrix of coef_: "classical", or robust "HC0" to "HC3".

        The robust kinds are White's sandwich estimator and its small-sample
        variants (the Advanced section derives them).
        """
        if kind == "classical":
            return self.cov_
        n, k = self._X.shape
        e2, h = self.resid_ ** 2, self.leverage_
        weights = {"HC0": e2, "HC1": e2 * n / (n - k), "HC2": e2 / (1 - h),
                   "HC3": e2 / (1 - h) ** 2}[kind]
        meat = (self._X.T * weights) @ self._X
        return self.xtx_inv_ @ meat @ self.xtx_inv_

    def summary(self, level=0.95, kind="classical"):
        """A Table of coefficients, standard errors, t, p, and intervals."""
        se = np.sqrt(np.diag(self.cov(kind)))
        t = self.coef_ / se
        q = t_ppf(0.5 + level / 2, self.df_resid_)
        return Table(term=np.array(self.names_), coef=self.coef_, se=se, t=t,
                     p=2 * t_sf(np.abs(t), self.df_resid_),
                     lo=self.coef_ - q * se, hi=self.coef_ + q * se)

    def influence(self):
        """A Table of leverage, studentized residuals, and Cook's distance."""
        k = len(self.coef_)
        h = self.leverage_
        r = self.resid_ / (self.sigma_ * np.sqrt(1 - h))
        return Table(leverage=h, student=r, cooks=r ** 2 * h / (k * (1 - h)))


def vif(X, names=None):
    """Variance inflation factors, 1 / (1 - R^2) from regressing each column of
    X on the others. X must include an intercept, whose entry is NaN."""
    X = np.asarray(X, dtype=float)
    out = np.full(X.shape[1], np.nan)
    for j in range(X.shape[1]):
        if np.ptp(X[:, j]) > 0:  # skip the constant column
            others = OLS().fit(np.delete(X, j, axis=1), X[:, j])
            out[j] = 1 / (1 - others.r2_)
    return Table(term=np.array(_names(names, X.shape[1])), vif=out)


def sigmoid(z):
    """The logistic function 1 / (1 + e^-z), computed without overflow."""
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(z, dtype=float)))


def _loglik(X, y, w):
    z = X @ w
    return np.sum(y * z - np.logaddexp(0.0, z))


class Logit:
    """Logistic regression by maximum likelihood, fitted by Newton's method.

    There is no penalty, so the coefficients are the maximum likelihood
    estimates and the standard errors come from the inverse of the Fisher
    information matrix. fit(X, y) uses X as given and y of 0s and 1s. After
    fitting: coef_, se_, z_, p_, cov_, loglik_, null_loglik_, fitted_ (the
    fitted probabilities), n_iter_, converged_, and names_. predict_proba(X)
    returns the columns [P(y=0), P(y=1)] for new rows.
    """

    def __init__(self, max_iter=50, tol=1e-8):
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y, names=None):
        X, y = _check(X, y)
        if not np.isin(y, [0.0, 1.0]).all():
            raise ValueError("y must contain only 0 and 1")
        w = np.zeros(X.shape[1])
        self.converged_ = False
        for iteration in range(1, self.max_iter + 1):
            p = sigmoid(X @ w)
            gradient = X.T @ (y - p)  # of the log-likelihood
            # minus the Hessian
            information = (X.T * (p * (1 - p))) @ X
            # lstsq rather than solve: under separation the
            # information
            # matrix becomes singular as the probabilities reach
            # 0 or 1.
            step = np.linalg.lstsq(information, gradient, rcond=None)[0]
            # A full Newton step can overshoot; halve it until
            # the fit improves.
            current = _loglik(X, y, w)
            while _loglik(X, y, w + step) < current and np.abs(step).max() > 1e-12:
                step = step / 2
            w = w + step
            if np.abs(step).max() < self.tol:
                self.converged_ = True
                break
        if not self.converged_ or np.abs(w).max() > 20:
            warnings.warn("Logit may not have converged; check for separation "
                          "(Section 11.7)", RuntimeWarning, stacklevel=2)
        p = sigmoid(X @ w)
        self.coef_, self.fitted_, self.n_iter_ = w, p, iteration
        self.cov_ = np.linalg.pinv((X.T * (p * (1 - p))) @ X)
        self.se_ = np.sqrt(np.diag(self.cov_))
        self.z_ = w / self.se_
        self.p_ = 2 * norm_sf(np.abs(self.z_))
        self.loglik_ = _loglik(X, y, w)
        # the intercept-only model predicts the overall rate
        q = y.mean()
        self.null_loglik_ = len(y) * (q * np.log(q) + (1 - q) * np.log(1 - q))
        self.names_ = _names(names, X.shape[1])
        return self

    def predict_proba(self, X):
        """The columns [P(y=0), P(y=1)] for each row of X."""
        X = np.asarray(X, dtype=float)
        p = sigmoid((X[:, None] if X.ndim == 1 else X) @ self.coef_)
        return np.column_stack([1 - p, p])

    def predict(self, X, threshold=0.5):
        """Predicts 1 where P(y=1) is at least threshold, and 0 elsewhere."""
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def summary(self, level=0.95):
        """A Table of coefficients, Wald intervals, and odds ratios."""
        q = norm_ppf(0.5 + level / 2)
        lo, hi = self.coef_ - q * self.se_, self.coef_ + q * self.se_
        return Table(term=np.array(self.names_), coef=self.coef_, se=self.se_,
                     z=self.z_, p=self.p_, lo=lo, hi=hi,
                     odds_ratio=np.exp(self.coef_), or_lo=np.exp(lo),
                     or_hi=np.exp(hi))

    def marginal_effects(self, X):
        """Average marginal effects on P(y=1) of each column of X.

        For a 0/1 column, the average change in probability when it is
        switched from 0 to 1 for every row; for other columns, the average
        derivative p(1 - p) * coef. The intercept's entry is NaN. Columns
        that appear in interactions need a hand calculation instead.
        """
        X = np.asarray(X, dtype=float)
        p = self.predict_proba(X)[:, 1]
        out = np.full(X.shape[1], np.nan)
        for j in range(X.shape[1]):
            column = X[:, j]
            if np.ptp(column) == 0:
                continue
            if np.isin(column, [0.0, 1.0]).all():
                on, off = X.copy(), X.copy()
                on[:, j], off[:, j] = 1.0, 0.0
                out[j] = np.mean(self.predict_proba(on)[:, 1]
                                 - self.predict_proba(off)[:, 1])
            else:
                out[j] = np.mean(p * (1 - p)) * self.coef_[j]
        return Table(term=np.array(self.names_), ame=out)
