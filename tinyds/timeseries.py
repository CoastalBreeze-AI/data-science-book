"""Time series and forecasting (Chapter 14).

A series is a 1-D float array in time order, one value per period, with no
gaps; dates, when needed, are a matching datetime64[D] array. A forecaster
is any function f(history, h) that returns forecasts for the next h periods,
which is all that backtest() needs to know about a model.
"""
import numpy as np

from tinyds.table import Table


def resample(dates, values, freq="W", how="sum"):
    """Aggregates a daily series to weeks (starting Monday), months, or years.

    Returns a Table with the start of each period, the aggregated value, and
    the number of days it covers, so partial periods at the ends are visible.
    """
    dates = np.asarray(dates, dtype="datetime64[D]")
    values = np.asarray(values, dtype=float)
    if freq == "W":
        # Day 0, 1970-01-01, was a Thursday, so Monday is 3 days
        # later.
        start = dates - ((dates.astype(int) + 3) % 7).astype("timedelta64[D]")
    elif freq in ("M", "Y"):
        start = dates.astype(f"datetime64[{freq}]").astype("datetime64[D]")
    else:
        raise ValueError(f"unknown freq {freq!r}; use 'W', 'M', or 'Y'")
    periods, index = np.unique(start, return_inverse=True)
    days = np.bincount(index)
    total = np.bincount(index, weights=values)
    if how == "sum":
        value = total
    elif how == "mean":
        value = total / days
    else:
        raise ValueError(f"unknown how {how!r}; use 'sum' or 'mean'")
    return Table(start=periods, value=value, days=days)


def rolling(values, window, how="mean", center=False):
    """A moving statistic over `window` consecutive values.

    The result has the same length as `values`, with NaN where the window
    doesn't fit. A trailing window (the default) uses only the past, so it
    is safe inside a forecast; a centered one is for description.
    """
    values = np.asarray(values, dtype=float)
    out = np.full(len(values), np.nan)
    if window > len(values):
        return out
    windows = np.lib.stride_tricks.sliding_window_view(values, window)
    if how == "std":
        # the sample sd, as in Table.group
        stat = windows.std(axis=1, ddof=1)
    else:
        stat = {"mean": np.mean, "median": np.median, "sum": np.sum}[how](
            windows, axis=1)
    first = (window - 1) // 2 if center else window - 1
    out[first:first + len(stat)] = stat
    return out


def difference(values, lag=1):
    """Differences y[t] - y[t - lag]; lag=7 removes a stable weekly pattern."""
    values = np.asarray(values, dtype=float)
    return values[lag:] - values[:-lag]


def acf(values, max_lag):
    """Sample autocorrelations r_0, r_1, ..., r_max_lag (r_0 is always 1)."""
    x = np.asarray(values, dtype=float)
    x = x - x.mean()
    denom = x @ x
    return np.array([x[:len(x) - k] @ x[k:] / denom for k in range(max_lag + 1)])


def decompose(values, period):
    """Classical additive decomposition: values = trend + seasonal + remainder.

    The trend is a centered moving average over one period; the seasonal
    component repeats the mean detrended value at each position in the
    period, adjusted to sum to zero. For a multiplicative pattern, decompose
    the logarithm. Returns a Table with columns trend, seasonal, remainder.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    if period % 2:
        trend = rolling(values, period, center=True)
    else:
        # An even window has no middle value, so average two
        # adjacent windows
        # (a "2 x m" moving average), which centers the result
        # on a period.
        trailing = rolling(values, period)
        trend = np.full(n, np.nan)
        trend[period // 2:n - period // 2] = (trailing[period - 1:-1]
                                              + trailing[period:]) / 2
    detrended = values - trend
    phase = np.arange(n) % period
    ok = ~np.isnan(detrended)
    means = (np.bincount(phase[ok], weights=detrended[ok], minlength=period)
             / np.bincount(phase[ok], minlength=period))
    seasonal = (means - means.mean())[phase]
    return Table(trend=trend, seasonal=seasonal,
                 remainder=values - trend - seasonal)


def naive(history, h):
    """Forecasts every future value as the last observed value."""
    return np.full(h, float(history[-1]))


def seasonal_naive(history, h, period):
    """Forecasts each future value as the value one period earlier."""
    last = np.asarray(history[-period:], dtype=float)
    return last[np.arange(h) % period]


def drift(history, h):
    """Extends the straight line from the first value to the last."""
    slope = (history[-1] - history[0]) / (len(history) - 1)
    return history[-1] + slope * np.arange(1, h + 1)


def _smooth(y, alpha, beta, gamma, m):
    """Runs additive exponential smoothing over y. Returns the sum of squared
    one-step errors and the final level, trend, and seasonal states."""
    level = y[:m].mean()
    trend = (y[m:2 * m].mean() - level) / m if beta else 0.0
    season = y[:m] - level
    sse = 0.0
    for t in range(m, len(y)):
        s = season[t % m]
        # the level expected for t, before seeing y[t]
        before = level + trend
        error = y[t] - (before + s)
        sse += error * error
        new_level = alpha * (y[t] - s) + (1 - alpha) * before
        season[t % m] = gamma * (y[t] - before) + (1 - gamma) * s
        if beta:
            trend = beta * (new_level - level) + (1 - beta) * trend
        level = new_level
    return sse, level, trend, season


ALPHAS = (0.05, 0.1, 0.2, 0.4, 0.6, 0.8)
BETAS = (0.01, 0.05, 0.2)
GAMMAS = (0.05, 0.1, 0.2, 0.4)


def fit_holt_winters(history, period=None, trend=True):
    """Chooses (alpha, beta, gamma) from a small grid by the sum of squared
    one-step-ahead errors. beta is 0 without a trend, gamma 0 without a period."""
    y = np.asarray(history, dtype=float)
    m = period or 1
    grid = [(a, b, g) for a in ALPHAS for b in (BETAS if trend else (0.0,))
            for g in (GAMMAS if period else (0.0,))]
    return min(grid, key=lambda params: _smooth(y, *params, m)[0])


def holt_winters(history, h, period=None, trend=True, params=None):
    """Forecasts h steps ahead by additive exponential smoothing.

    With period=None and trend=False this is simple exponential smoothing;
    with trend=True it is Holt's linear trend method; with a period it is
    the additive Holt-Winters method. params is (alpha, beta, gamma); if it
    is None, fit_holt_winters chooses it from the history.
    """
    y = np.asarray(history, dtype=float)
    m = period or 1
    if params is None:
        params = fit_holt_winters(y, period, trend)
    _, level, slope, season = _smooth(y, *params, m)
    k = np.arange(1, h + 1)
    return level + k * slope + season[(len(y) + k - 1) % m]


def fit_ar(history, p):
    """Fits y[t] = c + phi_1 y[t-1] + ... + phi_p y[t-p] + e[t] by least squares.

    Returns (coef, sigma): coef is [c, phi_1, ..., phi_p], and sigma is the
    residual standard deviation.
    """
    y = np.asarray(history, dtype=float)
    n = len(y)
    X = np.column_stack([np.ones(n - p)] + [y[p - k:n - k] for k in range(1, p + 1)])
    coef, *_ = np.linalg.lstsq(X, y[p:], rcond=None)
    resid = y[p:] - X @ coef
    return coef, float(np.sqrt(resid @ resid / (n - 2 * p - 1)))


def forecast_ar(history, coef, h):
    """Forecasts h steps ahead from a fitted AR model, feeding each forecast
    back in as if it had been observed."""
    p = len(coef) - 1
    path = list(np.asarray(history[-p:], dtype=float))
    for _ in range(h):
        # the last p values, newest first
        lags = np.array(path[-1:-p - 1:-1])
        path.append(coef[0] + coef[1:] @ lags)
    return np.array(path[p:])


def backtest(values, forecaster, first_origin, h, step=None):
    """Rolling-origin evaluation of forecaster(history, h).

    At each origin t = first_origin, first_origin + step, ..., the forecaster
    sees only values[:t] and forecasts values[t:t + h]. Returns (origins,
    forecasts, actuals); the last two have one row per origin.
    """
    values = np.asarray(values, dtype=float)
    origins = np.arange(first_origin, len(values) - h + 1, step or h)
    forecasts = np.array([forecaster(values[:t], h) for t in origins])
    actuals = np.array([values[t:t + h] for t in origins])
    return origins, forecasts, actuals


def mase_scale(history, period=1):
    """The in-sample mean absolute error of the (seasonal) naive method."""
    return float(np.mean(np.abs(difference(history, period))))


def accuracy(actual, forecast, scale=None):
    """MAE, RMSE, MAPE (in percent), and, given a scale, MASE."""
    actual = np.asarray(actual, dtype=float)
    error = actual - np.asarray(forecast, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        # infinite wherever the actual is zero
        ape = np.abs(error / actual)
    out = {"MAE": float(np.mean(np.abs(error))),
           "RMSE": float(np.sqrt(np.mean(error ** 2))),
           "MAPE": float(100 * np.mean(ape))}
    if scale is not None:
        out["MASE"] = out["MAE"] / scale
    return out


def interval_from_errors(errors, level=0.8):
    """Empirical prediction interval offsets, one pair per horizon, from past
    forecast errors (actual - forecast) arranged as (origins, horizon)."""
    tail = (1 - level) / 2
    return np.quantile(errors, tail, axis=0), np.quantile(errors, 1 - tail, axis=0)


def coverage(actual, lower, upper):
    """The share of actual values inside [lower, upper]."""
    actual = np.asarray(actual, dtype=float)
    return float(np.mean((actual >= lower) & (actual <= upper)))
