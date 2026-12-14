"""Tests for Chapter 14: time series and forecasting.

Run it from the folder that contains tests/ and tinyds/:
    python -m unittest tests.test_ch14
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyds.data import HOURS_WEEKDAY, OUTAGE_DATE, make_company, signup_rate  # noqa: E402
from tinyds.timeseries import (ALPHAS, BETAS, GAMMAS, accuracy, acf,  # noqa: E402
                               backtest, coverage, decompose, difference, drift,
                               fit_ar, fit_holt_winters, forecast_ar, holt_winters,
                               interval_from_errors, mase_scale, naive, resample,
                               rolling, seasonal_naive)

_COMPANY = None


def daily():
    """The company's daily table, generated once for the whole module."""
    global _COMPANY
    if _COMPANY is None:
        _COMPANY = make_company()
    return _COMPANY["daily"]


def ar_series(coefs, n, seed=0, c=0.0, burn=200):
    """Simulates an AR process with the given coefficients and unit noise."""
    rng = np.random.default_rng(seed)
    p = len(coefs)
    y = np.zeros(n + burn)
    e = rng.normal(size=n + burn)
    for t in range(p, n + burn):
        y[t] = c + np.dot(coefs, y[t - p:t][::-1]) + e[t]
    return y[burn:]


class TestResample(unittest.TestCase):
    def test_weeks_start_on_monday_and_count_days(self):
        dates = np.arange("2024-01-03", "2024-01-17", dtype="datetime64[D]")  # Wed..Tue
        weekly = resample(dates, np.ones(dates.size), "W")
        self.assertEqual(list(weekly["start"].astype(str)),
                         ["2024-01-01", "2024-01-08", "2024-01-15"])
        self.assertEqual(list(weekly["days"]), [5, 7, 2])
        self.assertEqual(list(weekly["value"]), [5.0, 7.0, 2.0])

    def test_months_and_means(self):
        dates = np.arange("2025-01-01", "2025-04-01", dtype="datetime64[D]")
        values = np.arange(dates.size, dtype=float)
        monthly = resample(dates, values, "M", how="mean")
        self.assertEqual(list(monthly["days"]), [31, 28, 31])
        self.assertAlmostEqual(monthly["value"][0], 15.0)
        self.assertAlmostEqual(monthly["value"][1], 31 + 13.5)
        yearly = resample(dates, values, "Y")
        self.assertAlmostEqual(yearly["value"][0], values.sum())

    def test_company_totals_and_partial_weeks(self):
        d = daily()
        weekly = resample(d["date"], d["signups"], "W")
        self.assertEqual(weekly.num_rows, 314)
        self.assertEqual(weekly["days"][0], 5)
        self.assertEqual(weekly["days"][-1], 3)
        self.assertEqual(weekly["value"].sum(), d["signups"].sum())
        self.assertEqual(weekly["days"].sum(), d.num_rows)

    def test_bad_arguments(self):
        dates = np.arange("2024-01-01", "2024-01-08", dtype="datetime64[D]")
        with self.assertRaises(ValueError):
            resample(dates, np.ones(7), "Q")
        with self.assertRaises(ValueError):
            resample(dates, np.ones(7), "W", how="median")


class TestRollingAndAcf(unittest.TestCase):
    def test_trailing_and_centered(self):
        x = np.arange(1.0, 8.0)
        np.testing.assert_allclose(rolling(x, 3), [np.nan, np.nan, 2, 3, 4, 5, 6])
        np.testing.assert_allclose(rolling(x, 3, center=True),
                                   [np.nan, 2, 3, 4, 5, 6, np.nan])
        np.testing.assert_allclose(rolling(x, 3, how="sum")[2:], [6, 9, 12, 15, 18])
        np.testing.assert_allclose(rolling(x, 3, how="std")[2:], np.ones(5))
        np.testing.assert_allclose(rolling(x, 3, how="median")[2:], [2, 3, 4, 5, 6])
        self.assertTrue(np.isnan(rolling(x, 10)).all())

    def test_difference(self):
        x = np.array([1.0, 4.0, 9.0, 16.0])
        np.testing.assert_allclose(difference(x), [3, 5, 7])
        np.testing.assert_allclose(difference(x, 2), [8, 12])

    def test_acf_known_answer(self):
        x = np.array([1.0, 2.0, 3.0, 4.0])
        # Deviations -1.5, -0.5, 0.5, 1.5; sum of squares 5.
        np.testing.assert_allclose(acf(x, 2), [1.0, 1.25 / 5, -1.5 / 5])

    def test_acf_of_ar1_and_white_noise(self):
        y = ar_series([0.7], 20000)
        r = acf(y, 3)
        np.testing.assert_allclose(r[1:], [0.7, 0.49, 0.343], atol=0.03)
        noise = np.random.default_rng(1).normal(size=10000)
        self.assertTrue(np.all(np.abs(acf(noise, 20)[1:]) < 4 / np.sqrt(10000)))


class TestDecompose(unittest.TestCase):
    def test_recovers_linear_trend_and_season(self):
        for period in [4, 7]:
            season = np.sin(np.arange(period)) - np.sin(np.arange(period)).mean()
            t = np.arange(10 * period, dtype=float)
            y = 3.0 + 0.5 * t + season[np.arange(t.size) % period]
            parts = decompose(y, period)
            ok = ~np.isnan(parts["trend"])
            np.testing.assert_allclose(parts["trend"][ok], (3.0 + 0.5 * t)[ok])
            np.testing.assert_allclose(parts["seasonal"][:period], season, atol=1e-12)
            np.testing.assert_allclose(parts["remainder"][ok], 0.0, atol=1e-12)
            self.assertEqual(ok.sum(), t.size - 2 * (period // 2))

    def test_company_weekday_factors_and_outage(self):
        d = daily()
        parts = decompose(np.log(d["hours_streamed"]), 7)
        factors = np.exp(parts["seasonal"][5:12])  # row 5 is a Monday
        truth = HOURS_WEEKDAY / np.exp(np.mean(np.log(HOURS_WEEKDAY)))
        np.testing.assert_allclose(factors, truth, atol=0.01)
        remainder = parts["remainder"]
        self.assertEqual(d["date"][np.nanargmin(remainder)], OUTAGE_DATE)
        self.assertAlmostEqual(np.exp(np.nanmin(remainder)), 0.3, delta=0.07)


class TestBaselines(unittest.TestCase):
    def test_known_answers(self):
        y = np.array([1.0, 2.0, 4.0, 3.0, 5.0])
        np.testing.assert_allclose(naive(y, 3), [5, 5, 5])
        np.testing.assert_allclose(seasonal_naive(y, 5, 2), [3, 5, 3, 5, 3])
        np.testing.assert_allclose(drift(y, 2), [6, 7])


class TestExponentialSmoothing(unittest.TestCase):
    def test_alpha_one_is_naive(self):
        y = np.array([3.0, 1.0, 4.0, 1.0, 5.0])
        np.testing.assert_allclose(holt_winters(y, 3, trend=False,
                                                params=(1.0, 0.0, 0.0)), [5, 5, 5])

    def test_ses_is_a_weighted_average(self):
        y = np.array([2.0, 4.0, 6.0])
        level = 2.0
        for value in y[1:]:
            level = 0.3 * value + 0.7 * level
        np.testing.assert_allclose(holt_winters(y, 2, trend=False,
                                                params=(0.3, 0.0, 0.0)), [level] * 2)

    def test_exact_seasonal_series(self):
        season = np.array([1.0, -2.0, 0.5, 0.5])
        y = 10.0 + season[np.arange(40) % 4]
        forecast = holt_winters(y, 6, period=4, trend=False, params=(0.3, 0.0, 0.2))
        np.testing.assert_allclose(forecast, 10.0 + season[np.arange(40, 46) % 4])

    def test_holt_follows_a_line(self):
        y = 5.0 + 2.0 * np.arange(200)
        forecast = holt_winters(y, 3, trend=True, params=(0.5, 0.2, 0.0))
        np.testing.assert_allclose(forecast, [405, 407, 409], atol=1e-6)

    def test_fit_returns_grid_member(self):
        y = daily()["signups"][-200:].astype(float)
        a, b, g = fit_holt_winters(y, 7, True)
        self.assertIn(a, ALPHAS)
        self.assertIn(b, BETAS)
        self.assertIn(g, GAMMAS)
        self.assertEqual(fit_holt_winters(y, None, False)[1:], (0.0, 0.0))


class TestAutoregression(unittest.TestCase):
    def test_recovers_coefficients(self):
        y = ar_series([0.5, -0.3], 5000, c=2.0)
        coef, sigma = fit_ar(y, 2)
        np.testing.assert_allclose(coef, [2.0, 0.5, -0.3], atol=0.06)
        self.assertAlmostEqual(sigma, 1.0, delta=0.05)

    def test_forecast_recursion(self):
        coef = np.array([1.0, 0.5])
        np.testing.assert_allclose(forecast_ar(np.array([0.0, 4.0]), coef, 3),
                                   [3.0, 2.5, 2.25])
        coef2 = np.array([0.0, 0.0, 1.0])  # y[t] = y[t-2]
        np.testing.assert_allclose(forecast_ar(np.array([1.0, 2.0]), coef2, 4),
                                   [1, 2, 1, 2])


class TestEvaluation(unittest.TestCase):
    def test_backtest_sees_only_the_past(self):
        seen = []

        def spy(history, h):
            seen.append(len(history))
            return np.full(h, history[-1])

        y = np.arange(20.0)
        origins, forecasts, actuals = backtest(y, spy, 10, 3, step=4)
        self.assertEqual(list(origins), [10, 14])
        self.assertEqual(seen, [10, 14])
        np.testing.assert_allclose(forecasts, [[9, 9, 9], [13, 13, 13]])
        np.testing.assert_allclose(actuals, [[10, 11, 12], [14, 15, 16]])
        self.assertEqual(backtest(y, spy, 10, 3)[0].tolist(), [10, 13, 16])

    def test_accuracy_known_answers(self):
        a = accuracy([10.0, 20.0], [12.0, 16.0], scale=2.0)
        self.assertAlmostEqual(a["MAE"], 3.0)
        self.assertAlmostEqual(a["RMSE"], np.sqrt(10.0))
        self.assertAlmostEqual(a["MAPE"], 20.0)
        self.assertAlmostEqual(a["MASE"], 1.5)
        self.assertEqual(accuracy([0.0, 1.0], [1.0, 1.0])["MAPE"], np.inf)
        self.assertNotIn("MASE", accuracy([1.0], [1.0]))
        self.assertAlmostEqual(mase_scale(np.array([1.0, 3.0, 2.0, 6.0]), 2), 2.0)

    def test_intervals_and_coverage(self):
        errors = np.tile(np.arange(-5.0, 6.0)[:, None], (1, 2))
        lo, hi = interval_from_errors(errors, level=0.8)
        np.testing.assert_allclose(lo, [-4, -4])
        np.testing.assert_allclose(hi, [4, 4])
        self.assertAlmostEqual(coverage([1, 2, 3, 10], 0, 5), 0.75)

    def test_company_backtest_ordering(self):
        d = daily()
        y = d["signups"].astype(float)
        first = int(np.flatnonzero(d["date"] == np.datetime64("2025-01-01"))[0])

        def mae(model):
            _, f, a = backtest(y, model, first, 28)
            return accuracy(a, f)["MAE"]

        naive_mae = mae(naive)
        ar_mae = mae(lambda h_, h: forecast_ar(h_, fit_ar(h_[-365:], 14)[0], h))
        truth_mae = mae(lambda h_, h: signup_rate(d["date"][len(h_):len(h_) + h]))
        self.assertLess(ar_mae, naive_mae)
        self.assertLess(truth_mae, ar_mae)


if __name__ == "__main__":
    unittest.main()
