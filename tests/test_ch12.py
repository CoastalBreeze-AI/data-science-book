"""Tests for Chapter 12: experiments and A/B testing (tinyds.experiment).

Run it from the folder that contains tests/ and tinyds/:
    python -m unittest tests.test_ch12
"""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyds.data import (EXPERIMENT_HOURS_LIFT, EXPERIMENT_UPGRADE_LIFT,  # noqa: E402
                         make_experiment)
from tinyds.experiment import (ABResult, Peeking, SRMResult, analyze_ab,  # noqa: E402
                               cuped, detectable_effect, power_of, sample_size,
                               simulate_peeking, srm_check)
from tinyds.prob import norm_ppf  # noqa: E402


class TestPlanning(unittest.TestCase):
    def test_sample_size_known_answer(self):
        z = norm_ppf(0.975) + norm_ppf(0.8)
        self.assertEqual(sample_size(0.05, 1.0), math.ceil(2 * z * z / 0.05 ** 2))
        self.assertEqual(sample_size(0.05, 1.0), 6280)
        # The rule of thumb: about 16 sd^2 / mde^2 per arm.
        self.assertAlmostEqual(sample_size(0.1, 2.0) / (16 * 4 / 0.01), 1, delta=0.02)

    def test_power_and_mde_are_consistent(self):
        n = sample_size(0.3, 2.0)
        self.assertAlmostEqual(float(power_of(n, 0.3, 2.0)), 0.8, delta=0.002)
        self.assertAlmostEqual(detectable_effect(n, 2.0), 0.3, delta=0.001)
        self.assertAlmostEqual(float(power_of(1000, 0.0, 1.0)), 0.05, places=10)
        p =power_of(np.array([100, 1000, 10_000]), 0.05, 1.0)
        self.assertTrue(np.all(np.diff(p) > 0))

    def test_power_matches_simulation(self):
        sim = simulate_peeking(1, 3000, effect=0.05, n_sims=20_000, seed=3).fixed
        self.assertAlmostEqual(sim, float(power_of(3000, 0.05, 1.0)), delta=0.015)


class TestAnalyzeAB(unittest.TestCase):
    def test_known_answer(self):
        y = np.array([1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0])
        t = np.array([False] * 4 + [True] * 4)
        r = analyze_ab(y, t)
        self.assertIsInstance(r, ABResult)
        self.assertEqual((r.n_control, r.n_treatment), (4, 4))
        self.assertAlmostEqual(r.diff.estimate, 2.5)
        self.assertAlmostEqual(r.lift.estimate, 1.0)
        se = math.sqrt(np.var(y[t], ddof=1) / 4 + np.var(y[~t], ddof=1) / 4)
        self.assertAlmostEqual(r.p_value, 2 * (1 - 0.5 * math.erfc(-2.5 / se / 2 ** 0.5)))
        self.assertIn("lift", str(r))

    def test_lift_interval_against_bootstrap(self):
        rng = np.random.default_rng(0)
        y = np.concatenate([rng.gamma(2, 3, 4000), rng.gamma(2, 3.3, 4000)])
        t = np.arange(8000) >= 4000
        r = analyze_ab(y, t)
        boots = []
        for _ in range(400):
            a = rng.choice(y[t], 4000)
            b = rng.choice(y[~t], 4000)
            boots.append(a.mean() / b.mean() - 1)
        delta_se = r.lift.width / (2 * 1.959964)
        self.assertAlmostEqual(delta_se / np.std(boots), 1, delta=0.15)

    def test_recovers_true_lifts_in_a_large_experiment(self):
        e = make_experiment(n=200_000, seed=5)
        t = e["variant"] == "treatment"
        for week, truth in zip(range(1, 5), EXPERIMENT_HOURS_LIFT):
            y = cuped(e[f"hours_week{week}"], e["pre_hours"])[0]
            lift = analyze_ab(y, t).lift
            se = lift.width / (2 * 1.959964)
            self.assertLess(abs(lift.estimate - truth), 3.5 * se)
        diff = analyze_ab(e["upgraded"], t).diff
        se = diff.width / (2 * 1.959964)
        self.assertLess(abs(diff.estimate - EXPERIMENT_UPGRADE_LIFT), 3.5 * se)

    def test_default_experiment_matches_data_facts(self):
        e = make_experiment()
        t = e["variant"] == "treatment"
        lifts = [analyze_ab(e[f"hours_week{w}"], t).lift.estimate for w in range(1, 5)]
        np.testing.assert_allclose(lifts, [0.102, 0.073, 0.050, 0.028], atol=0.0006)
        up = analyze_ab(e["upgraded"], t)
        self.assertAlmostEqual(up.diff.estimate, 0.0034, delta=0.00005)
        self.assertGreater(up.p_value, 0.05)  # underpowered


class TestSRM(unittest.TestCase):
    def test_known_answer(self):
        s = srm_check(10_067, 9_933)
        self.assertIsInstance(s, SRMResult)
        self.assertAlmostEqual(s.statistic, 2 * 67 ** 2 / 10_000)
        self.assertAlmostEqual(s.p_value, math.erfc(math.sqrt(s.statistic / 2)), places=10)
        self.assertAlmostEqual(s.share, 0.49665)
        self.assertEqual(srm_check(500, 500).p_value, 1.0)

    def test_unequal_design(self):
        s = srm_check(9_000, 1_000, expected=0.1)
        self.assertAlmostEqual(s.statistic, 0.0)
        self.assertLess(srm_check(5_000, 5_000, expected=0.1).p_value, 1e-10)

    def test_detects_the_logging_bug(self):
        e = make_experiment(srm=True)
        t = e["variant"] == "treatment"
        self.assertEqual((int((~t).sum()), int(t.sum())), (10_067, 9_220))
        self.assertLess(srm_check((~t).sum(), t.sum()).p_value, 1e-6)
        clean = make_experiment()
        tc = clean["variant"] == "treatment"
        self.assertGreater(srm_check((~tc).sum(), tc.sum()).p_value, 0.01)


class TestCuped(unittest.TestCase):
    def test_theta_and_variance(self):
        rng = np.random.default_rng(1)
        x = rng.normal(10, 2, 50_000)
        y = 3 + 0.5 * x + rng.normal(0, 1, 50_000)
        adjusted, theta = cuped(y, x)
        self.assertAlmostEqual(theta, np.cov(x, y)[0, 1] / np.var(x, ddof=1), places=10)
        rho = np.corrcoef(x, y)[0, 1]
        self.assertAlmostEqual(adjusted.var() / y.var(), 1 - rho ** 2, places=6)
        self.assertAlmostEqual(adjusted.mean(), y.mean(), places=10)

    def test_experiment_variance_reduction(self):
        e = make_experiment()
        y = e["hours_week1"]
        adjusted, _ = cuped(y, e["pre_hours"])
        self.assertAlmostEqual(adjusted.var() / y.var(), 0.38, delta=0.01)

    def test_unbiased_over_runs(self):
        # With a pre-period covariate and a known effect, CUPED is centered on it.
        rng = np.random.default_rng(2)
        est = []
        for _ in range(300):
            x = rng.normal(0, 1, 2000)
            t = rng.random(2000) < 0.5
            y = x + 0.2 * t + rng.normal(0, 0.5, 2000)
            est.append(analyze_ab(cuped(y, x)[0], t).diff.estimate)
        self.assertAlmostEqual(np.mean(est), 0.2, delta=0.005)


class TestPeeking(unittest.TestCase):
    def test_one_look_is_a_fixed_test(self):
        r = simulate_peeking(1, 500, n_sims=20_000, seed=1)
        self.assertIsInstance(r, Peeking)
        self.assertEqual(r.fixed, r.peeking)
        self.assertAlmostEqual(r.fixed, 0.05, delta=0.006)

    def test_peeking_inflates_false_positives(self):
        r = simulate_peeking(10, 1000, n_sims=10_000, seed=2)
        self.assertAlmostEqual(r.fixed, 0.05, delta=0.008)
        self.assertGreater(r.peeking, 0.15)
        self.assertEqual(r.stop_look.shape, (10_000,))
        self.assertTrue(set(np.unique(r.stop_look)) <= set(range(11)))
        self.assertAlmostEqual(np.mean(r.stop_look > 0), r.peeking)

    def test_reproducible(self):
        a = simulate_peeking(5, 100, n_sims=500, seed=7)
        b = simulate_peeking(5, 100, n_sims=500, seed=7)
        np.testing.assert_array_equal(a.stop_look, b.stop_look)


class TestModule(unittest.TestCase):
    def test_does_not_depend_on_chapter_10(self):
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "tinyds", "experiment.py")
        source = open(path, encoding="utf-8").read()
        self.assertNotIn("tinyds.hypothesis", source)


if __name__ == "__main__":
    unittest.main()
