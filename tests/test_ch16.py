"""Tests for Chapter 16: reproducible reports and privacy checks.

Run it from the folder that contains tests/ and tinyds/:
    python -m unittest tests.test_ch16
"""
import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyds.data import make_company  # noqa: E402
from tinyds.privacy import (DATE_LEVELS, anonymize, apply_levels,  # noqa: E402
                            class_sizes, equivalence_classes,
                            generalization_lattice, generalize_date,
                            generalize_zip, k_anonymity, l_diversity,
                            randomized_response, rr_epsilon, rr_estimate,
                            suppress)
from tinyds.report import (check_manifest, environment,  # noqa: E402
                           figure_markdown, manifest, markdown_table,
                           render_report, to_json, write_json, write_text)
from tinyds.table import Table  # noqa: E402


def small():
    """Six people: two classes on (zip, year), one person alone."""
    return Table(
        zip=["01701", "01701", "01702", "01702", "01702", "30305"],
        birth_date=np.array(["1980-01-02", "1980-05-06", "1975-03-03",
                             "1975-09-09", "1975-12-31", "1990-07-07"],
                            dtype="datetime64[D]"),
        year=["1980", "1980", "1975", "1975", "1975", "1990"],
        churned=[1, 1, 0, 1, 0, 0],
    )


LADDERS = {
    "zip": [("5 digits", lambda z: z), ("3 digits", lambda z: generalize_zip(z, 3)),
            ("1 digit", lambda z: generalize_zip(z, 1)),
            ("none", lambda z: generalize_zip(z, 0))],
    "birth_date": [(level, lambda d, level=level: generalize_date(d, level))
                   for level in DATE_LEVELS],
}


class TestFiles(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()

    def test_write_text_uses_lf_everywhere(self):
        path = write_text("a\nb\n", os.path.join(self.folder, "sub", "x.txt"))
        with open(path, "rb") as f:
            self.assertEqual(f.read(), b"a\nb\n")

    def test_to_json_is_canonical(self):
        a = to_json({"b": np.float64(0.5), "a": np.int64(2), "c": np.arange(2)})
        b = to_json({"c": [0, 1], "a": 2, "b": 0.5})
        self.assertEqual(a, b)
        self.assertTrue(a.endswith("\n"))
        self.assertEqual(json.loads(a)["c"], [0, 1])
        with self.assertRaises(TypeError):
            to_json({"x": object()})

    def test_manifest_and_check(self):
        p1 = write_text("one\n", os.path.join(self.folder, "b.txt"))
        p2 = write_json({"x": 1}, os.path.join(self.folder, "a", "r.json"))
        record = manifest([p1, p2], self.folder, seed=3, parameters={"k": 5})
        self.assertEqual([f["path"] for f in record["files"]], ["a/r.json", "b.txt"])
        self.assertEqual(record["files"][1]["bytes"], 4)
        self.assertEqual(record["seed"], 3)
        self.assertEqual(record["environment"]["numpy"], np.__version__)
        self.assertNotIn("created", record)
        self.assertIn("created", manifest([p1], self.folder, 0, created="today"))
        self.assertEqual(check_manifest(record, self.folder), [])
        # Identical inputs give an identical manifest.
        self.assertEqual(to_json(record),
                         to_json(manifest([p2, p1], self.folder, 3, {"k": 5})))
        write_text("two\n", p1)
        os.remove(p2)
        self.assertEqual(check_manifest(record, self.folder),
                         ["missing: a/r.json", "changed: b.txt"])
        record["environment"]["numpy"] = "0.0"
        self.assertTrue(any(p.startswith("environment: numpy")
                            for p in check_manifest(record, self.folder)))

    def test_environment(self):
        env = environment()
        self.assertEqual(set(env), {"python", "numpy", "implementation", "platform"})


class TestMarkdown(unittest.TestCase):
    def test_markdown_table(self):
        t = Table(name=["a", ""], n=[1200, 3], rate=[0.12345, np.nan])
        text = markdown_table(t, digits=2)
        lines = text.split("\n")
        self.assertEqual(lines[0], "| name | n | rate |")
        self.assertEqual(lines[1], "|---|---:|---:|")
        self.assertEqual(lines[2], "| a | 1,200 | 0.12 |")
        self.assertEqual(lines[3], "| - | 3 | - |")

    def test_render_report(self):
        folder = tempfile.mkdtemp()
        path = write_text("x\n", os.path.join(folder, "f.txt"))
        record = manifest([path], folder, seed=7, parameters={"cutoff": "2024"})
        text = render_report("T", ["First.", "Second."],
                             [("Part", ["Para.", figure_markdown("f.svg", "alt",
                                                                 "Cap.")])],
                             record)
        self.assertTrue(text.startswith("# T\n\n## Summary\n\n- First.\n- Second."))
        self.assertIn("## Part\n\nPara.\n\n![alt](f.svg)\n\n*Cap.*", text)
        self.assertIn("- Seed: 7", text)
        self.assertIn("- Parameter `cutoff`: 2024", text)
        self.assertIn("`f.txt`: 2 bytes", text)
        self.assertTrue(text.endswith("\n"))
        self.assertNotIn("How this report was made", render_report("T", [], []))


class TestKAnonymity(unittest.TestCase):
    def test_class_sizes_and_k(self):
        t = small()
        self.assertEqual(class_sizes(t, ["zip", "year"]).tolist(), [2, 2, 3, 3, 3, 1])
        self.assertEqual(k_anonymity(t, ["zip", "year"]), 1)
        self.assertEqual(k_anonymity(t, ["zip"]), 1)
        self.assertEqual(k_anonymity(t.where(t["zip"] != "30305"), ["zip"]), 2)
        self.assertEqual(k_anonymity(t.where(np.zeros(6, bool)), ["zip"]), 0)

    def test_equivalence_classes(self):
        classes = equivalence_classes(small(), ["zip"])
        self.assertEqual(classes["zip"].tolist(), ["01702", "01701", "30305"])
        self.assertEqual(classes["size"].tolist(), [3, 2, 1])

    def test_l_diversity(self):
        t = small().where(small()["zip"] != "30305")
        self.assertEqual(l_diversity(t, ["zip"], "churned"), 1)  # 01701: all churned
        self.assertEqual(l_diversity(t.where(t["zip"] == "01702"), ["zip"],
                                     "churned"), 2)

    def test_suppress(self):
        kept = suppress(small(), ["zip"], 2)
        self.assertEqual(kept.num_rows, 5)
        self.assertGreaterEqual(k_anonymity(kept, ["zip"]), 2)


class TestGeneralize(unittest.TestCase):
    def test_zip(self):
        z = np.array(["01702", "", "30305"])
        self.assertEqual(generalize_zip(z, 3).tolist(), ["017**", "", "303**"])
        self.assertEqual(generalize_zip(z, 0).tolist(), ["*****", "", "*****"])
        self.assertEqual(generalize_zip(z, 5).tolist(), z.tolist())

    def test_date_levels(self):
        d = np.array(["1984-05-19", "NaT", "1979-12-31"], dtype="datetime64[D]")
        expect = {"day": ["1984-05-19", "", "1979-12-31"],
                  "month": ["1984-05", "", "1979-12"],
                  "year": ["1984", "", "1979"],
                  "5 years": ["1980-1984", "", "1975-1979"],
                  "10 years": ["1980-1989", "", "1970-1979"],
                  "none": ["*", "", "*"]}
        for level in DATE_LEVELS:
            self.assertEqual(generalize_date(d, level).tolist(), expect[level])
        with self.assertRaises(ValueError):
            generalize_date(d, "week")

    def test_lattice_and_anonymize(self):
        t = small()
        lattice = generalization_lattice(t, LADDERS, k=2)
        self.assertEqual(lattice.num_rows, 4 * 6)
        top = lattice.where(lattice["height"] == 8)
        self.assertEqual(top["k"].tolist(), [6])
        self.assertEqual(lattice.where(lattice["height"] == 0)["at_risk"].tolist(), [6])
        released, levels = anonymize(t, LADDERS, k=2, max_suppressed=0.2)
        self.assertGreaterEqual(k_anonymity(released, ["zip", "birth_date"]), 2)
        self.assertEqual(levels, {"zip": "5 digits", "birth_date": "year"})
        self.assertEqual(released.num_rows, 5)
        with self.assertRaises(ValueError):
            anonymize(t, LADDERS, k=7)
        same = apply_levels(t, LADDERS, {"zip": 1, "birth_date": 2})
        self.assertEqual(same["zip"][0], "017**")
        self.assertEqual(same["birth_date"][0], "1980")


class TestCompanyRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.customers = make_company()["customers"]

    def test_zip_and_birth_date_identify_most_customers(self):
        sizes = class_sizes(self.customers, ["zip", "birth_date"])
        self.assertEqual(sizes.min(), 1)
        self.assertAlmostEqual(np.mean(sizes == 1), 0.940, places=3)

    def test_anonymize_customers(self):
        released, levels = anonymize(self.customers.select("zip", "birth_date"),
                                     LADDERS, k=5, max_suppressed=0.01)
        self.assertEqual(levels, {"zip": "5 digits", "birth_date": "5 years"})
        self.assertEqual(released.num_rows, 17443)
        self.assertEqual(k_anonymity(released, ["zip", "birth_date"]), 5)


class TestRandomizedResponse(unittest.TestCase):
    def test_answers(self):
        truth = np.array([True, False] * 50)
        rng = np.random.default_rng(0)
        self.assertTrue(np.array_equal(randomized_response(truth, 1.0, rng), truth))
        self.assertTrue(np.array_equal(randomized_response(truth, 0.0, rng), ~truth))
        for bad in [0.5, 1.5, -0.1]:
            with self.assertRaises(ValueError):
                randomized_response(truth, bad, rng)

    def test_estimate_is_unbiased_and_se_matches(self):
        rng = np.random.default_rng(1)
        truth = rng.random(200_000) < 0.3
        est = rr_estimate(randomized_response(truth, 0.75, rng), 0.75)
        self.assertAlmostEqual(est.estimate, truth.mean(), delta=0.01)
        lam = 0.25 + 0.5 * 0.3
        se = math.sqrt(lam * (1 - lam) / 200_000) / 0.5
        self.assertAlmostEqual((est.high - est.low) / (2 * 1.959964), se, delta=1e-4)
        estimates = [rr_estimate(randomized_response(truth[:1000], 0.8, rng), 0.8)
                     .estimate for _ in range(2000)]
        self.assertAlmostEqual(np.mean(estimates), truth[:1000].mean(), delta=0.005)

    def test_epsilon(self):
        self.assertAlmostEqual(rr_epsilon(0.75), math.log(3))
        self.assertAlmostEqual(rr_epsilon(0.25), math.log(3))
        self.assertAlmostEqual(rr_epsilon(0.9), math.log(9))


if __name__ == "__main__":
    unittest.main()
