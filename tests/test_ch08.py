"""Tests for Chapter 8: the SVG plotting module.

Run it from the folder that contains tests/ and tinyds/:
    python -m unittest tests.test_ch08
"""
import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyds.plot import (DASHES, MARKERS, PALETTE, Figure, Scale,  # noqa: E402
                         date_ticks, facet, format_tick, log_ticks, nice_number,
                         nice_ticks)

SVG = "{http://www.w3.org/2000/svg}"


def parse(fig):
    """Parses a figure's SVG, failing the test if it isn't well-formed XML."""
    return ET.fromstring(fig.to_svg())


def find(root, tag):
    return root.findall(f".//{SVG}{tag}")


class TestTicks(unittest.TestCase):
    def test_nice_number(self):
        self.assertEqual(nice_number(97, round_result=False), 100)
        self.assertEqual(nice_number(0.13), 0.1)
        self.assertEqual(nice_number(2.6), 2)
        self.assertEqual(nice_number(4.0), 5)
        self.assertEqual(nice_number(8.0), 10)
        self.assertEqual(nice_number(2.1, round_result=False), 5)

    def test_nice_ticks_known_answers(self):
        np.testing.assert_allclose(nice_ticks(0, 97), [0, 20, 40, 60, 80, 100])
        np.testing.assert_allclose(nice_ticks(0.013, 0.087),
                                   [0, 0.02, 0.04, 0.06, 0.08, 0.1])
        np.testing.assert_allclose(nice_ticks(-3.2, 14.9), [-5, 0, 5, 10, 15])
        np.testing.assert_allclose(nice_ticks(30.02, 120.05), [20, 40, 60, 80, 100,
                                                               120, 140])

    def test_nice_ticks_properties(self):
        rng = np.random.default_rng(0)
        for _ in range(500):
            lo = rng.uniform(-1e4, 1e4)
            hi = lo + 10 ** rng.uniform(-3, 4)
            ticks = nice_ticks(lo, hi)
            self.assertLessEqual(ticks[0], lo)
            self.assertGreaterEqual(ticks[-1], hi)
            self.assertTrue(3 <= len(ticks) <= 11, (lo, hi, ticks))
            steps = np.diff(ticks)
            np.testing.assert_allclose(steps, steps[0], rtol=1e-6)
            mantissa = steps[0] / 10 ** np.floor(np.log10(steps[0]) + 1e-9)
            self.assertTrue(any(abs(mantissa - m) < 1e-6 for m in (1, 2, 5, 10)))

    def test_nice_ticks_single_value(self):
        ticks = nice_ticks(5, 5)
        self.assertLess(ticks[0], 5)
        self.assertGreater(ticks[-1], 5)

    def test_log_ticks(self):
        np.testing.assert_allclose(log_ticks(2, 700), [2, 5, 10, 20, 50, 100, 200,
                                                       500, 1000])
        np.testing.assert_allclose(log_ticks(0.3, 20000), [0.1, 1, 10, 100, 1e3,
                                                           1e4, 1e5])

    def test_date_ticks(self):
        d = np.datetime64
        ticks, labels = date_ticks(d("2020-01-01"), d("2025-12-31"))
        self.assertEqual(labels, ["2020", "2021", "2022", "2023", "2024", "2025"])
        ticks, labels = date_ticks(d("2024-01-01"), d("2024-12-31"))
        self.assertEqual(labels, ["Jan 2024", "Apr 2024", "Jul 2024", "Oct 2024"])
        ticks, labels = date_ticks(d("2024-03-01"), d("2024-03-31"))
        self.assertEqual(labels, ["Mar 4", "Mar 11", "Mar 18", "Mar 25"])
        weekday = (ticks.astype(np.int64) + 3) % 7  # 0 is Monday
        self.assertTrue(np.all(weekday == 0))
        ticks, _ = date_ticks(d("2010-01-01"), d("2060-01-01"))
        self.assertLessEqual(len(ticks), 6)

    def test_format_tick(self):
        self.assertEqual(format_tick(12000.0, 2000), "12,000")
        self.assertEqual(format_tick(0.3000000004, 0.1), "0.3")
        self.assertEqual(format_tick(0.05, 0.05), "0.05")


class TestScale(unittest.TestCase):
    def test_linear_is_widened_to_nice_ticks(self):
        s = Scale(3, 97)
        self.assertEqual((s.lo, s.hi), (0, 100))
        np.testing.assert_allclose(s([0, 50, 100]), [0, 0.5, 1])
        self.assertEqual(s.labels[-1], "100")

    def test_fixed_limits_are_kept(self):
        s = Scale(0.045, 0.075, nice=False)
        self.assertEqual((s.lo, s.hi), (0.045, 0.075))
        self.assertTrue(np.all((s.ticks >= 0.045) & (s.ticks <= 0.075)))

    def test_log(self):
        s = Scale(2, 700, "log")
        self.assertEqual((s.lo, s.hi), (2, 1000))
        self.assertAlmostEqual(float(s(np.sqrt(2 * 1000))), 0.5)
        with self.assertRaises(ValueError):
            Scale(0, 10, "log")

    def test_band_and_date(self):
        s = Scale(0, 0, "band", categories=["a", "b", "c", "d"])
        np.testing.assert_allclose(s([0, 3]), [0.125, 0.875])
        self.assertEqual(s.labels, ["a", "b", "c", "d"])
        lo = float(np.datetime64("2024-01-01").astype(np.int64))
        s = Scale(lo, lo + 365, "date")
        self.assertEqual(s.labels[0], "Jan 2024")


class TestFigure(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.x = rng.uniform(0, 10, 50)
        self.y = 2 * self.x + rng.normal(0, 1, 50)

    def test_well_formed_and_self_contained(self):
        fig = Figure(500, 300, "Fish & chips <test>", "x", "y")
        fig.scatter(self.x, self.y, label="points").hline(5).legend("Key")
        root = parse(fig)
        self.assertEqual(root.tag, SVG + "svg")
        self.assertEqual(root.get("viewBox"), "0 0 500 300")
        self.assertEqual(root.get("font-family"), "sans-serif")
        self.assertEqual(root.find(SVG + "title").text, "Fish & chips <test>")
        background = root.find(SVG + "rect")
        self.assertEqual((background.get("width"), background.get("fill")),
                         ("500", "#FFFFFF"))
        text = fig.to_svg()
        for banned in ("<script", "@import", "href=", "<style"):
            self.assertNotIn(banned, text)

    def test_marks_are_counted(self):
        fig = Figure()
        y = self.y.copy()
        y[[3, 30]] = np.nan
        fig.scatter(self.x, y, color="#000000")
        circles = [c for c in find(parse(fig), "circle") if c.get("fill") == "#000000"]
        self.assertEqual(len(circles), 48)  # missing points are skipped

    def test_line_breaks_at_missing(self):
        fig = Figure()
        fig.line(np.arange(10), [1, 2, np.nan, 4, 5, 6, np.nan, np.nan, 9, 10])
        path = find(parse(fig), "path")[0].get("d")
        self.assertEqual(path.count("M"), 3)
        self.assertEqual(path.count("L"), 4)

    def test_text_stays_inside_the_canvas(self):
        fig = Figure(640, 400, "Monthly charge", "Dollars", "Customers")
        fig.hist(self.y * 1000, bins=12)
        for t in find(parse(fig), "text"):
            if t.get("transform"):
                continue
            x, size = float(t.get("x")), float(t.get("font-size"))
            width = 0.6 * size * len(t.text)
            left = {"start": x, "middle": x - width / 2, "end": x - width}
            left = left[t.get("text-anchor")]
            self.assertGreaterEqual(left, 0, t.text)
            self.assertLessEqual(left + width, 640, t.text)
            self.assertTrue(0 < float(t.get("y")) <= 400)

    def test_hist_bars_and_zero_baseline(self):
        fig = Figure()
        fig.hist(np.r_[self.x, np.nan], bins=5, color="#123456")
        bars = [r for r in find(parse(fig), "rect") if r.get("fill") == "#123456"]
        self.assertEqual(len(bars), 5)
        xs, ys = fig._scales()[0]
        self.assertEqual(ys.lo, 0)
        heights = [float(b.get("height")) for b in bars]
        counts, _ = np.histogram(self.x, bins=5)
        np.testing.assert_allclose(np.array(heights) / max(heights),
                                   counts / counts.max(), atol=0.01)

    def test_grouped_bars_and_categories(self):
        fig = Figure()
        fig.bar(["b", "a", "c"], [1, 2, 3], color="#111111")
        fig.bar(["a", "b", "c"], [3, 2, 1], color="#222222")
        xs, ys = fig._scales()[0]
        self.assertEqual(xs.kind, "band")
        self.assertEqual(xs.categories, ["b", "a", "c"])  # order first seen
        root = parse(fig)
        first = [r for r in find(root, "rect") if r.get("fill") == "#111111"]
        second = [r for r in find(root, "rect") if r.get("fill") == "#222222"]
        self.assertEqual(len(first), 3)
        self.assertLess(float(first[0].get("x")), float(second[1].get("x")))

    def test_dates_on_x(self):
        days = np.arange("2023-01-01", "2023-12-31", dtype="datetime64[D]")
        fig = Figure()
        fig.line(days, np.arange(days.size, dtype=float))
        fig.vline(np.datetime64("2023-09-11"))
        xs, _ = fig._scales()[0]
        self.assertEqual(xs.kind, "date")
        self.assertIn("Jul 2023", xs.labels)
        parse(fig)

    def test_log_axis_and_limits(self):
        fig = Figure(yscale="log")
        fig.scatter(self.x + 1, np.exp(self.x))
        _, ys = fig._scales()[0]
        self.assertEqual(ys.kind, "log")
        self.assertGreaterEqual(np.exp(self.x).min(), ys.lo)
        fig = Figure(ylim=(0.045, 0.075))
        fig.bar(["east", "west"], [0.05, 0.07])
        _, ys = fig._scales()[0]
        self.assertEqual((ys.lo, ys.hi), (0.045, 0.075))
        self.assertEqual(len(find(parse(fig), "clipPath")), 1)

    def test_band_errorbar_text(self):
        fig = Figure()
        fig.line([1, 2, 3], [1, 2, 3], color="#0072B2").band([1, 2, 3], [0, 1, 2],
                                                            [2, 3, 4])
        fig.errorbar([1, 2], [1, 2], [0.5, 1.5], [1.5, 2.5])
        fig.text(2, 3.5, "label")
        root = parse(fig)
        polygon = find(root, "polygon")[0]
        self.assertEqual(polygon.get("fill"), "#0072B2")  # the line's color
        self.assertEqual(len(polygon.get("points").split()), 6)
        self.assertIn("label", [t.text for t in find(root, "text")])
        with self.assertRaises(ValueError):
            Figure().line([1, 2, 3], [1, 2])

    def test_palette_and_legend(self):
        self.assertEqual(len(PALETTE), 8)
        self.assertEqual(len(set(PALETTE)), 8)
        self.assertTrue(all(c.startswith("#") and len(c) == 7 for c in PALETTE))
        fig = Figure()
        for k in range(3):
            fig.line([0, 1], [k, k + 1], label=f"series {k}")
        fig.line([0, 1], [5, 5], label="series 0")  # a repeated label
        fig.legend()
        texts = [t.text for t in find(parse(fig), "text")]
        self.assertEqual(sum(t.startswith("series") for t in texts), 3)
        colors = [lay["color"] for lay in fig.panels[0].layers]
        self.assertEqual(colors[:3], PALETTE[:3])
        no_legend = [t.text for t in find(parse(Figure().line([0, 1], [0, 1],
                                                                label="x")), "text")]
        self.assertNotIn("x", no_legend)

    def test_forwarding_and_set(self):
        fig = Figure()
        self.assertIs(fig.scatter([1], [1]), fig)  # forwarded calls chain
        self.assertIs(fig.panels[0].scatter([2], [2]), fig.panels[0])
        fig.set(title="t", ylim=(0, 1))
        self.assertEqual(fig.panels[0].ylim, (0, 1))
        with self.assertRaises(ValueError):
            fig.set(colour="red")
        grid = Figure(nrows=1, ncols=2)
        with self.assertRaises(AttributeError):
            grid.scatter([1], [1])

    def test_facet_shares_scales(self):
        groups = {"small": np.arange(5.0), "large": np.arange(50.0),
                  "middle": np.arange(20.0), "four": np.arange(4.0)}
        fig = facet(groups, lambda p, v: p.line(np.arange(v.size), v), ncols=3)
        self.assertEqual(len(fig.panels), 4)
        self.assertEqual([p.title for p in fig.panels],
                         ["small", "large", "middle", "four"])
        scales = fig._scales()
        self.assertEqual(len({(ys.lo, ys.hi) for _, ys in scales}), 1)
        self.assertEqual(len({(xs.lo, xs.hi) for xs, _ in scales}), 1)
        root = parse(fig)
        self.assertEqual(len(find(root, "clipPath")), 4)
        ids = [c.get("id") for c in find(root, "clipPath")]
        self.assertEqual(len(set(ids)), 4)
        free = facet(groups, lambda p, v: p.line(np.arange(v.size), v), sharey=False)
        self.assertEqual(len({(ys.lo, ys.hi) for _, ys in free._scales()}), 4)

    def test_save(self):
        fig = Figure(title="saved")
        fig.scatter([1, 2], [3, 4])
        with tempfile.TemporaryDirectory() as folder:
            path = fig.save(os.path.join(folder, "sub", "chart.svg"))
            root = ET.parse(path).getroot()
            self.assertEqual(root.tag, SVG + "svg")


class TestRedundantEncoding(unittest.TestCase):
    """Series differ in dash or marker shape as well as color (Section 8.6)."""

    def test_lines_cycle_dashes_with_colors(self):
        fig = Figure()
        for k in range(5):
            fig.line([0, 1], [k, k + 1], label=f"line {k}")
        layers = fig.panels[0].layers
        self.assertEqual([lay["dash"] for lay in layers], DASHES + [DASHES[0]])
        self.assertEqual([lay["color"] for lay in layers], PALETTE[:5])
        self.assertIsNone(DASHES[0])  # the first series is solid
        self.assertEqual(len(set(DASHES)), len(DASHES))
        paths = find(parse(fig.legend()), "path")
        self.assertEqual([p.get("stroke-dasharray") for p in paths],
                         DASHES + [DASHES[0]])

    def test_points_cycle_markers(self):
        fig = Figure()
        for k in range(3):
            fig.scatter([1, 2], [k, k + 1], label=f"points {k}")
        fig.errorbar([1, 2], [5, 6], [4, 5], [6, 7], label="estimates")
        shapes = [lay["marker"] for lay in fig.panels[0].layers]
        self.assertEqual(shapes, list(MARKERS)[:4])  # errorbar shares the cycle
        self.assertEqual(shapes[0], "circle")
        root = parse(fig.legend())
        self.assertEqual(len(find(root, "circle")), 2 + 1)  # data and legend key
        # Squares, triangles, and diamonds are polygons of 4, 3, and 4 points.
        sizes = [len(p.get("points").split()) for p in find(root, "polygon")]
        self.assertEqual(sorted(sizes), [3] * 3 + [4] * 6)

    def test_marker_shapes_have_about_equal_area(self):
        for shape, points in MARKERS.items():
            if points is None:
                continue
            x, y = np.array(points).T
            area = abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2
            self.assertAlmostEqual(area / np.pi, 1.0, delta=0.1, msg=shape)

    def test_a_given_color_keeps_the_first_style(self):
        fig = Figure()
        fig.scatter([1, 2], [1, 2])
        fig.line([0, 1], [0, 1], color="#000000", dash="4 3")
        fig.line([0, 1], [1, 0], color="#999999")
        fig.line([0, 1], [0.5, 0.5])  # the first palette line: solid
        fig.errorbar([1], [1], [0], [2], color="#222222")
        fig.scatter([1], [3])  # the second palette point series: a square
        dashes = [lay.get("dash") for lay in fig.panels[0].layers]
        markers = [lay.get("marker") for lay in fig.panels[0].layers]
        self.assertEqual(dashes[1:4], ["4 3", None, None])
        self.assertEqual(markers, ["circle", None, None, None, "circle", "square"])

    def test_explicit_dash_and_marker(self):
        fig = Figure()
        fig.line([0, 1], [0, 1])
        fig.line([0, 1], [1, 0], dash="solid")
        fig.line([0, 1], [1, 1], dash="1 4")
        fig.scatter([1], [1], marker="diamond")
        fig.errorbar([1], [1], [0], [2], color="#000000", marker="triangle")
        layers = fig.panels[0].layers
        self.assertEqual([lay["dash"] for lay in layers[:3]], [None, None, "1 4"])
        self.assertEqual([lay["color"] for lay in layers[:3]], PALETTE[:3])
        self.assertEqual(layers[3]["marker"], "diamond")
        self.assertEqual(layers[4]["marker"], "triangle")
        self.assertEqual(len(find(parse(fig), "polygon")), 2)
        with self.assertRaises(ValueError):
            Figure().scatter([1], [1], marker="star")

    def test_each_facet_panel_starts_the_cycle_again(self):
        groups = {"a": 1.0, "b": 2.0}
        fig = facet(groups, lambda p, v: p.line([0, 1], [0, v]).line([0, 1], [v, 0]))
        for panel in fig.panels:
            self.assertEqual([lay["dash"] for lay in panel.layers], DASHES[:2])


if __name__ == "__main__":
    unittest.main()
