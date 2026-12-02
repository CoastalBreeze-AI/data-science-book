"""SVG charts for tinyds (Chapter 8).

A Figure holds a grid of panels. Each panel collects layers (scatter, line, bar,
hist, band, errorbar, hline, vline, and text), and nothing is drawn until
to_svg() or save() is called. Then each panel works out its scales from its
data, and the figure lays out the panels and writes plain SVG 1.1: no scripts,
no external fonts, and a white background, so the files open in any browser
and in most EPUB readers.
"""
import math
import os
from xml.sax.saxutils import escape

import numpy as np

# The Okabe-Ito palette, ordered so that the colors easiest to
# see on white come
# first. Yellow is nearly invisible as a thin line, so it comes
# last but one.
OKABE_ITO = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
             "vermillion": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
             "yellow": "#F0E442", "black": "#000000"}
PALETTE = list(OKABE_ITO.values())
# Dash patterns and marker shapes that go with the colors, so
# that series can be
# told apart without color: in grayscale print, and by readers
# who confuse two of
# the colors. None is a solid line. A marker's points are
# offsets in units of its
# size, chosen so that every shape has about the area of the
# circle.
DASHES = [None, "7 3", "2 2", "7 3 2 3"]
MARKERS = {"circle": None,
           "square": [(-0.89, -0.89), (0.89, -0.89), (0.89, 0.89), (-0.89, 0.89)],
           "triangle": [(0, -1.5), (1.3, 0.75), (-1.3, 0.75)],
           "diamond": [(0, -1.25), (1.25, 0), (0, 1.25), (-1.25, 0)]}
INK, MUTED, GRID = "#222222", "#666666", "#E5E5E5"
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
# average glyph width as a fraction of the font size, for layout
CHAR = 0.6


def nice_number(x, round_result=True):
    """Returns a nice number (1, 2, or 5 times a power of ten) near x > 0.

    With round_result, it is the nearest nice number; otherwise, the smallest
    nice number at least as large as x. This is Heckbert's algorithm (1990).
    """
    exponent = math.floor(math.log10(x))
    fraction = x / 10.0 ** exponent
    if round_result:
        nice = next((n for cut, n in [(1.5, 1), (3, 2), (7, 5)] if fraction < cut), 10)
    else:
        nice = next((n for n in (1, 2, 5) if fraction <= n), 10)
    return nice * 10.0 ** exponent


def nice_ticks(lo, hi, n=5):
    """Returns about n evenly spaced nice values whose range covers [lo, hi]."""
    if not hi > lo:  # a single value: widen the range around it
        half = abs(lo) / 2 or 0.5
        lo, hi = lo - half, hi + half
    step = nice_number(nice_number(hi - lo, False) / max(n - 1, 1))
    # The small offsets keep rounding error from adding an extra
    # tick.
    first, last = math.floor(lo / step + 1e-9), math.ceil(hi / step - 1e-9)
    decimals = max(0, -math.floor(math.log10(step)))
    return np.round(np.arange(first, last + 1) * step, decimals)


def log_ticks(lo, hi):
    """Returns ticks at 1, 2, and 5 times powers of ten covering [lo, hi], lo > 0.

    Over more than three decades, only the powers of ten are used.
    """
    mults = (1,) if hi / lo > 1000 else (1, 2, 5)
    powers = range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1)
    candidates = [float(f"{m}e{p}") for p in powers for m in mults]
    start = max(t for t in candidates if t <= lo * (1 + 1e-9))
    stop = min(t for t in candidates if t >= hi * (1 - 1e-9))
    return np.array([t for t in candidates if start <= t <= stop])


def date_ticks(lo, hi, n=6):
    """Returns (ticks, labels) for a date axis from lo to hi, with at most n ticks.

    The step is the smallest of a day, a week (Mondays), a month, a quarter,
    half a year, or 1, 2, 5, or 10 years that gives at most n ticks. Ticks fall
    on the first day of a month or year, and labels shorten as the span grows.
    """
    lo, hi = np.datetime64(lo, "D"), np.datetime64(hi, "D")
    days = max(int((hi - lo) / np.timedelta64(1, "D")), 1)
    steps = [("D", 1, 1), ("D", 7, 7), ("M", 1, 30.4), ("M", 3, 91.3), ("M", 6, 183),
             ("Y", 1, 365.2), ("Y", 2, 730.5), ("Y", 5, 1826), ("Y", 10, 3652)]
    unit, step = next(((u, s) for u, s, length in steps if days / length <= n),
                      ("Y", 20))
    every = np.arange(lo.astype(f"datetime64[{unit}]"),
                      hi.astype(f"datetime64[{unit}]") + np.timedelta64(1, unit))
    # day 0 (1970-01-01) was a Thursday
    offset = 4 if step == 7 else 0
    ticks = every[(every.astype(np.int64) - offset) % step == 0].astype("datetime64[D]")
    ticks = ticks[(ticks >= lo) & (ticks <= hi)]
    text = [str(t) for t in ticks]
    if unit == "Y":
        labels = [s[:4] for s in text]
    elif unit == "M":
        labels = [f"{MONTHS[int(s[5:7]) - 1]} {s[:4]}" for s in text]
    else:
        labels = [f"{MONTHS[int(s[5:7]) - 1]} {int(s[8:])}" for s in text]
    return ticks, labels


def format_tick(value, step):
    """Formats a tick value with thousands separators and just enough decimals."""
    decimals = max(0, -math.floor(math.log10(step) + 1e-9)) if step > 0 else 0
    return f"{value:,.{decimals}f}"


class Scale:
    """Maps data values on one axis to positions from 0 (low end) to 1 (high end).

    kind is "linear", "log", "date" (values are days since 1970-01-01), or
    "band" (values are category numbers 0, 1, ..., named by categories). With
    nice=True, a linear or log range is widened to the nearest ticks; n is the
    rough number of ticks wanted. After construction, ticks holds the tick
    values and labels their text.
    """

    def __init__(self, lo, hi, kind="linear", nice=True, categories=(), n=5):
        self.kind, self.categories = kind, list(categories)
        if kind == "band":
            lo, hi = -0.5, len(self.categories) - 0.5
            ticks, labels = np.arange(len(self.categories)), self.categories
        elif kind == "date":
            if not hi > lo:
                lo, hi = lo - 1, hi + 1
            dates, labels = date_ticks(np.datetime64(int(lo), "D"),
                                       np.datetime64(int(hi), "D"), n + 1)
            ticks = dates.astype(np.int64).astype(float)
        elif kind == "log":
            if not lo > 0:
                raise ValueError("a log scale needs positive values")
            ticks = log_ticks(lo, max(hi, lo * 1.01))
            lo, hi = (ticks[0], ticks[-1]) if nice else (lo, hi)
            ticks = ticks[(ticks >= lo * (1 - 1e-9)) & (ticks <= hi * (1 + 1e-9))]
            labels = [f"{t:,.0f}" if t >= 1 else f"{t:g}" for t in ticks]
        elif kind == "linear":
            ticks = nice_ticks(lo, hi, n)
            step = ticks[1] - ticks[0]
            lo, hi = (ticks[0], ticks[-1]) if nice or not hi > lo else (lo, hi)
            ticks = ticks[(ticks >= lo - step * 1e-6) & (ticks <= hi + step * 1e-6)]
            labels = [format_tick(t, step) for t in ticks]
        else:
            raise ValueError(f"unknown scale kind {kind!r}")
        self.lo, self.hi = float(lo), float(hi)
        self.ticks, self.labels = np.asarray(ticks, float), [str(s) for s in labels]

    def __call__(self, values):
        """Returns the positions of values, from 0 to 1 inside the range."""
        v = np.asarray(values, float)
        if self.kind == "log":
            with np.errstate(divide="ignore", invalid="ignore"):
                v, lo, hi = np.log10(v), math.log10(self.lo), math.log10(self.hi)
            return (v - lo) / (hi - lo)
        return (v - self.lo) / (self.hi - self.lo)


def _is_text(values):
    return np.asarray(values).dtype.kind in "UO"


def _is_date(values):
    return np.issubdtype(np.asarray(values).dtype, np.datetime64)


def _numeric(values, categories):
    """Converts x or y values to floats: category numbers, days, or numbers."""
    values = np.atleast_1d(np.asarray(values))
    if _is_text(values):
        where = {c: i for i, c in enumerate(categories)}
        return np.array([where.get(str(v), np.nan) for v in values], float)
    if _is_date(values):
        days = values.astype("datetime64[D]")
        return np.where(np.isnat(days), np.nan, days.astype(np.int64).astype(float))
    return values.astype(float)


class Panel:
    """One set of axes in a figure: its layers, and how its scales are chosen.

    Each drawing method adds a layer and returns the panel, so calls can be
    chained. x values may be numbers, datetime64 dates, or strings (categories,
    kept in the order first seen); y values are numbers, with NaN for missing.
    """

    def __init__(self, title="", xscale="linear", yscale="linear", xlim=None,
                 ylim=None):
        self.title, self.xscale, self.yscale = title, xscale, yscale
        self.xlim, self.ylim = xlim, ylim
        self.layers, self._next_color = [], 0
        self._next_style = {"dash": 0, "marker": 0}

    def set(self, **options):
        """Changes any of title, xscale, yscale, xlim, and ylim; returns the panel."""
        for name, value in options.items():
            if name not in ("title", "xscale", "yscale", "xlim", "ylim"):
                raise ValueError(f"unknown panel option {name!r}")
            setattr(self, name, value)
        return self

    def _color(self, color):
        if color is None:  # take the next palette color
            color = PALETTE[self._next_color % len(PALETTE)]
            self._next_color += 1
        return color

    def _style(self, name, color, choice):
        """Returns the dash (name "dash") or marker ("marker") for a new series.

        A series that takes its color from the palette also takes the next dash
        or marker, so each series differs in two ways. One given a color is
        solid, or a circle. An explicit choice always wins; "solid" is no dash.
        """
        styles = DASHES if name == "dash" else list(MARKERS)
        if choice is None and color is None:
            choice = styles[self._next_style[name] % len(styles)]
            self._next_style[name] += 1
        elif choice is None:
            choice = styles[0]
        if name == "marker" and choice not in MARKERS:
            raise ValueError(f"unknown marker {choice!r}; use one of {list(MARKERS)}")
        return None if choice == "solid" else choice

    def _add(self, kind, x, ys, color, label, **style):
        x = np.atleast_1d(np.asarray(x))
        ys = [np.atleast_1d(np.asarray(y, float)) for y in ys]
        if any(len(y) != len(x) for y in ys):
            raise ValueError(f"{kind}: x and y have different lengths")
        self.layers.append(dict(kind=kind, x=x, ys=ys, color=color, label=label,
                                **style))
        return self

    def scatter(self, x, y, color=None, size=3.0, alpha=0.7, label=None,
                marker=None):
        """Draws a marker of radius size at each (x, y). A lower alpha (opacity)
        shows where points pile up. marker is "circle", "square", "triangle",
        or "diamond"; by default, the next one on this panel."""
        marker = self._style("marker", color, marker)
        return self._add("scatter", x, [y], self._color(color), label, size=size,
                         alpha=alpha, marker=marker)

    def line(self, x, y, color=None, width=2.0, dash=None, label=None):
        """Joins the points in the order given. A missing value breaks the line.
        dash is an SVG dash pattern, such as "4 3", or "solid"; by default, the
        next one on this panel."""
        dash = self._style("dash", color, dash)
        return self._add("line", x, [y], self._color(color), label, width=width,
                         dash=dash)

    def bar(self, x, height, color=None, label=None):
        """Draws a bar from zero for each category in x. Bars from several calls
        on one panel stand side by side within each category."""
        return self._add("bar", x, [height], self._color(color), label)

    def hist(self, values, bins=20, color=None, label=None, density=False):
        """Draws a histogram of the values that aren't missing. bins is a number
        of equal-width bins or an array of edges. With density=True, the bar
        areas sum to 1, so groups of different sizes can be compared."""
        values = np.asarray(values, float)
        counts, edges = np.histogram(values[~np.isnan(values)], bins=bins,
                                     density=density)
        return self._add("hist", edges[:-1], [counts], self._color(color), label,
                         edges=edges)

    def band(self, x, lo, hi, color=None, alpha=0.2, label=None):
        """Shades the area between lo and hi, such as an interval around a line.
        The default color is that of the layer added just before."""
        if color is None:
            color = self.layers[-1]["color"] if self.layers else PALETTE[0]
        return self._add("band", x, [lo, hi], color, label, alpha=alpha)

    def errorbar(self, x, y, lo, hi, color=None, label=None, marker=None):
        """Draws a marker at each estimate y with a line from lo to hi. marker is
        as for scatter."""
        marker = self._style("marker", color, marker)
        return self._add("errorbar", x, [y, lo, hi], self._color(color), label,
                         marker=marker)

    def hline(self, y, color=MUTED, dash="4 3", label=None):
        """Draws a horizontal reference line at y across the panel."""
        return self._add("hline", [np.nan], [[y]], color, label, dash=dash)

    def vline(self, x, color=MUTED, dash="4 3", label=None):
        """Draws a vertical reference line at x, which may be a date."""
        return self._add("vline", [x], [[np.nan]], color, label, dash=dash)

    def text(self, x, y, s, color=INK, size=11, anchor="start"):
        """Writes s at (x, y), to label a line or point directly. anchor is
        "start", "middle", or "end"."""
        return self._add("text", [x], [[y]], color, None, s=str(s), size=size,
                         anchor=anchor)


def _categories(panel):
    """Returns the text x values of all layers, in the order first seen."""
    seen = {}
    for layer in panel.layers:
        if _is_text(layer["x"]):
            seen.update((str(v), None) for v in layer["x"])
    return list(seen)


def _extent(panel, axis, categories):
    """Returns (kind, (lo, hi)) for the finite data on axis "x" or "y"."""
    if axis == "x":
        dated = any(_is_date(layer["x"]) for layer in panel.layers)
        kind = "band" if categories else "date" if dated else panel.xscale
        arrays = [_numeric(layer.get("edges", layer["x"]), categories)
                  for layer in panel.layers]
    else:
        kind, arrays = panel.yscale, [y for lay in panel.layers for y in lay["ys"]]
        if kind == "linear" and any(lay["kind"] in ("bar", "hist")
                                    for lay in panel.layers):
            arrays.append(np.zeros(1))  # bars start at zero
    v = np.concatenate(arrays) if arrays else np.zeros(0)
    v = v[np.isfinite(v) & ((v > 0) if kind == "log" else True)]
    if v.size == 0:
        return kind, (1.0, 10.0) if kind == "log" else (0.0, 1.0)
    return kind, (float(v.min()), float(v.max()))


def _draw(panel, xs, ys, box, show_x, show_y, clip):
    """Returns a panel's SVG elements, drawn in box = (left, top, width, height)."""
    x0, y0, w, h = box
    out = [f'<defs><clipPath id="{clip}"><rect x="{x0:.1f}" y="{y0:.1f}" '
           f'width="{w:.1f}" height="{h:.1f}"/></clipPath></defs>']
    # gridlines first, under the data
    for t, s in zip(ys.ticks, ys.labels):
        y = y0 + h - ys(t) * h
        out.append(_line(x0, y, x0 + w, y, GRID))
        if show_y:
            out.append(_text(x0 - 6, y + 4, s, anchor="end"))
    for t, s in zip(xs.ticks, xs.labels):
        x = x0 + xs(t) * w
        if xs.kind != "band":
            out.append(_line(x, y0, x, y0 + h, GRID))
        if show_x:
            out.append(_text(x, y0 + h + 15, s, anchor="middle"))
    out.append(_line(x0, y0 + h, x0 + w, y0 + h, "#999999"))
    out.append(f'<g clip-path="url(#{clip})">')
    n_bars, slot, labels = sum(lay["kind"] == "bar" for lay in panel.layers), 0, []
    base = y0 + h - ys(0.0 if ys.kind == "linear" else ys.lo) * h
    for lay in panel.layers:
        kind, color = lay["kind"], lay["color"]
        x = x0 + xs(_numeric(lay["x"], xs.categories)) * w
        y = [y0 + h - ys(v) * h for v in lay["ys"]]
        if kind == "scatter":
            out += [_marker(lay["marker"], a, b, lay["size"], color, lay["alpha"])
                    for a, b in zip(x, y[0]) if np.isfinite(a + b)]
        elif kind == "line":
            dash = f' stroke-dasharray="{lay["dash"]}"' if lay["dash"] else ""
            out.append(f'<path d="{_path(x, y[0])}" fill="none" stroke="{color}" '
                       f'stroke-width="{lay["width"]}" stroke-linejoin="round"'
                       f'{dash}/>')
        elif kind == "bar":
            inner = 0.8 * w / max(len(xs.categories), 1)
            left = x - inner / 2 + slot * inner / n_bars
            out += [_rect(a, min(base, b), inner / n_bars, abs(base - b), color)
                    for a, b in zip(left, y[0]) if np.isfinite(a + b)]
            slot += 1
        elif kind == "hist":
            right = x0 + xs(lay["edges"][1:]) * w
            out += [_rect(a, b, c - a, base - b, color, stroke="#FFFFFF")
                    for a, b, c in zip(x, y[0], right)]
        elif kind == "band":
            ok = np.isfinite(x + y[0] + y[1])
            pts = list(zip(x[ok], y[0][ok])) + list(zip(x[ok], y[1][ok]))[::-1]
            out.append('<polygon points="' + " ".join(f"{a:.1f},{b:.1f}"
                       for a, b in pts) + f'" fill="{color}" '
                       f'fill-opacity="{lay["alpha"]}"/>')
        elif kind == "errorbar":
            for a, b, lo, hi in zip(x, *y):
                if np.isfinite(a + lo + hi):
                    out += [_line(a, lo, a, hi, color, 1.5),
                            _line(a - 4, lo, a + 4, lo, color, 1.5),
                            _line(a - 4, hi, a + 4, hi, color, 1.5)]
                if np.isfinite(a + b):
                    out.append(_marker(lay["marker"], a, b, 3.5, color))
        elif kind == "hline":
            out.append(_line(x0, y[0][0], x0 + w, y[0][0], color, 1.2, lay["dash"]))
        elif kind == "vline":
            out.append(_line(x[0], y0, x[0], y0 + h, color, 1.2, lay["dash"]))
        # drawn after the clipped group, so never cut off
        elif kind == "text":
            labels.append(_text(x[0], y[0][0], lay["s"], lay["size"], color,
                                lay["anchor"]))
    out.append("</g>")
    if panel.title:
        out.append(_text(x0, y0 - 7, panel.title, 12, INK, weight="bold"))
    return out + labels


def _line(x1, y1, x2, y2, color, width=1.0, dash=None):
    dash = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{color}" stroke-width="{width}"{dash}/>')


def _rect(x, y, w, h, color, stroke=None, opacity=None):
    extra = f' stroke="{stroke}" stroke-width="0.5"' if stroke else ""
    extra += f' fill-opacity="{opacity}"' if opacity is not None else ""
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" '
            f'height="{max(h, 0):.1f}" fill="{color}"{extra}/>')


def _marker(shape, x, y, size, color, opacity=None):
    """Returns a marker centered on (x, y): a circle of radius size, or a polygon."""
    fill = f'fill="{color}"'
    fill += f' fill-opacity="{opacity}"' if opacity is not None else ""
    if MARKERS[shape] is None:
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{size}" {fill}/>'
    points = " ".join(f"{x + size * dx:.1f},{y + size * dy:.1f}"
                      for dx, dy in MARKERS[shape])
    return f'<polygon points="{points}" {fill}/>'


def _text(x, y, s, size=11, color=INK, anchor="start", weight=None, rotate=False):
    bold = f' font-weight="{weight}"' if weight else ""
    turn = f' transform="rotate(-90 {x:.1f} {y:.1f})"' if rotate else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size:g}" fill="{color}" '
            f'text-anchor="{anchor}"{bold}{turn}>{escape(str(s))}</text>')


def _path(x, y):
    """Returns SVG path data through the points, broken where a value is missing."""
    parts, pen_down = [], False
    for a, b in zip(x, y):
        if not np.isfinite(a + b):
            pen_down = False
            continue
        parts.append(f"{'L' if pen_down else 'M'}{a:.1f},{b:.1f}")
        pen_down = True
    return " ".join(parts) or "M0,0"


def _swatch(layer, x, y):
    """Returns a legend key for a layer: a marker, a short line, or a square. The
    line is long enough to show one repeat of the longest dash pattern."""
    kind, color = layer["kind"], layer["color"]
    if kind in ("scatter", "errorbar"):
        return _marker(layer["marker"], x + 11, y, 4, color)
    if kind in ("line", "hline", "vline"):
        return _line(x, y, x + 22, y, color, layer.get("width", 1.5), layer.get("dash"))
    return _rect(x + 5, y - 6, 12, 12, color, opacity=layer.get("alpha"))


def _scale(extent, lim, categories, n=5):
    """Builds a Scale from (kind, (lo, hi)), using the limits lim if given."""
    kind, (lo, hi) = extent
    if kind == "band":
        return Scale(0, 0, "band", categories=categories)
    if lim is not None:
        lo, hi = _numeric(list(lim), ())
        return Scale(lo, hi, kind, nice=False, n=n)
    return Scale(lo, hi, kind, n=n)


class Figure:
    """A chart: a title, axis labels, an optional legend, and a grid of panels.

    Figure(width, height, title) has one panel, and plotting calls such as
    fig.line(...) go to it. With nrows and ncols, fig.panels holds the panels
    in reading order. sharex and sharey give all panels the same scale on
    that axis and label it only on the outer panels. Other keywords (xscale,
    yscale, xlim, ylim) are passed to every panel.
    """

    def __init__(self, width=640, height=400, title="", xlabel="", ylabel="",
                 nrows=1, ncols=1, sharex=False, sharey=False, **panel_options):
        self.width, self.height, self.title = width, height, title
        self.xlabel, self.ylabel, self.ncols = xlabel, ylabel, ncols
        self.sharex, self.sharey = sharex, sharey
        self.panels = [Panel(**panel_options) for _ in range(nrows * ncols)]
        self.legend_title = None  # None means no legend

    def __getattr__(self, name):
        # Python calls this only when normal lookup fails. It
        # forwards
        # fig.scatter(...) and the like to the panel of a
        # one-panel figure, and
        # returns the figure instead of the panel, so calls can
        # be chained.
        panels = self.__dict__.get("panels", [])
        if len(panels) == 1 and not name.startswith("_"):
            method = getattr(panels[0], name)

            def forward(*args, **kwargs):
                result = method(*args, **kwargs)
                return self if result is panels[0] else result
            return forward
        raise AttributeError(f"Figure has no attribute {name!r}; use fig.panels[i]")

    def __repr__(self):
        layers = sum(len(p.layers) for p in self.panels)
        return (f"Figure({self.width}x{self.height}, {len(self.panels)} panel(s), "
                f"{layers} layer(s))")

    def legend(self, title=""):
        """Adds a legend of the labeled layers at the right, with an optional title."""
        self.legend_title = title
        return self

    def _scales(self):
        """Returns an (x scale, y scale) pair for each panel."""
        every = [c for p in self.panels for c in _categories(p)]
        shared = list(dict.fromkeys(every))
        cats = [shared if self.sharex else _categories(p) for p in self.panels]
        ext = [[_extent(p, "x", c), _extent(p, "y", c)]
               for p, c in zip(self.panels, cats)]
        for axis, together in ((0, self.sharex), (1, self.sharey)):
            used = [e[axis] for e, p in zip(ext, self.panels) if p.layers]
            if together and used:
                lo = min(e[1][0] for e in used)
                hi = max(e[1][1] for e in used)
                for e in ext:
                    e[axis] = (used[0][0], (lo, hi))
        # x ticks fit width
        n = max(3, min(5, int(self.width / self.ncols / 110)))
        return [(_scale(ex, p.xlim, c, n), _scale(ey, p.ylim, ()))
                for p, c, (ex, ey) in zip(self.panels, cats, ext)]

    def to_svg(self):
        """Returns the figure as an SVG 1.1 document (a string)."""
        W, H, scales = self.width, self.height, self._scales()
        n, ncols = len(self.panels), self.ncols
        nrows = math.ceil(n / ncols)
        widest = max([len(s) for _, ys in scales for s in ys.labels] + [1])
        tick_w = 8 + 11 * CHAR * widest
        # the first layer with each label, if there is a legend
        items = {}
        for lay in (lay for p in self.panels for lay in p.layers):
            if self.legend_title is not None and lay["label"] is not None:
                items.setdefault(str(lay["label"]), lay)
        names = list(items) + [self.legend_title or ""]
        legend_w = 38 + 11 * CHAR * max(map(len, names)) if items else 0
        last = max([len(xs.labels[-1]) for xs, _ in scales if xs.labels] + [1])
        top = 12 + (28 if self.title else 0)
        left = 12 + (20 if self.ylabel else 0) + (tick_w if self.sharey else 0)
        bottom = 10 + (20 if self.xlabel else 0) + (18 if self.sharex else 0)
        # room for half a label
        right = legend_w + max(18, 8 + 11 * CHAR * last / 2)
        gap, vgap = (20 if ncols > 1 else 0), (8 if nrows > 1 else 0)
        pad_left = 0 if self.sharey else tick_w
        pad_top = 20 if any(p.title for p in self.panels) else 6
        pad_bottom = 0 if self.sharex else 20
        cell_w = (W - left - right + gap) / ncols
        cell_h = (H - top - bottom + vgap) / nrows
        tag = "c" + "".join(ch for ch in self.title if ch.isalnum())[:12]
        out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
               f'viewBox="0 0 {W} {H}" font-family="sans-serif">',
               f"<title>{escape(self.title or 'Chart')}</title>",
               f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>']
        for i, (panel, (xs, ys)) in enumerate(zip(self.panels, scales)):
            row, col = divmod(i, ncols)
            box = (left + col * cell_w + pad_left, top + row * cell_h + pad_top,
                   cell_w - pad_left - gap, cell_h - pad_top - pad_bottom - vgap)
            # nothing below it
            show_x = not self.sharex or i + ncols >= n
            out += _draw(panel, xs, ys, box, show_x, not self.sharey or col == 0,
                         f"{tag}{i}")
        # shrink a long title rather than let it run off the
        # edge
        if self.title:
            size = min(16.0, (W - 24) / (CHAR * len(self.title)))
            out.append(_text(12, 30, self.title, round(size, 1), weight="bold"))
        if self.xlabel:
            out.append(_text((left + pad_left + W - right) / 2, H - 12, self.xlabel,
                             13, anchor="middle"))
        if self.ylabel:
            middle = top + (H - top - bottom) / 2
            out.append(_text(26, middle, self.ylabel, 13, anchor="middle",
                             rotate=True))
        x, y = W - legend_w - 6, top + pad_top + 4
        if items and self.legend_title:
            out.append(_text(x, y + 4, self.legend_title, 11, weight="bold"))
            y += 18
        for name, lay in items.items():
            out += [_swatch(lay, x, y), _text(x + 28, y + 4, name, 11)]
            y += 18
        return "\n".join(out + ["</svg>"]) + "\n"

    def save(self, path):
        """Writes the SVG to path, creating its folder if needed; returns path."""
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        # newline="\n" writes the same bytes on every operating
        # system, so a
        # figure's checksum doesn't depend on where it was made
        # (Chapter 16).
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(self.to_svg())
        return path


def facet(groups, draw, ncols=3, width=None, height=None, title="", xlabel="",
          ylabel="", sharex=True, sharey=True, **panel_options):
    """Draws small multiples: one panel per group, each drawn by draw(panel, value).

    groups maps each panel's title to whatever draw needs, often a Table. The
    panels share their scales unless sharex or sharey is False, so they can be
    compared at a glance. The default size is about 200 by 160 pixels a panel.
    Returns the Figure.
    """
    names = list(groups)
    ncols = min(ncols, len(names))
    nrows = math.ceil(len(names) / ncols)
    fig = Figure(width or 90 + 200 * ncols, height or 80 + 160 * nrows, title,
                 xlabel, ylabel, nrows, ncols, sharex, sharey, **panel_options)
    fig.panels = fig.panels[:len(names)]
    for panel, name in zip(fig.panels, names):
        panel.title = str(name)
        draw(panel, groups[name])
    return fig
