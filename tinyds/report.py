"""Reproducible reports: manifests, deterministic files, and Markdown (Chapter 16).

Writes files whose bytes don't depend on the operating system, records what
produced them in a manifest, and checks a manifest against the files on disk.
"""
import json
import os
import platform
import sys

import numpy as np

from tinyds.io import sha256_file


def write_text(text, path):
    """Writes text as UTF-8 with "\\n" line endings on every system; returns path."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return path


def _plain(value):
    """Converts NumPy scalars and arrays, which json can't write, to Python."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"can't write {type(value).__name__} as JSON")


def to_json(value):
    """Canonical JSON text: sorted keys, two-space indents, a final newline."""
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                      default=_plain) + "\n"


def write_json(value, path):
    """Writes a JSON-ready value as canonical JSON (see to_json); returns path."""
    return write_text(to_json(value), path)


def environment():
    """The versions that can change a numerical result: Python, NumPy, the OS."""
    return {"python": platform.python_version(), "numpy": np.__version__,
            "implementation": sys.implementation.name,
            "platform": f"{platform.system()} {platform.machine()}"}


def manifest(paths, root, seed, parameters=None, created=None):
    """Describes output files under root and what produced them.

    Each file is recorded by its path relative to root, its size, and its
    SHA-256 hash. created, a time stamp, is optional, because it would make
    two runs' manifests differ.
    """
    files = []
    for path in paths:
        rel = os.path.relpath(path, root).replace(os.sep, "/")
        files.append({"path": rel, "bytes": os.path.getsize(path),
                      "sha256": sha256_file(path)})
    record = {"seed": seed, "parameters": parameters or {},
              "environment": environment(),
              "files": sorted(files, key=lambda f: f["path"])}
    if created is not None:
        record["created"] = created
    return record


def check_manifest(record, root):
    """Lists missing and changed files under root, and environment changes."""
    problems = []
    for entry in record["files"]:
        path = os.path.join(root, *entry["path"].split("/"))
        if not os.path.exists(path):
            problems.append(f"missing: {entry['path']}")
        elif sha256_file(path) != entry["sha256"]:
            problems.append(f"changed: {entry['path']}")
    now = environment()
    for key, then in record.get("environment", {}).items():
        if now.get(key) != then:
            problems.append(f"environment: {key} was {then}, now {now.get(key)}")
    return problems


def _cell(value, digits):
    """One table cell: numbers with separators, missing values as a dash."""
    if isinstance(value, float):
        return "-" if np.isnan(value) else f"{value:,.{digits}f}"
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}"
    return "-" if value is None or value == "" else str(value)


def markdown_table(table, digits=3):
    """A Table as a Markdown pipe table, with numbers right-aligned."""
    names = table.columns
    rows = [[_cell(v, digits) for v in row.values()] for row in table.rows()]
    numeric = [table[n].dtype.kind in "fiu" for n in names]
    rule = ["---:" if num else "---" for num in numeric]
    lines = ["| " + " | ".join(names) + " |", "|" + "|".join(rule) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def render_report(title, summary, sections, record=None):
    """Assembles a Markdown report and returns its text.

    summary is a list of sentences, answer first. sections is a list of
    (heading, blocks), each block a paragraph, table, or figure. record, a
    manifest, adds a closing section saying exactly what produced the report.
    """
    parts = [f"# {title}", "## Summary", "\n".join(f"- {s}" for s in summary)]
    for heading, blocks in sections:
        parts.append(f"## {heading}")
        parts.extend(blocks)
    if record is not None:
        env = record["environment"]
        lines = [f"- Seed: {record['seed']}",
                 f"- Python {env['python']}, NumPy {env['numpy']}, {env['platform']}"]
        lines += [f"- Parameter `{k}`: {v}" for k, v in
                  sorted(record["parameters"].items())]
        lines += [f"- `{f['path']}`: {f['bytes']:,} bytes, SHA-256 "
                  f"`{f['sha256'][:16]}`" for f in record["files"]]
        parts += ["## How this report was made", "\n".join(lines)]
    return "\n\n".join(parts) + "\n"


def figure_markdown(path, alt, caption):
    """A Markdown image with alt text, followed by an italic caption."""
    return f"![{alt}]({path})\n\n*{caption}*"
