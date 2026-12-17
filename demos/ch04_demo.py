"""Chapter 4 demonstrations: Listings 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8,
4.9, 4.10, 4.25, 4.26.

Generated from the chapter, so it matches the printed code.
Printed numbers match the book's, except timings.
It writes data files to raw/ in the current folder, so run it from a new,
empty folder next to demos/ and tinyds/:
    python -X utf8 ../demos/ch04_demo.py
"""
import os
import sys

# Make tinyds, in the folder above demos/, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 4.1 ----
import os

from tinyds.data import make_company, write_raw_exports

company = make_company(seed=0)
raw = write_raw_exports("raw", seed=0, company=company)
for kind, path in raw["files"].items():
    print(f"{kind:<10} {os.path.basename(path):<28} {os.path.getsize(path):>8,} bytes")

with open(raw["files"]["customers"], "rb") as f:
    lines = f.read().split(b"\r\n")
for line in [lines[0], lines[4], lines[6]]:
    print(line)


# ---- Listing 4.2 ----
import csv

with open(raw["files"]["customers"], encoding="utf-8", newline="") as f:
    text = f.read()
header = text.splitlines()[0].split(",")

naive = [line.split(",") for line in text.splitlines()[1:]]
wrong = [row for row in naive if len(row) != len(header)]
print(f"str.split: {len(naive)} rows, {len(wrong)} with the wrong number of fields")
print("  for example:", wrong[0][:3])

with open(raw["files"]["customers"], encoding="utf-8", newline="") as f:
    rows = list(csv.reader(f))
counts = sorted({len(r) for r in rows})
print(f"csv.reader: {len(rows) - 1} rows, field counts {counts}")
print("  the same row:", next(r for r in rows if r[0] == wrong[0][0])[:2])


# ---- Listing 4.3 ----
from collections import Counter


def looks_numeric(text):
    """The test a naive reader applies: does float() accept it?"""
    try:
        float(text)
        return True
    except ValueError:
        return False


tokens = {"", "N/A", "unknown", "-"}
print(f"{'column':<15}{'numeric':>8}  missing-looking values")
for j, name in enumerate(header):
    values = [row[j] for row in rows[1:]]
    numeric = sum(looks_numeric(v) for v in values) / len(values)
    found = Counter(v for v in values if v.strip() in tokens)
    print(f"{name:<15}{numeric:>8.1%}  {dict(sorted(found.items()))}")

zips = [row[header.index("zip")] for row in rows[1:]]
print("zip read as a number:", zips[1], "->", float(zips[1]))
print("zip lengths:", dict(sorted(Counter(len(z) for z in zips).items())))


# ---- Listing 4.4 ----
import json

with open(raw["files"]["tickets"], encoding="utf-8") as f:
    tickets = [json.loads(line) for line in f]
print(f"{len(tickets)} tickets; the second one:")
print(json.dumps(tickets[1], indent=2))

shapes = Counter((tuple(t), tuple(t["customer"]), t["resolution"] is None)
                 for t in tickets)
for (keys, customer_keys, no_resolution), n in shapes.most_common():
    print(f"{n:5d}  tags={'tags' in keys!s:<5}  "
          f"region={'region' in customer_keys!s:<5}  resolution=null:{no_resolution}")


# ---- Listing 4.5 ----
tags = [{"ticket": t["id"], "tag": tag} for t in tickets for tag in t.get("tags", [])]
print(f"{len(tickets)} tickets -> {len(tags)} (ticket, tag) rows")
print("tags per ticket:", Counter(len(t.get("tags", [])) for t in tickets))
print(tags[:3])


# ---- Listing 4.6 ----
name = "José"
for encoding in ["utf-8", "latin-1", "utf-16"]:
    data = name.encode(encoding)
    print(f"{encoding:<8} {len(data):2d} bytes  {data.hex(' ')}")
print("ASCII:", name.encode("ascii", errors="replace"))

utf8 = name.encode("utf-8")
print("UTF-8 bytes read as cp1252:", utf8.decode("cp1252"))
twice = utf8.decode("cp1252").encode("utf-8").decode("cp1252")
print("...and garbled again:      ", twice)

with open(raw["files"]["partner"], "rb") as f:
    partner_bytes = f.read()
try:
    partner_bytes.decode("utf-8")
except UnicodeDecodeError as error:
    print("UTF-8 decode fails:", error.reason, "at byte", error.start,
          partner_bytes[error.start - 9:error.start + 6])
print("replace: ", partner_bytes.decode("utf-8", errors="replace").splitlines()[1])
print("latin-1: ", partner_bytes.decode("latin-1").splitlines()[1])


# ---- Listing 4.7 ----
import json
import urllib.error
import urllib.request

from tinyds.data import serve_company_api

server, base_url = serve_company_api(company, retry_after=1)
try:
    with urllib.request.urlopen(f"{base_url}/customers?page=1&per_page=2") as response:
        print(response.status, response.headers["Content-Type"])
        body = json.loads(response.read())
    print({k: v for k, v in body.items() if k != "data"})
    print(body["data"][0])

    statuses = []
    for page in range(2, 16):
        try:
            with urllib.request.urlopen(f"{base_url}/customers?page={page}") as r:
                statuses.append(r.status)
        except urllib.error.HTTPError as error:
            statuses.append(error.code)
            if error.code == 429:
                retry_after = error.headers["Retry-After"]
    print("statuses:", statuses, "| Retry-After:", retry_after)
finally:
    server.shutdown()      # stop the request loop
    server.server_close()  # release the port


# ---- Listing 4.8 ----
import numpy as np

rng = np.random.default_rng(0)
clients, base, attempts = 1000, 0.1, 5
plain = np.zeros((clients, attempts))
jittered = np.zeros((clients, attempts))
for a in range(attempts):
    cap = base * 2 ** a
    # everyone waits the same
    plain[:, a] = cap
    # "full jitter"
    jittered[:, a] = rng.uniform(0, cap, clients)
# Retries happen at the cumulative waits; count the busiest 10
# ms window.
for name, waits in [("exponential", plain), ("full jitter", jittered)]:
    times = np.cumsum(waits, axis=1).ravel()
    busiest = np.bincount((times / 0.01).astype(int)).max()
    print(f"{name:<12} busiest 10 ms: {busiest:4d} retries   "
          f"mean total wait {waits.sum(axis=1).mean():.2f} s")


# ---- Listing 4.9 ----
from urllib.robotparser import RobotFileParser

robots = RobotFileParser()
robots.parse("""User-agent: *
Disallow: /account/
Crawl-delay: 5

User-agent: BadBot
Disallow: /""".splitlines())
for agent, path in [("course-bot", "/plans"), ("course-bot", "/account/42"),
                    ("BadBot", "/plans")]:
    print(f"{agent:<10} {path:<12} allowed: {robots.can_fetch(agent, path)}")
print("crawl delay for course-bot:", robots.crawl_delay("course-bot"), "seconds")


# ---- Listing 4.10 ----
import hashlib

with open(raw["files"]["customers"], "rb") as f:
    original = f.read()
# a one-cent edit
edited = original.replace(b"$34.17", b"$34.18", 1)
print("bytes that differ:", sum(a != b for a, b in zip(original, edited)))
for name, data in [("original", original), ("edited", edited)]:
    print(f"{name:<9} {hashlib.sha256(data).hexdigest()}")


# ---- Listing 4.25 ----
import unicodedata

composed = "Zoë"       # one code point: e with diaeresis
decomposed = "Zoë"    # e, then a combining diaeresis
print(composed, decomposed, "equal:", composed == decomposed,
      "| lengths:", len(composed), len(decomposed))
for form in ["NFC", "NFD", "NFKC"]:
    a, b = (unicodedata.normalize(form, s) for s in (composed, decomposed))
    print(f"{form:<5} equal: {a == b}  code points: {[f'U+{ord(c):04X}' for c in a]}")

# A ligature, a circled digit, a full-width letter, and a
# superscript.
for text in ["ﬁle", "①", "ＡBC", "x²"]:
    print(f"  {text} -> NFKC {unicodedata.normalize('NFKC', text)}")

print("lower() matches:   ", "STRASSE".lower() == "straße".lower())
print("casefold() matches:", "STRASSE".casefold() == "straße".casefold())
print("look-alikes:", [unicodedata.name(c) for c in "АA"], "А" == "A")


# ---- Listing 4.26 ----
from io import StringIO

def parse_csv(text, delimiter=","):
    """Parses RFC 4180 text with a four-state machine and returns its rows.

    START is the beginning of a field, UNQUOTED is inside a plain field,
    QUOTED is inside quotes, and QUOTE means a quote was just seen inside
    quotes. Blank lines are skipped, as read_csv skips them.
    """
    rows, row, field, state = [], [], [], "START"
    # a final newline flushes the last row
    for ch in text + "\n":
        if state == "QUOTED":
            if ch == '"':
                # the closing quote, or half of a doubled one
                state = "QUOTE"
            else:
                # delimiters and newlines are data here
                field.append(ch)
        elif state == "QUOTE" and ch == '"':
            # a doubled quote is one literal quote
            field.append('"')
            state = "QUOTED"
        elif state == "START" and ch == '"':
            state = "QUOTED"
        elif ch == delimiter or ch in "\r\n":
            if ch == delimiter or row or field or state != "START":
                row.append("".join(field))
            if ch != delimiter and row:
                rows.append(row)
                row = []
            field, state = [], "START"
        else:
            # a stray quote inside a plain field is data
            field.append(ch)
            state = "UNQUOTED"
    return rows


tricky = 'id,note\r\n1,"Smith, Ann"\r\n2,"say ""hi"""\r\n3,"two\nlines"\r\n\r\n4,\r\n'
print(parse_csv(tricky))
print(parse_csv(tricky) == [r for r in csv.reader(StringIO(tricky, newline="")) if r])
with open(raw["files"]["customers"], encoding="utf-8", newline="") as f:
    text = f.read()
print("customer export agrees with csv.reader:",
      parse_csv(text) == list(csv.reader(StringIO(text, newline=""))))
