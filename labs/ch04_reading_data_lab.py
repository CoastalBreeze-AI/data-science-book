"""Chapter 4 lab: Listings 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9, 4.10, 4.19, 4.20, 4.21, 4.22, 4.23, 4.24.

Generated from the chapter by tools/listings.py, so it matches the printed
code; regenerate it rather than editing it. Run it from the book's root
folder, so that figures are written to Figures/, for example:
    python "Instructor Materials/Labs/labs/ch04_reading_data_lab.py"
"""
import os
import sys

# Make tinyds, in the folder above this one, importable.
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
    plain[:, a] = cap                               # everyone waits the same
    jittered[:, a] = rng.uniform(0, cap, clients)   # "full jitter"
# Retries happen at the cumulative waits; count the busiest 10 ms window.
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
edited = original.replace(b"$34.17", b"$34.18", 1)  # a one-cent edit
print("bytes that differ:", sum(a != b for a, b in zip(original, edited)))
for name, data in [("original", original), ("edited", edited)]:
    print(f"{name:<9} {hashlib.sha256(data).hexdigest()}")


# ---- Listing 4.19 ----
import re

from tinyds.io import NA_VALUES, read_csv

customers = read_csv(raw["files"]["customers"],
                     na_values=NA_VALUES + ("unknown", "-"))
kinds = {str(c.dtype.kind) for c in customers.values()}
print(customers.num_rows, "rows; dtype kinds:", kinds)
missing = {name: int((col == "").sum()) for name, col in customers.items()}
print("missing:", {k: v for k, v in missing.items() if v})
customers.select("customer_id", "name", "signup_date", "region", "zip",
                 "total_paid").show(6)


def shape(text):
    """Replaces digits with 9 and letters with a, so formats can be counted."""
    return re.sub(r"[A-Za-z]", "a", re.sub(r"\d", "9", text))


print("\nStill to clean in Chapter 6:")
print("  signup_date formats:", Counter(shape(v) for v in customers["signup_date"]))
spellings = sorted(set(customers["region"].tolist()) - {""})
print("  region spellings:   ", len(spellings), spellings[:8], "...")
print("  zip lengths:        ", Counter(len(z) for z in customers["zip"] if z))
print("  plan spellings:     ", sorted(set(customers["plan"].tolist())))
print("  money examples:     ", customers["monthly_charge"][0],
      customers["total_paid"][3], customers["total_paid"][4])
ids = Counter(customers["customer_id"])
print("  ids appearing twice:", sum(n == 2 for n in ids.values()), "of", len(ids))


# ---- Listing 4.20 ----
from tinyds.io import write_csv

clean = company["customers"]
write_csv(clean, "customers_clean.csv")
back = read_csv("customers_clean.csv")
print(repr(back))
print("round trip equal:", back.equals(clean))

south = clean.where(clean["region"] == "south").select("customer_id", "zip")
write_csv(south, "south.csv")
print("inferred zip dtype:  ", read_csv("south.csv")["zip"].dtype)
override = read_csv("south.csv", dtypes={"zip": "str"})
print("with dtypes override:", override["zip"].dtype)

try:
    read_csv(raw["files"]["customers"], dtypes={"signup_date": "date"})
except ValueError as error:
    print("ValueError:", error)


# ---- Listing 4.21 ----
from tinyds.io import guess_encoding

path = "raw/partner_signups_latin1.csv"
try:
    read_csv(path, delimiter=";")
except ValueError as error:
    print("ValueError:", error)
print("guess_encoding:", guess_encoding(path), "| documented:", raw["partner_encoding"])
partner = read_csv(path, delimiter=";", encoding="latin-1")
accented = partner.where(np.array([not n.isascii() for n in partner["full_name"]]))
accented.show(3)
known = set(company["customers"]["name"])
print("names found in the company's records:",
      sum(n in known for n in partner["full_name"]), "of", partner.num_rows)


# ---- Listing 4.22 ----
from tinyds.io import explode_json, flatten_json, read_jsonl

records = read_jsonl(raw["files"]["tickets"])
ticket_table = flatten_json(records)
print(ticket_table.num_rows, "rows:", ", ".join(ticket_table.columns))
ticket_table.select("id", "customer.id", "customer.region", "tags",
                    "resolution.hours").show(3)
print("missing region:", int((ticket_table["customer.region"] == "").sum()),
      "| missing tags:", int((ticket_table["tags"] == "").sum()),
      "| missing hours:", int(np.isnan(ticket_table["resolution.hours"]).sum()))

tag_table = explode_json(records, "tags")
tag_table.group("tags", n=("id", "size")).show()


# ---- Listing 4.23 ----
import os

from tinyds.io import ApiClient

server, base_url = serve_company_api(company, retry_after=1)
try:
    client = ApiClient(base_url, api_key=os.environ.get("COMPANY_API_KEY"))
    api_customers = client.get_table("customers", per_page=500,
                                     dates=["signup_date", "birth_date"])
    recent = client.get_table("tickets", since="2025-12-01", per_page=500,
                              dates=["opened"])
finally:
    server.shutdown()
    server.server_close()

print("same as make_company:", api_customers.equals(company["customers"]))
print("tickets since 2025-12-01:", recent.num_rows)
for entry in client.log[5:12]:
    print(f"  {entry['status']}  attempt {entry['attempt']}  "
          f"waited {entry['wait']:.3f} s  {entry['url'].split('/')[-1]}")
record = client.provenance()
print({k: record[k] for k in ["attempts", "urls", "statuses", "seconds_waited"]})


# ---- Listing 4.24 ----
from tinyds.io import file_record, sha256_json, write_manifest

manifest = [file_record(path, source="tinyds.data.write_raw_exports(seed=0)")
            for path in raw["files"].values()]
manifest[1]["notes"] = "Latin-1, ';' delimited, dates as dd.mm.yyyy"
# The server is gone, but every page is in the client's cache.
rows = client.get_all("customers", per_page=500)
manifest.append({"file": None, "source": f"company API {base_url}/customers",
                 "retrieved": record["first_request"], "rows": len(rows),
                 "requests": record["attempts"], "sha256": sha256_json(rows)})
write_manifest(manifest, os.path.join("raw", "MANIFEST.json"))
for entry in manifest:
    name = entry["file"] or "(API) /customers"
    print(f"{name:<27} {entry['sha256'][:12]}  {entry.get('notes', '')}")
print("cached responses used:", sum(e["status"] == "cached" for e in client.log))
