"""Chapter 6 demonstrations: Listings 6.1, 6.2, 6.3, 6.4, 6.5, 6.6, 6.7, 6.8,
6.9, 6.10, 6.11, 6.22.

Generated from the chapter, so it matches the printed code.
Printed numbers match the book's, except timings.
It writes data files to raw/ in the current folder, so run it from a new,
empty folder next to demos/ and tinyds/:
    python -X utf8 ../demos/ch06_demo.py
"""
import os
import sys

# Make tinyds, in the folder above demos/, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 6.1 ----
import numpy as np

from tinyds.data import make_company, write_raw_exports
from tinyds.io import NA_VALUES, read_csv, sha256_file

company = make_company(seed=0)
raw = write_raw_exports("raw", seed=0, company=company)
# The SHA-256 hash of this file that Chapter 4 recorded in its
# manifest.
expected = "3f1be3620ff0a75dcd13921fba0effbb2c6890d10ca510491c1b3dc59704e2ba"
print("export unchanged:", sha256_file(raw["files"]["customers"]) == expected)

customers = read_csv(raw["files"]["customers"], na_values=NA_VALUES + ("unknown", "-"))
print(customers.num_rows, "rows;", ", ".join(customers.columns))
customers.select("customer_id", "signup_date", "region", "zip", "plan",
                 "monthly_charge", "total_paid").show(5)


# ---- Listing 6.2 ----
from tinyds.clean import parse_number

print(parse_number(["$1,234.50", "1234.50", "(12.00)", "-$3", " 7 ", ""]))
print(parse_number(["1.234,50"], thousands=".", decimal=","))
for text in ["12,50", "$12.3.4", "about 5"]:
    try:
        parse_number([text])
    except ValueError as error:
        print("ValueError:", error)
print("with errors='missing':", parse_number(["12,50", "8"], errors="missing"))

charge = parse_number(customers["monthly_charge"])
paid = parse_number(customers["total_paid"])
for name, x in [("monthly_charge", charge), ("total_paid", paid)]:
    print(f"{name:<15} {np.nanmin(x):>8,.2f} to {np.nanmax(x):>9,.2f}, "
          f"missing {np.isnan(x).sum()}")


# ---- Listing 6.3 ----
from collections import Counter

from tinyds.clean import parse_date

signup = parse_date(customers["signup_date"])
birth = parse_date(customers["birth_date"])
print("signup formats:", dict(Counter(signup["format"].tolist())))
both = birth["format"] != ""
same = (signup["format"] == birth["format"])[both].sum()
print(f"rows whose two dates share a format: {same} of {both.sum()}")

slash = parse_date(customers["signup_date"], formats=("%m/%d/%Y", "%d/%m/%Y"),
                   errors="missing")
found = slash["format"] != ""
print("slash dates:", found.sum(), "| ambiguous:", slash["ambiguous"].sum(),
      "| month-first only:", (found & ~slash["ambiguous"]
                              & (slash["format"] == "%m/%d/%Y")).sum(),
      "| day-first only:", (slash["format"] == "%d/%m/%Y").sum())

partner = read_csv(raw["files"]["partner"], delimiter=";", encoding="latin-1")
partner_date = parse_date(partner["signup"], formats=("%d.%m.%Y",))["date"]
by_email = dict(zip(customers["email"], signup["date"]))
agree = [by_email[e] == d for e, d in zip(partner["email"], partner_date)]
print(f"partner signup dates equal to the export's: {sum(agree)} of {len(agree)}")


# ---- Listing 6.4 ----
from tinyds.clean import parse_timestamp
from tinyds.io import flatten_json, read_jsonl

records = read_jsonl(raw["files"]["tickets"])
tickets = flatten_json(records)
opened = parse_timestamp(tickets["opened"])
print(tickets["opened"][0], "->", opened[0], opened.dtype)
print(parse_timestamp(["2024-03-10T01:30:00-05:00", "2024-03-10T12:00:00+05:30"]))
try:
    parse_timestamp(["2024-03-10 01:30:00"])
except ValueError as error:
    print("ValueError:", error)

utc_day = opened.astype("datetime64[D]")
for city, hours in [("New York, winter", -5), ("Los Angeles, winter", -8),
                    ("Tokyo", 9)]:
    local_day = (opened + np.timedelta64(hours, "h")).astype("datetime64[D]")
    print(f"{city:<20} UTC{hours:+d}: {(local_day != utc_day).sum():>4} of "
          f"{len(opened)} tickets on another date")


# ---- Listing 6.5 ----
import unicodedata

from tinyds.clean import lump_rare, map_categories, normalize_text

print("names not in NFC:",
      sum(not unicodedata.is_normalized("NFC", n) for n in customers["name"]))
print(normalize_text(["  Zoë   MILLER ", "Gómez, Thomas", "Karen Østergaard"],
                     accents=False, punctuation=False))

regions = {"n": "north", "s": "south", "e": "east", "w": "west"}
region = map_categories(customers["region"], regions)
spellings = len(set(customers["region"].tolist()) - {""})
print(spellings, "spellings ->", dict(sorted(Counter(region.tolist()).items())))
try:
    map_categories(["north", "Nrth", "middle"], regions)
except ValueError as error:
    print("ValueError:", error)
plan = normalize_text(customers["plan"])
print("plans:", dict(sorted(Counter(plan.tolist()).items())))

# A spreadsheet dropped leading zeros, so a four-digit zip lost
# a 0.
zip_code = np.array([z.zfill(5) if len(z) == 4 else z for z in customers["zip"]])
restored = zip_code != customers["zip"]
print("zips restored:", restored.sum(), "| their regions:",
      sorted(set(region[restored].tolist())))
regions_of = {}
for z, r in zip(zip_code, region):
    if z and r:
        regions_of.setdefault(z, set()).add(r)
print("zips seen in two regions:", sum(len(s) > 1 for s in regions_of.values()))
lookup = {z: s.pop() for z, s in regions_of.items() if len(s) == 1}
filled = np.array([r or lookup.get(z, "") for z, r in zip(zip_code, region)])
print("regions filled from the zip:", ((region == "") & (filled != "")).sum(),
      "| still missing:", (filled == "").sum())
print("distinct zips:", len(set(zip_code) - {""}), "| after lumping those under 10:",
      len(set(lump_rare(zip_code, 10)) - {""}))


# ---- Listing 6.6 ----
from tinyds.clean import melt, pivot
from tinyds.io import explode_json

tags = explode_json(records, "tags")
month_of = dict(zip(tickets["id"], opened.astype("datetime64[M]").astype(str)))
long = tags.with_columns(month=np.array([month_of[i] for i in tags["id"]]), n=1.0)
half = long.where((long["month"] >= "2020-07") & (long["month"] <= "2020-12"))
wide = pivot(half, "month", "tags", "n", how="sum", fill=0.0)
wide.show()

back = melt(wide, "month", var_name="tags", value_name="n")
direct = half.group(["month", "tags"], n=("n", "sum"))
nonzero = back.where(back["n"] > 0)
print(f"melted: {back.num_rows} rows, {nonzero.num_rows} nonzero;",
      "equal to grouping the long table:",
      all(np.array_equal(nonzero[c], direct[c]) for c in ["month", "tags", "n"]))


# ---- Listing 6.7 ----
from tinyds.clean import duplicated

repeat = duplicated(customers)
print("rows equal to an earlier row:", repeat.sum())
print("same ids as the generator's list:",
      sorted(customers["customer_id"][repeat].tolist()) == raw["exact_duplicates"])
print("rows repeating an earlier id:", duplicated(customers, ["customer_id"]).sum())

work = customers.with_columns(
    signup_date=signup["date"], birth_date=birth["date"], region=filled,
    zip=zip_code, plan=plan, monthly_charge=charge, total_paid=paid,
    email=normalize_text(customers["email"]))
work = work.where(~repeat)
print(work.num_rows, "rows remain")


# ---- Listing 6.8 ----
from tinyds.clean import candidate_pairs, levenshtein, similarity

for a, b in [("kitten", "sitting"), ("taylor", "talyor"), ("patricia", "pat")]:
    print(f"{a:>9} {b:<8} distance {levenshtein(a, b)}, "
          f"similarity {similarity(a, b):.3f}")

keys = normalize_text(work["name"], accents=False, punctuation=False)
work = work.with_column("name_key", np.array([" ".join(sorted(k.split()))
                                              for k in keys]))
truth = {frozenset(p) for p in raw["true_duplicates"]}
ids = work["customer_id"]
everything = candidate_pairs(work)
blocked = candidate_pairs(work, "signup_date")
kept = sum(frozenset((ids[i], ids[j])) in truth for i, j in blocked)
print(f"all pairs {len(everything):,}; blocked on signup date {len(blocked)} "
      f"(reduction ratio {1 - len(blocked) / len(everything):.4f}); "
      f"true pairs kept {kept} of {len(truth)}")
same = [(ids[i], ids[j]) for i, j in everything
        if work["name_key"][i] == work["name_key"][j]]
print("pairs with identical name keys:", len(same), "| true duplicates among them:",
      sum(frozenset(p) in truth for p in same))


# ---- Listing 6.9 ----
from tinyds.clean import find_duplicates, pair_quality

print("fields             threshold  found  precision  recall")
for fields in [{"name_key": 1}, {"name_key": 1, "email": 1}]:
    for threshold in [0.9, 0.8, 0.7]:
        found = find_duplicates(work, fields, block="signup_date",
                                threshold=threshold, id_column="customer_id")
        q = pair_quality(zip(found["left"], found["right"]), raw["true_duplicates"])
        print(f"{' + '.join(fields):<18} {threshold:>9}  {found.num_rows:>5}  "
              f"{q['precision']:>9.3f}  {q['recall']:>6.3f}")

near = find_duplicates(work, {"name_key": 1}, block="signup_date", threshold=0.6,
                       id_column="customer_id")
name_of = dict(zip(work["customer_id"], work["name"]))
for a, b, s in zip(near["left"], near["right"], near["score"]):
    if 0.6 <= s < 0.8:
        status = "true" if frozenset((a, b)) in truth else "false"
        print(f"  {s:.3f} {status:<5} {name_of[a]} | {name_of[b]}")


# ---- Listing 6.10 ----
import json

from tinyds.clean import between, matches, not_missing, one_of, unique, validate
from tinyds.table import is_missing

with open(raw["files"]["plans"], encoding="utf-8") as f:
    price = {p["name"]: p["price"] for p in json.load(f)["plans"]}


def adult_at_signup(t):
    """Cross-field: at least 18 years from birth to signup, where both are known."""
    days = t["signup_date"] - t["birth_date"]
    return np.isnat(days) | (days >= np.timedelta64(int(18 * 365.25), "D"))


def charge_covers_plan(t):
    """Cross-field: the monthly charge is at least the plan's list price."""
    floor = np.array([price.get(p, np.inf) for p in t["plan"]])
    return is_missing(t["monthly_charge"]) | (t["monthly_charge"] >= floor)


def north_zip_starts_0(t):
    """Cross-field: northern zip codes begin with 0 (Appendix C)."""
    zip_code = t["zip"]
    return ((t["region"] != "north") | (zip_code == "")
            | np.char.startswith(zip_code, "0"))


rules = {
    "id present": not_missing("customer_id"),
    "id format": matches("customer_id", r"C\d{6}"),
    "id unique": unique("customer_id"),
    "email unique": unique("email"),
    "email format": matches("email", r"[^@\s]+@[^@\s]+\.[a-z]+"),
    "signup in range": between("signup_date", np.datetime64("2020-01-01"),
                               np.datetime64("2025-12-31")),
    "region known": one_of("region", ["north", "south", "east", "west"]),
    "region present": not_missing("region"),
    "zip format": matches("zip", r"\d{5}"),
    "north zips start 0": north_zip_starts_0,
    "plan known": one_of("plan", price),
    "charge >= plan price": charge_covers_plan,
    "adult at signup": adult_at_signup,
    "paid not negative": between("total_paid", 0, np.inf),
}
validate(work, rules, id_column="customer_id").show(len(rules))


# ---- Listing 6.11 ----
from tinyds.clean import keyword_category, tokenize

print(tokenize("Why did my bill go up?? pls help"), tokenize("Can't log in on my TV!!"))
counts = Counter(w for text in tickets["text"] for w in tokenize(text))
print(len(counts), "distinct tokens; most common:", counts.most_common(6))

keywords = {"cancellation": {"cancel"},
            "billing": {"charged", "bill", "billed", "refund", "payment", "promo",
                        "invoice", "amount"},
            "technical": {"app", "crashing", "buffering", "sound", "log", "subtitles",
                          "blurry", "freezes"},
            "account": {"email", "password", "profile", "card", "plan", "account"}}
guess = keyword_category(tickets["text"], keywords)
tag = np.array([json.loads(s)[0] if s else "" for s in tickets["tags"]])
has = tag != ""
print(f"agree with the tag: {(guess == tag)[has].sum()} of {has.sum()}; "
      f"no keyword: {(guess == '')[has].sum()}")
wrong = has & (guess != tag) & (guess != "")
print("wrong category:", [f"{t} -> {g}" for t, g in zip(tickets["text"][wrong],
                                                      guess[wrong])])
print("missed:", [str(t) for t in tickets["text"][has & (guess == "")][:3]])
print("tickets without tags, now categorized:", ((~has) & (guess != "")).sum(),
      "of", (~has).sum())


# ---- Listing 6.22 ----
from tinyds.clean import candidate_pairs

fields = {"name": work["name_key"], "signup": work["signup_date"].astype(str),
          "birth": work["birth_date"].astype(str), "zip": work["zip"],
          "charge": work["monthly_charge"].astype(str)}
pairs = candidate_pairs(work)
i, j = pairs[:, 0], pairs[:, 1]
G = np.column_stack([(v[i] == v[j]) & ~np.isin(v[i], ["", "NaT", "nan"])
                     for v in fields.values()]).astype(float)
is_match = np.array([frozenset((ids[a], ids[b])) in truth for a, b in pairs])

p, m, u = 0.01, np.full(5, 0.9), np.full(5, 0.1)
for step in range(100):
    log_m = np.log(p) + G @ np.log(m) + (1 - G) @ np.log(1 - m)
    log_u = np.log(1 - p) + G @ np.log(u) + (1 - G) @ np.log(1 - u)
    # E step
    g = 1 / (1 + np.exp(log_u - log_m))
    # M step
    p = g.mean()
    m = np.clip(g @ G / g.sum(), 1e-6, 1 - 1e-6)
    u = np.clip((1 - g) @ G / (1 - g).sum(), 1e-6, 1 - 1e-6)

print(f"{len(pairs):,} pairs; EM's expected number of matches: {p * len(pairs):.2f}")
print("field    m (EM)  m (truth)   u (EM)    u (truth)  agree weight")
for k, name in enumerate(fields):
    print(f"{name:<7} {m[k]:>7.3f} {G[is_match, k].mean():>10.3f} "
          f"{u[k]:>9.5f} {G[~is_match, k].mean():>11.5f} {np.log2(m[k] / u[k]):>12.1f}")
weight = G @ np.log2(m / u) + (1 - G) @ np.log2((1 - m) / (1 - u))
print(f"weights of true pairs: {weight[is_match].min():.1f} to "
      f"{weight[is_match].max():.1f}; highest non-match: {weight[~is_match].max():.1f}")
links = weight > 0
print("links:", links.sum(), "| true links:", (links & is_match).sum())
