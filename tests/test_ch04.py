"""Tests for Chapter 4: reading files and fetching data from the web API.

Run it from the folder that contains tests/ and tinyds/:
    python -m unittest tests.test_ch04
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyds.data import make_company, serve_company_api, write_raw_exports  # noqa: E402
from tinyds.io import (NA_VALUES, ApiClient, ApiError, explode_json,  # noqa: E402
                       file_record, flatten_json, flatten_record, guess_encoding,
                       infer_type, read_csv, read_jsonl, sha256_file, sha256_json,
                       write_csv, write_manifest)
from tinyds.table import Table  # noqa: E402

COMPANY = None
FOLDER = None
RAW = None


def setUpModule():
    global COMPANY, FOLDER, RAW
    COMPANY = make_company(seed=0)
    FOLDER = tempfile.mkdtemp(prefix="tinyds_ch04_")
    RAW = write_raw_exports(os.path.join(FOLDER, "raw"), company=COMPANY)


def tearDownModule():
    shutil.rmtree(FOLDER, ignore_errors=True)


def write_bytes(name, data):
    path = os.path.join(FOLDER, name)
    with open(path, "wb") as f:
        f.write(data)
    return path


class TestInferType(unittest.TestCase):
    def test_types(self):
        self.assertEqual(infer_type(["1", "-2", "+30"]), "int")
        self.assertEqual(infer_type(["1", "2.5", "1e3", ".5"]), "float")
        self.assertEqual(infer_type(["2024-03-05", "2020-12-31"]), "date")
        self.assertEqual(infer_type(["True", "false"]), "bool")
        self.assertEqual(infer_type(["a", "1"]), "str")
        self.assertEqual(infer_type([]), "str")

    def test_dangers_are_kept_as_strings(self):
        self.assertEqual(infer_type(["02134", "94301"]), "str")  # zip codes
        self.assertEqual(infer_type(["2024-02-30"]), "str")  # no such day
        self.assertEqual(infer_type(["03/05/2024"]), "str")  # ambiguous order
        self.assertEqual(infer_type(["$54.99"]), "str")
        self.assertEqual(infer_type(["0", "10"]), "int")  # a lone zero is fine


class TestReadCsv(unittest.TestCase):
    def test_quoting_types_and_missing(self):
        path = write_bytes("q.csv", (
            'id,name,score,n,joined,ok\r\n'
            '1,"Smith, Ann",1.5,3,2024-01-05,true\r\n'
            '2,"She said ""hi""",N/A,,2023-06-01,false\r\n'
            '3,"two\nlines",2,5,,true\r\n').encode("utf-8"))
        t = read_csv(path)
        self.assertEqual(t.columns, ["id", "name", "score", "n", "joined", "ok"])
        self.assertEqual(t["id"].dtype, np.int64)
        self.assertEqual(list(t["name"]), ["Smith, Ann", 'She said "hi"', "two\nlines"])
        self.assertTrue(np.isnan(t["score"][1]))
        self.assertEqual(t["n"].dtype, float)  # an int column with a gap
        self.assertTrue(np.isnan(t["n"][1]))
        self.assertEqual(t["joined"].dtype, np.dtype("datetime64[D]"))
        self.assertTrue(np.isnat(t["joined"][2]))
        self.assertEqual(t["ok"].dtype, bool)

    def test_na_values_and_dtypes(self):
        path = write_bytes("na.csv", b"zip,region,x\n02134,north,1\n94301,-,2\n"
                                     b"60601,unknown,3\n")
        t = read_csv(path)
        self.assertEqual(list(t["region"]), ["north", "-", "unknown"])
        t = read_csv(path, na_values=NA_VALUES + ("-", "unknown"))
        self.assertEqual(list(t["region"]), ["north", "", ""])
        self.assertEqual(list(t["zip"]), ["02134", "94301", "60601"])
        t = read_csv(path, dtypes={"x": "str", "zip": "str"})
        self.assertEqual(t["x"].dtype.kind, "U")
        t = read_csv(path, infer=False)
        self.assertTrue(all(c.dtype.kind == "U" for c in t.values()))

    def test_south_zips_without_override_become_numbers(self):
        path = write_bytes("south.csv", b"zip\n30301\n30302\n")
        self.assertEqual(read_csv(path)["zip"].dtype, np.int64)
        self.assertEqual(read_csv(path, dtypes={"zip": "str"})["zip"].dtype.kind, "U")

    def test_errors_name_the_line(self):
        path = write_bytes("bad.csv", b"a,b\n1,2\n3\n")
        with self.assertRaisesRegex(ValueError, "line 3"):
            read_csv(path)
        path = write_bytes("badtype.csv", b"a\n1\nx\n")
        with self.assertRaisesRegex(ValueError, "line 3"):
            read_csv(path, dtypes={"a": "int"})
        with self.assertRaises(ValueError):
            read_csv(path, dtypes={"a": "decimal"})
        with self.assertRaises(ValueError):
            read_csv(write_bytes("dup.csv", b"a,a\n1,2\n"))
        with self.assertRaises(ValueError):
            read_csv(write_bytes("empty.csv", b""))

    def test_encodings(self):
        text = "name\nJosé\nZoë\n"
        path = write_bytes("bom.csv", b"\xef\xbb\xbf" + text.encode("utf-8"))
        t = read_csv(path)
        self.assertEqual(t.columns, ["name"])  # the BOM isn't part of the name
        self.assertEqual(list(t["name"]), ["José", "Zoë"])
        path = write_bytes("latin.csv", text.encode("latin-1"))
        with self.assertRaisesRegex(ValueError, "line 2"):
            read_csv(path)
        self.assertEqual(list(read_csv(path, encoding="latin-1")["name"]),
                         ["José", "Zoë"])
        self.assertEqual(guess_encoding(path), "cp1252")
        self.assertEqual(guess_encoding(write_bytes("u16.csv", text.encode("utf-16"))),
                         "utf-16")

    def test_write_csv_round_trip(self):
        t = Table(id=["C1", "C2", "C3"], name=["Smith, Ann", 'a "b"', "Zoë"],
                  x=[0.1, np.nan, 1e-20], n=[1, 2, 3],
                  d=np.array(["2024-01-05", "NaT", "2020-02-29"],
                             dtype="datetime64[D]"),
                  ok=[True, False, True])
        path = os.path.join(FOLDER, "round.csv")
        write_csv(t, path)
        self.assertTrue(read_csv(path).equals(t))
        with open(path, "rb") as f:
            self.assertIn(b"\r\n", f.read())


class TestRawExports(unittest.TestCase):
    def test_customers_export(self):
        t = read_csv(RAW["files"]["customers"])
        self.assertEqual(t.num_rows, 533)
        self.assertEqual(t.num_rows, RAW["rows"]["customers"])
        # Nothing in this export is clean enough to infer as a number or date.
        self.assertTrue(all(c.dtype.kind == "U" for c in t.values()))
        lengths = np.char.str_len(t["zip"][t["zip"] != ""])
        self.assertTrue((lengths == 4).any() and (lengths == 5).any())
        self.assertTrue(any("," in v for v in t["total_paid"]))  # quoted fields
        wider = read_csv(RAW["files"]["customers"],
                         na_values=NA_VALUES + ("unknown", "-"))
        self.assertGreater((wider["region"] == "").sum(), (t["region"] == "").sum())
        self.assertFalse(np.isin(wider["region"], ["unknown", "-"]).any())

    def test_dates_fail_loudly_when_forced(self):
        with self.assertRaisesRegex(ValueError, "signup_date"):
            read_csv(RAW["files"]["customers"], dtypes={"signup_date": "date"})

    def test_partner_file_is_latin1(self):
        path = RAW["files"]["partner"]
        with self.assertRaises(ValueError):
            read_csv(path, delimiter=";")
        t = read_csv(path, delimiter=";", encoding=RAW["partner_encoding"])
        self.assertEqual(t.num_rows, RAW["rows"]["partner"])
        self.assertEqual(t.columns, ["partner_ref", "full_name", "signup", "email"])
        names = set(COMPANY["customers"]["name"])
        self.assertTrue(set(t["full_name"]) <= names)
        self.assertTrue(any(not n.isascii() for n in t["full_name"]))

    def test_tickets_jsonl(self):
        records = read_jsonl(RAW["files"]["tickets"])
        self.assertEqual(len(records), RAW["rows"]["tickets"])
        t = flatten_json(records)
        self.assertEqual(t.columns, ["id", "customer.id", "customer.region", "opened",
                                     "tags", "text", "resolution.hours"])
        nulls = sum(r["resolution"] is None for r in records)
        self.assertEqual(int(np.isnan(t["resolution.hours"]).sum()), nulls)
        no_tags = sum("tags" not in r for r in records)
        self.assertEqual(int((t["tags"] == "").sum()), no_tags)
        tags = explode_json(records, "tags")
        self.assertEqual(tags.num_rows, sum(len(r.get("tags", [])) for r in records))
        self.assertEqual(tags.columns, ["id", "position", "tags"])
        self.assertEqual(int((tags["tags"] == "urgent").sum()),
                         sum("urgent" in r.get("tags", []) for r in records))

    def test_bad_jsonl_line(self):
        path = write_bytes("bad.jsonl", b'{"a": 1}\n\n{"a": 2,}\n')
        with self.assertRaisesRegex(ValueError, "line 3"):
            read_jsonl(path)


class TestFlatten(unittest.TestCase):
    def test_flatten_record_and_json(self):
        records = [{"id": 1, "c": {"x": 1, "y": {"z": "a"}}, "r": None},
                   {"id": 2, "c": {"x": 2.5}, "r": {"h": 3}, "l": [1, 2]}]
        self.assertEqual(flatten_record(records[0]),
                         {"id": 1, "c.x": 1, "c.y.z": "a", "r": None})
        t = flatten_json(records)
        self.assertEqual(t.columns, ["id", "c.x", "c.y.z", "r.h", "l"])
        self.assertEqual(list(t["c.y.z"]), ["a", ""])
        self.assertTrue(np.isnan(t["r.h"][0]))
        self.assertEqual(json.loads(t["l"][1]), [1, 2])
        self.assertEqual(flatten_json(records, sep="_").columns[1], "c_x")

    def test_explode_objects(self):
        records = [{"id": "A", "items": [{"sku": "s1", "q": 2}, {"sku": "s2", "q": 1}]},
                   {"id": "B", "items": []}, {"id": "C"}]
        t = explode_json(records, "items")
        self.assertEqual(t.columns, ["id", "position", "items.sku", "items.q"])
        self.assertEqual(list(t["id"]), ["A", "A"])
        self.assertEqual(list(t["position"]), [0, 1])
        self.assertEqual(explode_json([{"id": 1}], "items").num_rows, 0)


class TestApiClient(unittest.TestCase):
    def setUp(self):
        self.server, self.base = serve_company_api(COMPANY, retry_after=0)
        self.waits = []

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def client(self, **kwargs):
        return ApiClient(self.base, sleep=self.waits.append, **kwargs)

    def test_customers_round_trip(self):
        client = self.client()
        t = client.get_table("customers", per_page=500,
                             dates=["signup_date", "birth_date"])
        self.assertTrue(t.equals(COMPANY["customers"]))
        statuses = [e["status"] for e in client.log]
        self.assertEqual(statuses.count(200), 36)  # ceil(17,556 / 500) pages
        self.assertIn(429, statuses)
        self.assertIn(503, statuses)
        self.assertEqual(len(self.waits), statuses.count(429) + statuses.count(503))
        record = client.provenance()
        self.assertEqual(record["urls"], 36)
        self.assertEqual(record["attempts"], len(client.log))

    def test_tickets_since(self):
        client = self.client()
        t = client.get_table("tickets", since="2025-12-01", per_page=500,
                             dates=["opened"])
        truth = COMPANY["tickets"]
        expected = int((truth["opened"] >= np.datetime64("2025-12-01")).sum())
        self.assertEqual(t.num_rows, expected)
        self.assertTrue((t["opened"] >= np.datetime64("2025-12-01")).all())

    def test_cache(self):
        client = self.client()
        first = client.get("customers", page=1, per_page=5)
        n = len(client.log)
        self.assertIs(client.get("customers", page=1, per_page=5), first)
        self.assertEqual(client.log[n]["status"], "cached")

    def test_client_errors_are_not_retried(self):
        client = self.client()
        with self.assertRaises(ApiError) as caught:
            client.get("nothing_here")
        self.assertIn(caught.exception.status, (404,))
        with self.assertRaises(ApiError) as caught:
            client.get("customers", per_page=10000)
        self.assertEqual(caught.exception.status, 400)

    def test_gives_up_after_max_retries(self):
        client = self.client(max_retries=0)
        with self.assertRaises(ApiError) as caught:
            for page in range(1, 8):  # the server's 7th request is a 429
                client.get("customers", page=page, per_page=1)
        self.assertEqual(caught.exception.status, 429)
        self.assertEqual(self.waits, [])

    def test_no_response_is_retried(self):
        # Simulate a network failure (no status at all) without waiting for
        # the operating system to refuse a connection, which can take seconds.
        client = self.client(max_retries=2, backoff=0.01)
        client._request = lambda url: (None, b"", None)
        with self.assertRaises(ApiError) as caught:
            client.get("customers")
        self.assertIsNone(caught.exception.status)
        self.assertEqual(len(self.waits), 2)
        self.assertEqual([e["attempt"] for e in client.log], [0, 1, 2])

    def test_delay(self):
        client = self.client(backoff=0.5, max_wait=3.0)
        self.assertEqual(client._delay(0, "2"), 2.0)
        waits = [client._delay(a, None) for a in range(10) for _ in range(20)]
        self.assertTrue(all(0 <= w <= 3.0 for w in waits))
        self.assertTrue(all(client._delay(0, None) <= 0.5 for _ in range(50)))
        # An HTTP-date Retry-After isn't supported; the client falls back to jitter.
        self.assertLessEqual(client._delay(0, "Wed, 21 Oct 2015 07:28:00 GMT"), 0.5)

    def test_key_is_sent_but_never_shown(self):
        client = self.client(api_key="sk-secret-123")
        client.get("customers", page=1, per_page=1)
        self.assertNotIn("sk-secret", repr(client))
        self.assertNotIn("sk-secret", json.dumps(client.log))
        self.assertNotIn("sk-secret", json.dumps(client.provenance()))


class TestProvenance(unittest.TestCase):
    def test_hashes(self):
        path = write_bytes("abc.txt", b"abc")
        self.assertEqual(sha256_file(path), "ba7816bf8f01cfea414140de5dae2223"
                                            "b00361a396177a9cb410ff61f20015ad")
        self.assertEqual(sha256_file(path, chunk_size=1), sha256_file(path))
        self.assertEqual(sha256_json({"a": 1, "b": [1, 2]}),
                         sha256_json({"b": [1, 2], "a": 1}))
        self.assertNotEqual(sha256_json({"a": 1}), sha256_json({"a": 2}))

    def test_manifest(self):
        path = RAW["files"]["customers"]
        record = file_record(path, source="write_raw_exports(seed=0)",
                             retrieved="2026-01-01T00:00:00+00:00")
        self.assertEqual(record["file"], "customers_export.csv")
        self.assertEqual(record["bytes"], os.path.getsize(path))
        out = os.path.join(FOLDER, "manifest.json")
        write_manifest([record], out)
        with open(out, encoding="utf-8") as f:
            self.assertEqual(json.load(f), [record])


if __name__ == "__main__":
    unittest.main()
