"""Reading and writing data files, and fetching data from web APIs (Chapter 4).

read_csv turns a delimited text file into a Table. It decodes the bytes with
an explicit encoding, maps missing-value tokens to the Table conventions, and
infers each column's type, which you can override with dtypes. It does no
semantic cleaning: a column of dates in mixed formats, or of prices written
as "$54.99", stays a string column. Chapter 6 parses and repairs those.

flatten_json and explode_json turn nested JSON records into tables, and
ApiClient fetches every page of a JSON API, retrying politely and logging
each request so that the data's provenance can be recorded.
"""
import csv
import datetime
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from io import StringIO

import numpy as np

from tinyds.table import Table, is_missing

# Tokens that mean "no value" in many exports. Data sets add
# their own, such as "unknown" or "-", so read_csv lets you pass
# a different tuple.
NA_VALUES = ("", "NA", "N/A", "n/a", "NaN", "nan", "NULL", "null", "None")

TYPES = ("str", "int", "float", "date", "bool")
_INT = re.compile(r"[+-]?\d+")
_FLOAT = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOL = {"true": True, "false": False}


def _has_leading_zero(text):
    """True for integer-like text such as '02134' that a number would mangle."""
    digits = text.lstrip("+-")
    return len(digits) > 1 and digits[0] == "0"


def infer_type(values):
    """Returns the narrowest type in TYPES that fits every string in values.

    values holds a column's non-missing entries, stripped of spaces. Integers
    with a leading zero, such as zip codes, stay strings, and only ISO 8601
    dates (YYYY-MM-DD) become dates; Chapter 6 parses other formats.
    """
    if not values:
        return "str"
    if all(v.lower() in _BOOL for v in values):
        return "bool"
    if all(_INT.fullmatch(v) for v in values):
        return "str" if any(_has_leading_zero(v) for v in values) else "int"
    if all(_FLOAT.fullmatch(v) for v in values):
        return "float"
    if all(_DATE.fullmatch(v) for v in values):
        try:
            # rejects 2024-02-30
            np.array(values, dtype="datetime64[D]")
            return "date"
        except ValueError:
            return "str"
    return "str"


def _convert(name, raw, missing, kind, lines):
    """Builds one typed column from raw strings, or raises naming the bad line."""
    if kind == "str":
        return np.array(["" if m else v for v, m in zip(raw, missing)], dtype=str)
    if kind == "bool" and missing.any():
        raise ValueError(f"column {name!r} is bool but has missing values")
    out = []
    for value, gone, line in zip(raw, missing, lines):
        text = value.strip()
        try:
            if gone:
                out.append(None)
            elif kind == "bool":
                out.append(_BOOL[text.lower()])
            elif kind == "int" and _INT.fullmatch(text):
                out.append(int(text))
            elif kind == "float" and _FLOAT.fullmatch(text):
                out.append(float(text))
            elif kind == "date" and _DATE.fullmatch(text):
                out.append(np.datetime64(text, "D"))
            else:
                raise ValueError
        except (KeyError, ValueError):
            raise ValueError(
                f"column {name!r}, line {line}: cannot read "
                f"{value!r} as {kind}") from None
    if kind == "bool":
        return np.array(out, dtype=bool)
    if kind == "date":
        return np.array([
            np.datetime64("NaT", "D") if v is None else v
            for v in out], dtype="datetime64[D]")
    if kind == "int" and not missing.any():
        return np.array(out, dtype=np.int64)
    # An integer column with gaps becomes float, the only type
    # with NaN.
    return np.array([np.nan if v is None else v for v in out], dtype=float)


def _decode(data, encoding, path):
    """Decodes bytes strictly, so a wrong encoding fails instead of garbling."""
    codec = encoding
    if encoding.lower().replace("_", "-") in ("utf-8", "utf8"):
        # also removes a byte order mark, if present
        codec = "utf-8-sig"
    try:
        return data.decode(codec)
    except UnicodeDecodeError as error:
        line = data[:error.start].count(b"\n") + 1
        raise ValueError(
            f"{path}, line {line}: byte {data[error.start]:#04x} is "
            f"not valid {encoding}; pass the file's real encoding"
            ) from None


def read_csv(path, delimiter=",", encoding="utf-8", na_values=NA_VALUES,
             dtypes=None, infer=True):
    """Reads a delimited text file, with a header row, into a Table.

    Quoting follows RFC 4180. A field whose stripped text is in na_values
    becomes missing. dtypes maps column names to a type in TYPES and
    overrides inference; with infer=False, other columns stay strings.
    A value that doesn't fit its type, or a row with the wrong number of
    fields, raises ValueError naming the line.
    """
    dtypes = dict(dtypes or {})
    unknown = set(dtypes.values()) - set(TYPES)
    if unknown:
        raise ValueError(f"unknown dtypes {sorted(unknown)}; use {TYPES}")
    with open(path, "rb") as f:
        text = _decode(f.read(), encoding, path)
    reader = csv.reader(StringIO(text, newline=""), delimiter=delimiter)
    header = next(reader, None)
    if header is None:
        raise ValueError(f"{path} is empty")
    if len(set(header)) != len(header):
        raise ValueError(f"{path}: duplicate column names in the header")
    rows, lines = [], []
    for row in reader:
        if not row:
            continue  # a blank line
        if len(row) != len(header):
            raise ValueError(
                f"{path}, line {reader.line_num}: expected "
                f"{len(header)} fields, found {len(row)}")
        rows.append(row)
        lines.append(reader.line_num)
    na = set(na_values)
    table = Table()
    for j, name in enumerate(header):
        raw = [row[j] for row in rows]
        missing = np.array([v.strip() in na for v in raw], dtype=bool)
        if name in dtypes:
            kind = dtypes[name]
        elif infer:
            kind = infer_type([v.strip() for v, m in zip(raw, missing) if not m])
            if kind == "bool" and missing.any():
                kind = "str"  # bool has no missing value
        else:
            kind = "str"
        table[name] = _convert(name, raw, missing, kind, lines)
    return table


def _format_column(column):
    """Formats a column as strings, writing every missing value as ''."""
    gone = is_missing(column)
    if column.dtype.kind == "f":
        # repr gives the shortest text that reads back as the
        # same float.
        return ["" if g else repr(float(v)) for v, g in zip(column, gone)]
    return ["" if g else str(v) for v, g in zip(column.tolist(), gone)]


def write_csv(table, path, delimiter=",", encoding="utf-8"):
    """Writes a Table as delimited text that read_csv reads back unchanged.

    Missing values become empty fields, and lines end with CRLF (RFC 4180).
    """
    columns = [_format_column(table[name]) for name in table.columns]
    with open(path, "w", newline="", encoding=encoding) as f:
        writer = csv.writer(f, delimiter=delimiter)
        writer.writerow(table.columns)
        writer.writerows(zip(*columns))


def guess_encoding(path, candidates=("utf-8", "cp1252", "latin-1")):
    """Returns the first candidate encoding that decodes the whole file.

    This is a guess, not a detection. Latin-1 decodes any bytes, so it must
    come last, and a clean decoding may still give the wrong characters.
    """
    with open(path, "rb") as f:
        data = f.read()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    if data.startswith(b"\xef\xbb\xbf"):
        return "utf-8"  # read_csv removes the mark
    for encoding in candidates:
        try:
            data.decode(encoding)
            return encoding
        except UnicodeDecodeError:
            continue
    raise ValueError(f"{path} doesn't decode as any of {candidates}")


def read_jsonl(path, encoding="utf-8"):
    """Reads a JSON Lines file, one JSON value per line, into a list.

    Blank lines are skipped. A line that isn't valid JSON raises ValueError
    with its line number, rather than silently dropping the record.
    """
    records = []
    with open(path, encoding=encoding) as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}, line {number}: {error.msg}") from None
    return records


def flatten_record(record, sep="."):
    """Flattens nested objects into one dict with keys such as 'customer.id'.

    Lists are left as they are; explode_json turns them into rows.
    """
    flat = {}

    def walk(value, name):
        if isinstance(value, dict) and value:
            for key, inner in value.items():
                walk(inner, f"{name}{sep}{key}" if name else key)
        else:
            flat[name] = value

    walk(record, "")
    return flat


def flatten_json(records, sep="."):
    """Turns a list of JSON objects into a Table, one row per object.

    Nested objects become columns such as 'customer.id'. The columns are the
    union over all records, and an absent key or a null becomes missing. A
    null standing in for an object gets no column of its own. Lists are kept
    as JSON text; explode_json makes a table of their elements.
    """
    flats = [flatten_record(r, sep) for r in records]
    columns = list(dict.fromkeys(k for flat in flats for k in flat))
    nested = {c for c in columns if any(o.startswith(c + sep) for o in columns)}
    columns = [c for c in columns
               if not (c in nested and all(f.get(c) is None for f in flats))]
    rows = []
    for flat in flats:
        row = {}
        for c in columns:
            value = flat.get(c)
            if isinstance(value, (list, dict)):
                value = json.dumps(value, ensure_ascii=False)
            row[c] = value
        rows.append(row)
    return Table.from_rows(rows, columns=columns)


def _lookup(record, path, sep):
    """Follows a path such as 'customer.id' into nested dicts, or returns None."""
    for part in path.split(sep):
        if not isinstance(record, dict):
            return None
        record = record.get(part)
    return record


def explode_json(records, field, key="id", sep="."):
    """Makes a child Table with one row per element of each record's list field.

    Its columns are the parent's key, the element's position in its list,
    and the element: one column for a scalar, or flattened columns such as
    'field.name' for an object. Records without the list contribute no rows.
    """
    rows = []
    for record in records:
        items = _lookup(record, field, sep)
        if not isinstance(items, list):
            continue
        parent = _lookup(record, key, sep)
        for position, item in enumerate(items):
            row = {key: parent, "position": position}
            if isinstance(item, dict):
                for name, value in flatten_record(item, sep).items():
                    row[f"{field}{sep}{name}"] = value
            else:
                row[field] = item
            rows.append(row)
    columns = list(dict.fromkeys(k for row in rows for k in row)) or [key, "position"]
    return Table.from_rows(rows, columns=columns)


# Status codes that mean "try again later": too many requests,
# and server errors that are usually temporary. Any other error
# is the client's fault, and retrying it would only repeat the
# mistake.
RETRY_STATUSES = (429, 500, 502, 503, 504)


class ApiError(Exception):
    """An HTTP request that failed for good, with its status and URL."""

    def __init__(self, status, url, message):
        super().__init__(f"{status} for {url}: {message}")
        self.status, self.url = status, url


def _utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


class ApiClient:
    """A client for a paginated JSON API that retries politely and keeps a log.

    A 429 or a temporary server error is retried up to max_retries times,
    after the wait that Retry-After asks for or, without one, a full-jitter
    wait between 0 and min(max_wait, backoff * 2**attempt) seconds. Other
    errors raise ApiError at once. Responses are cached by URL, and every
    attempt is appended to self.log. The API key is sent in a header and
    never logged. Pass sleep to replace time.sleep, for example in tests.
    """

    def __init__(self, base_url, api_key=None, max_retries=5, backoff=0.5,
                 max_wait=30.0, timeout=10.0, seed=0, sleep=time.sleep):
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self.backoff = backoff
        self.max_wait = max_wait
        self.timeout = timeout
        self.sleep = sleep
        self.log = []
        self.cache = {}
        self._api_key = api_key
        self._rng = np.random.default_rng(seed)

    def __repr__(self):
        # Never show the key, even in a traceback or a notebook
        # cell.
        return f"ApiClient({self.base_url!r}, {len(self.log)} requests logged)"

    def url(self, path, **params):
        """Returns the full URL for path with the query parameters encoded."""
        query = urllib.parse.urlencode(params)
        return f"{self.base_url}/{path.lstrip('/')}" + (f"?{query}" if query else "")

    def _delay(self, attempt, retry_after):
        """Seconds to wait before the next attempt."""
        if retry_after and retry_after.isdigit():
            # the server's request comes first
            return float(retry_after)
        cap = min(self.max_wait, self.backoff * 2 ** attempt)
        return float(self._rng.uniform(0, cap))

    def _request(self, url):
        """Makes one attempt. Returns (status, body, Retry-After or None)."""
        headers = {"Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return response.status, response.read(), None
        except urllib.error.HTTPError as error:
            with error:
                return error.code, error.read(), error.headers.get("Retry-After")
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            # no response at all: worth retrying
            return None, b"", None

    def get(self, path, **params):
        """Fetches path with query params and returns the decoded JSON body."""
        url = self.url(path, **params)
        if url in self.cache:
            self.log.append({
                "time": _utc_now(), "url": url, "status": "cached",
                "attempt": 0, "bytes": 0, "wait": 0.0})
            return self.cache[url]
        for attempt in range(self.max_retries + 1):
            status, body, retry_after = self._request(url)
            done = status == 200 or attempt == self.max_retries or (
                status is not None and status not in RETRY_STATUSES)
            wait = 0.0 if done else self._delay(attempt, retry_after)
            self.log.append({
                "time": _utc_now(), "url": url, "status": status,
                "attempt": attempt, "bytes": len(body), "wait": wait})
            if status == 200:
                self.cache[url] = json.loads(body)
                return self.cache[url]
            if done:
                detail = body.decode("utf-8", "replace")[:200] or "no response"
                raise ApiError(status, url, detail)
            self.sleep(wait)

    def get_all(self, path, per_page=100, **params):
        """Follows next_page from page 1 and returns all the rows.

        Raises ApiError if their number differs from the total reported.
        """
        rows, page = [], 1
        while page is not None:
            body = self.get(path, page=page, per_page=per_page, **params)
            rows.extend(body["data"])
            page = body["next_page"]
        if len(rows) != body["total"]:
            raise ApiError(
                200, self.url(path, **params),
                f"got {len(rows)} rows, but total is {body['total']}")
        return rows

    def get_table(self, path, dates=(), per_page=100, **params):
        """Returns get_all's rows as a Table, with the named columns as dates."""
        table = Table.from_rows(self.get_all(path, per_page=per_page, **params))
        for name in dates:
            text = table[name]
            table[name] = np.where(text == "", "NaT", text).astype("datetime64[D]")
        return table

    def provenance(self):
        """Summarizes the log: where the data came from, when, and at what cost."""
        statuses = {}
        for entry in self.log:
            key = str(entry["status"])
            statuses[key] = statuses.get(key, 0) + 1
        return {"source": self.base_url,
                "first_request": self.log[0]["time"] if self.log else None,
                "last_request": self.log[-1]["time"] if self.log else None,
                "attempts": len(self.log), "statuses": statuses,
                "urls": len({e["url"] for e in self.log}),
                "seconds_waited": round(sum(e["wait"] for e in self.log), 3)}


def sha256_file(path, chunk_size=1 << 20):
    """Returns the SHA-256 hash of a file's bytes as 64 hexadecimal digits."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value):
    """Returns the SHA-256 hash of a JSON-ready value, independent of key order."""
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_record(path, source, notes="", retrieved=None):
    """Describes one raw file for a manifest: name, size, hash, source, and time."""
    return {"file": os.path.basename(path), "bytes": os.path.getsize(path),
            "sha256": sha256_file(path), "source": source,
            "retrieved": retrieved or _utc_now(), "notes": notes}


def write_manifest(records, path):
    """Writes a list of provenance records as an indented JSON file."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
        f.write("\n")
