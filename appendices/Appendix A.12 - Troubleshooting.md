## A.12 Troubleshooting

This is an online supplement to Appendix A of *Data Science: Foundations, Algorithms, and Practice*. It is the full text of Section A.12, which the book condenses to the most common problems. Section numbers refer to the book.

Most of these problems came up while this book's code was being tested.

| Symptom | Likely cause | What to try |
|---|---|---|
| `ModuleNotFoundError: No module named 'tinyds'` | The folder that contains `tinyds` isn't on Python's path. Often the script is saved in another folder, or Python was started elsewhere | Run from the project folder, or set `PYTHONPATH` (Section A.6) |
| `ModuleNotFoundError: No module named 'tinyds.regress'` | You haven't built that module yet, or a module you built imports one you skipped | Build it from the listings in Table A.1, then rerun. Check the last column of Table A.1 |
| `ModuleNotFoundError: No module named 'tinyds.data'` in Chapter 1 or 2 | The simulator hasn't been downloaded | Download `data.py` and check its hash (Appendix C, Section C.10) |
| `ImportError: cannot import name ... from 'tinyds...'` | The listing that defines it hasn't been added yet, or its name was mistyped | Check Table A.1, and compare the spelling with the listing |
| The Chapter 7 tests fail on `lscv_bandwidth` | Listing 7.28, in the Advanced section, is missing from `explore.py` | Add it (Section A.4) |
| Your change to a module has no effect | Python is still using the version it imported earlier | Restart Python, or the notebook's kernel |
| `NameError: name 'company' is not defined` | A listing that continues a session was run on its own | Run the chapter's earlier listings in the same session first (Section A.6) |
| A `Figures` folder appears somewhere unexpected | A chart listing was run from another folder | Run it from the project folder (Section A.6) |
| `python` opens the Microsoft Store | Windows' app execution alias for Python | Install Python, or turn the alias off and use `py` (Section A.2) |
| `error: externally-managed-environment` from `pip` | The system's Python refuses packages outside a virtual environment | Create and activate a virtual environment (Section A.2) |
| PowerShell won't run `Activate.ps1` | The execution policy blocks scripts | See Section A.2 |
| `DeprecationWarning: The 'generic' unit for NumPy timedelta is deprecated` | Adding a bare integer to a date, such as `month + 1` | Add an explicit unit: `month + np.timedelta64(1, "M")` (Section 2.4) |
| A duration of about $-9.2 \times 10^{18}$ days | Converting a difference that involves NaT, such as an active customer's `end_date`, with `.astype(int)` or `.astype(float)` | Mask NaT first with `np.isnat`, or use the snapshot date for active customers |
| `len(table)` gives a small number | `len` counts a `Table`'s columns, because it's a `dict` | Use `table.num_rows` |
| `ValueError: The truth value of an array ... is ambiguous` when comparing tables | `table1 == table2` compares arrays | Use `table1.equals(table2)` |
| A round-tripped table isn't `equals` to the original | A column came back with another dtype, such as ZIP codes read as integers or an integer column with gaps read as floats | Compare the two tables' `repr`, and pass `dtypes` to `read_csv` (Section 4.8) |
| ZIP codes lose their leading zero | A reader converted an identifier to a number | Keep identifiers as strings; `tinyds.io.read_csv` does, and pandas needs `dtype=str` |
| Garbled names, or `UnicodeEncodeError: 'charmap' codec can't encode character ...` | A Windows console or redirected output using a legacy encoding | Set `PYTHONUTF8` to `1` (Section A.2) |
| `ValueError` naming a line and byte when reading a file | The file isn't in the encoding you asked for, such as the Latin-1 partner file read as UTF-8 | Pass the right `encoding`, or try `guess_encoding` (Chapter 4) |
| A file's hash differs from the book's, though its contents look the same | Line endings differ between systems (Section A.7) | Expected for `tickets.jsonl`, `plans.json`, and `write_manifest`'s output off Windows |
| Hashes change after a Git checkout | Git converted line endings | Mark the files `-text` in `.gitattributes` (Section A.7) |
| The API client times out or gets errors from a proxy | `HTTP_PROXY` is set, or security software blocks local servers | Set `NO_PROXY` (Section A.8) |
| `OSError: [Errno 98] Address already in use`, or responses that don't match your server | A fixed port is already in use by an earlier server | Use `port=0` and `base_url`, and shut servers down (Section A.8) |
| Chapter 4's lab pauses for seconds at a time | The client is honoring `Retry-After` | Expected; pass `retry_after=0` when you only want to test (Section A.7) |
| An `EXPLAIN QUERY PLAN` worded differently from Chapter 5's | A different SQLite version | Compare the plan's structure (Section A.9) |
| `sqlite3.OperationalError: near "...": syntax error` on a query of your own | A feature newer than your SQLite, or another database's syntax | Check `sqlite3.sqlite_version`, and the list in Section A.9 |
| `RuntimeWarning` from `Logit` about convergence or large coefficients | Separation: a column predicts the outcome perfectly in some group | Find the column or level responsible, and don't trust the coefficients until you've dealt with it |
| `ValueError` from `design_matrix` about missing values | Rows with NaN or `""` in a model column | Drop or impute those rows first, and say how many |
| Results close to, but not exactly, the printed ones | A different machine, BLAS library, or NumPy version | Normal, within the limits in Section A.7 |
| A command stalls for a minute in the project folder | A cloud-synced folder is downloading or uploading files | See Section A.3 |

*Table A.6: Common problems.*

When something goes wrong, make the problem smaller before you try to fix it. Rerun on a few hundred rows, print the shapes, types, and missing counts of each table at each step, and run the tests for the chapter you're working on. Most bugs in this book's labs show up as a wrong row count, a NaN, or a test that fails, long before they show up as a wrong answer.
