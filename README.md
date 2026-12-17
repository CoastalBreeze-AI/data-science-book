# Data Science: Foundations, Algorithms, and Practice — Code

The code for *Data Science: Foundations, Algorithms, and Practice*, by Kevin A. Lee, PhD, Book 2 of the Computer Science Series. The book teaches data science by building a small library, `tinyds`, from scratch in Python and NumPy, and applying it to a simulated subscription company whose true structure is known.

This repository matches the **first printing, 2026**. Corrections are listed in [ERRATA.md](ERRATA.md).

## What's here

| Item | Contents |
|---|---|
| `tinyds/` | The complete library: 17 modules and an empty `__init__.py`. The book prints the key parts of each module in its listings (Appendix A, Table A.1), with a `# ... omitted:` line where code is left out; this folder has every line. The company simulator, `data.py`, isn't printed at all |
| `tests/` | The library's tests, one file per chapter from 2 to 16, plus `test_appc.py` for the simulator of Appendix C (Appendix A, Section A.5) |
| `labs/` | Each chapter's lab listings that aren't module code, as one runnable script per chapter, generated from the chapter |
| `demos/` | Each chapter's script listings outside the lab section, as one runnable script per chapter, generated from the chapter. Where a lab continues the chapter's session, `labs/` repeats some of them |
| `appendices/` | The online supplements to Appendix A: the full mapping from `tinyds` to pandas, SQL, Matplotlib, SciPy, statsmodels, scikit-learn, and R (Section A.10), and the full troubleshooting table (Section A.12) |
| `diagrams/` | The book's 14 diagrams as SVG files, one per figure (`chNN/figNN_MM.svg` is Figure N.M). They're part of the book, not the code: see License below |
| `CHECKSUMS.txt` | The SHA-256 hash of every file in `tinyds/` |
| `ERRATA.md` | Corrections to the book and the code |

**Download it and use it.** `tinyds/` here is the finished library, so you don't need to type any module. The labs teach by having you read each module beside its listings, run the tests, break things on purpose to see what fails, and extend the code (Appendix A, Section A.4). Keep an untouched copy, so that you can go back to it after you change a module.

## Quick start

You need **Python 3.10 or newer** (the book was tested on Python 3.14.6) and **NumPy** (tested with 2.5.2). Nothing else: SQL comes from Python's `sqlite3`, and the charts are SVG files that a web browser opens.

No Git? On this page, choose **Code**, then **Download ZIP**, and unzip it. Otherwise, clone the repository:

```text
git clone https://github.com/coastalbreeze-ai/data-science-book.git
cd data-science-book
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install numpy
```

On Windows, also set `$env:PYTHONUTF8 = "1"` (Appendix A, Section A.2).

**Run the tests** from this folder:

```text
python -m unittest discover -s tests      # all 360 tests
python -m unittest tests.test_ch05        # one chapter's tests
```

**Run a lab script** from this folder. Charts land in `Figures/chNN/`, as the chapters say:

```text
python labs/ch02_tables_lab.py
```

Chapters 4 and 6 write data files to `raw/` (and Chapter 6 also to `clean/`), so run those two from an empty folder and delete it afterward:

```text
mkdir scratch
cd scratch
python ../labs/ch04_reading_data_lab.py
```

**Run a chapter's demonstrations** from this folder; they print the output shown in the book:

```text
python -X utf8 demos/ch03_demo.py
```

Run Chapters 4 and 6 from an empty folder, as for their lab scripts (`python -X utf8 ../demos/ch04_demo.py`). Most take a few seconds; Chapter 5's takes about five minutes, because some of its queries run before the index that speeds them up is added.

Each lab and demo script puts this folder on Python's path itself, so `tinyds` imports from anywhere. Your own scripts should live in this folder, next to `tinyds`, or set `PYTHONPATH` to it (Appendix A, Section A.6).

Printed numbers should match the book exactly, except timings and, on a different machine or BLAS library, the last digits of a few results (Appendix A, Section A.7).

## Checking `data.py`

The simulator generates every table the book analyzes, so a changed copy changes every number. Its SHA-256 hash must be the one printed in Appendix C, Section C.10:

```text
ba6835142273689964f98d22d356173e10ca9aaaf4c62a886a4964072841fd30
```

Check it with `sha256sum tinyds/data.py` (Linux), `shasum -a 256 tinyds/data.py` (macOS), or `(Get-FileHash tinyds\data.py).Hash` (Windows PowerShell). To check every file in the library, run `sha256sum -c CHECKSUMS.txt`. The repository's `.gitattributes` stops Git from converting line endings, which would change the hashes.

## What's not here

The solutions manual, the graded labs and their reference solutions, exam materials, slides, and other instructor materials are not in this repository. Instructors can request them by email at [instructors@coastalbreeze.ai](mailto:instructors@coastalbreeze.ai).

## License

The code in this repository is released under the [MIT License](LICENSE), copyright 2026 Kevin A. Lee. The book's text, including the appendix text in `appendices/`, is not covered by that license; it remains under the book's copyright, all rights reserved. The diagrams in `diagrams/` are part of the book too: they are copyright 2026 Kevin A. Lee, all rights reserved, and not covered by the MIT License.
