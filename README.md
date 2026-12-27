# Splitwarden

[![tests](https://github.com/sheikhabdullah-dev/splitwarden/actions/workflows/tests.yml/badge.svg)](https://github.com/sheikhabdullah-dev/splitwarden/actions/workflows/tests.yml)

Is your model good, or has it already seen the test? Splitwarden finds rows, groups and dates that leak between the splits of a dataset. It is one Python file with no dependencies, and it runs in a terminal, as a pre-commit hook or as a GitHub Action.

## Why it matters

A [popular heart disease file](https://github.com/sheikhabdullah-dev/mirrorbeat) has 1,025 rows but only 302 different patients. Shuffle it, keep 20% for testing, and Splitwarden reports:

```
LEAK  copied rows: 198 of 205 rows (96.6%) in test.csv are also in train.csv
```

A random forest scores 99.5% on that file and 82.0% once each patient appears only once.

## Quick start

You need Python 3.10 or later.

```bash
pip install git+https://github.com/sheikhabdullah-dev/splitwarden
```

```bash
splitwarden train.csv test.csv --target label
```

List the files in the order you use them: train, validation, test. It reads CSV, TSV and JSON Lines. If one file holds every split, name the column that says which is which:

```bash
splitwarden data.csv --split-column split --target label
```

## What it finds

| Check | Turn on with | Fails |
|---|---|---|
| The same row in two splits | always on | Yes |
| Rows that match apart from case, punctuation or small decimals | `--near` | Yes |
| A patient, user or shop in two splits | `--group COLUMN` | Yes |
| Test rows that are not later than the training rows | `--time COLUMN` | Yes |
| Copies whose labels disagree | `--target COLUMN` | No, a note |
| Rows repeated inside one split | always on | No, a note |
| A row number column that hides copies | always on | No, a note |

Values match by meaning, so `63` equals `63.0` and `NA` equals an empty cell, but the code `007` is not `7`.

## Example

The files in [`examples`](examples) hold invented patients:

```bash
splitwarden examples/train.csv examples/test.csv --target disease --group patient --time visit
```

```
Compared 4 columns in examples/train.csv (6 rows), examples/test.csv (4 rows)

LEAK  copied rows: 1 of 4 rows (25.0%) in examples/test.csv are also in examples/train.csv
      line 2 copies line 3

NOTE  conflicting labels: 1 of those 1 copies have a different 'disease'
      line 2 says '1', line 3 says '0'

LEAK  shared groups: 2 values of 'patient' are in both examples/train.csv and examples/test.csv, covering 2 of 4 rows (50.0%) in examples/test.csv
      'P02' has 1 row
      'P03' has 1 row

LEAK  overlapping dates: 2 of 4 rows (50.0%) in examples/test.csv are not later than the last 'visit' in examples/train.csv (line 7)
      line 2
      line 3

Leaks found. Scores on these splits may be too high.
```

It exits with 0 if no leak was found, 1 if one was, and 2 for bad input. Add `--json` for a report that other programs can read.

## Stop leaks before they are committed

In `.pre-commit-config.yaml`:

```yaml
repos:
  - repo: https://github.com/sheikhabdullah-dev/splitwarden
    rev: b93049e4779fccd7908b942a3d1e7c5a1509d8b4
    hooks:
      - id: splitwarden
        args: [data/train.csv, data/test.csv, --target, label]
```

In a GitHub workflow:

```yaml
- uses: sheikhabdullah-dev/splitwarden@b93049e4779fccd7908b942a3d1e7c5a1509d8b4
  with:
    args: data/train.csv data/test.csv --target label
```

In your own tests:

```python
from splitwarden import check

def test_no_leaks():
    report = check(["data/train.csv", "data/test.csv"], target="label")
    assert report.ok, report.findings
```

## Limits

- **Matching rows can be innocent.** With a few simple columns, two different people can share every value. Look at the examples before you delete anything.
- **Near copies are found by rounding**, so two close numbers on either side of a rounding step are missed. It does not recognise paraphrased text.
- **It cannot see leaks inside a column**, such as a feature worked out from the label.
- **It keeps the files in memory.** Checking 500,000 rows of 12 numbers took 12 seconds and about 700 MB, or 34 seconds with `--near`.

## Development

```bash
pip install pytest
pytest
```

Bug reports and ideas are welcome in the issues. [MIT licence](LICENSE). Built with AI assistance.
