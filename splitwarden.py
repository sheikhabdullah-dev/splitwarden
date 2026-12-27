"""Find rows, groups and dates that leak between the splits of a dataset."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import blake2b
from itertools import combinations
from pathlib import Path

__version__ = "0.1.0"

# The values pandas reads as missing by default.
MISSING = {"", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN",
           "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null"}
INTEGER = re.compile(r"[+-]?(?:0|[1-9]\d*)")
DECIMAL = re.compile(r"[+-]?(?:0|[1-9]\d*)?(?:\.\d*)?(?:[eE][+-]?\d+)?")
PUNCTUATION = re.compile(r"[.,;:!?'\"`\u2018\u2019\u201c\u201d\u2026()\[\]{}]")
MAX_EXAMPLES = 5


class InputError(ValueError):
    """The input cannot be checked. The message is written for the user."""


@dataclass
class Finding:
    """One kind of leak between two splits, or one warning about a single split."""

    check: str
    splits: tuple[str, ...]
    count: int
    total: int
    message: str
    leak: bool = True
    examples: list[str] = field(default_factory=list)


@dataclass
class Report:
    rows: dict[str, int]
    columns: list[str]
    findings: list[Finding]

    @property
    def ok(self) -> bool:
        return not any(f.leak for f in self.findings)

    def to_dict(self) -> dict:
        return {"ok": self.ok, **asdict(self)}


@dataclass
class _Split:
    name: str
    columns: list[str]
    rows: list[tuple[int, dict[str, str]]]


def _number(text: str) -> float | None:
    """The value of a plain number. Codes such as 007 stay text."""
    if not any(c.isdigit() for c in text) or not DECIMAL.fullmatch(text):
        return None
    value = float(text)
    return value if math.isfinite(value) else None


@lru_cache(maxsize=2**16)
def _exact(text: str) -> str:
    """One spelling per value, so 63, 63.0 and 6.3e1 match, as do Windows and Unix line ends."""
    text = text.replace("\r\n", "\n").strip()
    if text in MISSING:
        return ""
    if INTEGER.fullmatch(text):
        return str(int(text)) if len(text) < 4000 else text
    value = _number(text)
    if value is None:
        return text
    return str(int(value)) if value.is_integer() and abs(value) < 2**53 else repr(value)


def _near(text: str, digits: int) -> str:
    """Like _exact, but ignores case, punctuation, spacing and small differences after the decimal point."""
    text = _exact(text)
    value = _number(text)
    if value is None:
        return " ".join(PUNCTUATION.sub(" ", text.casefold()).split()) or text
    # Whole numbers are never rounded, so the years 2019 and 2021 stay different.
    return _exact(f"{value:.0f}" if abs(value) >= 10**digits else f"{value:.{digits}g}")


def _keys(split: _Split, columns: list[str], clean: Callable[[str], str]) -> list[bytes]:
    """A short fingerprint of each row, so two rows match when every cleaned value does."""
    return [blake2b(repr([clean(row.get(name, "")) for name in columns]).encode(), digest_size=16).digest()
            for _, row in split.rows]


def _text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    return str(value)


def _read_csv(path: Path, delimiter: str) -> tuple[list[str], list[tuple[int, dict[str, str]]]]:
    csv.field_size_limit(2**31 - 1)  # the default refuses long documents
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter=delimiter, strict=True)
        header = [name.strip() for name in next(reader, [])]
        if not header:
            raise InputError("the file is empty")
        repeated = [name for name, n in Counter(header).items() if n > 1]
        if repeated:
            raise InputError(f"column {repeated[0]!r} appears more than once")
        rows, line = [], reader.line_num + 1
        for values in reader:
            if values:
                if len(values) != len(header):
                    raise InputError(f"line {line}: expected {len(header)} values, found {len(values)}")
                rows.append((line, dict(zip(header, values))))
            line = reader.line_num + 1
    return header, rows


def _read_jsonl(path: Path) -> tuple[list[str], list[tuple[int, dict[str, str]]]]:
    columns: dict[str, None] = {}
    rows = []
    with path.open(encoding="utf-8-sig") as handle:
        for line, text in enumerate(handle, 1):
            if not text.strip():
                continue
            record = json.loads(text)
            if not isinstance(record, dict):
                raise InputError(f"line {line}: expected a JSON object")
            columns.update(dict.fromkeys(record))
            rows.append((line, {name: _text(value) for name, value in record.items()}))
    return list(columns), rows


def _read(path: Path) -> _Split:
    suffix, name = path.suffix.lower(), path.as_posix()
    try:
        if suffix in (".csv", ".tsv"):
            columns, rows = _read_csv(path, "\t" if suffix == ".tsv" else ",")
        elif suffix in (".jsonl", ".ndjson"):
            columns, rows = _read_jsonl(path)
        else:
            raise InputError("use a .csv, .tsv, .jsonl or .ndjson file")
    except OSError as error:
        raise InputError(f"{name}: {error.strerror or error}") from None
    except UnicodeDecodeError:
        raise InputError(f"{name}: the file is not UTF-8 text") from None
    except (InputError, csv.Error, json.JSONDecodeError) as error:
        raise InputError(f"{name}: {error}") from None
    if not rows:
        raise InputError(f"{name}: the file has no data rows")
    return _Split(name, columns, rows)


def _divide(split: _Split, column: str) -> list[_Split]:
    """Turn one file with a split column into one split per value, in order of appearance."""
    if column not in split.columns:
        raise InputError(f"{split.name}: no column named {column!r}")
    parts: dict[str, _Split] = {}
    columns = [name for name in split.columns if name != column]
    for line, row in split.rows:
        name = row.get(column, "").strip()
        if not name:
            raise InputError(f"{split.name}, line {line}: {column!r} is empty")
        parts.setdefault(name, _Split(name, columns, [])).rows.append((line, row))
    return list(parts.values())


def _when(text: str, where: str) -> float | None:
    """A date or number as a value that sorts by time. Dates without a zone count as UTC."""
    text = text.strip()
    if text in MISSING:
        return None
    value = _number(text)
    if value is not None:
        return value
    try:
        moment = datetime.fromisoformat(re.sub(r"[zZ]$", "+00:00", text))
    except ValueError:
        raise InputError(f"{where}: {text!r} is not an ISO date or a number") from None
    return (moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)).timestamp()


def _percent(count: int, total: int) -> str:
    share = 100 * count / total
    return "less than 0.1%" if 0 < share < 0.1 else f"{share:.1f}%"


def _first_lines(keys: Sequence[bytes], split: _Split) -> dict[bytes, int]:
    lines: dict[bytes, int] = {}
    for key, (line, _) in zip(keys, split.rows):
        lines.setdefault(key, line)
    return lines


def _row_numbers(splits: list[_Split], columns: list[str]) -> Iterator[Finding]:
    """A column that just counts rows makes every row look different and hides copies."""
    total = sum(len(split.rows) for split in splits)
    for name in columns if len(columns) > 1 and total > 2 else ():
        values = set()
        for text in (_exact(row.get(name, "")) for split in splits for _, row in split.rows):
            if not INTEGER.fullmatch(text) or text in values:
                break
            values.add(text)
        else:
            numbers = [int(text) for text in values]
            if max(numbers) - min(numbers) == total - 1:
                yield Finding("row numbers", tuple(split.name for split in splits), total, total,
                              f"{name!r} looks like a row number, which hides copied rows. "
                              f"Leave it out with --ignore {name}", leak=False)


def _compare(a: _Split, b: _Split, exact: dict[str, list[bytes]], near: dict[str, list[bytes]],
             target: str | None, group: str | None, time: str | None) -> Iterator[Finding]:
    pair, total = (a.name, b.name), len(b.rows)

    seen = _first_lines(exact[a.name], a)
    copies = [(line, seen[key]) for key, (line, _) in zip(exact[b.name], b.rows) if key in seen]
    if copies:
        yield Finding("copied rows", pair, len(copies), total,
                      f"{len(copies)} of {total} rows ({_percent(len(copies), total)}) in {b.name} are also in {a.name}",
                      examples=[f"line {new} copies line {old}" for new, old in copies[:MAX_EXAMPLES]])

    if copies and target and target in a.columns and target in b.columns:
        labels_a, labels_b = ({line: _exact(row.get(target, "")) for line, row in s.rows} for s in (a, b))
        clashes = [(new, old) for new, old in copies if labels_a[old] != labels_b[new]]
        if clashes:
            yield Finding("conflicting labels", pair, len(clashes), len(copies),
                          f"{len(clashes)} of those {len(copies)} copies have a different {target!r}", leak=False,
                          examples=[f"line {new} says {labels_b[new]!r}, line {old} says {labels_a[old]!r}"
                                    for new, old in clashes[:MAX_EXAMPLES]])

    if near:
        similar = _first_lines(near[a.name], a)
        close = [(line, similar[key]) for key, exact_key, (line, _) in zip(near[b.name], exact[b.name], b.rows)
                 if key in similar and exact_key not in seen]
        if close:
            yield Finding("near copies", pair, len(close), total,
                          f"{len(close)} of {total} rows ({_percent(len(close), total)}) in {b.name} "
                          f"nearly match a row in {a.name}",
                          examples=[f"line {new} is close to line {old}" for new, old in close[:MAX_EXAMPLES]])

    if group:
        groups_a = {_exact(row.get(group, "")) for _, row in a.rows} - {""}
        shared = Counter(value for _, row in b.rows if (value := _exact(row.get(group, ""))) in groups_a)
        if shared:
            count = sum(shared.values())
            yield Finding("shared groups", pair, count, total,
                          f"{len(shared)} values of {group!r} are in both {a.name} and {b.name}, "
                          f"covering {count} of {total} rows ({_percent(count, total)}) in {b.name}",
                          examples=[f"{value!r} has {n} row{'s' if n > 1 else ''}"
                                    for value, n in shared.most_common(MAX_EXAMPLES)])

    if time:
        times_a, times_b = ([(line, _when(row.get(time, ""), f"{s.name}, line {line}")) for line, row in s.rows]
                            for s in (a, b))
        last = max(((when, line) for line, when in times_a if when is not None), default=None)
        early = [line for line, when in times_b if last and when is not None and when <= last[0]]
        if early:
            yield Finding("overlapping dates", pair, len(early), total,
                          f"{len(early)} of {total} rows ({_percent(len(early), total)}) in {b.name} "
                          f"are not later than the last {time!r} in {a.name} (line {last[1]})",
                          examples=[f"line {line}" for line in early[:MAX_EXAMPLES]])


def check(paths: Sequence[str | Path], *, split_column: str | None = None, target: str | None = None,
          group: str | None = None, time: str | None = None, ignore: Sequence[str] = (),
          near: int | None = None) -> Report:
    """Compare every pair of splits. List them in the order they are used: train, validation, test.

    ``near`` also looks for near copies, with numbers rounded to that many significant digits.
    """
    if near is not None and near < 1:
        raise InputError("near must be 1 or more")
    splits = [_read(Path(path)) for path in paths]
    if split_column:
        if len(splits) != 1:
            raise InputError("a split column needs exactly one file")
        splits = _divide(splits[0], split_column)
        if len(splits) < 2:
            raise InputError(f"{split_column!r} has only one value, so there is nothing to compare")
    if len(splits) < 2:
        raise InputError("give at least two files, or one file and a split column")
    if len({split.name for split in splits}) != len(splits):
        raise InputError("the same file is listed twice")

    present = {name for split in splits for name in split.columns}
    for name in [target, *ignore]:
        if name and name not in present:
            raise InputError(f"no file has a column named {name!r}")
    for name in filter(None, [group, time]):
        for split in splits:
            if name not in split.columns:
                raise InputError(f"{split.name}: no column named {name!r}")

    # Test files often lack the target, so rows are compared on the columns every split has.
    columns = [name for name in splits[0].columns
               if name not in {target, *ignore} and all(name in split.columns for split in splits)]
    if not columns:
        raise InputError("the splits have no columns in common to compare")

    exact = {split.name: _keys(split, columns, _exact) for split in splits}
    loose = {split.name: _keys(split, columns, lambda text: _near(text, near)) for split in splits} if near else {}
    findings = [finding for a, b in combinations(splits, 2)
                for finding in _compare(a, b, exact, loose, target, group, time)]
    findings += _row_numbers(splits, columns)
    for split in splits:
        extra = len(split.rows) - len(set(exact[split.name]))
        if extra:
            findings.append(Finding("repeated rows", (split.name,), extra, len(split.rows),
                                    f"{extra} of {len(split.rows)} rows ({_percent(extra, len(split.rows))}) "
                                    f"in {split.name} repeat an earlier row", leak=False))
    return Report({split.name: len(split.rows) for split in splits}, columns, findings)


def _show(report: Report) -> str:
    lines = [f"Compared {len(report.columns)} columns in "
             + ", ".join(f"{name} ({count} rows)" for name, count in report.rows.items())]
    for finding in report.findings:
        lines.append(f"\n{'LEAK' if finding.leak else 'NOTE'}  {finding.check}: {finding.message}")
        lines += [f"      {example}" for example in finding.examples]
        if finding.examples and finding.check != "shared groups" and finding.count > len(finding.examples):
            lines.append(f"      and {finding.count - len(finding.examples)} more")
    lines.append("\nNo leaks found." if report.ok else "\nLeaks found. Scores on these splits may be too high.")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="splitwarden", description=__doc__,
                                     epilog="Exits with 0 if no leak was found, 1 if one was, and 2 for bad input.")
    parser.add_argument("files", nargs="+", help="splits in the order they are used: train, validation, test")
    parser.add_argument("--split-column", metavar="COLUMN", help="read the splits from this column of one file")
    parser.add_argument("--target", metavar="COLUMN", help="the label, left out when rows are compared")
    parser.add_argument("--group", metavar="COLUMN", help="values that must stay in one split, such as a patient id")
    parser.add_argument("--time", metavar="COLUMN", help="each split must be later than the one before")
    parser.add_argument("--ignore", metavar="COLUMN", action="append", default=[],
                        help="leave this column out, such as a row number (repeat for more)")
    parser.add_argument("--near", metavar="DIGITS", type=int, nargs="?", const=3,
                        help="also find near copies, rounding numbers to DIGITS significant digits (default 3)")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")  # Windows consoles cannot print every character
    try:
        report = check(args.files, split_column=args.split_column, target=args.target, group=args.group,
                       time=args.time, ignore=args.ignore, near=args.near)
    except InputError as error:
        print(f"splitwarden: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report.to_dict(), indent=2) if args.json else _show(report))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
