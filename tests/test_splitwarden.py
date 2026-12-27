import json
import subprocess
import sys
from pathlib import Path

import pytest

import splitwarden
from splitwarden import InputError, check, main

ROOT = Path(__file__).parent.parent


@pytest.fixture
def write(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def _write(**files):
        names = []
        for name, text in files.items():
            stem, _, suffix = name.rpartition("_")
            Path(f"{stem}.{suffix}").write_text(text, encoding="utf-8")
            names.append(f"{stem}.{suffix}")
        return names
    return _write


def found(report):
    return {(f.check, f.splits): f.count for f in report.findings}


def test_clean_splits_pass(write):
    report = check(write(train_csv="a,b\n1.5,x\n2.5,y\n", test_csv="a,b\n3.5,x\n"))
    assert report.ok and report.findings == []
    assert report.rows == {"train.csv": 2, "test.csv": 1}


def test_copied_rows_are_counted_in_the_later_split(write):
    report = check(write(train_csv="a,b\n1.5,x\n2.5,y\n", test_csv="a,b\n2.5,y\n2.5,y\n9.5,z\n"))
    assert not report.ok
    leak = report.findings[0]
    assert (leak.check, leak.count, leak.total) == ("copied rows", 2, 3)
    assert leak.examples == ["line 2 copies line 3", "line 3 copies line 3"]


def test_every_pair_is_compared(write):
    report = check(write(train_csv="a\nx\ny\n", val_csv="a\ny\nz\n", test_csv="a\nz\nx\n"))
    assert found(report) == {("copied rows", ("train.csv", "val.csv")): 1,
                             ("copied rows", ("train.csv", "test.csv")): 1,
                             ("copied rows", ("val.csv", "test.csv")): 1}


@pytest.mark.parametrize("left, right, same", [
    ("63", "63.0", True), ("0.1", ".10", True), ("1e3", "1000", True), ("-0", "0", True), (" x ", "x", True),
    ("NaN", "", True), ("NA", "null", True),
    ("007", "7", False), ("9007199254740993", "9007199254740992", False), ("x", "X", False), ("1", "1.0001", False),
    ("nan ", "banana", False), ("e", "0", False), (".", "0", False),
])
def test_values_match_by_meaning(left, right, same):
    assert (splitwarden._exact(left) == splitwarden._exact(right)) is same


@pytest.mark.parametrize("left, right, same", [
    ("1.2341", "1.2339", True), ("Hello, World!", "hello world", True), ("63.0001", "63", True),
    ("1234.2", "1234", True), ("0.00012341", "0.00012339", True),
    ("2019", "2021", False), ("1.23", "1.24", False), (">50K", "<=50K", False), ("C++", "C", False),
    ("!", "?", False), ("5", "-5", False),
])
def test_near_values(left, right, same):
    assert (splitwarden._near(left, 3) == splitwarden._near(right, 3)) is same


def test_moving_text_between_columns_is_not_a_copy(write):
    assert check(write(train_csv="a,b\nxy,z\n", test_csv="a,b\nx,yz\n")).ok


def test_near_copies_are_opt_in_and_exclude_exact_ones(write):
    files = write(train_csv="text,n\nGood film!,1.0001\nBad film,2.5\n",
                  test_csv="text,n\ngood film,1.0002\nBad film,2.5\n")
    assert found(check(files)) == {("copied rows", ("train.csv", "test.csv")): 1}
    report = check(files, near=3)
    assert found(report) == {("copied rows", ("train.csv", "test.csv")): 1, ("near copies", ("train.csv", "test.csv")): 1}
    assert report.findings[1].examples == ["line 2 is close to line 2"]


def test_target_is_left_out_and_clashes_are_reported(write):
    files = write(train_csv="a,y\nx,0\nz,1\n", test_csv="a,y\nx,1\nz,1\n")
    assert found(check(files)) == {("copied rows", ("train.csv", "test.csv")): 1}
    report = check(files, target="y")
    assert report.columns == ["a"]
    assert [(f.check, f.count, f.leak) for f in report.findings] == [("copied rows", 2, True),
                                                                    ("conflicting labels", 1, False)]
    assert report.findings[1].examples == ["line 2 says '1', line 2 says '0'"]


def test_test_file_without_target(write):
    report = check(write(train_csv="a,y\nx,0\n", test_csv="a\nx\n"), target="y")
    assert found(report) == {("copied rows", ("train.csv", "test.csv")): 1}


def test_columns_can_be_in_another_order(write):
    assert not check(write(train_csv="a,b\n1.5,x\n", test_csv="b,a\nx,1.5\n")).ok


def test_shared_groups(write):
    files = write(train_csv="who,v\namna,1.5\nbilal,2.5\n,3.5\n", test_csv="who,v\nbilal,4.5\nbilal,5.5\n,6.5\nsara,7.5\n")
    report = check(files, group="who")
    leak = report.findings[0]
    assert (leak.check, leak.count, leak.total, leak.examples) == ("shared groups", 2, 4, ["'bilal' has 2 rows"])


@pytest.mark.parametrize("train, test, early", [
    (["2024-01-01", "2024-03-01"], ["2024-02-01", "2024-03-01", "2024-04-01", ""], 2),
    (["2024-01-01T10:00:00Z"], ["2024-01-01T11:00:00+05:00", "2024-01-01T10:00:01"], 1),
    (["2023", "2024"], ["2024", "2025"], 1),
    (["2024-01-01"], ["2024-01-02"], 0),
    ([""], ["2024-01-02"], 0),
])
def test_overlapping_dates(write, train, test, early):
    files = write(train_csv="t,v\n" + "".join(f"{t},a{i}\n" for i, t in enumerate(train)),
                  test_csv="t,v\n" + "".join(f"{t},b{i}\n" for i, t in enumerate(test)))
    counts = found(check(files, time="t"))
    assert counts.get(("overlapping dates", ("train.csv", "test.csv")), 0) == early


def test_row_number_column_is_pointed_out(write):
    files = write(train_csv="id,a\n1,x\n2,y\n", test_csv="id,a\n3,x\n4,z\n")
    report = check(files)
    assert report.ok and [f.check for f in report.findings] == ["row numbers"]
    assert found(check(files, ignore=["id"])) == {("copied rows", ("train.csv", "test.csv")): 1}


def test_split_column(write):
    report = check(write(all_csv="split,a\ntrain,x\ntest,x\ntrain,y\n"), split_column="split")
    assert report.rows == {"train": 2, "test": 1}
    assert report.findings[0].examples == ["line 3 copies line 2"]


def test_repeats_inside_one_split_are_only_a_note(write):
    report = check(write(train_csv="a\nx\nx\nx\n", test_csv="a\ny\n"))
    assert report.ok and found(report) == {("repeated rows", ("train.csv",)): 2}


def test_jsonl_tsv_and_quoted_newlines(write):
    files = write(train_jsonl='{"q": "a\\nb", "n": 1, "tags": {"x": 1, "y": 2}}\n\n{"q": "c", "n": null}\n',
                  test_tsv='q\tn\ttags\n"a\nb"\t1.0\t"{""x"": 1, ""y"": 2}"\nc\t\t\n')
    report = check(files)
    assert report.findings[0].examples == ["line 2 copies line 1", "line 4 copies line 3"]


def test_line_ends_from_windows_and_unix_match(tmp_path):
    (tmp_path / "train.csv").write_bytes(b'q\r\n"a\r\nb"\r\n')
    (tmp_path / "test.csv").write_bytes(b'q\n"a\nb"\n')
    assert not check([tmp_path / "train.csv", tmp_path / "test.csv"]).ok


def test_long_documents(write):
    text = "word " * 40_000
    assert not check(write(train_csv=f"a\n{text}\n", test_csv=f"a\n{text}\n")).ok


@pytest.mark.parametrize("files, options, message", [
    ({"a_csv": "x\n1\n"}, {}, "at least two files"),
    ({"a_csv": "", "b_csv": "x\n1\n"}, {}, "a.csv: the file is empty"),
    ({"a_csv": "x\n", "b_csv": "x\n1\n"}, {}, "no data rows"),
    ({"a_csv": "x,x\n1,2\n", "b_csv": "x\n1\n"}, {}, "more than once"),
    ({"a_csv": "x,y\n1,2\n\n3\n", "b_csv": "x\n1\n"}, {}, "a.csv: line 4: expected 2 values, found 1"),
    ({"a_csv": 'x\n"1\n', "b_csv": "x\n1\n"}, {}, "a.csv: "),
    ({"a_jsonl": "[1]\n", "b_csv": "x\n1\n"}, {}, "expected a JSON object"),
    ({"a_jsonl": "{\n", "b_csv": "x\n1\n"}, {}, "a.jsonl: "),
    ({"a_txt": "x\n", "b_csv": "x\n1\n"}, {}, "use a .csv"),
    ({"a_csv": "x\n1\n", "b_csv": "y\n1\n"}, {}, "no columns in common"),
    ({"a_csv": "x\n1\n", "b_csv": "x\n1\n"}, {"target": "z"}, "no file has a column named 'z'"),
    ({"a_csv": "x\n1\n", "b_csv": "x\n1\n"}, {"ignore": ["z"]}, "no file has a column named 'z'"),
    ({"a_csv": "x\n1\n", "b_csv": "x,g\n1,1\n"}, {"group": "g"}, "a.csv: no column named 'g'"),
    ({"a_csv": "x\n1\n", "b_csv": "x\nsoon\n"}, {"time": "x"}, "b.csv, line 2: 'soon' is not"),
    ({"a_csv": "x\n1\n", "b_csv": "x\n1\n"}, {"near": 0}, "near must be"),
    ({"a_csv": "x\n1\n", "b_csv": "x\n1\n"}, {"split_column": "x"}, "exactly one file"),
    ({"a_csv": "x,s\n1,a\n"}, {"split_column": "s"}, "only one value"),
    ({"a_csv": "x,s\n1,a\n1,\n"}, {"split_column": "s"}, "line 3: 's' is empty"),
])
def test_bad_input_is_explained(write, files, options, message):
    with pytest.raises(InputError) as error:
        check(write(**files), **options)
    assert message in str(error.value)


def test_missing_binary_and_repeated_files(write, tmp_path):
    good, = write(a_csv="x\n1\n")
    (tmp_path / "b.csv").write_bytes(b"x\n\xff\xfe\n")
    for paths, message in ((["none.csv", good], "none.csv: "), (["b.csv", good], "not UTF-8"), ([good, good], "listed twice")):
        with pytest.raises(InputError) as error:
            check(paths)
        assert message in str(error.value)


def test_command_line(write, capsys):
    train, test, clean = write(train_csv="a\nx\n", test_csv="a\nx\n", clean_csv="a\nz\n")
    assert main([train, clean]) == 0
    assert "No leaks found." in capsys.readouterr().out
    assert main([train, test]) == 1
    assert "1 of 1 rows (100.0%) in test.csv are also in train.csv" in capsys.readouterr().out
    assert main([train, test, "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False
    assert main([train, "none.csv"]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.startswith("splitwarden: none.csv")


def test_example_in_the_readme_is_current():
    done = subprocess.run([sys.executable, "splitwarden.py", "examples/train.csv", "examples/test.csv", "--target",
                           "disease", "--group", "patient", "--time", "visit"], cwd=ROOT, capture_output=True, text=True, check=False)
    assert done.returncode == 1
    assert done.stdout in (ROOT / "README.md").read_text(encoding="utf-8")
