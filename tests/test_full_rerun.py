import shutil

import pandas as pd

from common.full_rerun import compare_csv, compare_text


def test_compare_csv(tmp_path):
    old = tmp_path / "old.csv"
    shutil.copy2("results/improve.csv", old)
    new = tmp_path / "new.csv"
    df = pd.read_csv(old)
    df["git_commit"], df["written_at"] = "abc", "later"          # ignored columns
    df.to_csv(new, index=False)
    assert compare_csv(old, new)[0] == "same"
    df.loc[0, "f1"] += 1e-5
    df.to_csv(new, index=False)
    assert compare_csv(old, new)[0] == "same (float noise)"
    df.loc[0, "f1"] += 0.01
    df.to_csv(new, index=False)
    assert compare_csv(old, new)[0] == "DIFFERENT"
    assert compare_csv(old, tmp_path / "nope.csv")[0] == "MISSING"
    shutil.copy2(old, new)
    assert compare_csv(old, new)[0] == "NOT RERUN"


def test_compare_text(tmp_path):
    a, b = tmp_path / "a.md", tmp_path / "b.md"
    a.write_text("x\ny\n"), b.write_text("x\ny\n")
    assert compare_text(a, b)[0] == "same"
    b.write_text("x\nz\nw\n")
    assert compare_text(a, b) == ("DIFFERENT", "2 lines differ")
